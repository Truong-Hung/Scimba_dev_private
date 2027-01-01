"""Collection of methods for solving PDEs using discrete PINNs."""

import copy
import warnings
from typing import Any, Callable

import scimba
from scimba_jax.domains.meshless_domains.base import VolumetricDomain
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa E501
    AbstractApproxSpace,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DEFAULT_N_BC_COLLOC,
    TensorizedSampler,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamVecFunction,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.evaluators import Evaluator
from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import (
    KEY_TYPE,
    Projector,
)
from scimba_jax.nonlinear_approximation.optimizers.losses import ProjectorLosses
from scimba_jax.physical_models.abstract_physical_model import (
    AbstractPhysicalModel,
)
from scimba_jax.physical_models.abstract_residuals import (
    PARAM_FUNC_TYPE,
)
from scimba_jax.time_discrete.abstract_time_discrete_nonlinear_solver import (
    AbstractTimeDiscreteNonlinearSolver,
)
from scimba_jax.time_discrete.butcher_tableau import (
    ButcherTableau,
    build_implicit_euler_tableau,
)

PDE_OR_FACTORY_TYPE = AbstractPhysicalModel | Callable[[float], AbstractPhysicalModel]


class DiscretePINN(AbstractTimeDiscreteNonlinearSolver):
    """Discrete PINN: Runge-Kutta in time (implicit, explicit or IMEX), PINN per stage.

    ``initialize`` and ``solve`` return a new instance; ``self`` is not trained.

    Args:
        main_domain: The main domain for the PDE.
        time_domain: The time domain for the PDE.
        sampler: The sampler for generating points.
        out_size: The output size of the PINN.
        nt: The number of time steps.
        butcher_tableau: The Butcher tableau for the Runge-Kutta method.
        explicit_pde: The explicit PDE, fixed or a ``t -> PDE`` factory rebuilt
            at each stage's time.
        implicit_pde: The implicit PDE, fixed or a ``t -> PDE`` factory rebuilt
            at each stage's time. A missing half is a zero-residual PDE.
        model_type: The type of the model.
        exact_solution: The exact solution of the PDE, which is used for
            computing the error of the discrete PINN solution.
            If not provided, the error cannot be computed.
        n_error: Number of points of the error evaluation.
        mass: Diagonal mass, one entry per output component (``0`` for an
            algebraic constraint); ``None`` is the identity.
    """

    def __init__(
        self,
        main_domain: VolumetricDomain,
        time_domain: tuple[float, float],
        sampler: TensorizedSampler,
        out_size: int,
        nt: int,
        butcher_tableau: ButcherTableau | None = build_implicit_euler_tableau(),
        explicit_pde: PDE_OR_FACTORY_TYPE | None = None,
        implicit_pde: PDE_OR_FACTORY_TYPE | None = None,
        model_type: str = "x",
        exact_solution: Callable | None = None,
        n_error: int = 150_000,
        mass: scimba.xp.ndarray | None = None,
    ):
        self.main_domain = main_domain
        self.time_domain = time_domain
        self.sampler = sampler

        self.exact_solution = exact_solution
        self.n_error = n_error
        self.mass = None if mass is None else scimba.xp.asarray(mass)

        self.out_size = out_size

        self.model_type = model_type

        self.nt = nt
        self.dt = (time_domain[1] - time_domain[0]) / self.nt

        if butcher_tableau is not None:
            butcher_tableau.require_dirk(type(self).__name__)
        self.butcher_tableau = butcher_tableau
        self.n_stages = self.butcher_tableau.n_stages

        self.get_explicit_implicit_pdes(explicit_pde, implicit_pde)

    def _interior(self, pde: AbstractPhysicalModel) -> Any:
        """The residual of ``pde`` on the main domain."""
        return pde.physical_residuals[self.main_domain.get_label()]

    def get_pde_residual(self, pde: AbstractPhysicalModel) -> Callable:
        """Helper function to get the residual of a PDE.

        Args:
            pde: the PDE for which to get the residual.

        Returns:
            The residual of the PDE.
        """
        return self._interior(pde).construct_residual

    def set_pde_residual(self, pde: AbstractPhysicalModel, new_residual: Callable):
        """Helper function to set a new residual for a PDE.

        Args:
            pde: the PDE for which to set the new residual.
            new_residual: the new residual to be set for the PDE.
        """
        self._interior(pde).construct_residual = new_residual

    def set_pde_rhs(self, pde: AbstractPhysicalModel, new_rhs: Callable):
        """Helper function to set a new right-hand side for a PDE.

        Args:
            pde: the PDE for which to set the new right-hand side.
            new_rhs: the new right-hand side to be set for the PDE.
        """
        self._interior(pde).f_rhs = new_rhs

    def _as_pde_factory(
        self, pde: PDE_OR_FACTORY_TYPE | None
    ) -> Callable[[float], AbstractPhysicalModel] | None:
        """Normalize a fixed PDE or a ``t -> PDE`` factory into a factory."""
        if pde is None:
            return None
        if isinstance(pde, AbstractPhysicalModel):
            return lambda t: copy.deepcopy(pde)
        assert callable(pde), (
            "explicit_pde/implicit_pde must be an AbstractPhysicalModel or a "
            "callable t -> AbstractPhysicalModel."
        )
        return pde

    def get_explicit_implicit_pdes(
        self,
        explicit_pde: PDE_OR_FACTORY_TYPE | None,
        implicit_pde: PDE_OR_FACTORY_TYPE | None,
    ):
        """Helper function to set the explicit and implicit PDEs of the IMEX scheme.

        Args:
            explicit_pde: The explicit PDE, fixed or as a ``t -> PDE`` factory.
            implicit_pde: The implicit PDE, fixed or as a ``t -> PDE`` factory.
        """
        msg = "At least one of explicit_pde and implicit_pde must be provided."
        assert explicit_pde is not None or implicit_pde is not None, msg

        explicit_factory = self._as_pde_factory(explicit_pde)
        implicit_factory = self._as_pde_factory(implicit_pde)

        def zero_residual(*vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
            return vars[0] * 0.0

        def representative(
            pde: PDE_OR_FACTORY_TYPE, factory: Callable[[float], AbstractPhysicalModel]
        ) -> AbstractPhysicalModel:
            if isinstance(pde, AbstractPhysicalModel):
                return pde
            return factory(self.time_domain[0])

        def zeroed_factory(
            source_factory: Callable[[float], AbstractPhysicalModel],
        ) -> Callable[[float], AbstractPhysicalModel]:
            """Stand in for the half (explicit or implicit) the user did not give.

            Rebuilt from ``source_factory`` at ``t`` with a zero interior residual.

            Args:
                source_factory: The user-provided factory to rebuild from.

            Returns:
                A ``t -> AbstractPhysicalModel`` factory whose interior
                residual is always zero.
            """

            def factory(t: float) -> AbstractPhysicalModel:
                pde = source_factory(t)
                self.set_pde_residual(pde, zero_residual)
                return pde

            return factory

        if explicit_factory is None:
            self.implicit_pde = representative(implicit_pde, implicit_factory)
            self.implicit_pde_factory = implicit_factory
            self.explicit_pde = copy.deepcopy(self.implicit_pde)
            self.set_pde_residual(self.explicit_pde, zero_residual)
            self.explicit_pde_factory = zeroed_factory(implicit_factory)

        elif implicit_factory is None:
            self.explicit_pde = representative(explicit_pde, explicit_factory)
            self.explicit_pde_factory = explicit_factory
            self.implicit_pde = copy.deepcopy(self.explicit_pde)
            self.set_pde_residual(self.implicit_pde, zero_residual)
            self.implicit_pde_factory = zeroed_factory(explicit_factory)

        else:
            self.explicit_pde = representative(explicit_pde, explicit_factory)
            self.explicit_pde_factory = explicit_factory
            self.implicit_pde = representative(implicit_pde, implicit_factory)
            self.implicit_pde_factory = implicit_factory

        self.explicit_rhs = self._interior(self.explicit_pde).f_rhs
        self.implicit_rhs = self._interior(self.implicit_pde).f_rhs

    def build_implicit_pde_for_stage(
        self, stage: int, t: float
    ) -> AbstractPhysicalModel:
        """Build one stage's implicit PDE ``rho + a_imp_ii * dt * residual`` at ``t``.

        Args:
            stage: 1-indexed Runge-Kutta stage.
            t: The stage's implicit time ``current_time + c_imp(stage) * dt``.

        Returns:
            The stage's implicit PDE, with its residual combined for the RK step.
        """
        pde = self.implicit_pde_factory(t)

        old_construct_residual = self.get_pde_residual(pde)
        a_imp_ii = self.butcher_tableau.compute_a_imp_ii(stage)
        mass = self.mass

        def new_construct_residual(
            *vars: PARAM_FUNC_TYPE,
            _old_construct_residual=old_construct_residual,
            _a_imp_ii=a_imp_ii,
        ) -> PARAM_FUNC_TYPE:
            rho = vars[0] if mass is None else vars[0] * mass
            return rho + _a_imp_ii * self.dt * _old_construct_residual(*vars)

        self.set_pde_residual(pde, new_construct_residual)
        return pde

    def build_rhs_general_rk(
        self, spaces: list[AbstractApproxSpace], t: float, stage: int
    ) -> Callable:
        """Function to build the rhs of IMEX scheme for a general Runge-Kutta method.

        Args:
            spaces: the approximation spaces of the stages computed so far.
            t: the current time.
            stage: the current stage of the IMEX scheme (starting from 1).

        Returns:
            A function computing the right-hand side of the current stage.
        """
        explicit_rhs, implicit_rhs = self.explicit_rhs, self.implicit_rhs
        butcher_tableau = self.butcher_tableau
        dt = self.dt
        # the node of a known slot (``c_idx``), u_n's included
        c_exp, c_imp = butcher_tableau.slot_node_exp, butcher_tableau.slot_node_imp

        # helper functions to evaluate rhs and residuals

        def eval_rhs(rhs, c, *args):
            return rhs(t + c * dt, *args) if rhs is not None else 0

        def eval_operator_residual(factory, c, space, *args):
            # rebuilds the operator at this known stage's own time (t + c*dt)
            res = self._interior(factory(t + c * dt))
            var = space.create_variables()
            return res.pre_processed_construct_residual(*var)(space, *args)

        # u_n's own value
        var_0 = spaces[0].create_variables()
        u_n_eval = Evaluator.construct_pointwise_evaluation(var_0)

        exp_terms, imp_terms = butcher_tableau.stage_terms(stage)

        def compute_update(*args):
            # Weighted sum over the known stages of (residual - rhs).
            sum_residuals = 0

            for w, j, c_idx in exp_terms:
                res_j = eval_operator_residual(
                    self.explicit_pde_factory, c_exp(c_idx), spaces[j], *args
                )
                rhs_j = eval_rhs(explicit_rhs, c_exp(c_idx), *args)
                sum_residuals += w * (res_j - rhs_j)

            for w, j, c_idx in imp_terms:
                res_j = eval_operator_residual(
                    self.implicit_pde_factory, c_imp(c_idx), spaces[j], *args
                )
                rhs_j = eval_rhs(implicit_rhs, c_imp(c_idx), *args)
                sum_residuals += w * (res_j - rhs_j)

            return sum_residuals

        def rhs_func(*args):
            # start by computing the value of the solution at time t^n
            u_n = u_n_eval(spaces[0], *args)
            if self.mass is not None:
                u_n = self.mass * u_n

            sum_residuals = compute_update(*args)

            a_ii = butcher_tableau.compute_a_imp_ii(stage)
            rhs = eval_rhs(implicit_rhs, butcher_tableau.compute_c_imp(stage), *args)

            return u_n - dt * sum_residuals + a_ii * dt * rhs

        return rhs_func

    def solve(
        self,
        key: scimba.xp.ndarray,
        space: AbstractApproxSpace,
        n_epochs: int,
        n_colloc: int,
        n_bc_colloc: int | dict = DEFAULT_N_BC_COLLOC,
        keep_space_history: bool = False,
        **kwargs,
    ) -> tuple[KEY_TYPE, "DiscretePINN"]:
        """Train the discrete PINN to solve the PDE.

        Args:
            key: the random key for training.
            space: the approximation space to be used for training.
            n_epochs: the number of epochs for training.
            n_colloc: the number of collocation points for training.
            n_bc_colloc: the number of boundary collocation points for training.
            keep_space_history: also return the space after every step, stacked
                (``space_history``), e.g. to checkpoint after the scan.
            **kwargs: passed to the Projector's constructor (optimiser settings).

        Returns:
            the random key and a new instance holding ``space``,
            ``errors_over_time`` and ``losses`` (every stage of every step), and
            ``space_history`` if asked.
        """
        times = scimba.xp.arange(self.nt) * self.dt + self.time_domain[0]

        # The errors draw from their own keys: the training stream must not
        # depend on whether an exact solution is given.
        error_key = scimba.random.fold_in(key, 0x5EED)
        _, l2_init, linf_init = self.compute_relative_error(
            scimba.random.fold_in(error_key, 0), space, times[0]
        )

        CarryType = tuple[KEY_TYPE, AbstractApproxSpace]
        StepOutputType = tuple[scimba.xp.ndarray, scimba.xp.ndarray]

        def time_step(
            carry: CarryType, x: tuple[scimba.xp.ndarray, scimba.xp.ndarray]
        ) -> tuple[CarryType, StepOutputType]:
            key, space = carry
            step_index, current_time = x

            # we build the list of spaces, one for each stage of the IMEX scheme
            spaces = [space]
            # loss history ("total" only) of each stage's projector, in order
            stage_losses = []

            # loop over the Butcher tableau stages
            for stage in range(1, self.n_stages + 1):
                # rebuild the implicit PDE at this stage's own implicit time
                t_stage = (
                    current_time + self.butcher_tableau.compute_c_imp(stage) * self.dt
                )
                pde = self.build_implicit_pde_for_stage(stage, t_stage)
                # modify the RHS of the PDE based on the current stage of IMEX scheme
                self.set_pde_rhs(
                    pde, self.build_rhs_general_rk(spaces, current_time, stage)
                )
                # `kwargs` configure the Projector; `project_scan` takes none.
                proj = Projector(pde, spaces[-1], self.sampler, **kwargs)
                key, proj = proj.project_scan(
                    key, spaces[-1], n_epochs, n_colloc, n_bc_colloc
                )
                spaces.append(proj.space)
                stage_losses.append(proj.losses.losses_history["total"])

            # compute the error at the current time step
            _, l2, linf = self.compute_relative_error(
                scimba.random.fold_in(error_key, step_index + 1),
                spaces[-1],
                current_time + self.dt,
            )
            step_losses = scimba.xp.concatenate(stage_losses, axis=0)
            history = spaces[-1] if keep_space_history else None
            return (key, spaces[-1]), (
                scimba.xp.array([l2, linf]),
                step_losses,
                history,
            )

        try:
            scan_tqdm = scimba.scan_tqdm

            time_step = scan_tqdm(self.nt, print_rate=1, tqdm_type="std")(time_step)
        except ImportError:
            warnings.warn(
                "jax_tqdm not installed, cannot display tqdm progress bar. \
                To display a progress bar, install jax_tqdm."
            )

        (key, space), (errors, step_losses, space_history) = scimba.lax.scan(
            time_step, (key, space), (scimba.xp.arange(self.nt), times)
        )

        initial_errors = scimba.xp.array([[l2_init, linf_init]])

        # step_losses has shape (nt, n_stages * n_epochs); flatten it to a single
        # chronologically ordered history of nt * n_stages * n_epochs entries.
        solve_losses_history = step_losses.reshape((-1,))
        base_losses = self.losses if self.losses is not None else ProjectorLosses({})
        init_losses_history = base_losses.losses_history.get(
            "total", scimba.xp.array([], dtype=solve_losses_history.dtype)
        )
        full_losses_history = scimba.xp.concatenate(
            [init_losses_history, solve_losses_history], axis=0
        )

        new_discrete_pinn = self._with_space(space)
        new_discrete_pinn.errors_over_time = scimba.xp.vstack([initial_errors, errors])
        new_discrete_pinn.losses = base_losses.set_losses_history(
            {"total": full_losses_history}
        )
        if keep_space_history:
            new_discrete_pinn.space_history = space_history

        return key, new_discrete_pinn

    def compute_relative_error(
        self,
        key: scimba.xp.ndarray,
        space: AbstractApproxSpace,
        t: float,
        n_error: int | None = None,
        exact_solution: Callable | None = None,
    ) -> tuple[KEY_TYPE, float, float]:
        """Compute the rel. L2 and Linf errors of the discrete PINN sol. at given time.

        Args:
            key: the random key for sampling points.
            space: the approximation space of the solution.
            t: the time at which to compute the error.
            n_error: the number of points of the evaluation; defaults to
                ``self.n_error``.
            exact_solution: the exact solution; defaults to ``self.exact_solution``.

        Returns:
            the random key, the rel. L2 error, and the rel. Linf error (NaN
            without an exact solution).
        """
        if exact_solution is not None:
            exact_sol = exact_solution
        else:
            exact_sol = self.exact_solution

        if exact_sol is None:
            return key, scimba.xp.nan, scimba.xp.nan

        n_error = self.n_error if n_error is None else n_error
        key, subkey = scimba.random.split(key)

        key, sample = self.sampler.sample(subkey, n_error)
        args = sample[self.main_domain.get_label()]

        variables = space.create_variables()
        all_together = ParamVecFunction.cat(variables)
        batched_func = all_together.vmap_on_physical_variables()
        u_pred = batched_func(space, *args)

        t_eval = scimba.xp.ones((n_error, 1)) * t
        u_exact = exact_sol(t_eval, *args)
        error = scimba.xp.abs(u_pred - u_exact)

        relative_l2 = scimba.xp.sqrt(scimba.xp.mean(error**2)) / scimba.xp.sqrt(
            scimba.xp.mean(u_exact**2)
        )
        relative_linf = scimba.xp.max(error) / scimba.xp.max(scimba.xp.abs(u_exact))

        return key, relative_l2, relative_linf
