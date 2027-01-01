"""Bi-level kinetic density approximation spaces (flow + field solver).

A backward flow for the distribution, an inner PINN solve for the fields
(Poisson/Maxwell), coupled by implicit differentiation.
"""

from __future__ import annotations

from abc import abstractmethod
from typing import Callable

import scimba
from scimba_jax.linear_approximation.quad.abstractquad import UnitSquareQuad
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa E501
    default_post_processing,
    default_pre_processing,
)
from scimba_jax.nonlinear_approximation.approximation_spaces.densityflow_approximation_spaces import (  # noqa E501
    _ConditionedDensityFlow,
)
from scimba_jax.nonlinear_approximation.approximation_spaces.densityflowfields_approximation_spaces import (  # noqa E501
    default_initial_density,
)
from scimba_jax.nonlinear_approximation.approximation_spaces.flow_approximation_spaces import (  # noqa E501
    AbstractFlowsApproxSpace,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam import (
    ParamFunction,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamFieldFunction,
    ParamScalarFunction,
    ParamVecFunction,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import (
    Projector,
)
from scimba_jax.utils.scimba_pytree import ScimbaPytree
from scimba_jax.utils.typing_protocols import (
    NDARRAY_TYPE,
)


class DensityFlowBiLevelApproximationSpace(
    _ConditionedDensityFlow, AbstractFlowsApproxSpace
):
    """Bi-level kinetic density space: backward flow + inner field solver.

    rho(x) = rho_0(T^{-1}(x)) |det J_{T^{-1}}(x)|; the fields solve `field_solver`,
    whose source is wired by the abstract `moment_to_fields_solver`.

    Args:
        dim: the dimension of the position space.
        params_dim: the dimension of the parameters.
        velocity_dim: the dimension of the velocity.
        models: the backward-flow models, one per time interval.
        add_id: whether the flow models are identity perturbations.
        time_intervals: the time interval of each flow.
        time_continuous: whether t is a continuous input of the flows.
        parametric_dependence: whether the space depends on mu.
        initial_density: the initial density, default to a Maxwellian.
        pre_processings: pre-processings of the flow models.
        post_processings: post-processings of the flow models.
        moment_computation: whether to expose (rho, u, T) moment variables.
        quadrature_velocity: velocity quadrature used for the moments.
        scan_moments: use lax.scan (True) or vmap (False) over the velocity
            quadrature points when computing moments.
        field_solver: the inner Projector solving the field PDE.
        field_epochs: number of inner epochs per outer evaluation.
    """

    initial_density: Callable
    time_intervals: NDARRAY_TYPE
    add_id: bool

    def __init__(
        self,
        dim: int = 2,
        params_dim: int = 0,
        velocity_dim: int = 0,
        models: list[ScimbaPytree] = [],
        add_id: bool = False,
        time_intervals: list[tuple[float, float]] = [],
        time_continuous: bool = True,
        parametric_dependence: bool = False,
        initial_density: Callable = default_initial_density,
        pre_processings: list[Callable] | None = None,
        post_processings: list[Callable] | None = None,
        moment_computation: bool = False,
        quadrature_velocity: UnitSquareQuad | None = None,
        scan_moments: bool = True,
        field_solver: Projector | None = None,
        field_epochs: int = 50,
    ):
        types_models = ["vec", "vec", "scalar"]
        # Before super().__init__ (compute_ndof); its role is declared after.
        self.idx_current_flow = 0
        pre_processings = pre_processings or [default_pre_processing] * len(models)
        post_processings = post_processings or [default_post_processing] * len(models)

        self.time_continuous = time_continuous
        self.parametric_dependence = parametric_dependence

        model_type = (
            "x_v"
            + ("_t" if self.time_continuous else "")
            + ("_mu" if self.parametric_dependence else "")
        )

        super().__init__(
            dim,
            params_dim,
            model_type,
            models,
            types_models,
            [],
            pre_processings,
            post_processings,
            velocity_dim=velocity_dim,
        )

        self._declare_current_flow()

        self.fields_model_type = (
            "x"
            + ("_t" if self.time_continuous else "")
            + ("_mu" if self.parametric_dependence else "")
        )

        self.size_models = [self.dim, 1]
        self.initial_density = initial_density
        self.time_intervals = scimba.xp.array(time_intervals)
        self.add_id = add_id
        self._inference_mode = False

        self.moment_computation = moment_computation
        self.quadrature_velocity = quadrature_velocity
        self.scan_moments = scan_moments

        self.field_solver = field_solver
        self.field_epochs = field_epochs

    @abstractmethod
    def moment_to_fields_solver(self, _var_density: ParamScalarFunction) -> Projector:
        """Wire the kinetic source term into the field-solver residual.

        Must return a new Projector, without reassigning ``self.field_solver``.

        Args:
            _var_density: The kinetic density as a ParamScalarFunction.

        Returns:
            A new Projector with the source term wired in.
        """

    def get_intermediate_values(self) -> tuple[NDARRAY_TYPE, ...]:
        """Solve the field problem (Poisson/Maxwell) and return flat theta_p*.

        Differentiable through ``_field_solve`` (implicit d(theta_p*)/d(theta_f)).

        Returns:
            A 1-tuple holding the flattened solved field parameters.
        """
        key = scimba.random.key(0)  # TODO: proper key management

        solved_field_space = _field_solve(self, key)
        flat, _ = scimba.ravel(solved_field_space)
        return (flat,)

    def get_intermediate_values_shapes(self) -> tuple[tuple[int, ...]]:
        """Shapes of the intermediate values.

        Returns:
            A 1-tuple holding the shape of the flattened field parameters.
        """
        flat, _ = scimba.ravel(self.field_solver.space)
        return (flat.shape,)

    def compute_flow_backward_continuous(
        self, space: DensityFlowBiLevelApproximationSpace, *args: NDARRAY_TYPE
    ) -> NDARRAY_TYPE:
        """Apply the current backward flow directly (continuous mode).

        Args:
            space: The approximation space carrying the models.
            *args: The call args.

        Returns:
            The transported phase-space point.
        """
        cargs = scimba.xp.concatenate(args, axis=-1)
        x = self.get("x", cargs)
        v = self.get("v", cargs)
        t = self.get("t", cargs)
        mu = self.get("mu", cargs)
        model = space.models[space.idx_current_flow]
        xv = scimba.xp.concatenate([x, v], axis=-1)
        return space._apply_model(model, xv, scimba.xp.concatenate([t, mu], axis=-1))

    def compute_flow_backward_compose_continuous(
        self, space: DensityFlowBiLevelApproximationSpace, *args: NDARRAY_TYPE
    ) -> NDARRAY_TYPE:
        """Compose backward flows in reverse order (continuous mode).

        Args:
            space: The approximation space carrying the models.
            *args: The call args.

        Returns:
            The transported phase-space point.
        """
        cargs = scimba.xp.concatenate(args, axis=-1)
        x = self.get("x", cargs)
        v = self.get("v", cargs)
        t = self.get("t", cargs)
        mu = self.get("mu", cargs)
        result = scimba.xp.concatenate([x, v], axis=-1)
        for i in range(space.idx_current_flow, -1, -1):
            t_ = t if i == space.idx_current_flow else space.time_intervals[i, 1:2]
            result = space._apply_model(
                space.models[i], result, scimba.xp.concatenate([t_, mu], axis=-1)
            )
        return result

    def abs_det_jacobian_compose_continuous(
        self, space: DensityFlowBiLevelApproximationSpace, *args: NDARRAY_TYPE
    ) -> NDARRAY_TYPE:
        """Product of |det J_{T_i^{-1}}| along the backward composition (continuous).

        Args:
            space: The approximation space carrying the models.
            *args: The call args.

        Returns:
            The product of the absolute Jacobian determinants.
        """
        cargs = scimba.xp.concatenate(args, axis=-1)
        x = self.get("x", cargs)
        v = self.get("v", cargs)
        t = self.get("t", cargs)
        mu = self.get("mu", cargs)
        det_total = scimba.xp.array(1.0)
        result = scimba.xp.concatenate([x, v], axis=-1)
        for i in range(space.idx_current_flow, -1, -1):
            t_ = t if i == space.idx_current_flow else space.time_intervals[i, 1:2]
            extra = scimba.xp.concatenate([t_, mu], axis=-1)
            det_total = det_total * space._abs_det_jac_wrt_x(
                space.models[i], result, extra
            )
            result = space._apply_model(space.models[i], result, extra)
        return det_total

    def compute_flow_backward_compose_continuous_inference(
        self, space: DensityFlowBiLevelApproximationSpace, *args: NDARRAY_TYPE
    ) -> NDARRAY_TYPE:
        """Backward flow in inference mode: idx determined dynamically from t.

        Args:
            space: The approximation space carrying the models.
            *args: The call args.

        Returns:
            The transported phase-space point.
        """
        cargs = scimba.xp.concatenate(args, axis=-1)
        x = self.get("x", cargs)
        v = self.get("v", cargs)
        t = self.get("t", cargs)
        mu = self.get("mu", cargs)
        n_flows = len(space.models)
        idx = self._get_flow_idx_from_t(t)

        def make_branch(k):
            def branch(x, v, t, mu):
                result = scimba.xp.concatenate([x, v], axis=-1)
                for i in range(k, -1, -1):
                    t_ = t if i == k else space.time_intervals[i, 1:2]
                    result = space._apply_model(
                        space.models[i],
                        result,
                        scimba.xp.concatenate([t_, mu], axis=-1),
                    )
                return result

            return branch

        branches = [make_branch(k) for k in range(n_flows)]
        return scimba.lax.switch(idx, branches, x, v, t, mu)

    def abs_det_jacobian_compose_continuous_inference(
        self, space: DensityFlowBiLevelApproximationSpace, *args: NDARRAY_TYPE
    ) -> NDARRAY_TYPE:
        """Product of |det J| in inference mode (JIT-compatible).

        Args:
            space: The approximation space carrying the models.
            *args: The call args.

        Returns:
            The product of the absolute Jacobian determinants.
        """
        cargs = scimba.xp.concatenate(args, axis=-1)
        x = self.get("x", cargs)
        v = self.get("v", cargs)
        t = self.get("t", cargs)
        mu = self.get("mu", cargs)
        n_flows = len(space.models)
        idx = self._get_flow_idx_from_t(t)

        def make_branch(k):
            def branch(x, v, t, mu):
                det_total = scimba.xp.array(1.0)
                result = scimba.xp.concatenate([x, v], axis=-1)
                for i in range(k, -1, -1):
                    t_ = t if i == k else space.time_intervals[i, 1:2]
                    extra = scimba.xp.concatenate([t_, mu], axis=-1)
                    det_total = det_total * space._abs_det_jac_wrt_x(
                        space.models[i], result, extra
                    )
                    result = space._apply_model(space.models[i], result, extra)
                return det_total

            return branch

        branches = [make_branch(k) for k in range(n_flows)]
        return scimba.lax.switch(idx, branches, x, v, t, mu)

    def create_variables(self) -> tuple[ParamFunction, ...]:
        """Create variables: backward flow, density, solved fields, moments.

        Returns:
            The variables of the models.
        """
        pos_dim = self.dim - self.dims["v"]
        fields_dims = {**self.dims, self.state_var: pos_dim, "v": 0}

        variables: tuple[ParamFunction, ...] = tuple()
        var_backward = ParamVecFunction(
            size=self.dim,
            dim=self.dims,
            fn=self.compute_flow_backward,
            f_type=self.model_type,
        )
        variables += (var_backward,)

        var_density = ParamScalarFunction(
            dims=self.dims,
            fn=self._dispatch_density,
            f_type=self.model_type,
        )
        variables += (var_density,)

        # theta_p* plays the role of dofsl: computed once, passed as last argument.
        field_solver_vars = self.field_solver.space.create_variables()

        t_dim = self.dims.get("t", 0)

        n_field_params = scimba.ravel(self.field_solver.space)[0].shape[0]
        field_f_type = self.model_type + "_dofsl"
        field_dims = {**self.dims, "dofsl": n_field_params}

        def make_eval_fn(i):
            def eval_fn(space, *args):
                # last argument = flat theta_p* (computed once upstream)
                theta_p_flat = args[-1]
                coords = args[:-1]
                _, unravel = scimba.ravel(space.field_solver.space)
                solved_field_space = unravel(theta_p_flat)
                # field coords (x, [t]) out of the kinetic coords (x, v, [t])
                cargs = scimba.xp.concatenate(coords, axis=-1)
                x_part = cargs[..., :pos_dim]
                if t_dim > 0:
                    t_part = cargs[..., -t_dim:]
                    field_cargs = scimba.xp.concatenate([x_part, t_part], axis=-1)
                else:
                    field_cargs = x_part
                return solved_field_space.models[i](field_cargs)

            return eval_fn

        # Kinetic signature (x_v_t_dofsl), so that they vmap in the Vlasov context
        for i, orig_var in enumerate(field_solver_vars):
            eval_fn = make_eval_fn(i)
            if isinstance(orig_var, ParamFieldFunction):
                var = ParamFieldFunction(
                    field_dims, eval_fn, field_f_type, orig_var.main_var
                )
            elif isinstance(orig_var, ParamScalarFunction):
                var = ParamScalarFunction(field_dims, eval_fn, field_f_type)
            elif isinstance(orig_var, ParamVecFunction):
                var = ParamVecFunction(orig_var.size, field_dims, eval_fn, field_f_type)
            else:
                var = ParamFunction(field_dims, eval_fn, field_f_type)
            variables += (var,)

        if self.moment_computation:
            var_rho = ParamScalarFunction(
                dims=fields_dims,
                fn=lambda space, *args: space.compute_moments(space, *args)[0],
                f_type=self.fields_model_type,
            )
            var_u = ParamVecFunction(
                size=self.dims["v"],
                dim=fields_dims,
                fn=lambda space, *args: space.compute_moments(space, *args)[1],
                f_type=self.fields_model_type,
            )
            var_T = ParamScalarFunction(
                dims=fields_dims,
                fn=lambda space, *args: space.compute_moments(space, *args)[2],
                f_type=self.fields_model_type,
            )
            variables += (var_rho, var_u, var_T)

        return variables


# Custom VJP of the bi-level solve phi(x ; theta_p*(theta_f)): implicit
# differentiation, v = (d2E/dw2)^-1 g, dL/dtheta_f = -d/dtheta_f [v . dE/dw].


def _field_solve_impl(
    kinetic_space: DensityFlowBiLevelApproximationSpace, key: NDARRAY_TYPE
):
    """Solve the field PDE and return the updated field space (theta_p*)."""
    # 1. kinetic distribution f(x, v ; theta_f); moments are taken downstream
    var_density = ParamScalarFunction(
        dims=kinetic_space.dims,
        fn=kinetic_space._dispatch_density,
        f_type=kinetic_space.model_type,
    )

    # 2. wire the source term: a new Projector, field_solver is not mutated
    field_solver = kinetic_space.moment_to_fields_solver(var_density)

    # 3. solve -> theta_p* (project_scan: JAX lax.scan loop, JIT-compatible)
    _, field_projector = field_solver.project_scan(
        key,
        field_solver.space,
        n_epochs=kinetic_space.field_epochs,
    )
    return field_projector.space


@scimba.custom_vjp
def _field_solve(
    kinetic_space: DensityFlowBiLevelApproximationSpace, key: NDARRAY_TYPE
):
    """Differentiable inner field solve (custom VJP)."""
    return _field_solve_impl(kinetic_space, key)


def _field_solve_fwd(kinetic_space, key):
    solved_field_space = _field_solve_impl(kinetic_space, key)
    return solved_field_space, (kinetic_space, solved_field_space, key)


def _solve_implicit_system(
    hvp: Callable[[NDARRAY_TYPE], NDARRAY_TYPE], g_flat: NDARRAY_TYPE
) -> NDARRAY_TYPE:
    """Solve v = (d2E/dw2)^-1 g, i.e. H v = g, by CG on Hessian-vector products."""
    v_flat, _ = scimba.scipy.sparse.linalg.cg(hvp, g_flat, maxiter=20)
    return v_flat


def _field_solve_bwd(res, g):
    kinetic_space, solved_field_space, key = res
    field_solver = kinetic_space.field_solver

    # build_sample_func gives the {label: [arrays]} dict losses_function expects
    _sample_func = field_solver.sampler.build_sample_func(1000)
    _, sample = _sample_func(key)

    w_flat, unravel = scimba.ravel(solved_field_space)
    g_flat, _ = scimba.ravel(g)

    def field_loss_flat(w):
        return field_solver.losses_function(unravel(w), sample)["total"]

    # ---- step 1: v = (d2E/dw2)^-1 g ----
    def hvp(v):
        return scimba.jvp(scimba.grad(field_loss_flat), (w_flat,), (v,))[1]

    v_flat = _solve_implicit_system(hvp, g_flat)

    # ---- step 2: dL/dtheta_f = -d/dtheta_f [ v . dE/dw(w* ; theta_f) ] ----
    # differentiate through theta_f only, not through theta_p*
    solved_sg = scimba.lax.stop_gradient(solved_field_space)

    def adjoint_fn(ks):
        _var_density = ParamScalarFunction(
            dims=ks.dims,
            fn=ks._dispatch_density,
            f_type=ks.model_type,
        )
        new_field_solver = ks.moment_to_fields_solver(_var_density)
        grad_w = scimba.grad(
            lambda fs: new_field_solver.losses_function(fs, sample)["total"]
        )(solved_sg)
        gw_flat, _ = scimba.ravel(grad_w)
        return scimba.xp.dot(v_flat, gw_flat)

    grad_ks = scimba.grad(adjoint_fn)(kinetic_space)
    grad_ks = scimba.tree_util.tree_map(lambda x: -x, grad_ks)

    return (grad_ks, scimba.xp.zeros_like(key))


_field_solve.defvjp(_field_solve_fwd, _field_solve_bwd)
