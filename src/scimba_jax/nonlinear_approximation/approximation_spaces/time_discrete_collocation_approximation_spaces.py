"""Approximation space backed by a time-dependent kernel collocation solve.

Each assembler is initialised and time-stepped at every call, so the whole
trajectory is differentiable. Three states are stacked per assembler: final,
one step before, initial (``FINAL``, ``PREV``, ``INIT``).
"""

from __future__ import annotations

from typing import Callable

import scimba
from scimba_jax.domains.meshless_domains.base import VolumetricDomain
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa: E501
    PARAMVEC_FUNC_TYPE,
    AbstractApproxSpace,
    dynamic,
    typed_variable,
)
from scimba_jax.nonlinear_approximation.approximation_spaces.collocation_approximation_spaces import (  # noqa: E501
    collocation_post_processing,
    collocation_pre_processing,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam import ParamFunction
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamVecFunction,
)
from scimba_jax.physical_models.abstract_residuals import (
    PARAM_FUNC_TYPE,
    InteriorResidual,
)
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE

# Indices along the "which state" axis get_intermediate_values() stacks.
N_STATES = 3
FINAL, PREV, INIT = range(N_STATES)


class TimeDiscreteCollocationApproximationSpace(AbstractApproxSpace):
    """Approximation space whose DOFs come from a time-dependent collocation solve.

    Args:
        dims: Input dimensions, e.g. ``{"x": 1, "dofsl": 1}``.
        list_assemblers: One ``TimeDiscreteCollocationScheme`` per (shared,
            reused) trajectory.
        u0: Initial condition, forwarded to each assembler's ``initialize()``.
        t0: Initial time, forwarded to each assembler's ``solve()``.
        nt: Number of time steps, forwarded to each assembler's ``solve()``.
        model_type: The model type string (default ``"x_dofsl"``).
        pre_processing: Pre-processing applied before evaluation.
        post_processing: Post-processing applied after evaluation.
        no_tqdm: Forwarded to each assembler's ``solve()``. Defaults to ``True``.
    """

    assemblers = dynamic()  # pytree children (differentiable kernel params)

    def __init__(
        self,
        dims: dict[str, int] = {},
        list_assemblers: list = [],
        u0: Callable = lambda x, mu=None: scimba.xp.zeros_like(x[..., :1]),
        t0: float = 0.0,
        nt: int = 1,
        model_type: str = "x_dofsl",
        pre_processing: Callable = collocation_pre_processing,
        post_processing: Callable = collocation_post_processing,
        no_tqdm: bool = True,
    ):
        # Set assemblers BEFORE super().__init__ so compute_ndof() can read them.
        self.assemblers = list(list_assemblers)
        self.u0 = u0
        self.t0 = float(t0)
        self.nt = int(nt)
        self.no_tqdm = bool(no_tqdm)

        list_variables = [asm.variables for asm in self.assemblers]
        # N_STATES entries per assembler (FINAL/PREV/INIT)
        types_models = [
            m.variable_type for m in list_variables for _ in range(N_STATES)
        ]
        size_models = [m.nb_variables for m in list_variables for _ in range(N_STATES)]
        pre_processings = [pre_processing for _ in types_models]
        post_processings = [post_processing for _ in types_models]

        # models=[] : assemblers are the pytree children (no double tracking).
        super().__init__(
            dims,
            model_type,
            [],
            types_models,
            size_models,
            pre_processings,
            post_processings,
        )

    def compute_ndof(self) -> int:
        """Total number of degrees of freedom over all assemblers.

        Returns:
            The summed number of DOFs.
        """
        return sum(asm.variables.ndof for asm in self.assemblers)

    def get_intermediate_values(self) -> tuple[NDARRAY_TYPE, ...]:
        """Time-step every assembler's trajectory and stack the coefficient arrays.

        Returns:
            A 1-tuple with the stacked ``dofsl``, ``(n_assemblers, 3, *dofsl_shape)``.
        """
        if len(self.assemblers) == 0:
            return (scimba.xp.zeros((0,)),)

        per_assembler = []
        for assembler in self.assemblers:
            dofsl_init = assembler.initialize(self.u0)
            dofsl_final, history = assembler.solve(
                dofsl_init, self.t0, self.nt, no_tqdm=self.no_tqdm
            )
            dofsl_prev = history[-2]
            states = [None] * N_STATES
            states[FINAL], states[PREV], states[INIT] = (
                dofsl_final,
                dofsl_prev,
                dofsl_init,
            )
            per_assembler.append(scimba.xp.stack(states, axis=0))

        return (scimba.xp.stack(per_assembler, axis=0),)

    def get_intermediate_values_shapes(self) -> tuple[tuple[int, ...], ...]:
        """Shape of the single stacked array ``get_intermediate_values`` returns.

        Returns:
            A 1-tuple containing the shape ``(n_assemblers, N_STATES,
            *dofsl_shape)``.
        """
        if len(self.assemblers) == 0:
            return ((0,),)
        dofsl_shape = self.assemblers[0].variables.dofsl.shape
        return ((len(self.assemblers), N_STATES) + dofsl_shape,)

    def create_variables(self) -> tuple[PARAMVEC_FUNC_TYPE, ...]:
        """Build the variable ParamFunctions (``N_STATES`` per assembler).

        Returns:
            A tuple of ParamFunctions evaluating each assembler's final
            state, one-step-back state, and fitted initial state, in that
            order (``FINAL``, ``PREV``, ``INIT``).
        """

        def make_eval_fn(i: int, which: int):
            def eval_fn(space, *args):
                # dofsl_stacked = args[-1]: (n_assemblers, N_STATES, *dofsl_shape)
                var = space.assemblers[i].variables
                return var._evaluate_pure(var, args[-1][i, which, ...], *args[:-1])

            return eval_fn

        variables: tuple[ParamFunction, ...] = tuple()
        for k, (type_var, size) in enumerate(zip(self.types_models, self.size_models)):
            i, which = divmod(k, N_STATES)
            eval_fn = make_eval_fn(i, which)
            var = ParamFunction(self.dims, eval_fn, f_type=self.model_type)
            pre, post = self.pre_processings[k], self.post_processings[k]
            variables += (typed_variable(var, pre, post, type_var, size),)
        return variables


class RKStageConsistencyResidual(InteriorResidual):
    """Two self-supervised checks for a trained ``TimeDiscreteCollocation`` basis.

    Component 0: last implicit RK stage ``u_i + a_ii dt A(u_i) - u_n = 0``.
    Component 1: initial-condition anchor ``u_0 - u0(x) = 0``.

    Args:
        domain: The spatial domain.
        spatial_residual: The spatial operator ``A``, at the last stage's time.
        a_ii: The diagonal Runge-Kutta coefficient of the last stage (``1.0``
            for implicit Euler).
        dt: The time step.
        u0: The initial condition, ``(x, mu) -> value``.
    """

    def __init__(
        self,
        domain: VolumetricDomain,
        spatial_residual: InteriorResidual,
        a_ii: float,
        dt: float,
        u0: Callable,
    ):
        self.spatial_residual = spatial_residual
        self.a_ii = float(a_ii)
        self.dt_value = float(dt)
        self.u0 = u0
        super().__init__(domain=domain, size=2, model_type="x", f_rhs=self._rhs)

    def _rhs(
        self, x: scimba.xp.ndarray, mu: scimba.xp.ndarray | None = None
    ) -> scimba.xp.ndarray:
        """RHS: zero for the RK-stage component, ``u0(x)`` for the IC anchor."""
        return scimba.xp.concatenate([scimba.xp.zeros((1,)), self.u0(x, mu)])

    def construct_residual(
        self, u_i: PARAM_FUNC_TYPE, u_n: PARAM_FUNC_TYPE, u_init: PARAM_FUNC_TYPE
    ) -> PARAM_FUNC_TYPE:
        """The 2-component LHS: RK-stage consistency, then the IC anchor.

        Args:
            u_i: The final state (``FINAL``).
            u_n: The one-step-before state (``PREV``).
            u_init: The fitted initial state (``INIT``).

        Returns:
            A size-2 ParamFunction.
        """
        stage = (
            u_i
            + self.a_ii * self.dt_value * self.spatial_residual.construct_residual(u_i)
            - u_n
        )
        return ParamVecFunction.cat([stage, u_init])
