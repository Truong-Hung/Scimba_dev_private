"""Kinetic density approximation spaces with auxiliary field models."""

from __future__ import annotations

from typing import Any, Callable

import scimba
from scimba_jax.linear_approximation.quad.abstractquad import UnitSquareQuad
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa E501
    default_post_processing,
    default_pre_processing,
)
from scimba_jax.nonlinear_approximation.approximation_spaces.densityflow_approximation_spaces import (  # noqa E501
    _ConditionedDensityFlow,
)
from scimba_jax.nonlinear_approximation.approximation_spaces.flow_approximation_spaces import (  # noqa E501
    AbstractFlowsApproxSpace,
    stack_flows_for_scan,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam import (
    ParamFunction,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamFieldFunction,
    ParamScalarFunction,
    ParamVecFunction,
)
from scimba_jax.utils.scimba_pytree import ScimbaPytree, trainable
from scimba_jax.utils.typing_protocols import (
    NDARRAY_TYPE,
)


def default_initial_density(xv: NDARRAY_TYPE, *args: Any) -> NDARRAY_TYPE:
    """Standard Maxwellian exp(-|xv|^2 / 2), position included.

    Args:
        xv: The phase-space point.
        *args: Additional (ignored) arguments.

    Returns:
        The initial density value.
    """
    return scimba.xp.exp(-0.5 * scimba.xp.sum(xv**2, axis=-1))


class DensityFlowFieldsApproximationSpace(
    _ConditionedDensityFlow, AbstractFlowsApproxSpace
):
    """Kinetic density space via a backward flow, with auxiliary field models.

    rho(x) = rho_0(T^{-1}(x)) |det J_{T^{-1}}(x)|, T^{-1}(x) = nn(x) (+ x if `add_id`);
    the field models are learned jointly with the current flow.

    Args:
        dim: the dimension of the position space.
        params_dim: the dimension of the parameters.
        velocity_dim: the dimension of the velocity.
        models: the backward-flow models, one per time interval.
        list_models_fields: auxiliary field models, as a list of
            (model, type, size) tuples with type in {"scalar", "field", "vec"}.
        add_id: whether the flow models are identity perturbations.
        time_intervals: the time interval of each flow.
        time_continuous: whether t is a continuous input of the flows.
        parametric_dependence: whether the space depends on mu.
        initial_density: the initial density, default to a Maxwellian.
        fields_pre_processings: pre-processings of the field models.
        fields_post_processings: post-processings of the field models.
        pre_processings: pre-processings of the flow models.
        post_processings: post-processings of the flow models.
        moment_computation: whether to expose (rho, u, T) moment variables.
        quadrature_velocity: velocity quadrature used for the moments.
        scan_moments: use lax.scan (True) or vmap (False) over the velocity
            quadrature points when computing moments.
        scan_frozen_flows: traverse the frozen flows with a lax.scan instead
            of an unrolled loop. Defaults to False.
    """

    initial_density: Callable
    time_intervals: NDARRAY_TYPE
    add_id: bool
    scan_frozen_flows: bool = False

    def __init__(
        self,
        dim: int = 2,
        params_dim: int = 0,
        velocity_dim: int = 0,
        models: list[ScimbaPytree] = [],
        list_models_fields: list[tuple[ScimbaPytree, str, int | None]] = [],
        add_id: bool = False,
        time_intervals: list[tuple[float, float]] = [],
        time_continuous: bool = True,
        parametric_dependence: bool = False,
        initial_density: Callable = default_initial_density,
        fields_pre_processings: list[Callable] | None = None,
        fields_post_processings: list[Callable] | None = None,
        pre_processings: list[Callable] | None = None,
        post_processings: list[Callable] | None = None,
        moment_computation: bool = False,
        quadrature_velocity: UnitSquareQuad | None = None,
        scan_moments: bool = True,
        scan_frozen_flows: bool = False,
    ):
        types_models = ["vec", "vec", "scalar"]
        # Before super().__init__ (compute_ndof); its role is declared after.
        self.idx_current_flow = 0
        pre_processings = pre_processings or [default_pre_processing] * len(models)
        post_processings = post_processings or [default_post_processing] * len(models)
        self.fields_pre_processings = fields_pre_processings or [
            default_pre_processing
        ] * len(list_models_fields)
        self.fields_post_processings = fields_post_processings or [
            default_post_processing
        ] * len(list_models_fields)

        self.time_continuous = time_continuous
        self.parametric_dependence = parametric_dependence

        model_type = (
            ("x_v" if velocity_dim > 0 else "x")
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
        self.fields_models = [m for m, _, _ in list_models_fields]
        # The field networks are learned jointly with the current flow: their
        # Linear fields declare the weights; this call selects nothing, it only
        # lifts a freeze (trainable(m, False)) a caller may have set.
        for field_model in self.fields_models:
            trainable(field_model, True)
        self.fields_types_models = [t for _, t, _ in list_models_fields]
        self.fields_size_models = [
            1 if size is None else size for _, _, size in list_models_fields
        ]

        self.size_models = [self.dim, 1]
        self.initial_density = initial_density
        self.time_intervals = scimba.xp.array(time_intervals)
        self.add_id = add_id
        self.scan_frozen_flows = scan_frozen_flows
        self._inference_mode = False

        self.moment_computation = moment_computation
        self.quadrature_velocity = quadrature_velocity
        self.scan_moments = scan_moments

    def compute_flow_backward_continuous(
        self, space: DensityFlowFieldsApproximationSpace, *args: NDARRAY_TYPE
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
        # Local time t - t_start: the identity at t_local=0
        t_local = t - space.time_intervals[space.idx_current_flow, 0:1]
        return space._apply_model(
            model, xv, scimba.xp.concatenate([t_local, mu], axis=-1)
        )

    def compute_flow_backward_compose_continuous(
        self, space: DensityFlowFieldsApproximationSpace, *args: NDARRAY_TYPE
    ) -> NDARRAY_TYPE:
        """Compose backward flows in reverse order (continuous mode).

        The current flow at the actual time, the frozen ones at their end times.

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

        idx = space.idx_current_flow
        t_local = t - space.time_intervals[idx, 0:1]
        result = space._apply_model(
            space.models[idx], result, scimba.xp.concatenate([t_local, mu], axis=-1)
        )

        frozen = (
            stack_flows_for_scan(space.models, space.time_intervals, idx)
            if space.scan_frozen_flows
            else None
        )
        if frozen is None:
            for i in range(idx - 1, -1, -1):
                t_local = space.time_intervals[i, 1:2] - space.time_intervals[i, 0:1]
                result = space._apply_model(
                    space.models[i],
                    result,
                    scimba.xp.concatenate([t_local, mu], axis=-1),
                )
            return result

        stacked_models, t_locals = frozen

        def step(res, inp):
            model_i, t_loc = inp
            return space._apply_model(
                model_i, res, scimba.xp.concatenate([t_loc, mu], axis=-1)
            ), None

        result, _ = scimba.lax.scan(step, result, (stacked_models, t_locals))
        return result

    def abs_det_jacobian_compose_continuous(
        self, space: DensityFlowFieldsApproximationSpace, *args: NDARRAY_TYPE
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
        result = scimba.xp.concatenate([x, v], axis=-1)

        idx = space.idx_current_flow
        t_local = t - space.time_intervals[idx, 0:1]
        extra = scimba.xp.concatenate([t_local, mu], axis=-1)
        det_total = space._abs_det_jac_wrt_x(space.models[idx], result, extra)
        result = space._apply_model(space.models[idx], result, extra)

        frozen = (
            stack_flows_for_scan(space.models, space.time_intervals, idx)
            if space.scan_frozen_flows
            else None
        )
        if frozen is None:
            for i in range(idx - 1, -1, -1):
                t_local = space.time_intervals[i, 1:2] - space.time_intervals[i, 0:1]
                extra = scimba.xp.concatenate([t_local, mu], axis=-1)
                det_total = det_total * space._abs_det_jac_wrt_x(
                    space.models[i], result, extra
                )
                result = space._apply_model(space.models[i], result, extra)
            return det_total

        stacked_models, t_locals = frozen

        def step(carry, inp):
            res, det = carry
            model_i, t_loc = inp
            extra = scimba.xp.concatenate([t_loc, mu], axis=-1)
            det = det * space._abs_det_jac_wrt_x(model_i, res, extra)
            res = space._apply_model(model_i, res, extra)
            return (res, det), None

        (_, det_total), _ = scimba.lax.scan(
            step, (result, det_total), (stacked_models, t_locals)
        )
        return det_total

    def compute_flow_backward_compose_continuous_inference(
        self, space: DensityFlowFieldsApproximationSpace, *args: NDARRAY_TYPE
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
        result = scimba.xp.concatenate([x, v], axis=-1)

        stacked = (
            stack_flows_for_scan(space.models, space.time_intervals, n_flows)
            if space.scan_frozen_flows
            else None
        )
        if stacked is None:
            # heterogeneous flows: fall back to one unrolled branch per index
            def make_branch(k):
                def branch(result, t, mu):
                    for i in range(k, -1, -1):
                        t_ = t if i == k else space.time_intervals[i, 1:2]
                        t_local = t_ - space.time_intervals[i, 0:1]
                        result = space._apply_model(
                            space.models[i],
                            result,
                            scimba.xp.concatenate([t_local, mu], axis=-1),
                        )
                    return result

                return branch

            branches = [make_branch(k) for k in range(n_flows)]
            return scimba.lax.switch(idx, branches, result, t, mu)

        # masked scan over all flows (order n-1..0): flow i is active when i <= idx
        stacked_models, _ = stacked
        order = scimba.xp.arange(n_flows - 1, -1, -1)

        def step(res, inp):
            model_i, i = inp
            t_abs = scimba.xp.where(i == idx, t, space.time_intervals[i, 1:2])
            t_local = t_abs - space.time_intervals[i, 0:1]
            out = space._apply_model(
                model_i, res, scimba.xp.concatenate([t_local, mu], axis=-1)
            )
            return scimba.xp.where(i <= idx, out, res), None

        result, _ = scimba.lax.scan(step, result, (stacked_models, order))
        return result

    def abs_det_jacobian_compose_continuous_inference(
        self, space: DensityFlowFieldsApproximationSpace, *args: NDARRAY_TYPE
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
        result = scimba.xp.concatenate([x, v], axis=-1)

        stacked = (
            stack_flows_for_scan(space.models, space.time_intervals, n_flows)
            if space.scan_frozen_flows
            else None
        )
        if stacked is None:
            # heterogeneous flows: fall back to one unrolled branch per index
            def make_branch(k):
                def branch(result, t, mu):
                    det_total = scimba.xp.array(1.0)
                    for i in range(k, -1, -1):
                        t_ = t if i == k else space.time_intervals[i, 1:2]
                        t_local = t_ - space.time_intervals[i, 0:1]
                        extra = scimba.xp.concatenate([t_local, mu], axis=-1)
                        det_total = det_total * space._abs_det_jac_wrt_x(
                            space.models[i], result, extra
                        )
                        result = space._apply_model(space.models[i], result, extra)
                    return det_total

                return branch

            branches = [make_branch(k) for k in range(n_flows)]
            return scimba.lax.switch(idx, branches, result, t, mu)

        # masked scan over all flows, same structure as the backward flow
        stacked_models, _ = stacked
        order = scimba.xp.arange(n_flows - 1, -1, -1)

        def step(carry, inp):
            res, det = carry
            model_i, i = inp
            t_abs = scimba.xp.where(i == idx, t, space.time_intervals[i, 1:2])
            t_local = t_abs - space.time_intervals[i, 0:1]
            extra = scimba.xp.concatenate([t_local, mu], axis=-1)
            active = i <= idx
            det = scimba.xp.where(
                active, det * space._abs_det_jac_wrt_x(model_i, res, extra), det
            )
            res = scimba.xp.where(active, space._apply_model(model_i, res, extra), res)
            return (res, det), None

        (_, det_total), _ = scimba.lax.scan(
            step, (result, scimba.xp.array(1.0)), (stacked_models, order)
        )
        return det_total

    def create_variables(self) -> tuple[ParamFunction, ...]:
        """Create variables: backward flow, density, fields and moments.

        Returns:
            The variables of the models.

        Raises:
            ValueError: If the model type is not supported.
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

        for i, (type_var, size) in enumerate(
            zip(self.fields_types_models, self.fields_size_models)
        ):
            # cat() promotes fields_model_type towards model_type when needed
            var = ParamFunction(
                fields_dims,
                lambda space, *args, i=i: space.fields_models[i](*args),
                self.fields_model_type,
            )
            var = var.compose_with_pre_processing(self.fields_pre_processings[i])
            var = var.compose_post_processing_with(self.fields_post_processings[i])
            if type_var == "scalar":
                var = ParamScalarFunction(var.dims, var.fn, var.f_type)
            elif type_var == "field":
                var = ParamFieldFunction(var.dims, var.fn, var.f_type, "x")
            elif type_var == "vec":
                var = ParamVecFunction(size, var.dims, var.fn, var.f_type)
            else:
                raise ValueError(f"Unsupported variable type: {type_var}")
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
