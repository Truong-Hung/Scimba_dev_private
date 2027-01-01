"""Approximation spaces for density flows."""

from __future__ import annotations

import copy
from functools import partial
from typing import Any, Callable

import numpy as np

import scimba
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa E501
    default_post_processing,
    default_pre_processing,
)
from scimba_jax.nonlinear_approximation.approximation_spaces.flow_approximation_spaces import (  # noqa E501
    AbstractFlowsApproxSpace,
    stack_flows_for_scan,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamScalarFunction,
    ParamVecFunction,
)
from scimba_jax.nonlinear_approximation.networks.structure_preserving_nets.invertible_nn import (  # noqa E501
    InvertibleNet,
)
from scimba_jax.utils.log_det import log_det
from scimba_jax.utils.scimba_pytree import ScimbaPytree
from scimba_jax.utils.typing_protocols import (
    ANY_NDARRAYS_FUNC_TYPE,
    NDARRAY_TYPE,
    # NDARRAYS_FUNC_TYPE,
)


def default_initial_density(x: NDARRAY_TYPE, *args: Any) -> NDARRAY_TYPE:
    """Default initial density function.

    Args:
        x: Input array.
        *args: Additional arguments.

    Returns:
        Input array.
    """
    return x


class _DensityFlowDispatch:
    """Methods shared by the density-flow spaces.

    The dispatchers on ``dims["t"]``, the flow index of a time and the DOF
    count of the current flow (the invertible space has its own). No field of
    its own (the treedef of a space is unchanged). Dispatchers are
    properties: a bound method in ``aux_data`` recompiles.
    """

    @property
    def compute_flow_backward(self) -> ANY_NDARRAYS_FUNC_TYPE:
        """Backward flow, continuous or discrete depending on ``dims["t"]``.

        Returns:
            The backward-flow callable.
        """
        if self.dims["t"] > 0:
            return self.compute_flow_backward_continuous
        return self.compute_flow_backward_discrete

    @property
    def compute_flow_backward_compose(self) -> ANY_NDARRAYS_FUNC_TYPE:
        """Composed backward flow, continuous or discrete.

        Returns:
            The composed-backward-flow callable.
        """
        if self.dims["t"] > 0:
            return self.compute_flow_backward_compose_continuous
        return self.compute_flow_backward_compose_discrete

    @property
    def abs_det_compose_jacobian(self) -> ANY_NDARRAYS_FUNC_TYPE:
        """Jacobian determinant of the composed flow, continuous or discrete.

        Returns:
            The determinant callable.
        """
        if self.dims["t"] > 0:
            return self.abs_det_jacobian_compose_continuous
        return self.abs_det_jacobian_compose_discrete

    @property
    def compute_density(self) -> ANY_NDARRAYS_FUNC_TYPE:
        """Density, in inference mode only when time is a variable.

        Returns:
            The density callable.
        """
        if self.dims["t"] > 0 and self._inference_mode:
            return self.compute_density_inference
        return self.compute_density_classic

    @property
    def inference_mode(self) -> bool:
        """Returns the current inference mode status.

        Returns:
            True if inference mode is active, False otherwise.
        """
        return self._inference_mode

    @inference_mode.setter
    def inference_mode(self, value: bool):
        self._inference_mode = bool(value)

    def _get_flow_idx_from_t(self, t: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Index of the flow whose time interval contains t."""
        n_flows = len(self.time_intervals)
        idx = scimba.xp.sum(t[0] >= self.time_intervals[:, 1]).astype(int)
        return scimba.xp.clip(idx, 0, n_flows - 1)

    def _dispatch_density(self, space, *args):
        return space.compute_density(space, *args)

    def compute_ndof(self):
        """Number of degrees of freedom of the current flow model.

        Returns:
            The number of degrees of freedom.
        """
        if len(self.models) <= self.idx_current_flow:
            return 0
        model = self.models[self.idx_current_flow]
        if hasattr(model, "ndof"):
            return model.ndof() if callable(model.ndof) else model.ndof
        leaves = scimba.tree_util.tree_leaves(model)
        return sum(scimba.xp.size(leaf) for leaf in leaves if hasattr(leaf, "size"))


class _ConditionedDensityFlow(_DensityFlowDispatch):
    """Methods shared by the fields and bi-level density-flow spaces.

    Each flow is a network of the phase-space point conditioned on ``(t, mu)``
    (``_apply_model``); no field of its own.
    """

    def warm_start_from_previous_flow(self) -> None:
        """Copy the weights of flow idx_current_flow-1 into the current flow.

        To be called after setting idx_current_flow and before creating the
        Projector. No-op if idx_current_flow == 0.
        """
        if self.idx_current_flow == 0:
            return
        src = self.models[self.idx_current_flow - 1]
        leaves, treedef = scimba.tree_util.tree_flatten(src)
        self.models[self.idx_current_flow] = scimba.tree_util.tree_unflatten(
            treedef, leaves
        )

    def _apply_model(
        self, model: ScimbaPytree, x: NDARRAY_TYPE, extra: NDARRAY_TYPE
    ) -> NDARRAY_TYPE:
        """Apply the model to x with the extra conditioning arguments."""
        out = model(scimba.xp.concatenate([x, extra], axis=-1))
        if self.add_id:
            out = out + x
        return out

    def _abs_det_jac_wrt_x(
        self, model: ScimbaPytree, xv: NDARRAY_TYPE, extra: NDARRAY_TYPE
    ) -> NDARRAY_TYPE:
        """Compute |det J_{T^{-1}}(x)|, accounting for add_id."""
        if not self.add_id and hasattr(model, "abs_det_jacobian"):
            return model.abs_det_jacobian(scimba.xp.concatenate([xv, extra], axis=-1))
        jac = scimba.jacfwd(lambda xv_: self._apply_model(model, xv_, extra))(xv)
        return scimba.xp.abs(scimba.xp.linalg.det(jac))

    def compute_flow_backward_discrete(
        self, space: Any, *args: NDARRAY_TYPE
    ) -> NDARRAY_TYPE:
        """Apply the current backward flow directly (discrete mode).

        Args:
            space: The approximation space carrying the models.
            *args: The call args.

        Returns:
            The transported phase-space point.
        """
        cargs = scimba.xp.concatenate(args, axis=-1)
        x = self.get("x", cargs)
        v = self.get("v", cargs)
        mu = self.get("mu", cargs)
        model = space.models[space.idx_current_flow]
        result = scimba.xp.concatenate([x, v], axis=-1)
        return space._apply_model(model, result, mu)

    def compute_flow_backward_compose_discrete(
        self, space: Any, *args: NDARRAY_TYPE
    ) -> NDARRAY_TYPE:
        """Compose backward flows in reverse order (discrete mode).

        Args:
            space: The approximation space carrying the models.
            *args: The call args.

        Returns:
            The transported phase-space point.
        """
        cargs = scimba.xp.concatenate(args, axis=-1)
        x = self.get("x", cargs)
        v = self.get("v", cargs)
        mu = self.get("mu", cargs)
        result = scimba.xp.concatenate([x, v], axis=-1)
        for i in range(space.idx_current_flow, -1, -1):
            result = space._apply_model(space.models[i], result, mu)
        return result

    def abs_det_jacobian_compose_discrete(
        self, space: Any, *args: NDARRAY_TYPE
    ) -> NDARRAY_TYPE:
        """Product of |det J_{T_i^{-1}}| along the backward composition (discrete).

        Args:
            space: The approximation space carrying the models.
            *args: The call args.

        Returns:
            The product of the absolute Jacobian determinants.
        """
        cargs = scimba.xp.concatenate(args, axis=-1)
        x = self.get("x", cargs)
        v = self.get("v", cargs)
        mu = self.get("mu", cargs)
        result = scimba.xp.concatenate([x, v], axis=-1)
        det_total = scimba.xp.array(1.0)
        for i in range(space.idx_current_flow, -1, -1):
            det_total = det_total * space._abs_det_jac_wrt_x(
                space.models[i], result, mu
            )
            result = space._apply_model(space.models[i], result, mu)
        return det_total

    def compute_density_classic(self, space: Any, *args: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Kinetic density f(x,v) = f_0(T^{-1}(x,v)) * |det J_{T^{-1}}(x,v)|.

        Args:
            space: The approximation space carrying the models.
            *args: The call args.

        Returns:
            The density value.
        """
        cargs = scimba.xp.concatenate(args, axis=-1)
        t = self.get("t", cargs)
        mu = self.get("mu", cargs)
        det_jac = self.abs_det_compose_jacobian(space, *args)
        xv_backward = self.compute_flow_backward_compose(space, *args)
        return self.initial_density(xv_backward, t, mu) * det_jac

    def compute_density_inference(
        self, space: Any, *args: NDARRAY_TYPE
    ) -> NDARRAY_TYPE:
        """Kinetic density in inference mode (JIT-compatible, variable t).

        Args:
            space: The approximation space carrying the models.
            *args: The call args.

        Returns:
            The density value.
        """
        cargs = scimba.xp.concatenate(args, axis=-1)
        t = space.get("t", cargs)
        mu = space.get("mu", cargs)
        det_jac = space.abs_det_jacobian_compose_continuous_inference(space, *args)
        xv_backward = space.compute_flow_backward_compose_continuous_inference(
            space, *args
        )
        return space.initial_density(xv_backward, t, mu) * det_jac

    def compute_moments(
        self, space: Any, *args: NDARRAY_TYPE
    ) -> tuple[NDARRAY_TYPE, NDARRAY_TYPE, NDARRAY_TYPE]:
        """Evaluate f(x, v_q) at the velocity quadrature points and integrate.

        Called per point (vmap over x); ``args`` has no ``v``.

        Args:
            space: The approximation space carrying the models.
            *args: The call args (without v).

        Returns:
            (rho, u, T): scalar density, mean velocity, scalar temperature.
        """
        quad = space.quadrature_velocity
        v_points = quad.volumic_points  # [N_v, v_dim]
        w_q = quad.volumic_weights  # [N_v]

        # args = (x, [t,] [mu,]) in fields_model_type order, not model_type's
        fields_vars = space.fields_model_type.split("_")
        _args = dict(zip(fields_vars, args))
        x = _args["x"]
        t = _args.get("t", scimba.xp.empty(x.shape[:-1] + (0,)))
        mu = _args.get("mu", scimba.xp.empty(x.shape[:-1] + (0,)))

        if space.scan_moments:

            def scan_body(_, v_q):
                args_den = scimba.xp.concatenate([x, v_q, t, mu], axis=-1)
                return None, space.compute_density(space, args_den)

            _, density = scimba.lax.scan(scan_body, None, v_points)  # [N_v]
        else:

            def density_at_v(v_q):
                args_den = scimba.xp.concatenate([x, v_q, t, mu], axis=-1)
                return space.compute_density(space, args_den)

            density = scimba.vmap(density_at_v)(v_points)  # [N_v]

        rho = scimba.xp.dot(w_q, density)
        u = scimba.xp.einsum("q,q,qd->d", w_q, density, v_points) / rho
        T = scimba.xp.dot(
            w_q * density, scimba.xp.sum((v_points - u) ** 2, axis=-1)
        ) / (v_points.shape[-1] * rho)

        return rho, u, T


class DensityFlowInvertibleApproximationSpace(
    _DensityFlowDispatch, AbstractFlowsApproxSpace
):
    """Approximation space for density estimation via composed invertible flows.

    rho(x, t) = rho_0(phi^{-1}(x, t)) / |det J_phi(phi^{-1}(x, t), t)|.

    Args:
        dim: the dimension of the space, default to 2.
        params_dim: the dimension of the parameters, default to 0.
        models: the models, default to [].
        time_intervals: the time intervals, default [].
        model_type: the type of the model, default to "x_mu".
        initial_density: the initial density, default to default_initial_density;
            called on the point only, ``initial_density(x)`` (before 2026-11-12
            it received ``args[dim:]``, i.e. ``mu`` or ``t`` in 1D only).
        velocity_dim: the dimension of the velocity, default to 0.
    """

    initial_density: Callable
    time_intervals: NDARRAY_TYPE

    def __init__(
        self,
        dim: int = 2,
        params_dim: int = 0,
        models: list[InvertibleNet] = [],
        time_intervals: list[tuple[float, float]] = [],
        model_type: str = "x_mu",
        initial_density: Callable = default_initial_density,
        velocity_dim: int = 0,
    ):
        types_models = ["vec", "vec", "scalar"]

        pre_processings = [default_pre_processing] * len(models)
        post_processings = [default_post_processing] * len(models)

        super().__init__(
            dim,
            params_dim,
            model_type,
            models,
            types_models,
            [],
            pre_processings,
            post_processings,
        )

        # After `super().__init__`: the setter declares which flow is trained.
        self.idx_current_flow = 0

        self.size_models = [self.dim, self.dim, 1]
        self.initial_density = initial_density

        self.time_intervals = scimba.xp.array(time_intervals)

        self._inference_mode = False

    # Dispatchers are properties: a bound method in `aux_data` recompiles.

    @property
    def compute_flow_forward(self) -> ANY_NDARRAYS_FUNC_TYPE:
        """Forward flow, continuous or discrete depending on ``dims["t"]``.

        Returns:
            The forward-flow callable.
        """
        if self.dims["t"] > 0:
            return self.compute_flow_continuous
        return self.compute_flow_discrete

    def compute_ndof(self):
        """Total number of degrees of freedom.

        Returns:
            The total number of degrees of freedom.
        """
        res = (
            self.models[self.idx_current_flow].ndof()
            if len(self.models) > self.idx_current_flow
            else 0
        )
        return res

    def compute_flow_discrete(
        self, space: DensityFlowInvertibleApproximationSpace, *args: NDARRAY_TYPE
    ) -> NDARRAY_TYPE:
        """Applies successively flows to idx_current_flow, discrete mode.

        Args:
            space: The space of the density flow approximation.
            *args: The arguments of the density flow approximation.

        Returns:
            The result of the density flow approximation.
        """
        cargs = scimba.xp.concatenate(args, axis=-1)
        x = self.get("x", cargs)
        mu = self.get("mu", cargs)
        model = space.models[space.idx_current_flow]
        return model(scimba.xp.concatenate([x, mu], axis=-1))

    def compute_flow_continuous(
        self, space: DensityFlowInvertibleApproximationSpace, *args: NDARRAY_TYPE
    ) -> NDARRAY_TYPE:
        """Applies flow, continuous mode.

        Args:
            space: The space of the density flow approximation.
            *args: The arguments of the density flow approximation.

        Returns:
            The result of the density flow approximation.
        """
        cargs = scimba.xp.concatenate(args, axis=-1)
        x = self.get("x", cargs)
        t = self.get("t", cargs)
        mu = self.get("mu", cargs)
        model = space.models[space.idx_current_flow]
        return model(scimba.xp.concatenate([x, t, mu], axis=-1))

    def compute_flow_backward_discrete(
        self, space: DensityFlowInvertibleApproximationSpace, *args: NDARRAY_TYPE
    ) -> NDARRAY_TYPE:
        """Applies backward flow, discrete mode.

        Args:
            space: The space of the density flow approximation.
            *args: The arguments of the density flow approximation.

        Returns:
            The result of the density flow approximation.
        """
        cargs = scimba.xp.concatenate(args, axis=-1)
        x = self.get("x", cargs)
        mu = self.get("mu", cargs)
        model = space.models[space.idx_current_flow]
        assert isinstance(model, InvertibleNet)
        return model.backward(scimba.xp.concatenate([x, mu], axis=-1))

    def compute_flow_backward_compose_discrete(
        self, space: DensityFlowInvertibleApproximationSpace, *args: NDARRAY_TYPE
    ) -> NDARRAY_TYPE:
        """Apply composed backward flow in reverse order, discrete mode.

        Args:
            space: The space of the density flow approximation.
            *args: The arguments of the density flow approximation.

        Returns:
            The result of the density flow approximation.
        """
        cargs = scimba.xp.concatenate(args, axis=-1)
        x = self.get("x", cargs)
        mu = self.get("mu", cargs)
        result = x
        x = cargs[..., : self.dim]
        mu = cargs[..., self.dim :]
        result = x
        # Walk the models in reverse order
        for i in range(space.idx_current_flow, -1, -1):
            model = space.models[i]
            assert isinstance(model, InvertibleNet)
            result = model.backward(scimba.xp.concatenate([result, mu], axis=-1))
        return result

    def compute_flow_backward_continuous(
        self, space: DensityFlowInvertibleApproximationSpace, *args: NDARRAY_TYPE
    ) -> NDARRAY_TYPE:
        """Applies successively backward flows to idx_current_flow, continuous mode.

        Args:
            space: The space of the density flow approximation.
            *args: The arguments of the density flow approximation.

        Returns:
            The result of the density flow approximation.
        """
        cargs = scimba.xp.concatenate(args, axis=-1)
        x = self.get("x", cargs)
        t = self.get("t", cargs)
        mu = self.get("mu", cargs)
        model = space.models[space.idx_current_flow]
        assert isinstance(model, InvertibleNet)
        return model.backward(scimba.xp.concatenate([x, t, mu], axis=-1))

    def compute_flow_backward_compose_continuous(
        self, space: DensityFlowInvertibleApproximationSpace, *args: NDARRAY_TYPE
    ) -> NDARRAY_TYPE:
        """Apply composed backward flow in reverse order, continuous mode.

        Args:
            space: The space of the density flow approximation.
            *args: The arguments of the density flow approximation.

        Returns:
            The result of the density flow approximation.
        """
        cargs = scimba.xp.concatenate(args, axis=-1)
        x = self.get("x", cargs)
        t = self.get("t", cargs)
        mu = self.get("mu", cargs)
        result = x
        for i in range(space.idx_current_flow, -1, -1):
            t_ = t if i == space.idx_current_flow else space.time_intervals[i, 1:2]
            model = space.models[i]
            assert isinstance(model, InvertibleNet)
            result = model.backward(scimba.xp.concatenate([result, t_, mu], axis=-1))
        return result

    def abs_det_jacobian_compose_discrete(
        self, space: DensityFlowInvertibleApproximationSpace, *args: NDARRAY_TYPE
    ) -> NDARRAY_TYPE:
        """Compute |det(Jacobian)| of the InvertibleNet model (discrete mode).

        Args:
            space: InvertibleFlowApproximationSpace object.
            *args: Input arguments.

        Returns:
            |det(Jacobian)| of the InvertibleNet model.
        """
        cargs = scimba.xp.concatenate(args, axis=-1)
        x = self.get("x", cargs)
        mu = self.get("mu", cargs)
        det_total = scimba.xp.array(1.0)
        result = x
        for i in range(space.idx_current_flow + 1):
            model = space.models[i]
            inputs = scimba.xp.concatenate([result, mu], axis=-1)
            assert isinstance(model, InvertibleNet)
            det_total = det_total * model.abs_det_jacobian(inputs)
            result = model(inputs)
        return det_total

    def abs_det_jacobian_compose_continuous(
        self, space: DensityFlowInvertibleApproximationSpace, *args: NDARRAY_TYPE
    ) -> NDARRAY_TYPE:
        """Compute |det(Jacobian)| of the InvertibleNet model (discrete mode).

        Args:
            space: InvertibleFlowApproximationSpace object.
            *args: Input arguments.

        Returns:
            |det(Jacobian)| of the InvertibleNet model.
        """
        cargs = scimba.xp.concatenate(args, axis=-1)
        x = self.get("x", cargs)
        t = self.get("t", cargs)
        mu = self.get("mu", cargs)
        det_total = scimba.xp.array(1.0)
        result = x
        for i in range(space.idx_current_flow + 1):
            t_ = t if i == space.idx_current_flow else space.time_intervals[i, 1:2]
            inputs = scimba.xp.concatenate([result, t_, mu], axis=-1)
            model = space.models[i]
            assert isinstance(model, InvertibleNet)
            det_total = det_total * model.abs_det_jacobian(inputs)
            result = model(inputs)
        return det_total

    def compute_flow_backward_compose_continuous_inference(
        self, space: DensityFlowInvertibleApproximationSpace, *args: NDARRAY_TYPE
    ) -> NDARRAY_TYPE:
        """Backward flow in inference mode: idx_current_flow determined from t.

        Applies inverse flows in reverse order up to the flow corresponding to t.
        JIT-compatible with a variable t spanning multiple intervals.

        Args:
            space: density flow space
            *args: concatenated arguments (x, t, mu)

        Returns:
            x: transformed x
        """
        cargs = scimba.xp.concatenate(args, axis=-1)
        x = self.get("x", cargs)
        t = self.get("t", cargs)
        mu = self.get("mu", cargs)
        n_flows = len(space.models)
        idx = self._get_flow_idx_from_t(t)

        def make_branch(k):
            def branch(x, t, mu):
                result = x
                for i in range(k, -1, -1):
                    t_ = t if i == k else space.time_intervals[i, 1:2]
                    model = space.models[i]
                    assert isinstance(model, InvertibleNet)
                    result = model.backward(
                        scimba.xp.concatenate([result, t_, mu], axis=-1)
                    )
                return result

            return branch

        branches = [make_branch(k) for k in range(n_flows)]
        return scimba.lax.switch(idx, branches, x, t, mu)

    def abs_det_jacobian_compose_continuous_inference(
        self, space: DensityFlowInvertibleApproximationSpace, *args: NDARRAY_TYPE
    ) -> NDARRAY_TYPE:
        """Compute product of |det(Jacobian)| of flows in inference mode.

        JIT-compatible with a variable t spanning multiple intervals.

        Args:
            space: DensityFlowInvertibleApproximationSpace object.
            *args: Arguments to the function.

        Returns:
            Product of |det(Jacobian)| of flows.
        """
        cargs = scimba.xp.concatenate(args, axis=-1)
        x = self.get("x", cargs)
        t = self.get("t", cargs)
        mu = self.get("mu", cargs)
        n_flows = len(space.models)
        idx = self._get_flow_idx_from_t(t)

        def make_branch(k):
            def branch(x, t, mu):
                result = x
                det_total = scimba.xp.array(1.0)
                for i in range(k + 1):
                    t_ = t if i == k else space.time_intervals[i, 1:2]
                    inputs = scimba.xp.concatenate([result, t_, mu], axis=-1)
                    model = space.models[i]
                    assert isinstance(model, InvertibleNet)
                    det_total = det_total * model.abs_det_jacobian(inputs)
                    result = model(inputs)
                return det_total

            return branch

        branches = [make_branch(k) for k in range(n_flows)]
        return scimba.lax.switch(idx, branches, x, t, mu)

    def compute_density_inference(
        self, space: DensityFlowInvertibleApproximationSpace, *args: NDARRAY_TYPE
    ) -> NDARRAY_TYPE:
        """Compute density in inference mode (JIT-compatible, variable t).

        rho(x, t) = rho_0(phi^{-1}(x, t)) / |det J_phi(phi^{-1}(x, t), t)|
        Uses the inference versions of backward flow and Jacobian.

        Args:
            space: The space to compute the density for.
            *args: The arguments to the density function.

        Returns:
            The density at the given arguments.
        """
        cargs = scimba.xp.concatenate(args, axis=-1)
        t = space.get("t", cargs)
        mu = space.get("mu", cargs)
        x_backward = space.compute_flow_backward_compose_continuous_inference(
            space, *args
        )
        det_jac = space.abs_det_jacobian_compose_continuous_inference(
            space, scimba.xp.concatenate([x_backward, t, mu], axis=-1)
        )
        return space.initial_density(x_backward) / det_jac

    def compute_density_classic(
        self, space: DensityFlowInvertibleApproximationSpace, *args: NDARRAY_TYPE
    ) -> NDARRAY_TYPE:
        """Density: initial_density(flow_backward(args)) / abs_det_jacobian(args).

        Args:
            space: The space to compute the density for.
            *args: The arguments to the density function.

        Returns:
            The density at the given arguments.
        """
        cargs = scimba.xp.concatenate(args, axis=-1)
        t = self.get("t", cargs)
        mu = self.get("mu", cargs)
        x_backward = self.compute_flow_backward_compose(space, *args)
        det_jac = self.abs_det_jacobian_compose_continuous(
            space, scimba.xp.concatenate([x_backward, t, mu], axis=-1)
        )
        return self.initial_density(x_backward) / det_jac

    def create_variables(self):
        """Construct the variables: forward and backward flows, and density.

        Returns:
            The variables of the models.
        """
        var_forward = ParamVecFunction(
            size=self.dim,
            dim=self.dims,
            fn=self.compute_flow_forward,
            f_type=self.model_type,
        )

        var_backward = ParamVecFunction(
            size=self.dim,
            dim=self.dims,
            fn=self.compute_flow_backward,
            f_type=self.model_type,
        )

        var_density = ParamScalarFunction(
            dims=self.dims,
            fn=self._dispatch_density,
            f_type=self.model_type,
        )

        return var_forward, var_backward, var_density


class DensityFlowApproximationSpace(_DensityFlowDispatch, AbstractFlowsApproxSpace):
    """Density approximation space using a backward flow only (ScimbaPytree models).

    ρ(x) = ρ₀(T^{-1}(x)) |det J_{T^{-1}}(x)|, with T^{-1}(x) = nn(x), or x + h nn(x)
    if `add_id`. `create_variables` returns `var_backward` and `var_density`.

    Args:
        dim: the dimension of the space, default to 2.
        params_dim: the dimension of the parameters, default to 0.
        models: the models, default to [].
        time_intervals: the time intervals, default to [].
        model_type: the type of the model, default to "x_mu".
        initial_density: the initial density, default to default_initial_density;
            called on the point only, ``initial_density(x)`` (before 2026-11-12
            it received ``args[dim:]``, i.e. ``mu`` or ``t`` in 1D only).
        velocity_dim: the dimension of the velocity, default to 0.
        add_id: whether to add the identity, default to True.
        h: scaling of the identity perturbation (used when add_id=True).
        scan_frozen_flows: traverse the frozen flows with a lax.scan instead
            of an unrolled loop. Defaults to False.
    """

    initial_density: Callable
    time_intervals: NDARRAY_TYPE
    add_id: bool
    h: float = 1.0
    scan_frozen_flows: bool = False

    def __init__(
        self,
        dim: int = 2,
        params_dim: int = 0,
        models: list[ScimbaPytree] = [],
        time_intervals: list[tuple[float, float]] = [],
        model_type: str = "x_mu",
        initial_density: Callable = default_initial_density,
        velocity_dim: int = 0,
        add_id: bool = False,
        h: float = 1.0,
        scan_frozen_flows: bool = False,
    ):
        types_models = ["vec", "scalar"]

        pre_processings = [default_pre_processing] * len(models)
        post_processings = [default_post_processing] * len(models)

        super().__init__(
            dim,
            params_dim,
            model_type,
            models,
            types_models,
            [],
            pre_processings,
            post_processings,
            velocity_dim,
        )

        # After `super().__init__`: the setter declares which flow is trained.
        self.idx_current_flow = 0

        self.size_models = [self.dim, 1]
        self.initial_density = initial_density
        self.time_intervals = scimba.xp.array(time_intervals)
        self.add_id = add_id
        self.h = h
        self.scan_frozen_flows = scan_frozen_flows
        self._inference_mode = False

    def _apply_model(
        self, model: ScimbaPytree, x: NDARRAY_TYPE, extra: NDARRAY_TYPE
    ) -> NDARRAY_TYPE:
        """Applies the model to `x` with additional arguments `extra`."""
        out = model(scimba.xp.concatenate([x, extra], axis=-1))
        if self.add_id:
            out = x + self.h * out
        return out

    def _abs_det_jac_wrt_x(
        self, model: ScimbaPytree, x: NDARRAY_TYPE, extra: NDARRAY_TYPE
    ) -> NDARRAY_TYPE:
        """Compute |det J_{T^{-1}}(x)|, accounting for add_id."""
        if not self.add_id and hasattr(model, "abs_det_jacobian"):
            return model.abs_det_jacobian(scimba.xp.concatenate([x, extra], axis=-1))
        jac = scimba.jacfwd(lambda x_: self._apply_model(model, x_, extra))(x)
        return scimba.xp.abs(scimba.xp.linalg.det(jac))

    def compute_flow_backward_discrete(
        self, space: DensityFlowApproximationSpace, *args: NDARRAY_TYPE
    ) -> NDARRAY_TYPE:
        """Applies backward flow, discrete mode.

        Args:
            space: The space of the density flow approximation.
            *args: The arguments of the density flow approximation.

        Returns:
            The result of the density flow approximation.
        """
        cargs = scimba.xp.concatenate(args, axis=-1)
        x = self.get("x", cargs)
        mu = self.get("mu", cargs)
        model = space.models[space.idx_current_flow]
        return space._apply_model(model, x, mu)

    def compute_flow_backward_continuous(
        self, space: DensityFlowApproximationSpace, *args: NDARRAY_TYPE
    ) -> NDARRAY_TYPE:
        """Applies successively backward flows to idx_current_flow, continuous mode.

        Args:
            space: The space of the density flow approximation.
            *args: The arguments of the density flow approximation.

        Returns:
            The result of the density flow approximation.
        """
        cargs = scimba.xp.concatenate(args, axis=-1)
        x = self.get("x", cargs)
        t = self.get("t", cargs)
        mu = self.get("mu", cargs)
        model = space.models[space.idx_current_flow]
        # local time t - t_start of the current flow (identity at t_local=0)
        t_local = t - space.time_intervals[space.idx_current_flow, 0:1]
        return space._apply_model(
            model, x, scimba.xp.concatenate([t_local, mu], axis=-1)
        )

    def compute_flow_backward_compose_discrete(
        self, space: DensityFlowApproximationSpace, *args: NDARRAY_TYPE
    ) -> NDARRAY_TYPE:
        """Apply composed backward flow in reverse order, discrete mode.

        Args:
            space: The space of the density flow approximation.
            *args: The arguments of the density flow approximation.

        Returns:
            The result of the density flow approximation.
        """
        cargs = scimba.xp.concatenate(args, axis=-1)
        x = self.get("x", cargs)
        mu = self.get("mu", cargs)
        result = x
        for i in range(space.idx_current_flow, -1, -1):
            result = space._apply_model(space.models[i], result, mu)
        return result

    def compute_flow_backward_compose_continuous(
        self, space: DensityFlowApproximationSpace, *args: NDARRAY_TYPE
    ) -> NDARRAY_TYPE:
        """Apply composed backward flow in reverse order, continuous mode.

        Args:
            space: The space of the density flow approximation.
            *args: The arguments of the density flow approximation.

        Returns:
            The result of the density flow approximation.
        """
        cargs = scimba.xp.concatenate(args, axis=-1)
        x = self.get("x", cargs)
        t = self.get("t", cargs)
        mu = self.get("mu", cargs)

        idx = space.idx_current_flow
        t_local = t - space.time_intervals[idx, 0:1]
        result = space._apply_model(
            space.models[idx], x, scimba.xp.concatenate([t_local, mu], axis=-1)
        )

        # frozen flows idx-1..0 through one lax.scan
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

    def abs_det_jacobian_compose_discrete(
        self, space: DensityFlowApproximationSpace, *args: NDARRAY_TYPE
    ) -> NDARRAY_TYPE:
        """Compute |det(Jacobian)| of the InvertibleNet model (discrete mode).

        Args:
            space: InvertibleFlowApproximationSpace object.
            *args: Input arguments.

        Returns:
            |det(Jacobian)| of the InvertibleNet model.
        """
        cargs = scimba.xp.concatenate(args, axis=-1)
        x = self.get("x", cargs)
        mu = self.get("mu", cargs)
        det_total = scimba.xp.array(1.0)
        result = x
        for i in range(space.idx_current_flow, -1, -1):
            det_total = det_total * space._abs_det_jac_wrt_x(
                space.models[i], result, mu
            )
            result = space._apply_model(space.models[i], result, mu)
        return det_total

    def abs_det_jacobian_compose_continuous(
        self, space: DensityFlowApproximationSpace, *args: NDARRAY_TYPE
    ) -> NDARRAY_TYPE:
        """Compute |det(Jacobian)| of the InvertibleNet model (discrete mode).

        Args:
            space: InvertibleFlowApproximationSpace object.
            *args: Input arguments.

        Returns:
            |det(Jacobian)| of the InvertibleNet model.
        """
        cargs = scimba.xp.concatenate(args, axis=-1)
        x = self.get("x", cargs)
        t = self.get("t", cargs)
        mu = self.get("mu", cargs)

        idx = space.idx_current_flow
        t_local = t - space.time_intervals[idx, 0:1]
        extra = scimba.xp.concatenate([t_local, mu], axis=-1)
        det_total = space._abs_det_jac_wrt_x(space.models[idx], x, extra)
        result = space._apply_model(space.models[idx], x, extra)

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
        self, space: DensityFlowApproximationSpace, *args: NDARRAY_TYPE
    ) -> NDARRAY_TYPE:
        """Backward flow in inference mode: idx_current_flow determined from t.

        Applies inverse flows in reverse order up to the flow corresponding to t.
        JIT-compatible with a variable t spanning multiple intervals.

        Args:
            space: density flow space
            *args: concatenated arguments (x, t, mu)

        Returns:
            x: transformed x
        """
        cargs = scimba.xp.concatenate(args, axis=-1)
        x = self.get("x", cargs)
        t = self.get("t", cargs)
        mu = self.get("mu", cargs)
        n_flows = len(space.models)
        idx = self._get_flow_idx_from_t(t)

        stacked = (
            stack_flows_for_scan(space.models, space.time_intervals, n_flows)
            if space.scan_frozen_flows
            else None
        )
        if stacked is None:
            # heterogeneous flows: fall back to one unrolled branch per index
            def make_branch(k):
                def branch(x, t, mu):
                    result = x
                    for i in range(k, -1, -1):
                        t_abs = t if i == k else space.time_intervals[i, 1:2]
                        t_local = t_abs - space.time_intervals[i, 0:1]
                        result = space._apply_model(
                            space.models[i],
                            result,
                            scimba.xp.concatenate([t_local, mu], axis=-1),
                        )
                    return result

                return branch

            branches = [make_branch(k) for k in range(n_flows)]
            return scimba.lax.switch(idx, branches, x, t, mu)

        # masked scan over all flows (order n-1..0): flow i is active when i <= idx
        stacked_models, _ = stacked
        order = scimba.xp.arange(n_flows - 1, -1, -1)
        result = x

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
        self, space: DensityFlowApproximationSpace, *args: NDARRAY_TYPE
    ) -> NDARRAY_TYPE:
        """Compute product of |det(Jacobian)| of flows in inference mode.

        JIT-compatible with a variable t spanning multiple intervals.

        Args:
            space: DensityFlowInvertibleApproximationSpace object.
            *args: Arguments to the function.

        Returns:
            Product of |det(Jacobian)| of flows.
        """
        cargs = scimba.xp.concatenate(args, axis=-1)
        x = self.get("x", cargs)
        t = self.get("t", cargs)
        mu = self.get("mu", cargs)
        n_flows = len(space.models)
        idx = self._get_flow_idx_from_t(t)

        stacked = (
            stack_flows_for_scan(space.models, space.time_intervals, n_flows)
            if space.scan_frozen_flows
            else None
        )
        if stacked is None:
            # heterogeneous flows: fall back to one unrolled branch per index
            def make_branch(k):
                def branch(x, t, mu):
                    det_total = scimba.xp.array(1.0)
                    result = x
                    for i in range(k, -1, -1):
                        t_abs = t if i == k else space.time_intervals[i, 1:2]
                        t_local = t_abs - space.time_intervals[i, 0:1]
                        extra = scimba.xp.concatenate([t_local, mu], axis=-1)
                        det_total = det_total * space._abs_det_jac_wrt_x(
                            space.models[i], result, extra
                        )
                        result = space._apply_model(space.models[i], result, extra)
                    return det_total

                return branch

            branches = [make_branch(k) for k in range(n_flows)]
            return scimba.lax.switch(idx, branches, x, t, mu)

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
            step, (x, scimba.xp.array(1.0)), (stacked_models, order)
        )
        return det_total

    def compute_density_classic(
        self, space: DensityFlowApproximationSpace, *args: NDARRAY_TYPE
    ) -> NDARRAY_TYPE:
        """Density: initial_density(flow_backward(args)) / abs_det_jacobian(args).

        Args:
            space: The space to compute the density for.
            *args: The arguments to the density function.

        Returns:
            The density at the given arguments.
        """
        det_jac = self.abs_det_compose_jacobian(space, *args)
        x_backward = self.compute_flow_backward_compose(space, *args)
        return self.initial_density(x_backward) * det_jac

    def compute_density_inference(
        self, space: DensityFlowApproximationSpace, *args: NDARRAY_TYPE
    ) -> NDARRAY_TYPE:
        """Compute density in inference mode (JIT-compatible, variable t).

        rho(x) = rho_0(phi^{-1}(x)) / |det J_phi(phi^{-1}(x))|
        Uses the inference versions of backward flow and Jacobian.

        Args:
            space: The space to compute the density for.
            *args: The arguments to the density function.

        Returns:
            The density at the given arguments.
        """
        det_jac = space.abs_det_jacobian_compose_continuous_inference(space, *args)
        x_backward = space.compute_flow_backward_compose_continuous_inference(
            space, *args
        )
        return space.initial_density(x_backward) * det_jac

    def create_variables(self) -> tuple[ParamVecFunction | ParamScalarFunction, ...]:
        """Construct the variables: backward flow and density (no forward flow).

        Returns:
            The variables of the models.
        """
        var_backward = ParamVecFunction(
            size=self.dim,
            dim=self.dims,
            fn=self.compute_flow_backward,
            f_type=self.model_type,
        )

        var_density = ParamScalarFunction(
            dims=self.dims,
            fn=self._dispatch_density,
            f_type=self.model_type,
        )

        return var_backward, var_density

    # -- fits of the current flow from data --
    #
    # The Lagrangian-PINN path above (``create_variables``, trained through a
    # ``Projector``) is not touched: these are separate entry points that train
    # the current flow on DATA, one sub-flow per data window, the earlier flows
    # frozen (``idx_current_flow``) and composed by the functions above.

    def with_current_flow(
        self, idx: int, warm: bool = True
    ) -> DensityFlowApproximationSpace:
        """A copy of the space whose current (trained) flow is ``idx``.

        The models are copied (the role marks of ``idx_current_flow`` are set
        on the copies, not on the models of ``self``). ``warm``: the flow
        ``idx`` starts from the parameters of the flow ``idx - 1`` (a warm
        start, natural when the windows see the same dynamics); it must have
        the same architecture.

        Args:
            idx: The flow to train next.
            warm: Start it from the previous flow.

        Returns:
            The new space.

        Raises:
            ValueError: For an ``idx`` with no model.
        """
        if not 0 <= idx < len(self.models):
            raise ValueError(
                f"flow {idx} requested, the space has {len(self.models)} flows: "
                "build it with one model per window"
            )
        models = [copy.copy(m) for m in self.models]
        if warm and idx > 0:
            models[idx] = scimba.tree_util.tree_map(scimba.xp.array, models[idx - 1])
        new = copy.copy(self)
        new.models = models
        new.idx_current_flow = idx
        return new

    def _flow_args(self, z: NDARRAY_TYPE) -> tuple[NDARRAY_TYPE, ...]:
        """The inputs of one point at the END of the current flow's interval.

        Args:
            z: ``(dim,)``.

        Returns:
            The inputs in ``model_type`` order (``t`` the interval's end,
            ``mu`` of size 0).
        """
        args = []
        for name in self.model_type.split("_"):
            if name == "t":
                args.append(self.time_intervals[self.idx_current_flow, 1:2])
            elif name == self.state_var:
                args.append(z)
            else:
                args.append(scimba.xp.zeros((self.dims.get(name, 0),)))
        return tuple(args)

    def current_backward_map(self, z: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """The current flow alone (its backward map) at one point.

        Args:
            z: ``(dim,)``.

        Returns:
            ``(dim,)``.
        """
        return self.compute_flow_backward(self, *self._flow_args(z))

    def density_at(self, z: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """The composed density ``rho_0(B z) |det grad B|`` at one point.

        Args:
            z: ``(dim,)``.

        Returns:
            ``(1,)``.
        """
        return scimba.xp.reshape(
            self._dispatch_density(self, *self._flow_args(z)), (1,)
        )

    def fit_backward_map(
        self,
        points: NDARRAY_TYPE,
        targets: NDARRAY_TYPE,
        weights: NDARRAY_TYPE | None = None,
        n_epochs: int = 200,
        optimizer_class: type | None = None,
        **optimizer_kwargs: Any,
    ) -> tuple[DensityFlowApproximationSpace, NDARRAY_TYPE]:
        """Train the current flow so that it maps ``points`` to ``targets``.

        The regression of a backward map on pairs: ``sum_p w_p |B(z_p) -
        Z_p|^2 / sum_p w_p``, ``B`` the current flow alone (the flows before it
        frozen, they are composed after). For a window of trajectories, ``z_p`` is
        the position at the window's end, ``Z_p`` the position at its start.

        Args:
            points: ``(n, dim)``.
            targets: ``(n, dim)``.
            weights: ``(n,)``; uniform if None.
            n_epochs: Optimisation steps (one compiled scan).
            optimizer_class: The rule; ``ScimbaLBfgs`` if None.
            **optimizer_kwargs: Its settings.

        Returns:
            ``(space, best_loss)``.
        """
        return self._fit(
            _BackwardMapLoss(),
            (points, targets, weights),
            n_epochs,
            optimizer_class,
            optimizer_kwargs,
        )

    def fit_max_likelihood(
        self,
        samples: NDARRAY_TYPE,
        weights: NDARRAY_TYPE | None = None,
        probes: NDARRAY_TYPE | None = None,
        n_epochs: int = 200,
        optimizer_class: type | None = None,
        **optimizer_kwargs: Any,
    ) -> tuple[DensityFlowApproximationSpace, NDARRAY_TYPE]:
        """Train the current flow by maximum likelihood on weighted samples.

        Minimises ``- sum_p w_p log rho(z_p) / sum_p w_p``, ``rho`` the composed
        density (normalised as ``rho_0`` is, for a diffeomorphic map): the
        Kullback-Leibler divergence from the samples' law, up to a constant.
        The current flow's log-determinant is SIGNED with a barrier
        (:func:`log_det_barrier`), and the same barrier (its fold part only,
        ``max(floor - det, 0) / floor``) is added at the ``probes``: a fold
        away from the samples (between them, beyond them) makes the density
        cover the space twice, its mass 2 or 3 (measured on the OU case)
        while the likelihood at the samples does not see it.

        Args:
            samples: ``(n, dim)``.
            weights: ``(n,)``, non-negative; uniform if None.
            probes: ``(q, dim)`` points where folds are penalised; the
                samples only if None.
            n_epochs: Optimisation steps (one compiled scan).
            optimizer_class: The rule; ``ScimbaLBfgs`` if None.
            **optimizer_kwargs: Its settings.

        Returns:
            ``(space, best_loss)``.
        """
        probes = samples if probes is None else probes
        return self._fit(
            _LikelihoodLoss(),
            (samples, probes, weights),
            n_epochs,
            optimizer_class,
            optimizer_kwargs,
        )

    def _fit(
        self,
        problem: Any,
        data: tuple,
        n_epochs: int,
        optimizer_class: Any,
        optimizer_kwargs: dict,
    ) -> tuple[DensityFlowApproximationSpace, NDARRAY_TYPE]:
        """The shared training call of the two fits (``train_pytree``)."""
        from scimba_jax.nonlinear_approximation.optimizers.native_optimizers import (  # noqa: E501
            ScimbaLBfgs,
            train_pytree,
        )

        n = data[0].shape[0]
        weights = data[-1]
        if weights is None:
            weights = scimba.xp.ones((n,))
        data = (*data[:-1], scimba.xp.reshape(weights, (n,)))
        best, loss, _ = train_pytree(
            problem,
            self,
            data,
            int(n_epochs),
            ScimbaLBfgs if optimizer_class is None else optimizer_class,
            tuple(sorted(optimizer_kwargs.items())),
        )
        return best, loss

    # -- second function: sub-flows fitted on whole trajectories (P8, NOTES) --

    def sub_flows(self, base: Any = None) -> Any:
        """The sub-flows of the space as a ``SubFlows`` state, none fitted.

        Args:
            base: the base density (``log_density(z)``); ``initial_density``
                if None.

        Returns:
            The ``SubFlows``, windows ``time_intervals`` when they give one row
            per model (zeros otherwise: each fit writes its own).
        """
        from scimba_jax.nonlinear_approximation.approximation_spaces.densityflow_subflows import (  # noqa: E501
            AnalyticBase,
            SubFlows,
            _stack,
        )

        n = len(self.models)
        windows = np.asarray(self.time_intervals, dtype=float)  # host: no program
        if windows.shape != (n, 2):
            windows = np.zeros((n, 2))
        return SubFlows(
            _stack(self.models),
            0,
            windows,
            AnalyticBase(self.initial_density) if base is None else base,
            self.dim,
            self.dims.get("mu", 0),
            self.dims["t"] > 0,
            self.add_id,
            self.h,
        )

    def _sub_flow_fit(
        self,
        trajectories: Any,
        loss: str,
        species: int,
        n_epochs: int,
        optimizer_class: type | str | None,
        optimizer_kwargs: dict,
        warm: bool,
        **problem: str,
    ) -> tuple[Callable, str, tuple]:
        """``(fit_sub_flow with its settings, loss kind, (z, t, w))`` of a window."""
        from scimba_jax.nonlinear_approximation.approximation_spaces.densityflow_subflows import (  # noqa: E501
            TrajectoryLoss,
            fit_sub_flow,
            trajectory_data,
        )

        if self.dims.get("mu", 0) > 0:
            raise ValueError(
                "fit_trajectories: a parametric space (mu) is not supported"
            )
        if loss == "auto":
            loss = "regression" if trajectories.deterministic else "likelihood"
        fit = partial(
            fit_sub_flow,
            problem=TrajectoryLoss(loss, "backward", **problem),
            n_epochs=int(n_epochs),
            optimizer_class=optimizer_class,
            optimizer_kwargs=tuple(sorted(optimizer_kwargs.items())),
            warm=bool(warm),
        )
        return fit, loss, trajectory_data(trajectories, species, loss)

    def fit_trajectories(
        self,
        trajectories: Any,
        flows: Any = None,
        loss: str = "auto",
        species: int = 0,
        n_epochs: int = 100,
        optimizer_class: type | str | None = None,
        warm: bool = True,
        **optimizer_kwargs: Any,
    ) -> tuple[Any, NDARRAY_TYPE]:
        """Fit the next sub-flow on a FORWARD window of trajectories.

        A continuous space reads every recorded time of the window, a discrete
        one its end. One compiled program for every window of a run.

        Args:
            trajectories: a forward record of trajectories.
            flows: the ``SubFlows`` state; ``self.sub_flows()`` when None.
            loss: ``"auto"`` (``"regression"`` on a deterministic window,
                ``"likelihood"`` otherwise), ``"regression"`` or ``"likelihood"``.
            species: the species read.
            n_epochs: the optimisation steps.
            optimizer_class: the rule, a class or a ``Projector`` name; None:
                ENG for a regression (a projection, ``Projector``), L-BFGS for
                a likelihood (no residual).
            warm: start the flow from the previous one.
            **optimizer_kwargs: the rule's settings.

        Returns:
            ``(flows, best_loss)``.

        Raises:
            ValueError: when every sub-flow is already fitted (concrete index),
                or for a parametric space.
        """
        flows = self.sub_flows() if flows is None else flows
        if (
            not scimba.is_tracing(flows.n_fitted)
            and int(flows.n_fitted) >= flows.n_flows
        ):
            raise ValueError(
                f"the {flows.n_flows} sub-flows are all fitted: build the space with "
                "one model per window"
            )
        fit, _, (z, t, w) = self._sub_flow_fit(
            trajectories,
            loss,
            species,
            n_epochs,
            optimizer_class,
            optimizer_kwargs,
            warm,
        )
        tw = scimba.at(scimba.xp.zeros((z.shape[0],)))
        tw = tw[1:].set(1.0) if flows.continuous else tw[-1].set(1.0)
        return fit(flows, z=z, t=t, w=w, tw=tw)

    def fit_trajectories_adaptive(
        self,
        trajectories: Any,
        step: float,
        tol: float | None = None,
        flows: Any = None,
        loss: str = "auto",
        species: int = 0,
        n_epochs: int = 100,
        optimizer_class: type | str | None = None,
        **optimizer_kwargs: Any,
    ) -> tuple[Any, list[tuple]]:
        """Fit sub-flows on ONE recorded trajectory, their windows chosen adaptively.

        Flow ``k`` (the space's model ``k``) is trained on ``(t_k, H]``, ``H``
        grown by ``step``, while its final training loss stays ``<= tol``; flow
        ``k + 1`` starts at the last good ``H``. A fresh flow failing at its
        first horizon halves ``step``; the fit stops with a warning below
        ``step / 64`` or when the space's models are all used.

        Args:
            trajectories: a forward record of trajectories, every time kept.
            step: the horizon step (a multiple of the recording step).
            tol: the threshold: mean squared error per component for a
                regression (1e-5 if None), NLL per sample for a likelihood
                (required).
            flows: the state; ``self.sub_flows()`` when None.
            loss: ``"auto"``, ``"regression"`` or ``"likelihood"``.
            species: the species read.
            n_epochs: the optimisation steps per horizon.
            optimizer_class: the rule, a class or a ``Projector`` name; None:
                ENG for a regression (a projection, ``Projector``), L-BFGS for
                a likelihood (no residual).
            **optimizer_kwargs: the rule's settings.

        Returns:
            ``(flows, history)``, ``history`` a list of ``(k, t_k, t_{k+1},
            training loss, horizons tried)``.

        Raises:
            ValueError: for a likelihood without ``tol``.
        """
        import warnings

        fit, loss, data = self._sub_flow_fit(
            trajectories,
            loss,
            species,
            n_epochs,
            optimizer_class,
            optimizer_kwargs,
            False,
            scale="absolute",
        )
        if tol is None and loss == "likelihood":
            raise ValueError(
                "fit_trajectories_adaptive: an NLL has no absolute scale, give tol "
                "(nats per sample)"
            )
        tol = 1e-5 if tol is None else float(tol)
        flows = self.sub_flows() if flows is None else flows
        z, t, w = (np.asarray(a) for a in data)
        eps = 1e-9 * max(1.0, abs(t[-1] - t[0]))
        step = float(step)
        min_step, history, i_k = step / 64, [], 0
        while t[i_k] < t[-1] - eps:
            k = int(flows.n_fitted)
            if k >= flows.n_flows:
                warnings.warn(f"all {k} models used: fitted until {t[i_k]}")
                break
            zk, tk, wk = (np.roll(a, -i_k, axis=0) for a in (z, t, w))
            trial, good, horizon, tried = flows, None, t[i_k], 0
            while horizon < t[-1] - eps:
                horizon = min(horizon + step, t[-1])
                tw = ((tk > t[i_k] + eps) & (tk <= horizon + eps)).astype(z.dtype)
                if not tw.any():
                    continue
                new, value = fit(trial, z=zk, t=tk, w=wk, tw=tw)
                value, tried = float(value), tried + 1
                if not value <= tol:  # also NaN
                    break
                good = (new, float(tk[tw > 0].max()), value)
                trial = copy.copy(new)  # the same flow again, warm (warm=False)
                trial.n_fitted = flows.n_fitted  # k again: no new array
            if good is None:
                step = step / 2
                if step < min_step:
                    warnings.warn(
                        f"tol not reached below min_step: fitted until {t[i_k]}"
                    )
                    break
                continue
            flows, t_next, value = good
            history.append((k, float(t[i_k]), t_next, value, tried))
            i_k = int(np.argmin(np.abs(t - t_next)))
        return flows, history


class _BackwardMapLoss(ScimbaPytree):
    """``sum_p w_p |B(z_p) - Z_p|^2 / sum_p w_p``, ``B`` the current flow."""

    def loss(
        self,
        space: DensityFlowApproximationSpace,
        points: NDARRAY_TYPE,
        targets: NDARRAY_TYPE,
        weights: NDARRAY_TYPE,
    ) -> NDARRAY_TYPE:
        """The loss.

        Args:
            space: The space being trained.
            points: ``(n, dim)``.
            targets: ``(n, dim)``.
            weights: ``(n,)``.

        Returns:
            A scalar.
        """
        mapped = scimba.vmap(space.current_backward_map)(points)
        r = scimba.xp.sum((mapped - targets) ** 2, axis=-1)
        return scimba.xp.sum(weights * r) / scimba.xp.sum(weights)


def log_det_barrier(jac: NDARRAY_TYPE) -> NDARRAY_TYPE:
    """``log det jac`` with the fold barrier (floor 0.1, cap 40; utils NOTES).

    A map trained by likelihood with ``log |det|`` folds: a non-injective ``B``
    covers the samples twice and the likelihood grows without bound.

    Args:
        jac: ``(m, m)``.

    Returns:
        A scalar.
    """
    return log_det(jac, floor=0.1, cap=40.0)


class _LikelihoodLoss(ScimbaPytree):
    """``- sum_p w_p log rho(z_p) / sum_p w_p``, ``rho`` the composed density.

    ``log rho(z) = log rho_prev(B z) + log det grad B(z)``, ``B`` the current
    flow, ``rho_prev`` the density of the flows before it (``rho_0`` for the
    first), the log-determinant SIGNED with a barrier against folds
    (:func:`log_det_barrier`).
    """

    def loss(
        self,
        space: DensityFlowApproximationSpace,
        samples: NDARRAY_TYPE,
        probes: NDARRAY_TYPE,
        weights: NDARRAY_TYPE,
    ) -> NDARRAY_TYPE:
        """The loss.

        Args:
            space: The space being trained.
            samples: ``(n, dim)``.
            probes: ``(q, dim)``, where folds are penalised.
            weights: ``(n,)``.

        Returns:
            A scalar.
        """
        idx = space.idx_current_flow
        previous = None
        if idx > 0:
            previous = copy.copy(space)
            previous._idx_current_flow = idx - 1  # evaluation only, no role change

        def log_rho(z: NDARRAY_TYPE) -> NDARRAY_TYPE:
            y = space.current_backward_map(z)
            jac = scimba.jacfwd(space.current_backward_map)(z)
            if previous is None:
                rho = scimba.xp.reshape(space.initial_density(y), ())
            else:
                rho = previous.density_at(y)[0]
            return scimba.xp.log(scimba.xp.maximum(rho, 1e-300)) + log_det_barrier(jac)

        def fold(z: NDARRAY_TYPE, floor: float = 0.1) -> NDARRAY_TYPE:
            jac = scimba.jacfwd(space.current_backward_map)(z)
            sign, logabs = scimba.xp.linalg.slogdet(jac)
            return scimba.xp.maximum(floor - sign * scimba.xp.exp(logabs), 0.0) / floor

        values = scimba.vmap(log_rho)(samples)
        likelihood = -scimba.xp.sum(weights * values) / scimba.xp.sum(weights)
        return likelihood + scimba.xp.mean(scimba.vmap(fold)(probes))
