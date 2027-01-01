"""Sub-flows of a density-flow space fitted on whole trajectories.

The second function of ``DensityFlowApproximationSpace`` (``sub_flows``,
``fit_trajectories``), next to its Lagrangian-PINN path, which this module does
not touch. A sub-flow ``S_k`` maps the data to the base; the composed map at
``t`` is ``S = S_0 o ... o S_k`` and ``f(z, t) = f_0(S z) |det grad S(z)|``.
Design: NOTES.md, ``notes/flows_and_fbpinns.md``, "Sub-flows fitted on whole
trajectories".
"""

from __future__ import annotations

import copy
from functools import partial
from typing import Any, Callable, Sequence

import numpy as np

import scimba
from scimba_jax.utils.scimba_pytree import (
    ScimbaPytree,
    stack_pytrees,
    take_slot,
    trainable,
)
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE

#: the smallest density whose logarithm is taken
_TINY = 1e-300


class AnalyticBase(ScimbaPytree):
    """The base density ``f_0`` given as a function (the space's ``initial_density``).

    Args:
        density: ``(d,) -> (1,)`` or ``()``, positive.
    """

    def __init__(self, density: Callable):
        self.density = density

    def __eq__(self, other: object) -> bool:
        """Equal when holding the same function (no leaf: lands in ``aux_data``)."""
        return isinstance(other, AnalyticBase) and other.density is self.density

    def __hash__(self) -> int:
        """The function's identity."""
        return hash((AnalyticBase, id(self.density)))

    def log_density(self, z: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """``log f_0(z)``.

        Args:
            z: ``(d,)``.

        Returns:
            A scalar.
        """
        value = scimba.xp.reshape(self.density(z), ())
        return scimba.xp.log(scimba.xp.maximum(value, _TINY))


class BulkBase(AnalyticBase):
    """The base density read from a bulk's ``evaluate_pointwise`` (arrays: children).

    The bulk's other inputs (``mu``, ``t``) are zeros.

    Args:
        bulk: the bulk.
    """

    def __init__(self, bulk: Any):
        self.bulk = bulk

    __eq__, __hash__ = ScimbaPytree.__eq__, ScimbaPytree.__hash__

    def density(self, z: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """The bulk's first output at ``z``.

        Args:
            z: ``(d,)``.

        Returns:
            ``(1,)``.
        """
        names = [n for n in self.bulk.model_type.split("_") if n != "dofsl"]
        state = next(n for n in names if n not in ("t", "mu"))
        args = [
            z if n == state else scimba.xp.zeros((self.bulk.dims.get(n, 0),))
            for n in names
        ]
        return self.bulk.evaluate_pointwise(*args)[:1]


def _stack(models: Sequence[Any]) -> Any:
    """The models stacked, on the treedef of a copy of model 0 declared trainable."""
    treedef = scimba.tree_util.tree_structure(trainable(copy.copy(models[0]), True))
    leaves = [scimba.tree_util.tree_leaves(m) for m in models]
    shapes = [[scimba.xp.shape(a) for a in m] for m in leaves]
    if any(
        type(m) is not type(models[0]) or s != shapes[0] for m, s in zip(models, shapes)
    ):
        raise ValueError(
            "the sub-flows of fit_trajectories are stacked: give every window "
            "the same architecture (same class, same sizes)"
        )
    return scimba.tree_util.tree_unflatten(treedef, stack_pytrees(*leaves))


class SubFlows(ScimbaPytree):
    """The sub-flows of a density-flow space, stacked, with a dynamic current index.

    Built by ``DensityFlowApproximationSpace.sub_flows``.

    Args:
        stack: the sub-flows' parameters, stacked (leading axis ``n_flows``).
        n_fitted: the number of fitted flows (dynamic).
        t_windows: ``(n_flows, 2)``, the windows ``[t_k, t_{k+1}]``.
        base: the base density (``log_density``).
        dim: the state dimension.
        params_dim: the size of ``mu`` (zeros: the trajectories carry none).
        continuous: whether the flows read the local time.
        add_id: ``S = x + h nn`` (else ``S = nn``).
        h: the scale of ``add_id``.
    """

    # the stack is data of every fit: never trained through a SubFlows
    stack = trainable(False)

    def __init__(
        self,
        stack: Any,
        n_fitted: NDARRAY_TYPE,
        t_windows: NDARRAY_TYPE,
        base: Any,
        dim: int,
        params_dim: int = 0,
        continuous: bool = False,
        add_id: bool = False,
        h: float = 1.0,
    ):
        self.stack = stack
        if not scimba.is_tracing(n_fitted):  # a host int32 array: no program
            n_fitted = np.asarray(n_fitted, dtype=np.int32)
        self.n_fitted = scimba.xp.asarray(n_fitted, dtype=scimba.xp.int32)
        self.t_windows = scimba.xp.asarray(t_windows)
        self.base = base
        self.dim, self.params_dim = int(dim), int(params_dim)
        self.continuous, self.add_id, self.h = bool(continuous), bool(add_id), float(h)

    @property
    def n_flows(self) -> int:
        """The number of sub-flows (the stack's length)."""
        return int(self.t_windows.shape[0])

    def _inputs(self, x: NDARRAY_TYPE, t_loc: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """The model's input ``concat(x, t_loc, mu)`` (no ``t_loc`` when discrete)."""
        t = [scimba.xp.reshape(t_loc, (1,))] if self.continuous else []
        return scimba.xp.concatenate([x, *t, scimba.xp.zeros((self.params_dim,))])

    def apply(self, model: Any, x: NDARRAY_TYPE, t_loc: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """``S(x; t_loc)`` for one flow.

        Args:
            model: the flow (unstacked).
            x: ``(d,)``.
            t_loc: the local time (ignored by a discrete flow).

        Returns:
            ``(d,)``.
        """
        out = model(self._inputs(x, t_loc))
        return x + self.h * out if self.add_id else out

    def log_det(self, model: Any, x: NDARRAY_TYPE, t_loc: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """``log |det grad_x S(x; t_loc)|``: the model's own when it has one.

        Args:
            model: the flow.
            x: ``(d,)``.
            t_loc: the local time.

        Returns:
            A scalar.
        """
        if not self.add_id and hasattr(model, "log_abs_det_jacobian"):
            return model.log_abs_det_jacobian(self._inputs(x, t_loc))
        jac = scimba.jacfwd(lambda y: self.apply(model, y, t_loc))(x)
        return scimba.xp.linalg.slogdet(jac)[1]

    def inverse(self, model: Any, y: NDARRAY_TYPE, t_loc: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """``S^{-1}(y; t_loc)`` (the push), closed form.

        Args:
            model: the flow.
            y: ``(d,)``.
            t_loc: the local time.

        Returns:
            ``(d,)``.

        Raises:
            TypeError: for a model without a closed-form inverse.
        """
        if self.add_id or not hasattr(model, "backward"):
            raise TypeError(
                f"{type(model).__name__} (add_id={self.add_id}) has no closed-form "
                "inverse: use a GatedCouplingFlow (or direction='backward', which "
                "regresses S itself)"
            )
        return model.backward(self._inputs(y, t_loc))

    def _compose(
        self, z: NDARRAY_TYPE, t: NDARRAY_TYPE | None, push: bool, log_det: bool
    ) -> tuple[NDARRAY_TYPE, NDARRAY_TYPE]:
        """The masked scan: ``(S z, log |det grad S|)``, or ``(S^{-1} z, 0)`` (push)."""
        start, end = self.t_windows[:, 0], self.t_windows[:, 1]
        active, t_loc = scimba.xp.arange(self.n_flows) < self.n_fitted, end - start
        if t is not None:
            t = scimba.xp.reshape(t, ())
            if self.continuous:
                active, t_loc = active & (t > start), scimba.xp.minimum(t, end) - start
            else:
                active = active & (
                    t >= end - 1e-9 * scimba.xp.maximum(end - start, 1.0)
                )

        def step(carry, i):
            (y, ld), model = carry, take_slot(self.stack, i)
            out = (self.inverse if push else self.apply)(model, y, t_loc[i])
            if log_det:
                ld = ld + scimba.xp.where(
                    active[i], self.log_det(model, y, t_loc[i]), 0.0
                )
            return (scimba.xp.where(active[i], out, y), ld), None

        zero = scimba.xp.zeros((), dtype=z.dtype)
        order = scimba.xp.arange(self.n_flows)
        return scimba.lax.scan(step, (z, zero), order, reverse=not push)[0]

    def backward(self, z: NDARRAY_TYPE, t: NDARRAY_TYPE | None = None) -> NDARRAY_TYPE:
        """``S(z; t)``, the composed map from the data to the base.

        Args:
            z: ``(d,)``.
            t: the time; None for the end of the fitted windows.

        Returns:
            ``(d,)``.
        """
        return self._compose(z, t, push=False, log_det=False)[0]

    def push(self, z0: NDARRAY_TYPE, t: NDARRAY_TYPE | None = None) -> NDARRAY_TYPE:
        """``S^{-1}(z0; t)``: a base point carried to the time ``t``.

        Args:
            z0: ``(d,)``.
            t: the time; None for the end of the fitted windows.

        Returns:
            ``(d,)``.
        """
        return self._compose(z0, t, push=True, log_det=False)[0]

    def log_density(
        self, z: NDARRAY_TYPE, t: NDARRAY_TYPE | None = None
    ) -> NDARRAY_TYPE:
        """``log f(z, t) = log f_0(S z) + log |det grad S(z)|``.

        Args:
            z: ``(d,)``.
            t: the time; None for the end of the fitted windows.

        Returns:
            A scalar.
        """
        y, ld = self._compose(z, t, push=False, log_det=True)
        return self.base.log_density(y) + ld

    def density(self, z: NDARRAY_TYPE, t: NDARRAY_TYPE | None = None) -> NDARRAY_TYPE:
        """``f(z, t)``.

        Args:
            z: ``(d,)``.
            t: the time; None for the end of the fitted windows.

        Returns:
            A scalar.
        """
        return scimba.xp.exp(self.log_density(z, t))

    def with_flow(self, model: Any, window: NDARRAY_TYPE) -> SubFlows:
        """The flows with ``model`` written at ``n_fitted`` and ``n_fitted + 1``.

        Args:
            model: the fitted flow (unstacked, the stack's structure).
            window: ``(2,)``, its window ``[t_k, t_{k+1}]``.

        Returns:
            The new flows.
        """
        i, new = self.n_fitted, copy.copy(self)
        new.stack = scimba.tree_util.tree_map(
            lambda a, b: scimba.at(a)[i].set(b), self.stack, model
        )
        window = scimba.xp.asarray(window, self.t_windows.dtype)
        new.t_windows = scimba.at(self.t_windows)[i].set(window)
        new.n_fitted = i + 1
        return new

    def restart(self, base: Any, t_windows: NDARRAY_TYPE | None = None) -> SubFlows:
        """New sub-flows on a new base: ``n_fitted = 0``, the stack kept (a warm start).

        Args:
            base: the new base (:class:`BulkBase`, :class:`AnalyticBase`).
            t_windows: the new windows; the current ones if None.

        Returns:
            The new flows.
        """
        new = copy.copy(self)
        new.base, new.n_fitted = base, scimba.xp.zeros((), scimba.xp.int32)
        if t_windows is not None:
            new.t_windows = scimba.xp.asarray(t_windows, self.t_windows.dtype)
        return new


class TrajectoryLoss(ScimbaPytree):
    """The loss of one sub-flow on a window's trajectories (formulas: NOTES).

    Args:
        kind: ``"regression"`` or ``"likelihood"``.
        direction: ``"forward"`` (``S^{-1}`` of the start against the data)
            or ``"backward"`` (``S`` of the data against the start).
        scale: ``"relative"`` or ``"absolute"`` (regression only).

    Raises:
        ValueError: for an unknown loss, direction or scale.
    """

    def __init__(self, kind: str, direction: str = "forward", scale: str = "relative"):
        for name, value, allowed in (
            ("loss", kind, ("regression", "likelihood")),
            ("direction", direction, ("forward", "backward")),
            ("scale", scale, ("relative", "absolute")),
        ):
            if value not in allowed:
                raise ValueError(f"{name} is one of {allowed}, got {value!r}")
        self.kind, self.direction, self.scale = kind, direction, scale

    def loss(
        self,
        model: Any,
        flows: SubFlows,
        z: NDARRAY_TYPE,
        t: NDARRAY_TYPE,
        w: NDARRAY_TYPE,
        tw: NDARRAY_TYPE,
    ) -> NDARRAY_TYPE:
        """The loss of ``model`` (the flow ``n_fitted`` of ``flows``).

        Args:
            model: the flow being trained.
            flows: the frozen sub-flows.
            z: ``(n_times, n, d)``.
            t: ``(n_times,)``.
            w: ``(n_times, n)``, the weights at each time.
            tw: ``(n_times,)``, the time weights.

        Returns:
            A scalar.
        """
        weights, start = tw[:, None] * w, z[0]

        def one(x: NDARRAY_TYPE, x0: NDARRAY_TYPE, tj: NDARRAY_TYPE) -> NDARRAY_TYPE:
            if self.kind == "likelihood":
                y = flows.apply(model, x, tj)
                return -flows.log_density(y) - flows.log_det(model, x, tj)
            if self.direction == "forward":
                return scimba.xp.sum((flows.inverse(model, x0, tj) - x) ** 2)
            return scimba.xp.sum((flows.apply(model, x, tj) - x0) ** 2)

        r = scimba.vmap(
            lambda zj, tj: scimba.vmap(lambda x, x0: one(x, x0, tj))(zj, start)
        )(z, t - t[0])
        if self.kind == "likelihood" or self.scale == "absolute":
            dim = z.shape[-1] if self.kind == "regression" else 1
            return scimba.xp.sum(weights * r) / (dim * scimba.xp.sum(weights))
        scale = scimba.xp.sum((z - start[None]) ** 2, axis=-1)
        return scimba.xp.sum(weights * r) / (scimba.xp.sum(weights * scale) + _TINY)


@partial(
    scimba.jit,
    static_argnames=("n_epochs", "optimizer_class", "optimizer_kwargs", "warm"),
)
def fit_sub_flow(
    flows: SubFlows,
    problem: TrajectoryLoss,
    z: NDARRAY_TYPE,
    t: NDARRAY_TYPE,
    w: NDARRAY_TYPE,
    tw: NDARRAY_TYPE,
    n_epochs: int,
    optimizer_class: type | str | None,
    optimizer_kwargs: tuple = (),
    warm: bool = True,
) -> tuple[SubFlows, NDARRAY_TYPE]:
    """Train the next sub-flow on one window and write it back (one program).

    A regression is a projection (:func:`_project_sub_flow`, a ``Projector``,
    ENG by default); a likelihood has no residual and keeps its own loop
    (``train_pytree``, L-BFGS by default). The window written is ``[t[0],
    t_j]``, ``t_j`` the last time with ``tw_j > 0``.

    Args:
        flows: the sub-flows (``n_fitted`` the flow to train).
        problem: the loss (the returned value; the regression's direction is
            ``"backward"``, the projected variable being ``S``).
        z: ``(n_times, n, d)``.
        t: ``(n_times,)``.
        w: ``(n_times, n)``.
        tw: ``(n_times,)``.
        n_epochs: the optimisation steps (static).
        optimizer_class: the rule, a class or a ``Projector`` name (static);
            None for the default.
        optimizer_kwargs: its settings, a hashable tuple (static).
        warm: start from the previous flow (static).

    Returns:
        ``(flows with one more fitted flow, its loss)``.
    """
    from scimba_jax.nonlinear_approximation.optimizers.native_optimizers import (  # noqa: E501
        ScimbaLBfgs,
        train_pytree,
    )

    i = scimba.xp.maximum(flows.n_fitted - 1, 0) if warm else flows.n_fitted
    start = take_slot(flows.stack, i)
    if problem.kind == "regression":
        best = _project_sub_flow(
            flows, start, z, t, tw, n_epochs, optimizer_class, optimizer_kwargs
        )
    else:  # no residual: the exception to the Projector rule (NOTES)
        optimizer_class = ScimbaLBfgs if optimizer_class is None else optimizer_class
        best, _, _ = train_pytree(
            problem,
            start,
            (flows, z, t, w, tw),
            n_epochs,
            optimizer_class,
            optimizer_kwargs,
        )
    end = scimba.xp.max(scimba.xp.where(tw > 0, t, t[0]))  # the last weighted time
    loss = problem.loss(best, flows, z, t, w, tw)
    return flows.with_flow(best, scimba.xp.stack([t[0], end])), loss


def optimizer_name(optimizer: type | str | None) -> str:
    """The ``Projector`` name of an optimiser.

    ``"ENG"`` for None, a name as
    is, a class looked up in the native and physics tables.

    Args:
        optimizer: None, a name or an optimiser class.

    Returns:
        The name.
    """
    from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import (
        PHYSICS_OPTIMIZERS,
    )
    from scimba_jax.nonlinear_approximation.optimizers.native_optimizers import (  # noqa: E501
        NATIVE_OPTIMIZERS,
    )

    if optimizer is None or isinstance(optimizer, str):
        return "ENG" if optimizer is None else optimizer
    tables = {**NATIVE_OPTIMIZERS, **PHYSICS_OPTIMIZERS}
    return next(k for k, v in tables.items() if v is optimizer)


def _project_sub_flow(
    flows: SubFlows,
    model: Any,
    z: NDARRAY_TYPE,
    t: NDARRAY_TYPE,
    tw: NDARRAY_TYPE,
    n_epochs: int,
    optimizer: type | str | None,
    optimizer_kwargs: tuple,
) -> Any:
    """``S(x_j; t_j - t_0) = z_0``, projected on ``var_backward`` (NOTES)."""
    from scimba_jax.nonlinear_approximation.approximation_spaces.densityflow_approximation_spaces import (  # noqa: E501
        DensityFlowApproximationSpace,
    )
    from scimba_jax.nonlinear_approximation.integration.data_sampler import (
        DataSampler,
    )
    from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
        TensorizedSampler,
        UniformTimeSampler,
    )
    from scimba_jax.nonlinear_approximation.integration.monte_carlo_parameters import (  # noqa: E501
        UniformParametricSampler,
    )
    from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import (
        Projector,
    )
    from scimba_jax.physical_models.abstract_physical_model import (
        AbstractPhysicalModel,
    )
    from scimba_jax.physical_models.data_residuals import CollocDataResidual

    xp = scimba.xp
    n_times, n, d = z.shape
    start = z[0]
    if flows.continuous:
        keep = (tw > 0)[:, None, None]
        x = xp.where(keep, z, start[None]).reshape(-1, d)
        t_loc = xp.where(tw > 0, t - t[0], 0.0)
        args = (x, xp.repeat(t_loc, n)[:, None])
        target, model_type = xp.tile(start, (n_times, 1)), "x_t_mu"
        samplers = [UniformTimeSampler((0.0, 1.0))]
    else:
        last = xp.argmax(xp.where(tw > 0, t, -xp.inf))
        args, target, model_type, samplers = (z[last],), start, "x_mu", []
    data = (*args, xp.zeros((target.shape[0], 0)), target)

    space = DensityFlowApproximationSpace(
        dim=d,
        models=[model],
        time_intervals=[(0.0, 1.0)],
        model_type=model_type,
        add_id=flows.add_id,
        h=flows.h,
    )
    pde = AbstractPhysicalModel(time_domain=(0.0, 1.0))
    pde.add_data_residual(
        "data",
        CollocDataResidual(d, model_type, data=data, batchable_args=True),
    )
    sampler = TensorizedSampler(
        [UniformParametricSampler([(0.0, 1.0)] * d), *samplers,
         UniformParametricSampler([])],
        model_type=model_type,
        bc=False,
        ic=False,
        domain_vars=[],
        data_samplers={"data": DataSampler(data)},
    )  # fmt: skip
    projector = Projector(
        pde,
        space,
        sampler,
        optimizer=optimizer_name(optimizer),
        **dict(optimizer_kwargs),
    )
    _, projector = projector.project_scan(
        scimba.random.key(0),
        space,
        n_epochs,
        n_colloc=0,
        n_bc_colloc=0,
        n_ic_colloc=0,
        n_dl_colloc=target.shape[0],
        resample=False,
    )
    return projector.space.models[0]


def trajectory_data(
    trajectories: Any, species: int, kind: str
) -> tuple[NDARRAY_TYPE, NDARRAY_TYPE, NDARRAY_TYPE]:
    """``(z, t, w)`` of one species of a FORWARD trajectory record for a loss.

    The weights: ``"vol"`` at the start for a regression (uniform without it),
    the weight channel times the ``"alive"`` mask for a likelihood.

    Args:
        trajectories: the window.
        species: the species.
        kind: the loss.

    Returns:
        ``z (n_times, n, d)``, ``t (n_times,)``, ``w (n_times, n)``.

    Raises:
        ValueError: for a backward window.
    """
    if trajectories.direction < 0:
        raise ValueError(
            "fit_trajectories reads a FORWARD window (the trajectories from the "
            "window's start); a backward window gives the feet"
        )
    # concrete data are read on the host (numpy): no eager device program
    data, t = trajectories.data, trajectories.t
    xp = scimba.xp if scimba.is_tracing(data) else np
    if xp is np:
        data, t = np.asarray(data), np.asarray(t)

    def feature(name: str) -> NDARRAY_TYPE:
        lo, hi = trajectories._bounds(name)
        return data[:, species, :, lo:hi]

    z = xp.concatenate([feature(n) for n in trajectories.variables], axis=-1)
    if kind == "regression":
        w = xp.ones(z.shape[1:2], z.dtype)
        if "vol" in trajectories.names:
            w = feature("vol")[0, :, 0]
        w = xp.broadcast_to(w, z.shape[:2])
    else:
        w = feature(trajectories.weight)[..., 0]
        if "alive" in trajectories.names:
            w = w * feature("alive")[..., 0]
    return z, t, w


__all__ = [
    "AnalyticBase",
    "BulkBase",
    "SubFlows",
    "TrajectoryLoss",
    "fit_sub_flow",
    "trajectory_data",
]
