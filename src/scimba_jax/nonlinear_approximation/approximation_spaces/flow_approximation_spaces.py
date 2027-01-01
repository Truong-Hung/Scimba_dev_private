"""Discrete-ODE flow approximation spaces (merged-state and phase-space)."""

from __future__ import annotations

import operator
from functools import partial
from typing import Any, Callable

import scimba
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa: E501
    AbstractApproxSpace,
    default_post_processing,
    default_pre_processing,
    per_model,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamVecFunction,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (
    n_trainable,
)
from scimba_jax.utils.model_type import state_vars as _state_vars
from scimba_jax.utils.rollout import rollout_steps
from scimba_jax.utils.scimba_pytree import ScimbaPytree, trainable
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE


def get_var_strides(model_type: str, dims: dict[str, int]):
    """Compute each variable's (start, end) slice bounds in the concatenated args.

    Args:
        model_type: The model_type string, e.g. "t_x_mu".
        dims: Dimension of each named variable in `model_type`.

    Returns:
        A dict mapping each variable name to its (start, end) slice bounds.
    """
    vars: list[str] = model_type.split("_")
    strides: list[tuple[int, int]] = []
    stride = 0
    for var in vars:
        strides.append((stride, stride + dims[var]))
        stride = stride + dims[var]
    return {key: val for key, val in zip(vars, strides)}


def stack_flows_for_scan(
    models: list[ScimbaPytree],
    time_intervals: NDARRAY_TYPE,
    upto_idx: int,
    reverse: bool = True,
) -> tuple[ScimbaPytree, NDARRAY_TYPE]:
    """Stack flow models (and their local end-times) for a lax.scan.

    The leaves of flows `0..upto_idx-1` are stacked on a new leading axis; the
    flows must share class and leaf shapes/dtypes, the first one's aux is reused.

    Args:
        models: The list of flow models.
        time_intervals: The (n, 2) array of flow time intervals.
        upto_idx: Stack the flows `0..upto_idx-1`.
        reverse: Whether to stack in reverse application order.

    Returns:
        A (stacked_models, t_locals) pair, or None when there is nothing to
        stack or the flows differ in architecture.
    """
    flows = models[:upto_idx]
    if reverse:
        flows = flows[::-1]
    if not flows:
        return None
    first = flows[0]
    if any(type(m) is not type(first) for m in flows[1:]):
        return None
    flat = [scimba.tree_util.tree_flatten(m) for m in flows]
    leaves0, treedef0 = flat[0]
    sig0 = [(scimba.xp.shape(leaf), scimba.xp.result_type(leaf)) for leaf in leaves0]
    for leaves, _ in flat[1:]:
        if len(leaves) != len(leaves0):
            return None
        if any(
            scimba.xp.shape(leaf) != shape or scimba.xp.result_type(leaf) != dtype
            for leaf, (shape, dtype) in zip(leaves, sig0)
        ):
            return None
    stacked_leaves = [
        scimba.xp.stack(leaves) for leaves in zip(*(leaves for leaves, _ in flat))
    ]
    stacked = scimba.tree_util.tree_unflatten(treedef0, stacked_leaves)
    order = (
        scimba.xp.arange(upto_idx - 1, -1, -1)
        if reverse
        else scimba.xp.arange(0, upto_idx)
    )
    t_locals = time_intervals[order, 1:2] - time_intervals[order, 0:1]
    return stacked, t_locals


def _model_ndof(model: Any) -> int:
    """Degrees of freedom of a model: its ``ndof``, else its declared trainable size."""
    if model is None:
        return 0
    if hasattr(model, "ndof"):
        return model.ndof() if callable(model.ndof) else model.ndof
    return n_trainable(model)


#: The time step of a flow, read from it at call time.
_flow_dt = operator.attrgetter("dt")


@partial(scimba.jit, static_argnames=("n_steps",))
def _jit_rollout(owner: Any, space: Any, args: tuple, n_steps: int) -> Any:
    """``owner._rollout(space, *args, n_steps)``, compiled once per space structure.

    Module level, so the jit key is stable: the class and the static fields
    come in through ``owner``'s treedef, the weights as its leaves. ``space``
    None stands for ``owner`` itself (the usual call), flattened once.
    """
    return owner._rollout(owner if space is None else space, *args, n_steps=n_steps)


def _compiled_rollout(owner: Any, space: Any, args: tuple, n_steps: int) -> Any:
    """:func:`_jit_rollout`; ``space`` is not flattened twice when it is ``owner``."""
    return _jit_rollout(owner, None if space is owner else space, args, int(n_steps))


class _FlowSpace(AbstractApproxSpace):
    """Shared plumbing of the flow spaces: named slices of the args, ``.step``."""

    argsstrides: dict[str, tuple[int, int]]

    def get(self, symbol: str, args: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Slice out the named variable (its model_type symbol) from the args.

        Args:
            symbol: Name of the variable to extract.
            args: The concatenated call args.

        Returns:
            The slice of `args` corresponding to `symbol`, or a zero-size
            array if `symbol` isn't part of this space's model_type.
        """
        if symbol not in self.argsstrides:
            return scimba.xp.zeros((*args.shape[:-1], 0))
        return args[..., self.argsstrides[symbol][0] : self.argsstrides[symbol][1]]

    # historical alias of `get`
    get_var = get

    def compute_ndof(self) -> int:
        """Number of trainable degrees of freedom in the wrapped model.

        Returns:
            The number of trainable degrees of freedom.
        """
        return _model_ndof(self.models[0]) if self.models else 0

    def _time_args(self, t: NDARRAY_TYPE | None) -> tuple[NDARRAY_TYPE, ...]:
        """``(t,)`` for a time-dependent model, ``()`` otherwise."""
        if self.dims["t"] == 0:
            return ()
        assert t is not None, "t must be provided for time-dependent models"
        return (t,)

    def _t0(self, t: NDARRAY_TYPE | None) -> NDARRAY_TYPE | None:
        """The rollout's initial time: ``t`` for a time-dependent model, else None."""
        time = self._time_args(t)
        return time[0] if time else None

    def _checked_step(self, example: str) -> ParamVecFunction:
        """The wrapped model's ``.step``, checked against ``model_type``."""
        model = self.models[0]
        step = getattr(model, "step", None)
        if step is None:
            raise ValueError(
                f"{model!r} must expose a .step ParamVecFunction (e.g. {example})."
            )
        if step.f_type != self.model_type:
            raise ValueError(
                f"{model!r}.step has f_type={step.f_type!r}, expected "
                f"model_type={self.model_type!r}"
            )
        return step

    def _processed(self, var: ParamVecFunction) -> tuple[ParamVecFunction]:
        """The variable composed with the model's pre- and post-processing."""
        var = var.compose_with_pre_processing(self.pre_processings[0])
        return (var.compose_post_processing_with(self.post_processings[0]),)

    def _step_variable(self, example: str) -> tuple[ParamVecFunction]:
        """``.step`` itself as the space's variable (multistep spaces)."""
        step = self._checked_step(example)
        fn = lambda space, *a, _step=step: _step(space.models[0], *a)  # noqa: E731
        return (ParamVecFunction(step.size, self.dims, fn, self.model_type),)

    def _rolled_step_variable(self, example: str, size: int) -> tuple:
        """``.step`` composed ``rollout`` times, its args sliced from one array."""
        # Flat trajectory (rollout * dim,); t is the current time of each step.
        rolled = self._checked_step(example).self_compose_traj(
            self.rollout, time_step=_flow_dt
        )
        symbols = self.model_type.split("_")

        def rolled_fn(space: _FlowSpace, args: NDARRAY_TYPE) -> NDARRAY_TYPE:
            return rolled(space.models[0], *(self.get(s, args) for s in symbols))

        return self._processed(
            ParamVecFunction(size, self.dims, rolled_fn, self.model_type)
        )


class AbstractFlowsApproxSpace(_FlowSpace):
    """Base class for single-merged-state discrete-ODE flow approximation spaces.

    The state variable is the single non-reserved symbol of ``model_type``.

    Args:
        state_dim: Dimension of the merged state variable.
        params_dim: Dimension of mu.
        model_type: model_type string; must have exactly one plain state
            variable (besides t/mu/n/dofsl). Defaults to "u_mu".
        models: The wrapped models.
        types_models: Model types ("scalar", "field" or "vec").
        size_models: Output size of each model.
        pre_processing: Pre-processing callable(s), one per model.
        post_processing: Post-processing callable(s), one per model.
        velocity_dim: Dimension of an optional velocity slot appended to
            the merged state.

    Raises:
        ValueError: If model_type has not exactly one plain state variable.
    """

    dim: int
    state_var: str

    #: Flow being trained (composed-flow spaces only; the others leave it at 0).
    _idx_current_flow: int = 0

    @property
    def idx_current_flow(self) -> int:
        """Index of the flow currently being trained.

        Returns:
            The index of the current flow.
        """
        return self._idx_current_flow

    @idx_current_flow.setter
    def idx_current_flow(self, idx: int) -> None:
        """Move to a flow, and re-declare which model an optimiser may move.

        Args:
            idx: The index of the flow to train next.
        """
        self._idx_current_flow = int(idx)
        self._declare_current_flow()

    def _declare_current_flow(self) -> None:
        """Mark the current flow trainable, the others frozen (no-op without models)."""
        for i, model in enumerate(getattr(self, "models", ())):
            trainable(model, i == self._idx_current_flow)

    def __init__(
        self,
        state_dim: int = 0,
        params_dim: int = 0,
        model_type: str = "u_mu",
        models: list[ScimbaPytree] = [],
        types_models: list[str] = [],  # either scalar, field or vec
        size_models: list[int] = [],
        pre_processing: Callable | list[Callable] = [default_pre_processing],
        post_processing: Callable | list[Callable] = [default_post_processing],
        velocity_dim: int = 0,
    ):
        # "v" is the optional velocity slot, not a state variable candidate
        plain_vars = [s for s in _state_vars(model_type) if s != "v"]
        if len(plain_vars) != 1:
            raise ValueError(
                f"model_type {model_type!r} must have exactly one plain "
                f"state variable (besides t/mu/n/dofsl/v), got {plain_vars}"
            )
        self.state_var = plain_vars[0]

        dims = {
            self.state_var: state_dim,
            "mu": params_dim,
            "t": 1 if "t" in model_type.split("_") else 0,
            "v": velocity_dim,
        }
        super().__init__(
            dims,
            model_type,
            models,
            types_models,
            size_models,
            per_model(pre_processing, len(models), "pre_processings"),
            per_model(post_processing, len(models), "post_processings"),
        )

        self.dim = self.dims[self.state_var] + self.dims["v"]
        if "v" not in self.model_type.split("_"):
            # merged layout: the velocity slot is absorbed into the state variable
            self.dims[self.state_var] = self.dim
        # kinetic layout ("x_v_t"): state and velocity keep their own slots
        self.argsstrides = get_var_strides(self.model_type, self.dims)


class FlowsApproximationSpace(AbstractFlowsApproxSpace):
    """Discrete-ODE flow with a single merged state variable.

    The model is a raw callable (looped) or exposes a ``.step`` ParamVecFunction
    (composed with ``self_compose_traj``).

    Args:
        state_dim: Dimension of the merged state variable.
        params_dim: Dimension of mu.
        model: The wrapped model.
        model_type: model_type string; must have exactly one plain state
            variable (besides t/mu/n/dofsl). Defaults to "u_mu".
        pre_processing: Pre-processing callable(s), one per model.
        post_processing: Post-processing callable(s), one per model.
        rollout: Number of times the model is applied to itself.
        velocity_dim: Dimension of an optional velocity slot appended to
            the merged state.
    """

    rollout: int

    def __init__(
        self,
        state_dim: int = 0,
        params_dim: int = 0,
        model: ScimbaPytree | None = None,
        model_type: str = "u_mu",
        pre_processing: Callable | list[Callable] = [default_pre_processing],
        post_processing: Callable | list[Callable] = [default_post_processing],
        rollout: int = 1,
        velocity_dim: int = 0,
    ):
        models: list[ScimbaPytree] = [] if model is None else [model]
        super().__init__(
            state_dim,
            params_dim,
            model_type,
            models,
            ["vec"],
            [],
            pre_processing,
            post_processing,
        )
        self.size_models = [sum(self.dims.values())]
        self.rollout = rollout

    def _raw_advance(
        self, model: Callable, conditioning: NDARRAY_TYPE
    ) -> Callable[[NDARRAY_TYPE], tuple[NDARRAY_TYPE, NDARRAY_TYPE]]:
        """One call of a raw-callable model, reading ``[state, t?, mu]``.

        ``t`` is a fixed conditioning input of the model, not advanced.
        """

        def advance(state: NDARRAY_TYPE) -> tuple[NDARRAY_TYPE, NDARRAY_TYPE]:
            state = model(scimba.xp.concatenate([state, conditioning], axis=-1))
            return state, state

        return advance

    def rolled_fn(
        self, space: FlowsApproximationSpace, args: NDARRAY_TYPE
    ) -> NDARRAY_TYPE:
        """Roll a raw-callable model forward ``rollout`` times.

        ``t`` conditions every call unchanged (the model reads ``[state, t?, mu]``).

        Args:
            space: The approximation space carrying the model weights.
            args: The space's args, ``[t?, state_var, mu]`` in model_type order.

        Returns:
            Flat trajectory of shape (rollout * dim,).
        """
        time_mu = [self.get("t", args), self.get("mu", args)]
        conditioning = scimba.xp.concatenate(time_mu, axis=-1)
        advance = self._raw_advance(space.models[0], conditioning)
        state0 = self.get(self.state_var, args)
        traj = rollout_steps(
            lambda _t, s, _mu: advance(s)[0],
            state0,
            n=self.rollout,
            keep="all",
            first=False,
        )
        # Flat trajectory (rollout * dim,), as ParamVecFunction.self_compose_traj
        return traj.reshape(-1)

    def rollout_trajectory(
        self,
        space: FlowsApproximationSpace,
        state0: NDARRAY_TYPE,
        mu0: NDARRAY_TYPE,
        n_steps: int,
        t: NDARRAY_TYPE | None = None,
    ) -> NDARRAY_TYPE:
        """Roll the flow forward n_steps times, collecting all intermediate states.

        One model call (one dt) per step, whatever ``self.rollout`` (training only).
        Compiled, once per space structure and ``n_steps``.

        Args:
            space: The approximation space carrying the model weights.
            state0: Initial state, shape (dim,).
            mu0: Parameter vector, shape (params_dim,).
            n_steps: Number of steps (= tf / dt).
            t: Time, shape (1,), for time-dependent models only. For a flow
                with a ``.step`` it is the initial time, advanced by the
                flow's ``dt`` at each step; for a raw-callable model it is a
                fixed conditioning input.

        Returns:
            Trajectory of shape (n_steps + 1, dim), starting with state0.
        """
        return _compiled_rollout(self, space, (state0, mu0, t), n_steps)

    def _rollout(
        self,
        space: FlowsApproximationSpace,
        state0: NDARRAY_TYPE,
        mu0: NDARRAY_TYPE,
        t: NDARRAY_TYPE | None,
        n_steps: int,
    ) -> NDARRAY_TYPE:
        """Body of :meth:`rollout_trajectory`."""
        model = space.models[0]
        step = getattr(model, "step", None)
        if step is None:
            time = self._time_args(t)
            raw = self._raw_advance(model, scimba.xp.concatenate([*time, mu0], -1))
            return rollout_steps(
                lambda _t, s, _mu: raw(s)[0], state0, n=n_steps, keep="all"
            )

        def one(t, state, mu):
            return step(model, *(() if t is None else (t,)), state, mu)

        return rollout_steps(
            one, state0, self._t0(t), model.dt, n_steps, mu0, keep="all"
        )

    def create_variables(self) -> tuple[ParamVecFunction, ...]:
        """Build the rolled-out flow as a single ParamVecFunction.

        Returns:
            A one-tuple containing the rolled-out ParamVecFunction.
        """
        size = self.rollout * self.size_models[0]
        if getattr(self.models[0], "step", None) is not None:
            return self._rolled_step_variable("RK4Flow", size)
        return self._processed(
            ParamVecFunction(size, self.dims, self.rolled_fn, self.model_type)
        )


class MultistepFlowsApproxSpace(_FlowSpace):
    """Discrete-ODE flow space for k-step (k=2 or 3) explicit multistep schemes.

    ``.step`` reads a window of named states ``"un"``, ``"unm1"`` (and ``"unm2"``),
    each of size ``dim``: ``model_type`` is ``"(t_)?un_unm1(_unm2)?_mu"``.

    Args:
        dim: Physical state dimension (the size of each window variable).
        params_dim: Dimension of mu.
        model: The wrapped multistep flow (e.g. ``AdamsBashforth2Flow``),
            exposing ``.step`` (a ``ParamVecFunction`` of ``model_type``) and ``.dt``.
        model_type: See above; determines k (2 or 3 window slots).
        pre_processing: Pre-processing callable(s), one per model.
        post_processing: Post-processing callable(s), one per model.

    Raises:
        ValueError: If ``model_type`` is not a valid window spec.
    """

    dim: int
    state_vars: tuple[str, ...]

    _WINDOWS: dict[int, tuple[str, ...]] = {
        2: ("un", "unm1"),
        3: ("un", "unm1", "unm2"),
    }

    def __init__(
        self,
        dim: int = 0,
        params_dim: int = 0,
        model: ScimbaPytree | None = None,
        model_type: str = "un_unm1_mu",
        pre_processing: Callable | list[Callable] = [default_pre_processing],
        post_processing: Callable | list[Callable] = [default_post_processing],
    ):
        plain_vars = tuple(_state_vars(model_type))
        k = next(
            (kk for kk, names in self._WINDOWS.items() if plain_vars == names), None
        )
        if k is None:
            raise ValueError(
                f"model_type {model_type!r} must have plain state variables "
                f"{self._WINDOWS[2]} or {self._WINDOWS[3]} (in that order), "
                f"got {plain_vars}"
            )
        self.state_vars = self._WINDOWS[k]

        dims = {var: dim for var in self.state_vars}
        dims["mu"] = params_dim
        dims["t"] = 1 if "t" in model_type.split("_") else 0

        models: list[ScimbaPytree] = [] if model is None else [model]
        super().__init__(
            dims,
            model_type,
            models,
            ["vec"],
            [],
            per_model(pre_processing, len(models), "pre_processings"),
            per_model(post_processing, len(models), "post_processings"),
        )
        self.dim = dim
        self.argsstrides = get_var_strides(self.model_type, self.dims)

    def create_variables(self) -> tuple[ParamVecFunction, ...]:
        """Build the wrapped model's ``.step`` as the space's ParamVecFunction.

        Returns:
            A one-tuple containing ``self.models[0].step``, adapted to be
            called with ``space`` = this approximation space.
        """
        return self._step_variable("AdamsBashforth2Flow/AdamsBashforth3Flow")

    def rollout_trajectory(
        self,
        space: MultistepFlowsApproxSpace,
        window0: tuple[NDARRAY_TYPE, ...],
        mu0: NDARRAY_TYPE,
        n_steps: int,
        t0: NDARRAY_TYPE | None = None,
    ) -> NDARRAY_TYPE:
        """Roll the multistep flow forward n_steps, shifting the window each step.

        Args:
            space: The approximation space carrying the model weights.
            window0: The k most recent states, most recent first, each ``(dim,)``
                (see ``bootstrap_multistep_window``).
            mu0: Parameter vector, shape (params_dim,).
            n_steps: Number of steps to roll out.
            t0: Time of ``window0[0]``, shape (1,), for time-dependent models;
                advances by ``model.dt`` at each step.

        Returns:
            Trajectory of the "un" slot, shape (n_steps + 1, dim), from ``window0[0]``.
        """
        args = (tuple(window0), mu0, t0)
        return _compiled_rollout(self, space, args, n_steps)

    def _rollout(
        self,
        space: MultistepFlowsApproxSpace,
        window0: tuple[NDARRAY_TYPE, ...],
        mu0: NDARRAY_TYPE,
        t0: NDARRAY_TYPE | None,
        n_steps: int,
    ) -> NDARRAY_TYPE:
        """Body of :meth:`rollout_trajectory`."""
        model = space.models[0]

        def shift(t, window, mu):
            un_next = model.step(model, *(() if t is None else (t,)), *window, mu)
            return (un_next, *window[:-1])

        return rollout_steps(
            shift,
            tuple(window0),
            self._t0(t0),
            model.dt,
            n_steps,
            mu0,
            keep="all",
            observe=lambda window: window[0],
        )


class PhaseSpaceFlowApproximationSpace(_FlowSpace):
    """Approximation space for discrete-ODE flows with a native position/velocity split.

    The two non-reserved symbols of ``model_type`` (default "q_p_mu") share
    ``state_dim``; ``.step`` of ``(t?, pos, vel, mu)`` is composed ``rollout`` times.

    Args:
        state_dim: Dimension shared by the position and velocity/momentum
            variables.
        params_dim: Dimension of mu.
        model: The wrapped model, exposing a ``.step`` ParamVecFunction.
        model_type: model_type string; must have exactly two plain state
            variables (besides t/mu/n/dofsl). Defaults to "q_p_mu".
        pre_processing: Pre-processing callable(s), one per model.
        post_processing: Post-processing callable(s), one per model.
        rollout: Number of times ``.step`` is composed with itself.

    Raises:
        ValueError: If model_type doesn't have exactly two plain state
            variables.
    """

    dim: int
    rollout: int
    pos_var: str
    vel_var: str

    def __init__(
        self,
        state_dim: int = 0,
        params_dim: int = 0,
        model: ScimbaPytree | None = None,
        model_type: str = "q_p_mu",
        pre_processing: Callable | list[Callable] = [default_pre_processing],
        post_processing: Callable | list[Callable] = [default_post_processing],
        rollout: int = 1,
    ):
        plain_vars = _state_vars(model_type)
        if len(plain_vars) != 2:
            raise ValueError(
                f"model_type {model_type!r} must have exactly two plain "
                "state variables (position, velocity/momentum), besides "
                f"t/mu/n/dofsl, got {plain_vars}"
            )
        self.pos_var, self.vel_var = plain_vars
        dims = {
            self.pos_var: state_dim,
            self.vel_var: state_dim,
            "mu": params_dim,
            "t": 1 if "t" in model_type.split("_") else 0,
        }
        models: list[ScimbaPytree] = [] if model is None else [model]
        super().__init__(
            dims,
            model_type,
            models,
            ["vec"],
            [],
            per_model(pre_processing, len(models), "pre_processings"),
            per_model(post_processing, len(models), "post_processings"),
        )
        self.dim = state_dim
        self.size_models = [2 * state_dim]
        self.argsstrides = get_var_strides(self.model_type, self.dims)
        self.rollout = rollout

    def create_variables(self) -> tuple[ParamVecFunction, ...]:
        """Build the rolled-out flow as a single ParamVecFunction.

        Returns:
            A one-tuple containing the rolled-out ParamVecFunction.
        """
        size = self.rollout * self.size_models[0]
        return self._rolled_step_variable("SymplecticEulerFlowSep", size)

    def rollout_trajectory(
        self,
        space: PhaseSpaceFlowApproximationSpace,
        q0: NDARRAY_TYPE,
        p0: NDARRAY_TYPE,
        mu0: NDARRAY_TYPE,
        n_steps: int,
        t: NDARRAY_TYPE | None = None,
    ) -> tuple[NDARRAY_TYPE, NDARRAY_TYPE]:
        """Roll the flow forward n_steps times, collecting all (x, v).

        One model call (one dt) per step, whatever ``self.rollout`` (training only).

        Args:
            space: The approximation space carrying the model weights.
            q0: Initial position, shape (state_dim,).
            p0: Initial velocity/momentum, shape (state_dim,).
            mu0: Parameter vector, shape (params_dim,).
            n_steps: Number of steps (= tf / dt).
            t: Initial time, shape (1,), for time-dependent models only;
                advanced by the flow's ``dt`` at each step.

        Returns:
            (q trajectory, p trajectory), each of shape (n_steps + 1, ...),
            starting with (q0, p0).
        """
        return _compiled_rollout(self, space, (q0, p0, mu0, t), n_steps)

    def _rollout(
        self,
        space: PhaseSpaceFlowApproximationSpace,
        q0: NDARRAY_TYPE,
        p0: NDARRAY_TYPE,
        mu0: NDARRAY_TYPE,
        t: NDARRAY_TYPE | None,
        n_steps: int,
    ) -> tuple[NDARRAY_TYPE, NDARRAY_TYPE]:
        """Body of :meth:`rollout_trajectory`."""
        model = space.models[0]
        n = self.dims[self.pos_var]

        def one(t, pair, mu):
            state_next = model.step(model, *(() if t is None else (t,)), *pair, mu)
            return (state_next[:n], state_next[n:])

        return rollout_steps(
            one, (q0, p0), self._t0(t), model.dt, n_steps, mu0, keep="all"
        )


class MultistepPhaseSpaceApproxSpace(_FlowSpace):
    """k-step multistep flow space with a native position/velocity split.

    The window is 2k named variables, one (pos, vel) pair per step with suffixes
    "", "m", "mm": e.g. ``"q_p_qm_pm_mu"`` for k=2.

    Args:
        state_dim: Dimension shared by pos_var/vel_var.
        params_dim: Dimension of mu.
        model: The wrapped multistep flow (e.g.
            ``DegenerateVariationalIntegratorFlow``), exposing ``.step`` and ``.dt``.
        model_type: See above; determines k (2 or 3 window steps).
        pos_var: Name of the position variable. Defaults to "q".
        vel_var: Name of the velocity/momentum variable. Defaults to "p".
        pre_processing: Pre-processing callable(s), one per model.
        post_processing: Post-processing callable(s), one per model.

    Raises:
        ValueError: If model_type's plain state variables don't match the
            expected 2*k (pos, vel) pairs for k=2 or k=3.
    """

    dim: int
    pos_var: str
    vel_var: str
    window_suffixes: tuple[str, ...]

    _WINDOWS: dict[int, tuple[str, ...]] = {2: ("", "m"), 3: ("", "m", "mm")}

    def __init__(
        self,
        state_dim: int = 0,
        params_dim: int = 0,
        model: ScimbaPytree | None = None,
        model_type: str = "q_p_qm_pm_mu",
        pos_var: str = "q",
        vel_var: str = "p",
        pre_processing: Callable | list[Callable] = [default_pre_processing],
        post_processing: Callable | list[Callable] = [default_post_processing],
    ):
        plain_vars = tuple(_state_vars(model_type))

        def _expected(suffixes: tuple[str, ...]) -> tuple[str, ...]:
            return tuple(f"{v}{s}" for s in suffixes for v in (pos_var, vel_var))

        k = next(
            (kk for kk, sfx in self._WINDOWS.items() if plain_vars == _expected(sfx)),
            None,
        )
        if k is None:
            raise ValueError(
                f"model_type {model_type!r} must have plain state variables "
                f"{_expected(self._WINDOWS[2])} or {_expected(self._WINDOWS[3])} "
                f"(in that order), got {plain_vars}"
            )
        self.pos_var = pos_var
        self.vel_var = vel_var
        self.window_suffixes = self._WINDOWS[k]

        dims = {name: state_dim for name in _expected(self.window_suffixes)}
        dims["mu"] = params_dim
        dims["t"] = 1 if "t" in model_type.split("_") else 0

        models: list[ScimbaPytree] = [] if model is None else [model]
        super().__init__(
            dims,
            model_type,
            models,
            ["vec"],
            [],
            per_model(pre_processing, len(models), "pre_processings"),
            per_model(post_processing, len(models), "post_processings"),
        )
        self.dim = state_dim
        self.argsstrides = get_var_strides(self.model_type, self.dims)

    def create_variables(self) -> tuple[ParamVecFunction, ...]:
        """Build the wrapped model's ``.step`` as the space's ParamVecFunction.

        Returns:
            A one-tuple containing ``self.models[0].step``, adapted to be
            called with ``space`` = this approximation space.
        """
        return self._step_variable("DegenerateVariationalIntegratorFlow")

    def rollout_trajectory(
        self,
        space: MultistepPhaseSpaceApproxSpace,
        window0: tuple[NDARRAY_TYPE, ...],
        mu0: NDARRAY_TYPE,
        n_steps: int,
        t0: NDARRAY_TYPE | None = None,
    ) -> tuple[NDARRAY_TYPE, NDARRAY_TYPE]:
        """Roll the multistep phase-space flow forward n_steps.

        ``model.step`` returns ``[q_next, p_next]``; the window shifts by one pair.

        Args:
            space: The approximation space carrying the model weights.
            window0: The 2k most recent values ``q0, p0, qm0, pm0[, qmm0, pmm0]``,
                each ``(state_dim,)``.
            mu0: Parameter vector, shape (params_dim,).
            n_steps: Number of steps to roll out.
            t0: Time of the most recent step, shape (1,), for time-dependent models.

        Returns:
            (q trajectory, p trajectory), each of shape (n_steps + 1, ...),
            starting with (q0, p0).
        """
        args = (tuple(window0), mu0, t0)
        return _compiled_rollout(self, space, args, n_steps)

    def _rollout(
        self,
        space: MultistepPhaseSpaceApproxSpace,
        window0: tuple[NDARRAY_TYPE, ...],
        mu0: NDARRAY_TYPE,
        t0: NDARRAY_TYPE | None,
        n_steps: int,
    ) -> tuple[NDARRAY_TYPE, NDARRAY_TYPE]:
        """Body of :meth:`rollout_trajectory`."""
        model = space.models[0]
        n = self.dim

        def shift(t, window, mu):
            state_next = model.step(model, *(() if t is None else (t,)), *window, mu)
            return (state_next[:n], state_next[n:], *window[:-2])

        return rollout_steps(
            shift,
            tuple(window0),
            self._t0(t0),
            model.dt,
            n_steps,
            mu0,
            keep="all",
            observe=lambda window: (window[0], window[1]),
        )
