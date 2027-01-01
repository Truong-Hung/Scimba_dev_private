"""Time-dependent problems and their snapshots (phase T1 of the time ROMs).

Time is one more entry of the parameter: a :class:`TimeProblem` wraps a
``ParametricProblem`` whose parameter is the pytree ``{"mu": mu, "t": t}``, so
that the pointwise data, the training data and the hyper-reductions of phases
A and B work unchanged with a time axis (the training pairs are ``(mu_j,
t_k)``). The FOM is the semi-discrete ODE ``M v' = -R(lifting + v, t, mu)`` on
the homogeneous free DOFs; :class:`FOMField` is its vector field, handed to a
flow of ``ode_approx`` (an implicit Euler, an RK4...) and composed by the
single engine ``utils.rollout``. :class:`TimeSnapshots` stores the batched
trajectories.
"""

from __future__ import annotations

import copy
from typing import Any, Callable

import numpy as np

import scimba
from scimba_jax.ode_approx.basic_discrete_ode_nets import ImplicitEulerFlow
from scimba_jax.rom.inner_product import InnerProduct
from scimba_jax.rom.problem import ParametricProblem
from scimba_jax.rom.snapshots import Snapshots
from scimba_jax.utils.rollout import rollout_steps
from scimba_jax.utils.scimba_pytree import ScimbaPytree, StaticRef

__all__ = [
    "FOMField",
    "FlowStep",
    "TimeProblem",
    "TimeSnapshots",
    "extend",
    "trajectories_batch",
]


def extend(mu: Any, t: Any) -> dict:
    """The extended parameter ``{"mu": mu, "t": t}`` (``t`` a scalar).

    Args:
        mu: The parameter.
        t: The time (a scalar, or a one-entry array).

    Returns:
        The pytree the inner ``ParametricProblem`` reads.
    """
    return {"mu": mu, "t": scimba.xp.reshape(scimba.xp.asarray(t), ())}


class _AtTime:
    """``(shared, {"mu", "t"}) -> build(shared, mu, t)``, equal when ``build`` is."""

    def __init__(self, build: Callable):
        self.build = build

    def __call__(self, shared: Any, p: dict) -> Any:
        return self.build(shared, p["mu"], p["t"])

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _AtTime) and other.build is self.build

    def __hash__(self) -> int:
        return hash(self.build)


class TimeProblem(ScimbaPytree):
    """``(mu, t) -> scheme``, the initial condition and the FOM field.

    ``build`` and ``initial`` must be stable callables (module-level
    functions): they are statics of every program built on the problem.

    Args:
        build: ``(shared, mu, t) -> scheme``, a stationary FEM or DG scheme
            whose residual is ``a(u, v) - l(v)`` at time ``t``; ``mu`` and
            ``t`` must be leaves of the scheme, never captured by a closure.
        initial: ``(shared, mu) -> (N,)``, the full DOFs of the initial
            state.
        shared: What every scheme reads (a pytree), or None.
        solver: The FOM solver of the stationary problem (unused by the time
            stepping), or None.
        matrix_free: See ``ParametricProblem``.
    """

    def __init__(
        self,
        build: Callable,
        initial: Callable,
        shared: Any = None,
        solver: Any = None,
        matrix_free: bool = True,
    ):
        self.problem = ParametricProblem(_AtTime(build), shared, solver, matrix_free)
        self.initial = initial

    # -- the scheme -----------------------------------------------------------
    def scheme(self, mu: Any, t: Any) -> Any:
        """The scheme at ``(mu, t)``.

        Args:
            mu: The parameter.
            t: The time.

        Returns:
            The stationary scheme.
        """
        return self.problem.scheme(extend(mu, t))

    def prepare(self, mu: Any, t: Any = 0.0) -> "TimeProblem":
        """Build one scheme eagerly (see ``ParametricProblem.prepare``).

        Args:
            mu: A concrete parameter.
            t: A concrete time.

        Returns:
            ``self``.
        """
        self.problem.prepare(extend(mu, t))
        return self

    def lifting(self, mu: Any, t: Any) -> scimba.xp.ndarray:
        """The Dirichlet lifting at ``(mu, t)``.

        Args:
            mu: The parameter.
            t: The time.

        Returns:
            ``(N,)``.
        """
        return self.problem.lifting(extend(mu, t))

    def free(self, mu: Any) -> scimba.xp.ndarray:
        """1 on the free DOFs, 0 on the constrained ones.

        Args:
            mu: A parameter (the mask is topology).

        Returns:
            ``(N,)``.
        """
        return self.problem.free(extend(mu, 0.0))

    def residual(self, mu: Any, t: Any, dofs: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """The FOM residual ``a(u, .) - l(.)`` at flat full DOFs.

        Args:
            mu: The parameter.
            t: The time.
            dofs: ``(N,)``, the full DOFs (lifting included).

        Returns:
            ``(N,)``.
        """
        return self.problem.residual(extend(mu, t), dofs)

    def energy(
        self,
        mu: Any,
        t: Any,
        dofs: scimba.xp.ndarray,
        structure: str = "gradient_flow",
        n_nodes: int = 3,
    ) -> scimba.xp.ndarray:
        """The FOM energy ``E(u) - E(lifting)`` at flat full DOFs, ``(1,)``.

        The same line integral as the reduced energy (``ReducedEnergy``), on the
        free part ``v = free * (u - lifting)``: ``int_0^1 <S R(lifting + s v), v>
        ds`` with ``S`` the identity (``"gradient_flow"``: ``R = grad E``) or the
        canonical ``J`` of node-major ``(q, p)`` DOFs (``"hamiltonian"``:
        ``grad H = (R_p, -R_q)``, ``M q' = -R_q``, ``M p' = -R_p``). Exact
        when the residual is a polynomial of degree ``<= 2 n_nodes - 1``.

        Args:
            mu: The parameter.
            t: The time.
            dofs: ``(N,)``, the full DOFs (lifting included).
            structure: ``"gradient_flow"`` or ``"hamiltonian"`` (the
                ``structure`` of the reduced model, ``rom.structure``).
            n_nodes: Gauss nodes on ``[0, 1]``.

        Returns:
            ``(1,)``.

        Raises:
            ValueError: For another structure (``"noncanonical"`` reads a
                vector potential the FOM does not declare).
        """
        if structure not in ("gradient_flow", "hamiltonian"):
            raise ValueError(
                f"structure={structure!r}: the FOM energy is defined for "
                "'gradient_flow' and 'hamiltonian'"
            )
        x, w = np.polynomial.legendre.leggauss(int(n_nodes))
        nodes = scimba.xp.asarray(0.5 * (x + 1.0))
        weights = scimba.xp.asarray(0.5 * w)
        lifting = self.lifting(mu, t)
        v = self.free(mu) * (dofs - lifting)

        def gradient(s):
            r = self.free(mu) * self.residual(mu, t, lifting + s * v)
            if structure == "gradient_flow":
                return r
            q, p = r[0::2], r[1::2]
            return scimba.xp.stack([p, -q], axis=1).reshape(r.shape)

        values = scimba.vmap(lambda s: gradient(s) @ v)(nodes)
        return (weights @ values)[None]

    def spaces_at(self, mu: Any) -> tuple:
        """The FE/DG variables of the scheme of a concrete parameter.

        Args:
            mu: A concrete parameter.

        Returns:
            A tuple (one space in T1).
        """
        return tuple(self.scheme(mu, 0.0).variables_list)

    def initial_state(self, mu: Any, t0: Any = 0.0) -> scimba.xp.ndarray:
        """The homogeneous part of the initial state, ``(u0 - lifting) * free``.

        Args:
            mu: The parameter.
            t0: The initial time (the Dirichlet lifting is read there).

        Returns:
            ``(N,)``.
        """
        u0 = self.initial(self.problem.shared, mu)
        return (u0 - self.lifting(mu, t0)) * self.free(mu)

    # -- the FOM --------------------------------------------------------------
    def fom_field(self, mu0: Any) -> "FOMField":
        """The FOM vector field (eager: it builds the restricted mass inverse).

        Args:
            mu0: A concrete parameter (the topology and the free mask).

        Returns:
            The :class:`FOMField`.

        Raises:
            NotImplementedError: For a multi-space scheme.
        """
        self.prepare(mu0)
        spaces = self.spaces_at(mu0)
        if len(spaces) != 1:
            raise NotImplementedError("T1: one FE/DG space per problem")
        free = np.asarray(self.free(mu0))
        mass = np.asarray(InnerProduct.l2(spaces[0]).dense())
        keep = free > 0
        restricted = np.where(keep[:, None] & keep[None, :], mass, 0.0)
        restricted = restricted + np.diag(np.where(keep, 0.0, 1.0))
        inverse = np.linalg.inv(restricted)
        return FOMField(self, scimba.xp.asarray(free), scimba.xp.asarray(inverse))


class FOMField(ScimbaPytree):
    """``(t, v, mu) -> -X_free^{-1} (free * R(lifting + v, t, mu))``.

    The semi-discrete FOM on the homogeneous free DOFs; ``X_free`` is the L2
    mass restricted to the free DOFs (the identity on the constrained ones).
    The lifting is time-independent in T1.

    Args:
        problem: The :class:`TimeProblem`.
        free: ``(N,)``, 1 on the free DOFs.
        mass_inverse: ``(N, N)``, the inverse of the restricted mass.
    """

    def __init__(
        self, problem: TimeProblem, free: scimba.xp.ndarray, mass_inverse: Any
    ):
        self.problem = problem
        self.free = free
        self.mass_inverse = mass_inverse

    def __call__(self, t: Any, v: Any, mu: Any) -> Any:
        """The right-hand side ``v'``.

        Args:
            t: The time (a one-entry array or a scalar).
            v: ``(N,)``, the homogeneous DOFs.
            mu: The parameter.

        Returns:
            ``(N,)``.
        """
        t = scimba.xp.reshape(t, ())
        residual = self.problem.residual(mu, t, self.problem.lifting(mu, t) + v)
        return -self.mass_inverse @ (self.free * residual)


class FlowStep(ScimbaPytree):
    """``step(t, state, mu)`` of an ``ode_approx`` flow, the engine's contract.

    Args:
        flow: A time-dependent flow with a ``step`` (``Rk4Flow``,
            ``ImplicitEulerFlow``...).
    """

    def __init__(self, flow: Any):
        self.flow = flow

    def __call__(self, t: Any, state: Any, mu: Any) -> Any:
        """One step of the flow.

        Args:
            t: The time, a one-entry array.
            state: The state.
            mu: The parameter.

        Returns:
            The next state.
        """
        return self.flow.step(self.flow, t, state, mu)


def _trajectories_body(
    step: FlowStep, states0: Any, t0: Any, dt: Any, mus: Any, n: int, keep: Any
) -> Any:
    return scimba.vmap(
        lambda s0, mu: rollout_steps(step, s0, t0, dt, n, mu, keep=keep, first=True)
    )(states0, mus)


_trajectories_jit = scimba.jit(_trajectories_body, static_argnums=(5, 6))


def trajectories_batch(
    step: FlowStep, states0: Any, t0: Any, dt: Any, mus: Any, n: int, keep: Any = "all"
) -> Any:
    """``vmap`` over the batch of ``rollout_steps``, one compiled program.

    The step is an argument of the program (its leaves are traced: a new
    value of a weight, ``dt`` or ``mu`` does not recompile).

    Args:
        step: The :class:`FlowStep`.
        states0: ``(B, ...)``, the initial states.
        t0: The initial time, a one-entry array.
        dt: The time increment (a 0-d array).
        mus: ``(B, p)``, the parameters.
        n: The number of steps (static).
        keep: ``"all"`` or an int ``k`` (every k-th state), the initial one
            included.

    Returns:
        ``(B, T, ...)``.
    """
    return _trajectories_jit(step, states0, t0, dt, mus, int(n), keep)


def _time_axis(t0: Any, dt: Any, n: int, keep: Any) -> Any:
    stride = 1 if keep == "all" else int(keep)
    count = n // stride
    return scimba.xp.reshape(t0, ()) + stride * dt * scimba.xp.arange(count + 1)


@scimba.jit
def _field_over(field: Any, times: Any, states: Any, mus: Any) -> Any:
    def one(mu, traj):
        return scimba.vmap(lambda t, v: field(t, v, mu))(times, traj)

    return scimba.vmap(one)(mus, states)


@scimba.jit
def _liftings_over(problem: TimeProblem, mus: Any, times: Any) -> Any:
    return scimba.vmap(lambda mu: scimba.vmap(lambda t: problem.lifting(mu, t))(times))(
        mus
    )


@scimba.jit
def _initial_over(problem: TimeProblem, mus: Any, t0: Any) -> Any:
    return scimba.vmap(lambda mu: problem.initial_state(mu, t0))(mus)


class TimeSnapshots(ScimbaPytree):
    """Batched trajectories of the FOM: states, times, parameters, right-hand sides.

    The states are the homogeneous parts (zero on the constrained DOFs); the
    lifting of each ``(mu, t)`` comes beside them.

    Args:
        states: ``(B, T, N)``.
        lifting: ``(B, T, N)``.
        times: ``(T,)``.
        mus: ``(B, p)``.
        space: The FE/DG variables.
        rhs: ``(B, T, N)``, the FOM right-hand sides ``F(t, v, mu)``, or None.
    """

    def __init__(
        self,
        states: Any,
        lifting: Any,
        times: Any,
        mus: Any,
        space: Any,
        rhs: Any = None,
    ):
        self.states = states
        self.lifting = lifting
        self.times = times
        self.mus = mus
        spaces = tuple(space) if isinstance(space, (list, tuple)) else (space,)
        self.space_ref = StaticRef(spaces)
        self.rhs = rhs

    @property
    def spaces(self) -> tuple:
        """The FE/DG variables.

        Returns:
            A tuple.
        """
        return self.space_ref.value

    @property
    def n_parameters(self) -> int:
        """Number of parameters ``B``.

        Returns:
            ``B``.
        """
        return int(self.states.shape[0])

    @property
    def n_times(self) -> int:
        """Number of stored times ``T`` (the initial one included).

        Returns:
            ``T``.
        """
        return int(self.states.shape[1])

    @classmethod
    def compute(
        cls,
        problem: TimeProblem,
        mus: Any,
        t0: float,
        dt: float,
        n: int,
        *,
        flow: type = ImplicitEulerFlow,
        flow_options: dict | None = None,
        keep: Any = "all",
        store_rhs: bool = False,
    ) -> "TimeSnapshots":
        """The FOM trajectories of a batch of parameters (``vmap`` of the rollout).

        Args:
            problem: The :class:`TimeProblem`.
            mus: ``(B, p)``, the parameters.
            t0: The initial time.
            dt: The time step of the FOM flow.
            n: The number of steps.
            flow: A flow class of ``ode_approx`` (``Rk4Flow``,
                ``ImplicitEulerFlow``...) advancing the FOM field.
            flow_options: Extra constructor arguments of the flow.
            keep: ``"all"`` or an int ``k``: every k-th state is stored.
            store_rhs: Also store the right-hand sides ``F(t, v, mu)``.

        Returns:
            The :class:`TimeSnapshots`.
        """
        mus = scimba.xp.asarray(mus)
        mu0 = mus[0]
        field = problem.fom_field(mu0)
        n_dofs = int(field.free.shape[0])
        dt_a = scimba.xp.asarray(dt, dtype=float)
        t0_a = scimba.xp.asarray([t0], dtype=float)
        fom_flow = flow(
            dim=n_dofs,
            vector_field=field,
            dt=dt_a,
            time_dependent=True,
            params_dim=int(mus.shape[1]),
            state_var="u",
            **(flow_options or {}),
        )
        v0 = _initial_over(problem, mus, t0_a[0])
        states = trajectories_batch(FlowStep(fom_flow), v0, t0_a, dt_a, mus, n, keep)
        times = _time_axis(t0_a, dt_a, n, keep)
        lifting = _liftings_over(problem, mus, times)
        rhs = _field_over(field, times, states, mus) if store_rhs else None
        return cls(states, lifting, times, mus, problem.spaces_at(mu0), rhs)

    def full(self) -> Any:
        """The FOM solutions ``states + lifting``.

        Returns:
            ``(B, T, N)``.
        """
        return self.states + self.lifting

    def to_snapshots(self, pool: str = "time_parameter") -> Snapshots:
        """The existing :class:`Snapshots`: every ``(mu, t)`` pair is a column.

        Args:
            pool: ``"time_parameter"`` (parameter-major columns).

        Returns:
            ``Snapshots`` of ``(N, B T)`` columns.

        Raises:
            ValueError: For another pooling.
        """
        if pool != "time_parameter":
            raise ValueError(f"pool={pool!r}: only 'time_parameter'")
        n = self.states.shape[-1]
        values = self.states.reshape(-1, n).T
        lifting = self.lifting.reshape(-1, n).T
        return Snapshots(values, lifting, self.spaces)

    def trajectory(self, j: int) -> Any:
        """The homogeneous trajectory of parameter ``j``, columns in time.

        Args:
            j: The parameter's index.

        Returns:
            ``(N, T)``.
        """
        return self.states[j].T

    def extended_parameters(self, stride: int = 1) -> dict:
        """The ``(mu, t)`` pairs as the inner problem's parameter pytree.

        Args:
            stride: Keep every ``stride``-th stored time.

        Returns:
            ``{"mu": (S, p), "t": (S,)}``, parameter-major.
        """
        times = self.times[::stride]
        b, k = self.n_parameters, int(times.shape[0])
        return {
            "mu": scimba.xp.repeat(self.mus, k, axis=0),
            "t": scimba.xp.tile(times, b),
        }

    def pooled_states(self, stride: int = 1) -> tuple:
        """The pairs' homogeneous states and liftings, in the order of the pairs.

        Args:
            stride: Keep every ``stride``-th stored time.

        Returns:
            ``(values (S, N), lifting (S, N))``.
        """
        n = self.states.shape[-1]
        return (
            self.states[:, ::stride].reshape(-1, n),
            self.lifting[:, ::stride].reshape(-1, n),
        )

    def subset(self, indices: Any) -> "TimeSnapshots":
        """The trajectories of some parameters.

        Args:
            indices: A list of parameter indices.

        Returns:
            A new :class:`TimeSnapshots`.
        """
        out = copy.copy(self)
        idx = np.asarray(indices)
        out.states = self.states[idx]
        out.lifting = self.lifting[idx]
        out.mus = self.mus[idx]
        out.rhs = None if self.rhs is None else self.rhs[idx]
        return out
