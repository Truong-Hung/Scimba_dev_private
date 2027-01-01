"""Point selection of the collocated hyper-reductions, samples and gappy POD.

A *point* is a row of the FE/DG weak residual (a magic DOF, as in
:class:`~scimba_jax.rom.hyperreduction.residual_deim.ResidualDEIM`). A
:class:`PointSelector` chooses ``n_points`` rows from modes ``U`` (N x k):

- :class:`DEIMPoints`: the DEIM greedy (``collateral._deim_indices``);
- :class:`QDEIMPoints`: QR with column pivoting (``qdeim_indices``);
- :class:`SOPTPoints`: the greedy S-optimality of Shin and Xiu (2016),
  ``n_points >= k`` allowed (over-collocation);
- :class:`GivenPoints`: fixed indices (a :class:`CollocationSample`).

``source`` says which modes a fit reads: ``"residual"`` the POD of the
quantity the hyper-reduction interpolates (the residual at the training
states), ``"state"`` the POD of the FOM solutions (no residual snapshot,
Cocola et al.). DEIM and Q-DEIM pick at most ``k`` points from ``k`` modes:
over-collocation reads the first ``n_points`` modes of a longer POD (the rule of
``ResidualDEIM(n_points=)``).

:class:`CollocationSample` is a fixed set of points with its sample plan and the
closure DOFs (what a decoder known on the sample only outputs);
:class:`GappyPOD` reconstructs a full field from closure values.

Plan: ``notes/rom_hyperreduction_autoencoders_plan.md`` (phase HR1).
"""

from __future__ import annotations

import functools
import math
from types import SimpleNamespace
from typing import Any

import numpy as np

import scimba
from scimba_jax.utils.scimba_pytree import ScimbaPytree

__all__ = [
    "SOURCES",
    "CollocationSample",
    "DEIMPoints",
    "GappyPOD",
    "GivenPoints",
    "PointSelector",
    "QDEIMPoints",
    "SOPTPoints",
    "sopt_indices",
    "source_modes",
]

#: The modes a selector may read.
SOURCES = ("residual", "state")


@functools.partial(scimba.jit, static_argnums=(1,))
def sopt_indices(modes: Any, n_points: int) -> Any:
    """Greedy S-optimal rows of ``modes`` (Shin and Xiu, SISC 38, 2016).

    Maximises ``S(P) = (sqrt(det(U_P^T U_P)) / prod_j ||U_P[:, j]||)^(1/c)``
    one row at a time; while fewer than ``k`` rows are taken, on the leading
    ``c = |P| + 1`` columns. Each step evaluates the candidate Gram matrices
    ``U_P^T U_P + x x^T`` for every row ``x`` (``N c^2`` floats). Ties (every
    row of a single column has ``S = 1``) go to the largest determinant, which
    keeps the selection invariant to a positive scaling of the columns. Static
    sizes, ``n_points`` steps (traceable).

    Args:
        modes: ``(N, k)``.
        n_points: Number of rows (static), any value up to ``N``.

    Returns:
        ``(n_points,)`` integer indices.
    """
    n, k = modes.shape
    picks: list = []
    taken = scimba.xp.zeros(n, dtype=bool)
    for t in range(n_points):
        c = min(t + 1, k)
        u = modes[:, :c]
        if picks:
            up = scimba.xp.take(u, scimba.xp.stack(picks), axis=0)
            gram, norms = up.T @ up, scimba.xp.sum(up * up, axis=0)
        else:
            gram, norms = scimba.xp.zeros((c, c), u.dtype), scimba.xp.zeros(c, u.dtype)
        cand = gram[None] + u[:, :, None] * u[:, None, :]
        sign, logdet = scimba.vmap(scimba.xp.linalg.slogdet)(cand)
        col = scimba.xp.sum(scimba.xp.log(scimba.xp.maximum(norms + u * u, 1e-300)), 1)
        valid = (sign > 0) & ~taken
        score = scimba.xp.where(valid, 0.5 * (logdet - col), -scimba.xp.inf)
        best = scimba.xp.max(score)
        near = valid & (score >= best - 1e-10 * scimba.xp.maximum(1.0, abs(best)))
        j = scimba.xp.argmax(scimba.xp.where(near, logdet, -scimba.xp.inf))
        picks.append(j)
        taken = taken | (scimba.xp.arange(n) == j)
    return scimba.xp.stack(picks)


def _check_count(name: str, n_points: int, k: int) -> None:
    if n_points > k:
        raise ValueError(
            f"{name}: {n_points} points from {k} modes; DEIM and Q-DEIM pick at most "
            "one point per mode (give more modes, or SOPTPoints() which "
            "over-collocates)"
        )


class PointSelector(ScimbaPytree):
    """Base class: ``select(modes, n_points) -> (n_points,)`` integer rows.

    Args:
        source: ``"residual"`` or ``"state"`` (see the module docstring).

    Raises:
        ValueError: On an unknown source.
    """

    #: Whether the selector takes ``n_points`` points from ``n_points`` modes
    #: (DEIM, Q-DEIM); False: from any number of modes (S-OPT).
    one_point_per_mode = True

    def __init__(self, source: str = "residual"):
        if source not in SOURCES:
            raise ValueError(f"source={source!r}: pick one of {SOURCES}")
        self.source = source

    def select(self, modes: Any, n_points: int) -> np.ndarray:
        """The selected rows (eager).

        Args:
            modes: ``(N, k)``.
            n_points: Number of rows.

        Returns:
            ``(n_points,)`` numpy integers.

        Raises:
            NotImplementedError: In the base class.
        """
        raise NotImplementedError

    def describe(self) -> str:
        """A short description for the reports.

        Returns:
            A string.
        """
        return f"{type(self).__name__}(source={self.source!r})"


class DEIMPoints(PointSelector):
    """The DEIM greedy on the first ``n_points`` modes."""

    def select(self, modes: Any, n_points: int) -> np.ndarray:
        """DEIM indices of ``modes[:, :n_points]``.

        Args:
            modes: ``(N, k)``, ``k >= n_points``.
            n_points: Number of rows.

        Returns:
            ``(n_points,)`` numpy integers.
        """
        from scimba_jax.rom.hyperreduction.collateral import _deim_indices

        _check_count("DEIMPoints", n_points, int(modes.shape[1]))
        out = _deim_indices(scimba.xp.asarray(modes)[:, :n_points])
        return np.asarray(scimba.device_get(out), dtype=int)


class QDEIMPoints(PointSelector):
    """Q-DEIM (QR with column pivoting of ``U^T``) on the first ``n_points`` modes."""

    def select(self, modes: Any, n_points: int) -> np.ndarray:
        """Q-DEIM indices of ``modes[:, :n_points]``.

        Args:
            modes: ``(N, k)``, ``k >= n_points``.
            n_points: Number of rows.

        Returns:
            ``(n_points,)`` numpy integers.
        """
        from scimba_jax.rom.hyperreduction.residual_deim import qdeim_indices

        _check_count("QDEIMPoints", n_points, int(modes.shape[1]))
        out = qdeim_indices(scimba.xp.asarray(modes)[:, :n_points])
        return np.asarray(scimba.device_get(out), dtype=int)


class SOPTPoints(PointSelector):
    """Greedy S-optimality (:func:`sopt_indices`), over-collocation allowed."""

    one_point_per_mode = False

    def select(self, modes: Any, n_points: int) -> np.ndarray:
        """S-OPT rows of ``modes``.

        Args:
            modes: ``(N, k)``; ``n_points`` may exceed ``k``.
            n_points: Number of rows.

        Returns:
            ``(n_points,)`` numpy integers.
        """
        out = sopt_indices(scimba.xp.asarray(modes), int(n_points))
        return np.asarray(scimba.device_get(out), dtype=int)


class GivenPoints(PointSelector):
    """Fixed rows: an index array, or the points of a :class:`CollocationSample`.

    Args:
        points: ``(m,)`` integer rows, or a :class:`CollocationSample`.
    """

    def __init__(self, points: Any):
        super().__init__("residual")
        self.source = "given"
        if isinstance(points, CollocationSample):
            self.sample = points
            points = points.indices
        else:
            self.sample = None
        self.indices = np.asarray(points, dtype=int).reshape(-1)

    @property
    def n_points(self) -> int:
        """The number of given rows.

        Returns:
            ``m``.
        """
        return int(self.indices.size)

    def select(self, modes: Any, n_points: int) -> np.ndarray:
        """The given rows.

        Args:
            modes: Unused.
            n_points: Must be the number of given rows.

        Returns:
            ``(m,)`` numpy integers.

        Raises:
            ValueError: When ``n_points`` differs from the number of given rows.
        """
        if int(n_points) != self.n_points:
            raise ValueError(
                f"GivenPoints holds {self.n_points} rows, {n_points} were asked"
            )
        return self.indices

    def describe(self) -> str:
        """A short description for the reports.

        Returns:
            A string.
        """
        return f"GivenPoints({self.n_points} rows)"


def source_modes(data: Any, source: str, k: int) -> tuple:
    """The first ``k`` POD modes (Euclidean, free rows) a selector reads (eager).

    Args:
        data: The ``TrainingData`` of a nonlinear model.
        source: ``"residual"`` (the FOM residual at the training states) or
            ``"state"`` (the homogeneous FOM snapshots ``data.snapshots``).
        k: Number of modes wanted (capped by the rank).

    Returns:
        ``(modes (N, min(k, rank)), rank)``.

    Raises:
        ValueError: On a ``"state"`` source without snapshots, or zero snapshots.
    """
    free = np.asarray(scimba.device_get(data.free))
    if source == "residual":
        from scimba_jax.rom.hyperreduction.residual_deim import _state_residuals

        snaps = _state_residuals(data.problem, data.state_mus, data.states, data.free)
        snaps = np.asarray(scimba.device_get(snaps))
    else:
        if data.snapshots is None:
            raise ValueError(
                "points on the solution modes (source='state') need the FOM "
                "snapshots of the training parameters"
            )
        snaps = np.asarray(scimba.device_get(data.snapshots)).T * free[None, :]
    _, s, vt = np.linalg.svd(snaps, full_matrices=False)
    if not s.size or s[0] <= 0.0:
        raise ValueError(f"the {source} snapshots are zero")
    rank = int(np.sum(s > 1e-13 * s[0]))
    return scimba.xp.asarray(vt[: min(int(k), rank)].T), rank


def select_points(
    points: PointSelector,
    data: Any,
    n_points: int | None,
    oversampling: float,
    n_unknowns: int,
) -> np.ndarray:
    """The rows of a fit: resolve the count, read the source modes, select (eager).

    ``n_points`` None: ``ceil(oversampling * n_unknowns)``, capped by the rank
    of the source snapshots for DEIM and Q-DEIM (at least ``n_unknowns``).

    Args:
        points: The selector.
        data: The ``TrainingData``.
        n_points: The requested count, or None.
        oversampling: The ratio used when ``n_points`` is None.
        n_unknowns: Number of reduced unknowns.

    Returns:
        ``(m,)`` numpy integer rows.

    Raises:
        ValueError: When DEIM or Q-DEIM are asked more points than the rank.
    """
    if isinstance(points, GivenPoints):
        return points.select(None, points.n_points if n_points is None else n_points)
    wanted = math.ceil(oversampling * n_unknowns) if n_points is None else n_points
    modes, rank = source_modes(data, points.source, wanted)
    if points.one_point_per_mode:
        if n_points is None:
            wanted = max(min(wanted, rank), n_unknowns)
        if wanted > rank:
            raise ValueError(
                f"{points.describe()}: {wanted} points but the {points.source} "
                f"snapshots have rank {rank}; use SOPTPoints(source="
                f"{points.source!r}) to over-collocate, or more training data"
            )
    return points.select(modes, int(wanted))


class CollocationSample(ScimbaPytree):
    """Fixed points with their sample plan and closure DOFs.

    The closure is every DOF of the cells the entities reaching the points read
    (``pointwise.sample_plan``); ``closure`` lists them as sorted flat DOFs. A
    decoder known on the sample only outputs these ``n_s`` values
    (:class:`~scimba_jax.rom.manifold.sampled.SampledManifold`).

    Build it with :meth:`from_modes`.

    Args:
        indices: ``(m,)`` numpy integer rows (the points).
        plan: The ``SamplePlan`` of the reaching entities.
        closure: ``(n_s,)`` sorted numpy flat DOFs of the plan's cells.
        n: Number of full DOFs.
    """

    def __init__(self, indices: Any, plan: Any, closure: Any, n: int):
        self.indices = np.asarray(indices, dtype=int)
        self.plan = plan
        self.closure = np.asarray(closure, dtype=int)
        self.n = int(n)

    @property
    def n_closure(self) -> int:
        """``n_s``, the number of closure DOFs.

        Returns:
            The count.
        """
        return int(self.closure.size)

    @classmethod
    def from_modes(
        cls,
        problem: Any,
        mu: Any,
        modes: Any,
        n_points: int,
        points: PointSelector | None = None,
    ) -> "CollocationSample":
        """Points selected on ``modes`` and their closure (eager).

        Args:
            problem: The ``ParametricProblem`` (its scheme gives the entities).
            mu: The parameter whose scheme is read (the sample is geometric:
                the first training parameter is as good as any).
            modes: ``(N, k)`` or a reduced basis (its ``full_modes()``), e.g. the
                POD of the solutions (Cocola et al.: Q-DEIM on them).
            n_points: Number of points.
            points: The selector (``source`` is ignored: it reads ``modes``);
                ``QDEIMPoints(source="state")`` if None.

        Returns:
            The sample.
        """
        from scimba_jax.linear_approximation.galerkin.pointwise import (
            entity_cells,
            sample_plan,
        )
        from scimba_jax.rom.hyperreduction.residual_deim import _reaching_entities
        from scimba_jax.rom.manifold.base import closure_indices

        if points is None:
            points = QDEIMPoints(source="state")
        if hasattr(modes, "full_modes"):
            modes = modes.full_modes()
        modes = scimba.xp.asarray(modes)
        problem.prepare(mu)
        scheme = problem.scheme(mu)
        free = problem.free(mu)
        modes = modes * free[:, None]
        indices = points.select(modes, int(n_points))
        n = int(modes.shape[0])
        test = scimba.xp.asarray(np.eye(n)[:, indices])
        template = problem.pointwise(mu, problem.lifting(mu))
        view = SimpleNamespace(scheme=scheme, template=template, phi=test, free=free)
        groups = tuple(template.groups)
        picks = _reaching_entities(view, groups, test)
        cells = [entity_cells(scheme, groups[g], q) for g, q in enumerate(picks)]
        plan = sample_plan(scheme, np.concatenate(cells))
        rows = closure_indices(scheme, plan, n)
        closure = np.unique(np.concatenate([r.reshape(-1) for r in rows]))
        return cls(indices, plan, closure, n)

    def restrict(self, states: Any) -> Any:
        """The closure values of full states: the training data of a sampled decoder.

        Args:
            states: ``(S, N)`` or ``(N,)``.

        Returns:
            ``(S, n_s)`` or ``(n_s,)``.
        """
        return scimba.xp.take(scimba.xp.asarray(states), self.closure, axis=-1)


class GappyPOD(ScimbaPytree):
    """Full field from closure values: ``Phi_r (P_s Phi_r)^+ v`` (Everson-Sirovich).

    ``P_s`` selects the closure DOFs; ``(P_s Phi_r)^+`` (``r_g x n_s``) is computed
    once. A field in the span of ``Phi_r`` is recovered exactly from its closure
    values (when ``P_s Phi_r`` has full column rank); otherwise the result is
    the least-squares fit on the closure. The cost of a reconstruction is
    ``O(N r_g)``.

    Args:
        modes: ``(N, r_g)`` or a reduced basis (its ``full_modes()``).
        closure: ``(n_s,)`` numpy flat DOFs (``CollocationSample.closure``) or a
            :class:`CollocationSample`.
        relu: ``max(0, .)`` after the reconstruction (positive quantities,
            Cocola et al.): the output map is then not linear; the solve never
            uses it.

    Raises:
        ValueError: When ``P_s Phi_r`` does not have full column rank.
    """

    def __init__(self, modes: Any, closure: Any, relu: bool = False):
        if hasattr(modes, "full_modes"):
            modes = modes.full_modes()
        if isinstance(closure, CollocationSample):
            closure = closure.closure
        self.closure = np.asarray(closure, dtype=int)
        self.modes = scimba.xp.asarray(modes)
        sampled = np.asarray(scimba.device_get(self.modes))[self.closure]
        s = np.linalg.svd(sampled, compute_uv=False)
        if s.size < self.modes.shape[1] or s[-1] <= 1e-12 * s[0]:
            raise ValueError(
                f"GappyPOD: the {self.closure.size} closure rows of the "
                f"{self.modes.shape[1]} modes are rank deficient; take more points "
                "or fewer modes"
            )
        self.pinv = scimba.xp.asarray(np.linalg.pinv(sampled))
        self.relu = bool(relu)

    @property
    def rank(self) -> int:
        """``r_g``.

        Returns:
            The number of modes.
        """
        return int(self.modes.shape[1])

    def coefficients(self, values: Any) -> Any:
        """``(P_s Phi_r)^+ v``.

        Args:
            values: ``(n_s,)``, in the order of ``closure``.

        Returns:
            ``(r_g,)``.
        """
        return self.pinv @ values

    def __call__(self, values: Any) -> Any:
        """The reconstructed field.

        Args:
            values: ``(n_s,)``, in the order of ``closure``.

        Returns:
            ``(N,)``.
        """
        out = self.modes @ self.coefficients(values)
        return scimba.xp.maximum(out, 0.0) if self.relu else out

    def report(self) -> dict:
        """The keys a model report adds for an approximate decode.

        Returns:
            A dict with ``decode`` and ``output_cost``.
        """
        return {
            "decode": (
                f"approximate: gappy POD of rank {self.rank} from "
                f"{self.closure.size} sampled DOFs"
                + (" (then max(0, .))" if self.relu else "")
            ),
            "output_cost": (
                f"O(N r_g) with r_g = {self.rank}, only when a full field is asked"
            ),
        }
