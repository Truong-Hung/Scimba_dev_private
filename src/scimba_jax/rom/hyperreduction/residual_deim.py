"""DEIM of the residual (gappy POD): the residual at a few DOFs and their entities.

The FOM residual at the states a nonlinear reduced model visits is
approximated in a collateral basis ``U`` (POD of residual snapshots at the
training states, free rows only) interpolated at ``m`` magic DOFs ``P``:
``R(u) ~ U B^{-1} R_P(u)``, ``B = U[P, :]`` (Chaturantabut and Sorensen,
SISC 32, 2010; the residual variant of GNAT, Carlberg, Farhat, Cortial and
Amsallem, JCP 242, 2013). The indices are the DEIM greedy
(``hyperreduction/collateral.py``) or Q-DEIM (the pivots of a QR with
column pivoting of ``U^T``, Drmac and Gugercin, SISC 38, 2016).

``R_P`` is exact from the entities whose terms reach the magic DOFs (the
cells holding them, the faces of those cells): ``R_P = sum_e <H_e, N_e>``
and its Jacobian ``J_P = sum_e <G_e, D_e>``, with ``H_e``, ``G_e`` the
pullbacks of ``S_P^T r(N)`` and ``S_P^T A(D) Phi`` (``S_P`` the selection of
the magic DOFs) read off the scheme's own assembly, as for the empirical
quadrature (``quadrature.py``). Online only those entities are evaluated, on
the closure state ``lifting + Phi a``.

Projections: Galerkin, ``Phi^T U B^{-1} R_P = 0``; LSPG, the Gauss-Newton
iteration on ``min_a ||U B^{-1} R_P(a)||_{X^{-1}}``, i.e. ``c^T W c`` with
``c = B^{-1} R_P`` and ``W = U^T X^{-1} U`` assembled offline (``X`` the L2
mass by default, any :class:`~scimba_jax.rom.inner_product.InnerProduct`).
"""

from __future__ import annotations

import copy
import dataclasses
from typing import Any

import numpy as np

import scimba
from scimba_jax.linear_approximation.galerkin.pointwise import (
    entity_cells,
    entity_values,
    sample_plan,
    sampled_state,
)
from scimba_jax.rom.basis import energy_rank
from scimba_jax.rom.hyperreduction.base import (
    HyperReduction,
    TrainingData,
    closure_state,
    sampled_modes,
)
from scimba_jax.rom.hyperreduction.collateral import CollateralBasis
from scimba_jax.rom.hyperreduction.quadrature import (
    _flat,
    _leaves,
    _maps,
    _selected_maps,
)

#: The index selections a :class:`ResidualDEIM` offers.
METHODS = ("deim", "qdeim")


@scimba.jit
def _state_residuals(problem: Any, mus: Any, states: Any, free: Any) -> Any:
    """``(S, N)``: the FOM residual at each training state, free rows only."""
    return scimba.vmap(problem.residual)(mus, states) * free[None, :]


@scimba.jit
def qdeim_indices(modes: Any) -> Any:
    """Q-DEIM indices: the pivots of a QR with column pivoting of ``modes^T``.

    Modified Gram-Schmidt on the rows of ``modes`` (the columns of
    ``modes^T``), the row of largest remaining norm picked at each step;
    ``m`` steps, static shapes (traceable).

    Args:
        modes: ``(N, m)``.

    Returns:
        ``(m,)`` integer indices.
    """
    n, m = modes.shape
    rows = modes  # the columns of modes^T, one per row
    norms = scimba.xp.sum(rows * rows, axis=1)
    taken = scimba.xp.zeros(n, dtype=bool)
    picks = []
    for _ in range(m):
        j = scimba.xp.argmax(scimba.xp.where(taken, -1.0, norms))
        picks.append(j)
        taken = taken | (scimba.xp.arange(n) == j)
        q = rows[j] / scimba.xp.sqrt(scimba.xp.maximum(norms[j], 1e-300))
        rows = rows - scimba.xp.outer(rows @ q, q)
        norms = scimba.xp.sum(rows * rows, axis=1)
    return scimba.xp.stack(picks)


def _all_entities(groups: tuple) -> tuple:
    return tuple(np.arange(g.n) for g in groups)


class ResidualDEIM(HyperReduction):
    """DEIM / Q-DEIM of the residual at magic DOFs (nonlinear reduced models).

    The residual snapshots are taken at the training states of
    ``NonlinearROM`` (projected snapshots and unreduced Newton iterates): the
    residual vanishes at the FOM solutions, so snapshots there would carry
    nothing. See :class:`NonlinearTermDEIM` for the classical variant (the
    nonlinear term at the FOM solutions, the linear part kept exact).

    Args:
        m: Number of collateral modes (static, at least the number of
            reduced unknowns), or None (from ``tol``, at least the number of
            reduced unknowns).
        tol: Relative discarded energy of the POD of the residual snapshots
            when ``m`` is None.
        method: ``"deim"`` (the greedy of ``CollateralBasis``) or
            ``"qdeim"`` (QR with column pivoting).
        n_points: Number of magic DOFs, at least ``m`` (gappy POD: the
            points are the DEIM / Q-DEIM points of the first ``n_points``
            POD modes, the ``m`` coefficients the least-squares fit of the
            residual there); ``m`` if None (plain DEIM).
        oversampling: With ``n_points`` None: ``n_points = ceil(oversampling
            m)``, capped by the rank of the snapshots (the choice of
            ``NonlinearROM.build(hyper_reduction="deim", projection="lspg")``
            is 2).
        points: A point selector of ``hyperreduction/points.py`` in place of
            ``method`` (None: ``method``, unchanged): ``SOPTPoints()``,
            ``QDEIMPoints(source="state")`` (the points of the solution POD),
            ``GivenPoints(...)``. Source ``"residual"`` reads the collateral
            modes; the ``n_points`` (or ``m``) count is unchanged.

    Raises:
        ValueError: On an unknown method, or ``n_points < m``.
    """

    #: The smallest ``m`` relative to the number of reduced unknowns.
    _MIN_M_IS_N = True

    def __init__(
        self,
        m: int | None = None,
        tol: float = 1e-10,
        method: str = "deim",
        n_points: int | None = None,
        oversampling: float | None = None,
        points: Any = None,
    ):
        if method not in METHODS:
            raise ValueError(f"method={method!r}: pick one of {METHODS}")
        if m is not None and n_points is not None and int(n_points) < int(m):
            raise ValueError(f"n_points={n_points} < m={m}")
        self.m = None if m is None else int(m)
        self.tol = float(tol)
        self.method = method
        self.n_points = None if n_points is None else int(n_points)
        self.oversampling = None if oversampling is None else float(oversampling)
        self.points = points
        self.groups = ()
        self.entities = ()
        self.maps_d = ()
        self.maps_n = ()
        self.rows = ()
        self.lu = None
        self.pivots = None
        self.pinv = None
        self.galerkin_map = None
        self.weight = None
        self.metric = None
        self.time_maps = None
        self.plan = None
        self.modes = None
        self.n_reduced = 0
        self.n_magic = 0
        self.n_modes = 0
        self.singular_values = None
        self._fitted = False

    def _new(self) -> "ResidualDEIM":
        """An unfitted copy with the same hyper-parameters.

        Returns:
            The copy.
        """
        return ResidualDEIM(
            self.m, self.tol, self.method, self.n_points, self.oversampling, self.points
        )

    # -- offline --------------------------------------------------------------
    def fit(self, data: TrainingData) -> "ResidualDEIM":
        """The collateral basis, the magic DOFs, their entities and maps (eager).

        Args:
            data: The training data of a nonlinear model (with ``states``).

        Returns:
            The fitted copy.

        Raises:
            NotImplementedError: On the data of a linear model (the residual
                snapshots are read at the training states of
                ``NonlinearROM``).
        """
        if data.linear or data.states is None:
            raise NotImplementedError(
                "ResidualDEIM interpolates the residual at the training states "
                "of a nonlinear model (NonlinearROM.build); for LinearROM use "
                "OperatorEIM or EmpiricalQuadrature"
            )
        residuals = _state_residuals(
            data.problem, data.state_mus, data.states, data.free
        )
        return self._fit_collateral(data, residuals)

    def retarget(self, data: TrainingData) -> "ResidualDEIM":
        """The same magic DOFs and entities, the Galerkin map read on ``data.phi``.

        The fit is deterministic in the residual snapshots (``phi`` enters the
        trial maps and the Galerkin map only), so it is run again and the
        sample is checked to be the same.

        Args:
            data: The training data whose ``phi`` is the new trial matrix.

        Returns:
            The fitted copy.

        Raises:
            ValueError: When the new fit picked another sample.
        """
        out = self.fit(data)
        if not np.array_equal(self.plan.cells, out.plan.cells):
            raise ValueError("retarget: the sample changed with phi")
        return out

    def _fit_collateral(self, data: TrainingData, snapshots: Any) -> "ResidualDEIM":
        """Collateral basis, points, entities and maps of snapshots ``(S, N)``.

        Args:
            data: The training data.
            snapshots: ``(S, N)``, the quantity interpolated (free rows).

        Returns:
            The fitted copy.

        Raises:
            ValueError: When the snapshots are all zero, when ``m`` is below
                the number of reduced unknowns (plain residual DEIM: the
                reduced system would be singular) or ``n_points`` above the
                rank of the snapshots.
        """
        name = type(self).__name__
        s = np.linalg.svd(np.asarray(scimba.device_get(snapshots)), compute_uv=False)
        if not s.size or s[0] <= 0.0:
            raise ValueError(f"{name}: the snapshots are zero")
        rank = int(np.sum(s > 1e-13 * s[0]))
        n = int(data.phi.shape[1])
        unknowns = n if data.n_unknowns is None else int(data.n_unknowns)
        floor = unknowns if self._MIN_M_IS_N else 1
        if self.m is None:
            m = max(min(energy_rank(s, self.tol), rank), floor)
        else:
            m = self.m
        if self.n_points is not None:
            p = max(self.n_points, m)
        elif self.oversampling is not None:
            p = max(min(int(np.ceil(self.oversampling * m)), rank), m)
        else:
            p = m
        if m < floor:
            raise ValueError(
                f"{name}(m={m}) with {unknowns} reduced unknowns: the reduced "
                "system Phi^T U B^{-1} R_P has rank at most m, so m >= n is "
                "needed (measured: m = 4 for n = 6 gave relative errors of 1e5)"
            )
        if p > rank:
            raise ValueError(
                f"{name}: {p} modes (m or n_points) but the snapshots have rank "
                f"{rank}; more training parameters or states are needed"
            )
        collateral = CollateralBasis(r=p).build(snapshots.T)
        u_all = collateral.modes  # (N, p)
        if self.points is not None:
            indices = scimba.xp.asarray(self._selected(data, u_all, p))
        elif self.method == "qdeim":
            indices = qdeim_indices(u_all)
        else:
            indices = collateral.indices
        u = u_all[:, :m]
        b = scimba.xp.take(u, indices, axis=0)  # (p, m)
        out = self._new()
        self._fit_sample(data, indices, out)
        phi_u = data.phi.T @ u  # (n, m)
        if p == m:
            out.lu, out.pivots = scimba.scipy.linalg.lu_factor(b)
            # Galerkin: Phi^T U B^{-1}, (n, m).
            out.galerkin_map = scimba.scipy.linalg.lu_solve(
                (out.lu, out.pivots), phi_u.T, trans=1
            ).T
        else:
            out.pinv = scimba.xp.linalg.pinv(b)  # (m, p): least squares
            out.galerkin_map = phi_u @ out.pinv  # (n, p)
        if data.projection == "lspg":
            from scimba_jax.rom.hyperreduction.operator_eim import l2_product

            x = l2_product(data.basis.spaces) if data.norm is None else data.norm
            # U^T Y U: a solve per mode for an inner product, ``m`` applications
            # of P for a preconditioned metric (``(P U)^T (P U)``), offline.
            w = x.dual_gram(u)
            out.weight = 0.5 * (w + w.T)
            if data.norm is not None:
                out.metric = x.describe()
                if data.time_mass is not None:
                    out.time_maps = _time_maps(x, data.time_mass, data.phi, u)
        out.n_reduced = n
        out.n_magic = int(p)
        out.n_modes = int(m)
        out.singular_values = s
        out._fitted = True
        return out

    def _selected(self, data: TrainingData, collateral: Any, p: int) -> np.ndarray:
        """The rows of ``self.points`` (``source="residual"``: the collateral modes)."""
        from scimba_jax.rom.hyperreduction.points import GivenPoints, source_modes

        if isinstance(self.points, GivenPoints):
            return self.points.select(None, p)
        if self.points.source == "residual":
            return self.points.select(collateral, p)
        modes, rank = source_modes(data, self.points.source, p)
        if self.points.one_point_per_mode and p > rank:
            raise ValueError(
                f"{self.points.describe()}: {p} points but the state snapshots have "
                f"rank {rank}; use SOPTPoints(source='state') or more training data"
            )
        return self.points.select(modes, p)

    def _fit_sample(self, data: TrainingData, indices: Any, out: Any) -> None:
        """The entities reaching the rows ``indices``, their maps and the plan (eager).

        Writes ``groups``, ``entities``, ``rows``, ``maps_d``, ``maps_n``,
        ``plan`` and ``modes`` (the closure rows of ``data.phi``) on ``out``.

        Args:
            data: The training data.
            indices: ``(p,)`` integer rows (the magic DOFs).
            out: The fitted copy being filled.
        """
        n_dofs = int(data.phi.shape[0])
        test = scimba.xp.asarray(
            np.eye(n_dofs)[:, np.asarray(scimba.device_get(indices))]
        )  # S_P, (N, p)
        groups = tuple(data.template.groups)
        picks = _reaching_entities(data, groups, test)
        maps_d, maps_n = _maps(data, "D", picks, test), _maps(data, "N", picks, test)
        out.groups = groups
        out.entities = picks
        maps_d = tuple(
            tuple(maps_d.get((g, t)) for t in range(len(data.template.values[g][1])))
            for g in range(len(groups))
        )
        maps_n = tuple(maps_n.get((g, -1)) for g in range(len(groups)))
        out.rows, out.maps_d, out.maps_n = _compress(maps_d, maps_n)
        cells = [entity_cells(data.scheme, groups[g], q) for g, q in enumerate(picks)]
        out.plan = sample_plan(data.scheme, np.concatenate(cells))
        out.modes = sampled_modes(data.scheme, out.plan, data.phi)

    # -- online ---------------------------------------------------------------
    def _magic_sums(self, scheme: Any, state: Any) -> tuple:
        """``(S_P^T r(N), S_P^T A(D) Phi)`` from the reaching entities on a state."""
        r_p = scimba.xp.zeros(self.n_magic)
        j_p = scimba.xp.zeros((self.n_magic, self.n_reduced))
        for g, picks in enumerate(self.entities):
            if not picks.size:
                continue
            group, rows = self.groups[g], self.rows[g]
            n_values, d_values = scimba.vmap(
                lambda e, _g=group: entity_values(scheme, _g, e, state=state)
            )(scimba.xp.asarray(picks))
            if self.maps_n[g] is not None:
                c = scimba.xp.einsum("elk,ek->el", self.maps_n[g], _flat(n_values, 1))
                r_p = scimba.at(r_p)[rows].add(c)
            for t, d in enumerate(d_values):
                g_map = self.maps_d[g][t]
                if d is None or g_map is None:
                    continue
                c = scimba.xp.einsum("elbk,ek->elb", g_map, _flat(d, 1))
                j_p = scimba.at(j_p)[rows].add(c)
        return r_p, j_p

    def magic_residual(self, problem: Any, mu: Any, a: Any) -> tuple:
        """``R_P`` and ``J_P = dR_P / da`` at ``lifting + Phi a``.

        Args:
            problem: The ``ParametricProblem``.
            mu: The parameter.
            a: ``(n,)``.

        Returns:
            ``(R_P (p,), J_P (p, n))``.
        """
        scheme = problem.scheme(mu)
        state = sampled_state(scheme, self.plan, closure_state(self.modes, a))
        return self._magic_sums(scheme, state)

    def galerkin(self, problem: Any, mu: Any, a: Any = None) -> tuple:
        """``Phi^T U B^+ R_P`` and its Jacobian.

        Args:
            problem: The ``ParametricProblem``.
            mu: The parameter.
            a: ``(n,)``, or None (zero).

        Returns:
            ``(r (n,), J (n, n))``.
        """
        if a is None:
            a = scimba.xp.zeros(self.n_reduced)
        r_p, j_p = self.magic_residual(problem, mu, a)
        return self.galerkin_map @ r_p, self.galerkin_map @ j_p

    def lspg(self, problem: Any, mu: Any, a: Any) -> tuple:
        """Gauss-Newton system of ``min_a c^T W c``, ``c = B^+ R_P(a)``.

        Args:
            problem: The ``ParametricProblem``.
            mu: The parameter.
            a: ``(n,)``.

        Returns:
            ``(Jc^T W c, Jc^T W Jc)``.

        Raises:
            ValueError: When fitted for a Galerkin model (no ``W``).
        """
        if self.weight is None:
            raise ValueError(f"{type(self).__name__} fitted without LSPG")
        r_p, j_p = self.magic_residual(problem, mu, a)
        c = self._interpolate(r_p)
        jc = self._interpolate(j_p)
        w_jc = self.weight @ jc
        return w_jc.T @ c, jc.T @ w_jc

    def lspg_time(self, problem: Any, mu: Any, z: Any, d: Any, dt: Any) -> tuple:
        """Gauss-Newton system of the time-discrete residual in the metric ``Y``.

        ``r_n(z) = X Phi d / dt + R(Phi z)`` with ``d = z - z_n``, minimised in
        ``||.||_Y``: with ``S = X Phi``, ``R ~ U c``, ``A Phi ~ U Jc``, the
        gradient is ``S^T Y S d / dt^2 + S^T Y U c / dt + Jc^T (S^T Y U)^T d / dt
        + Jc^T W c`` and the matrix ``S^T Y S / dt^2 + (Q Jc + (Q Jc)^T) / dt +
        Jc^T W Jc`` (``Q = S^T Y U``). ``S^T Y S`` and ``Q`` were built offline
        (:attr:`time_maps`), the metric is not seen online.

        Args:
            problem: The ``ParametricProblem``.
            mu: The parameter (with the time of the step).
            z: ``(n,)``, the iterate.
            d: ``(n,)``, ``z - z_n``.
            dt: The time step.

        Returns:
            ``(gradient (n,), matrix (n, n))``.

        Raises:
            ValueError: When fitted without a residual metric and ``time_mass``.
        """
        if self.time_maps is None:
            raise ValueError(
                f"{type(self).__name__} was fitted without time_maps (a residual "
                "metric and the FOM time mass)"
            )
        r_p, j_p = self.magic_residual(problem, mu, z)
        c, jc = self._interpolate(r_p), self._interpolate(j_p)
        mdt, q = self.time_maps
        w_jc = self.weight @ jc
        qj = q @ jc
        grad = mdt @ d / dt**2 + q @ c / dt + qj.T @ d / dt + w_jc.T @ c
        return grad, mdt / dt**2 + (qj + qj.T) / dt + jc.T @ w_jc

    def _interpolate(self, values: Any) -> Any:
        """``B^{-1} values`` (plain DEIM) or ``B^+ values`` (oversampled)."""
        if self.pinv is not None:
            return self.pinv @ values
        return scimba.scipy.linalg.lu_solve((self.lu, self.pivots), values)

    def residual_norm_squared(self, problem: Any, mu: Any, a: Any) -> Any:
        """``c^T W c``: the hyper-reduced ``||R(Phi a)||^2_{X^{-1}}`` (LSPG fits).

        Args:
            problem: The ``ParametricProblem``.
            mu: The parameter.
            a: ``(n,)``.

        Returns:
            A scalar.
        """
        r_p, _ = self.magic_residual(problem, mu, a)
        c = self._interpolate(r_p)
        return c @ (self.weight @ c)

    def n_entity_programs(self) -> int:
        """Entity programs per online call: the entities reaching the magic DOFs.

        Returns:
            The count.
        """
        return int(sum(p.size for p in self.entities))

    def report(self) -> dict:
        """The magic DOFs, the entities per kind, the closure size.

        Returns:
            A dict.
        """
        per_kind: dict = {}
        for group, picks in zip(self.groups, self.entities):
            per_kind[group.kind] = per_kind.get(group.kind, 0) + int(picks.size)
        rule = self.method if self.points is None else self.points.describe()
        out = {
            "hyper_reduction": f"{type(self).__name__}({rule})",
            "magic_dofs": self.n_magic,
            "modes": self.n_modes,
            "entities": per_kind,
            "entity_programs": self.n_entity_programs(),
            "closure_cells": self.plan.n_cells,
        }
        if self.metric is not None:
            out["residual_metric"] = self.metric
            out["metric_cost"] = (
                f"offline: {self.n_modes} applications to the residual modes; "
                "online: none"
            )
        return out


@scimba.jit
def _time_maps(x: Any, time_mass: Any, phi: Any, u: Any) -> tuple:
    """``(S^T Y S, S^T Y U)``, ``S = X Phi``: offline maps of the time-discrete LSPG.

    ``n`` applications of the metric to the columns of ``S`` (and the ones to
    ``U`` of the weight, reused through ``dual_left``).
    """
    s = time_mass.apply(phi)  # (N, n)
    left, right = x.dual_pair(s)
    mdt = right.T @ left
    return 0.5 * (mdt + mdt.T), right.T @ x.dual_left(u)


@scimba.jit
def _nonlinear_terms(problem: Any, mus: Any, homogeneous: Any, free: Any) -> Any:
    """``(S, N)``: ``R(u) - r(N_0) - A(D_0) u`` at the given states, free rows.

    ``u = lifting + homogeneous``; ``N_0``, ``D_0`` the pointwise flux and
    tangent at the zero (lifted) DOFs: what remains of the residual once its
    linearisation at the lifting is taken out.
    """
    from scimba_jax.linear_approximation.galerkin.pointwise import (
        assemble_from_flux,
        assemble_from_tangents,
        pointwise,
    )

    def one(mu, v):
        scheme = problem.scheme(mu)
        zero = pointwise(scheme, None)
        full = problem.residual(mu, problem.lifting(mu) + v)
        linear = assemble_from_flux(scheme, zero) + assemble_from_tangents(
            scheme, zero
        )(v)
        return (full - linear) * free

    return scimba.vmap(one)(mus, homogeneous)


#: The snapshot sets of :class:`NonlinearTermDEIM`.
TERM_SNAPSHOTS = ("solutions", "solutions+projected")


class NonlinearTermDEIM(ResidualDEIM):
    """Classical DEIM: the nonlinear term interpolated, the linear part exact.

    The residual is split at the lifting (zero DOFs, ``N_0``, ``D_0`` the
    pointwise flux and tangent there): ``R(u) = r(N_0) + A(D_0) u +
    R_nl(u)``. The linear part is the linear reduced model of the problem
    linearised at the lifting, hyper-reduced by ``linear`` (an
    :class:`OperatorEIM`, exact when it is affine in ``mu``); the nonlinear
    term ``R_nl`` is interpolated by DEIM from its snapshots at the FOM
    solutions (Chaturantabut and Sorensen), where it does not vanish. Online
    the magic entities are read at the state and at the lifting:
    ``R_nl,P(a) = S_P^T (r(N(a)) - r(N_0)) - S_P^T A(D_0) Phi a``.

    Since the linear part is exact, ``m`` may be smaller than the number of
    reduced unknowns. Galerkin only (the LSPG norm would need the Gram of
    the linear terms with ``U``).

    Args:
        m: Number of collateral modes, or None (from ``tol``).
        tol: Relative discarded energy of the POD of the snapshots.
        method: ``"deim"`` or ``"qdeim"``.
        n_points: Number of magic DOFs (gappy POD), ``m`` if None.
        snapshots: ``"solutions"`` (the FOM solutions of the training
            parameters) or ``"solutions+projected"`` (and their projections
            on the basis).
        linear: The hyper-reduction of the linear part (an unfitted
            ``OperatorEIM``); ``OperatorEIM()`` if None.

    Raises:
        ValueError: On an unknown ``snapshots``.
    """

    _MIN_M_IS_N = False

    def __init__(
        self,
        m: int | None = None,
        tol: float = 1e-10,
        method: str = "deim",
        n_points: int | None = None,
        snapshots: str = "solutions",
        linear: Any = None,
    ):
        super().__init__(m, tol, method, n_points)
        if snapshots not in TERM_SNAPSHOTS:
            raise ValueError(f"snapshots={snapshots!r}: pick one of {TERM_SNAPSHOTS}")
        self.snapshots = snapshots
        self.linear = linear

    def _new(self) -> "NonlinearTermDEIM":
        """An unfitted copy with the same hyper-parameters.

        Returns:
            The copy.
        """
        return NonlinearTermDEIM(
            self.m, self.tol, self.method, self.n_points, self.snapshots, self.linear
        )

    def fit(self, data: TrainingData) -> "NonlinearTermDEIM":
        """The linear part's hyper-reduction, then DEIM of the nonlinear term.

        Args:
            data: The training data of a nonlinear model (with ``snapshots``).

        Returns:
            The fitted copy.

        Raises:
            NotImplementedError: Without FOM snapshots, or for LSPG.
        """
        from scimba_jax.rom.hyperreduction.operator_eim import OperatorEIM
        from scimba_jax.rom.problem import first_item, pointwise_batch

        if data.linear or data.snapshots is None:
            raise NotImplementedError(
                "NonlinearTermDEIM needs the FOM snapshots of a nonlinear model "
                "(NonlinearROM.build)"
            )
        if data.projection != "galerkin":
            raise NotImplementedError(
                "NonlinearTermDEIM is Galerkin only; use ResidualDEIM for LSPG"
            )
        values = data.snapshots.T  # (Ns, N), homogeneous
        mus = data.mus
        if self.snapshots == "solutions+projected":
            projected = data.basis.reconstruct(data.basis.coefficients(data.snapshots))
            values = scimba.xp.concatenate([values, projected.T])
            mus = scimba.tree_util.tree_map(
                lambda x: scimba.xp.concatenate([x, x]), mus
            )
        terms = _nonlinear_terms(data.problem, mus, values, data.free)
        out = self._fit_collateral(data, terms)
        batch = pointwise_batch(data.problem, data.mus)
        linear_data = dataclasses.replace(
            data,
            template=first_item(batch),
            batch=batch,
            linear=True,
            residual_norm=False,
        )
        linear = OperatorEIM() if self.linear is None else self.linear
        out.linear = linear.fit(linear_data)
        return out

    def online(self) -> "NonlinearTermDEIM":
        """With the linear part's online copy.

        Returns:
            A shallow copy.
        """
        out = copy.copy(self)
        out.linear = self.linear.online()
        return out

    def galerkin(self, problem: Any, mu: Any, a: Any = None) -> tuple:
        """``K_0 a + f_0 + Phi^T U B^+ R_nl,P(a)`` and its Jacobian.

        Args:
            problem: The ``ParametricProblem``.
            mu: The parameter.
            a: ``(n,)``, or None (zero).

        Returns:
            ``(r (n,), J (n, n))``.
        """
        if a is None:
            a = scimba.xp.zeros(self.n_reduced)
        k0, f0 = self.linear.linear_system(problem, mu)
        scheme = problem.scheme(mu)
        at_a = sampled_state(scheme, self.plan, closure_state(self.modes, a))
        at_0 = sampled_state(scheme, self.plan)
        r_a, j_a = self._magic_sums(scheme, at_a)
        r_0, j_0 = self._magic_sums(scheme, at_0)
        r_nl = r_a - r_0 - j_0 @ a
        j_nl = j_a - j_0
        return (
            k0 @ a + f0 + self.galerkin_map @ r_nl,
            k0 + self.galerkin_map @ j_nl,
        )

    def lspg(self, problem: Any, mu: Any, a: Any) -> tuple:
        """Not offered.

        Args:
            problem: Unused.
            mu: Unused.
            a: Unused.

        Returns:
            Nothing (raises).

        Raises:
            NotImplementedError: Always.
        """
        raise NotImplementedError("NonlinearTermDEIM is Galerkin only")

    def n_entity_programs(self) -> int:
        """Entity programs per call: the reaching entities twice, the linear part.

        Returns:
            The count.
        """
        return 2 * super().n_entity_programs() + self.linear.n_entity_programs()


def _compress(maps_d: tuple, maps_n: tuple) -> tuple:
    """Keep, per entity, the rows of the magic DOFs it reaches (eager).

    An entity reaches a few magic DOFs (the nodes of a cell, the two cells
    of a face): the maps ``(e, m, ...)`` become ``(e, L, ...)`` with ``L``
    the largest count, and ``rows (e, L)`` says where each row goes (padding
    rows have zero maps). Measured on Q1 20x20, m = 16, n = 8: the full maps
    were 4.6 MB read at every Newton iterate, 0.35 ms of 0.6 ms per call.

    Args:
        maps_d: Per group, per trial space, ``(e, m, n, k)`` or None.
        maps_n: Per group ``(e, m, k)`` or None.

    Returns:
        ``(rows, maps_d, maps_n)``, per group.
    """
    rows_out, d_out, n_out = [], [], []
    for d_maps, n_map in zip(maps_d, maps_n):
        arrays = [np.asarray(scimba.device_get(m)) for m in d_maps if m is not None]
        if n_map is not None:
            arrays.append(np.asarray(scimba.device_get(n_map)))
        if not arrays:
            rows_out.append(None)
            d_out.append(d_maps)
            n_out.append(n_map)
            continue
        n_ent = arrays[0].shape[0]
        reach = np.zeros(arrays[0].shape[:2], dtype=bool)
        for x in arrays:
            reach |= np.abs(x.reshape(x.shape[0], x.shape[1], -1)).max(axis=2) > 0.0
        width = max(int(reach.sum(axis=1).max()), 1)
        rows = np.zeros((n_ent, width), dtype=int)
        valid = np.zeros((n_ent, width), dtype=bool)
        for e in range(n_ent):
            hit = np.nonzero(reach[e])[0]
            rows[e, : hit.size] = hit
            valid[e, : hit.size] = True

        def gather(x, _rows=rows, _valid=valid):
            if x is None:
                return None
            picked = np.take_along_axis(
                np.asarray(scimba.device_get(x)),
                _rows.reshape(_rows.shape + (1,) * (x.ndim - 2)),
                axis=1,
            )
            mask = _valid.reshape(_valid.shape + (1,) * (x.ndim - 2))
            return scimba.xp.asarray(np.where(mask, picked, 0.0))

        rows_out.append(scimba.xp.asarray(rows))
        d_out.append(tuple(gather(m) for m in d_maps))
        n_out.append(gather(n_map))
    return tuple(rows_out), tuple(d_out), tuple(n_out)


def _reaching_entities(data: TrainingData, groups: tuple, test: Any) -> tuple:
    """Per group, the entities whose flux reaches a magic DOF (eager).

    The pullback of ``S_P^T r(N)`` over every entity: an entity is kept when
    one of its entries is nonzero.
    """
    n_magic = int(test.shape[1])
    cot = scimba.xp.asarray(np.eye(n_magic))
    everything = tuple(scimba.xp.asarray(e) for e in _all_entities(groups))
    out = _selected_maps(
        data.scheme,
        data.template,
        data.phi,
        data.free,
        cot,
        everything,
        part="N",
        test=test,
    )
    picks = [np.zeros(0, dtype=int) for _ in groups]
    for (g, _t, _x), value in zip(_leaves(data.template.values, "N"), out):
        size = np.abs(np.asarray(scimba.device_get(value))).max(axis=(0, 2))
        picks[g] = np.nonzero(size > 0.0)[0]
    return tuple(picks)
