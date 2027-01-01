"""Reduced over-collocation: LSPG on a few rows of the residual (C-DEIM).

``min_z ||W^(1/2) S_P^T R(decode(z))||_2`` (Romor, Stabile and Rozza, JCP 524,
2025, C-DEIM; Cocola et al., arXiv 2303.09630, collocation LSPG): no
collateral basis, no ``(P U)^+``, the residual at ``m`` rows ``P`` (``m`` at
least the number of reduced unknowns). The rows are the magic DOFs of the weak
residual; ``R_P`` and its Jacobian are read exactly from the entities reaching
them, as in :class:`~scimba_jax.rom.hyperreduction.residual_deim.ResidualDEIM`
(this class reuses its sample, maps and online sums, and replaces the
interpolation and the weight by the identity).

Time (``ReducedTimeScheme(projection="lspg")``): the implicit Euler residual
in collocation is ``S_P^T (X Phi d / dt + R)``, ``d = z - z_n``; with ``A =
S_P^T X Phi`` built offline (:attr:`time_maps`) the Gauss-Newton system is
``(A / dt + J_P)^T W (A d / dt + R_P)``.

Plan: ``notes/rom_hyperreduction_autoencoders_plan.md`` (2.3).
"""

from __future__ import annotations

from typing import Any

import numpy as np

import scimba
from scimba_jax.rom.hyperreduction.base import TrainingData
from scimba_jax.rom.hyperreduction.points import (
    PointSelector,
    QDEIMPoints,
    select_points,
)
from scimba_jax.rom.hyperreduction.residual_deim import ResidualDEIM

__all__ = ["ROW_WEIGHTS", "CollocatedResidual"]

#: The row weightings a :class:`CollocatedResidual` offers.
ROW_WEIGHTS = (None, "diagonal_mass")


class CollocatedResidual(ResidualDEIM):
    """LSPG on ``m`` sampled rows of the FOM residual (nonlinear reduced models).

    Use: ``NonlinearROM.build(..., projection="lspg",
    hyper_reduction=CollocatedResidual(...))`` (a basis, a feature manifold, a
    :class:`~scimba_jax.rom.manifold.sampled.SampledManifold`), or in time
    ``ReducedModel.build(..., projection="lspg", hyper_reduction=...)`` then
    ``ReducedTimeScheme(projection="lspg")``.

    Refused: Galerkin (collocation is a least-squares projection), a
    ``residual_metric`` (it needs residual modes to be carried offline), a
    linear model (``LinearROM``: use ``NonlinearROM(projection="lspg")``,
    which also solves a linear problem).

    Args:
        n_points: Number of rows ``m`` (static, at least the number of reduced
            unknowns), or None: ``ceil(oversampling n)`` (capped by the rank of
            the source snapshots for DEIM / Q-DEIM points), or the count of
            :class:`~scimba_jax.rom.hyperreduction.points.GivenPoints`.
        oversampling: The ratio used when ``n_points`` is None.
        points: The selector; ``QDEIMPoints(source="state")`` if None (Q-DEIM on
            the POD of the FOM solutions: no residual snapshot).
        row_weights: None (identity) or ``"diagonal_mass"`` (the inverse lumped
            mass at the rows, ``1 / sum_j X_ij``).

    Raises:
        ValueError: On an unknown ``row_weights`` or a selector that is not one.
    """

    def __init__(
        self,
        n_points: int | None = None,
        oversampling: float = 2.0,
        points: PointSelector | None = None,
        row_weights: str | None = None,
    ):
        super().__init__(None, 1e-10, "qdeim", n_points, oversampling)
        if row_weights not in ROW_WEIGHTS:
            raise ValueError(f"row_weights={row_weights!r}: pick one of {ROW_WEIGHTS}")
        if points is None:
            points = QDEIMPoints(source="state")
        if not isinstance(points, PointSelector):
            raise ValueError(f"points={points!r}: give a PointSelector")
        self.points = points
        self.row_weights = row_weights
        self.indices = None

    def _new(self) -> "CollocatedResidual":
        """An unfitted copy with the same hyper-parameters.

        Returns:
            The copy.
        """
        return CollocatedResidual(
            self.n_points, self.oversampling, self.points, self.row_weights
        )

    # -- offline --------------------------------------------------------------
    def fit(self, data: TrainingData) -> "CollocatedResidual":
        """The rows, their reaching entities and maps, the weights (eager).

        Args:
            data: The training data of a nonlinear model.

        Returns:
            The fitted copy.

        Raises:
            ValueError: On a linear model, a Galerkin projection, a residual
                metric, or fewer rows than reduced unknowns.
        """
        if data.linear or data.states is None:
            raise ValueError(
                "CollocatedResidual on a linear model: use NonlinearROM.build(..., "
                "projection='lspg'), which also solves a linear problem"
            )
        if data.projection != "lspg":
            raise ValueError(
                "CollocatedResidual is a least-squares projection: build with "
                "projection='lspg' (Galerkin: ResidualDEIM or EmpiricalQuadrature)"
            )
        if data.norm is not None:
            raise ValueError(
                "CollocatedResidual takes no residual_metric (a metric needs "
                "residual modes to carry it offline): use ResidualDEIM(...) with "
                "residual_metric="
            )
        n = int(data.phi.shape[1])
        unknowns = n if data.n_unknowns is None else int(data.n_unknowns)
        indices = select_points(
            self.points, data, self.n_points, self.oversampling, unknowns
        )
        p = int(indices.size)
        if p < unknowns:
            raise ValueError(
                f"CollocatedResidual: {p} rows for {unknowns} reduced unknowns; the "
                "least-squares problem needs at least as many rows"
            )
        free = np.asarray(scimba.device_get(data.free))
        if np.any(free[indices] == 0.0):
            raise ValueError("CollocatedResidual: a selected row is a Dirichlet DOF")
        out = self._new()
        self._fit_sample(data, indices, out)
        x = data.time_mass
        if x is None:
            x = data.basis.full_inner_product()
        rows = scimba.xp.asarray(indices)
        # A = S_P^T X Phi (p, n): the time derivative of the collocated residual.
        out.time_maps = scimba.xp.take(x.apply(data.phi), rows, axis=0)
        if self.row_weights == "diagonal_mass":
            lumped = x.apply(scimba.xp.ones(int(data.phi.shape[0])))
            out.weight = 1.0 / scimba.xp.take(lumped, rows)
        else:
            out.weight = scimba.xp.ones(p)
        out.indices = indices
        out.n_reduced = n
        out.n_magic = p
        out.n_modes = 0
        out._fitted = True
        return out

    # -- online ---------------------------------------------------------------
    def galerkin(self, problem: Any, mu: Any, a: Any = None) -> tuple:
        """Refused: collocation is a least-squares projection.

        Args:
            problem: Unused.
            mu: Unused.
            a: Unused.

        Returns:
            Nothing (raises).

        Raises:
            ValueError: Always.
        """
        raise ValueError(
            "CollocatedResidual is least squares (projection='lspg'); Galerkin: "
            "ResidualDEIM or EmpiricalQuadrature"
        )

    def lspg(self, problem: Any, mu: Any, a: Any) -> tuple:
        """Gauss-Newton system of ``min_a R_P^T W R_P``.

        Args:
            problem: The ``ParametricProblem``.
            mu: The parameter.
            a: ``(n,)``.

        Returns:
            ``(J_P^T W R_P, J_P^T W J_P)``.
        """
        r_p, j_p = self.magic_residual(problem, mu, a)
        w_j = self.weight[:, None] * j_p
        return w_j.T @ r_p, j_p.T @ w_j

    def lspg_time(self, problem: Any, mu: Any, z: Any, d: Any, dt: Any) -> tuple:
        """Gauss-Newton system of the collocated time residual ``A d / dt + R_P``.

        Args:
            problem: The ``ParametricProblem``.
            mu: The parameter (with the time of the step).
            z: ``(n,)``, the iterate.
            d: ``(n,)``, ``z - z_n``.
            dt: The time step.

        Returns:
            ``(gradient (n,), matrix (n, n))``.
        """
        r_p, j_p = self.magic_residual(problem, mu, z)
        res = self.time_maps @ d / dt + r_p
        jac = self.time_maps / dt + j_p
        w_j = self.weight[:, None] * jac
        return w_j.T @ res, jac.T @ w_j

    def residual_norm_squared(self, problem: Any, mu: Any, a: Any) -> Any:
        """``R_P^T W R_P``.

        Args:
            problem: The ``ParametricProblem``.
            mu: The parameter.
            a: ``(n,)``.

        Returns:
            A scalar.
        """
        r_p, _ = self.magic_residual(problem, mu, a)
        return r_p @ (self.weight * r_p)

    def report(self) -> dict:
        """The rows, the entities per kind, the closure size, the online cost.

        Returns:
            A dict.
        """
        per_kind: dict = {}
        for group, picks in zip(self.groups, self.entities):
            per_kind[group.kind] = per_kind.get(group.kind, 0) + int(picks.size)
        programs = self.n_entity_programs()
        return {
            "hyper_reduction": "collocation",
            "points": self.points.describe(),
            "n_points": self.n_magic,
            "row_weights": self.row_weights or "identity",
            "entities": per_kind,
            "entity_programs": programs,
            "closure_cells": self.plan.n_cells,
            "online_cost": (
                f"independent of N: {self.n_magic} rows, {programs} entities"
            ),
        }

    def uses_sample(self, sample: Any) -> bool:
        """Whether the fitted rows and plan are those of ``sample``.

        Args:
            sample: A :class:`~scimba_jax.rom.hyperreduction.points.CollocationSample`.

        Returns:
            True when the rows and the plan's cells match.
        """
        return bool(
            np.array_equal(np.asarray(self.indices), sample.indices)
            and np.array_equal(self.plan.cells, sample.plan.cells)
        )
