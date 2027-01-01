"""Natural-parameter continuation: solve ``F(u, mu) = 0`` along ``mu``, step adapted.

The solve at one ``mu`` is the caller's (any scheme, any strategy); this
module only chooses the next ``mu``, predicts the start and backs off on
failure. Reasons and measurements are in NOTES.md.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Callable

import numpy as np

import scimba
from scimba_jax.linear_approximation.solvers.base import SolveReport

SolveAt = Callable[[float, Any], tuple[Any, SolveReport]]


@dataclasses.dataclass
class ContinuationPath:
    """The converged points of a continuation, in order.

    Attributes:
        mu: The parameter values reached.
        dofsl: The solution at each of them.
        reports: The solve report at each of them.
        refused: The reports of the refused solves (their cost counts too).
        stopped: ``"end"`` when ``mu_end`` was reached, ``"min_step"`` when
            the step fell below ``min_step`` (a fold, or a too hard problem).
    """

    mu: list[float] = dataclasses.field(default_factory=list)
    dofsl: list[Any] = dataclasses.field(default_factory=list)
    reports: list[SolveReport] = dataclasses.field(default_factory=list)
    refused: list[SolveReport] = dataclasses.field(default_factory=list)
    stopped: str = ""

    @property
    def rejected(self) -> int:
        """Number of refused steps."""
        return len(self.refused)

    def total(self, field: str = "n_iter") -> int:
        """A report field summed over every solve, the refused ones included."""
        return sum(int(getattr(r, field)) for r in self.reports + self.refused)

    def at(self, mu: float) -> Any:
        """The solution reached at ``mu`` (one of the ``stops``)."""
        return self.dofsl[int(np.argmin(np.abs(np.asarray(self.mu) - mu)))]


def _accepted(dofsl: Any, report: SolveReport) -> bool:
    if not bool(report.converged):
        return False
    leaves = scimba.tree_util.tree_leaves(dofsl)
    return all(bool(scimba.xp.all(scimba.xp.isfinite(leaf))) for leaf in leaves)


def natural_continuation(
    solve_at: SolveAt,
    mu_start: float,
    mu_end: float,
    dofsl_init: Any = None,
    *,
    step: float,
    min_step: float | None = None,
    max_step: float | None = None,
    stops: tuple[float, ...] = (),
    target_iters: int = 4,
    predictor: str = "secant",
) -> ContinuationPath:
    """Follow the solution from ``mu_start`` to ``mu_end`` (either direction).

    Each step predicts the start, calls ``solve_at(mu, start)`` and keeps the
    result if it converged and is finite. The step doubles after a solve of at
    most ``target_iters / 2`` iterations, shrinks by 0.7 above
    ``target_iters``, and halves on a refused solve; the path ends at
    ``mu_end``, or earlier when the step falls below ``min_step``.

    Args:
        solve_at: ``(mu, dofsl_init) -> (dofsl, SolveReport)``; ``dofsl_init``
            is None at the first call when ``dofsl_init`` is.
        mu_start: First parameter value, solved from ``dofsl_init``.
        mu_end: Last parameter value.
        dofsl_init: Initial guess at ``mu_start``.
        step: First step length (positive).
        min_step: Smallest step before giving up (default ``step / 1024``).
        max_step: Largest step (default ``|mu_end - mu_start|``).
        stops: Values strictly between the ends to land on exactly.
        target_iters: Nonlinear iterations a step should take.
        predictor: ``"secant"`` (extrapolate the last two points) or
            ``"constant"`` (start from the last point).

    Returns:
        The path of converged points.

    Raises:
        RuntimeError: When the solve at ``mu_start`` does not converge.
        ValueError: On an unknown predictor or a non-positive step.
    """
    if predictor not in ("secant", "constant"):
        raise ValueError(f"predictor must be 'secant' or 'constant', not {predictor!r}")
    if step <= 0.0:
        raise ValueError("step must be positive")
    span = abs(mu_end - mu_start)
    direction = 1.0 if mu_end >= mu_start else -1.0
    min_step = step / 1024.0 if min_step is None else min_step
    max_step = span if max_step is None else max_step
    # the landing points, in the order they are met
    targets = sorted(
        (s for s in stops if 0.0 < direction * (s - mu_start) < span),
        key=lambda s: direction * (s - mu_start),
    ) + ([mu_end] if mu_end != mu_start else [])

    path = ContinuationPath()
    dofsl, report = solve_at(mu_start, dofsl_init)
    if not _accepted(dofsl, report):
        raise RuntimeError(
            f"continuation: no solution at the start mu = {mu_start} "
            f"(||F|| = {float(report.residual):.2e})"
        )
    path.mu.append(float(mu_start))
    path.dofsl.append(dofsl)
    path.reports.append(report)

    h = min(step, max_step)
    while targets:
        mu = path.mu[-1]
        target = targets[0]
        h_try = min(h, abs(target - mu))
        mu_new = target if h_try >= abs(target - mu) else mu + direction * h_try
        start = path.dofsl[-1]
        if predictor == "secant" and len(path.mu) > 1:
            slope = (mu_new - mu) / (mu - path.mu[-2])
            start = scimba.tree_util.tree_map(
                lambda a, b: a + slope * (a - b), path.dofsl[-1], path.dofsl[-2]
            )
        dofsl, report = solve_at(mu_new, start)
        if not _accepted(dofsl, report):
            path.refused.append(report)
            h = h_try / 2.0
            if h < min_step:
                path.stopped = "min_step"
                return path
            continue
        path.mu.append(float(mu_new))
        path.dofsl.append(dofsl)
        path.reports.append(report)
        # a step shortened to land on a stop says nothing against the longer one
        base = h if mu_new == target else h_try
        if mu_new == target:
            targets.pop(0)
        n_iter = int(report.n_iter)
        if 2 * n_iter <= target_iters:
            h = min(2.0 * base, max_step)
        elif n_iter > target_iters:
            h = max(0.7 * base, min_step)
        else:
            h = base
    path.stopped = "end"
    return path
