"""What every problem of the benchmark shares: integrators, time step, one row.

The time step is the former examples' explicit CFL rule,
``dt = 0.2 h / ((2 p + 1) speed_scale)``, ``nt = round(T / dt)``. The implicit
rows (``dirk45``) take the rule of the former
``1d_shallow_water_bases_and_integrators.py``: a step ten times larger,
snapped to ``T``. That file also snapped its RK4 step to ``T``
(``dt = T / nt``) where the other files kept ``dt`` and let ``nt dt`` land
near ``T``; ``snap_dt`` keeps each file's choice.
"""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np

import scimba
from scimba_jax.linear_approximation.galerkin.dg.enriched_approach.well_balanced_enrichment import (  # noqa: E501
    solve,
)
from scimba_jax.time_discrete.butcher_tableau import (
    build_dirk_4_5_tableau,
    build_rk4_tableau,
)

#: name -> (tableau builder, Krylov method of the stage solves, dt factor).
#: The explicit stages are a mass solve alone (SPD: CG, ``"lax"``); an implicit
#: stage couples the mass to ``a_ii dt`` times a non-symmetric Jacobian.
INTEGRATORS: dict[str, tuple[Callable, str, float]] = {
    "rk4": (build_rk4_tableau, "lax", 1.0),
    "dirk45": (build_dirk_4_5_tableau, "bicgstab", 10.0),
}

CATEGORIES = (
    "no_prior",
    "with_prior_additive",
    "with_prior_multiplicative",
    "with_prior_mixed",
)
PRIOR_FITS = ("pinn", "exact")
BASES = ("taylor", "lagrange")

NAN = float("nan")


def time_grid(
    h: float,
    order: int,
    speed_scale: float,
    t_final: float,
    integrator: str,
    snap_dt: bool,
) -> tuple[float, int]:
    """``(dt, nt)`` of a row (see the module docstring).

    Args:
        h: The (smallest) cell size.
        order: The polynomial degree.
        speed_scale: A bound on the wave speeds.
        t_final: The final time.
        integrator: A key of :data:`INTEGRATORS`.
        snap_dt: Whether an explicit step is snapped to ``t_final / nt``.

    Returns:
        The time step and the number of steps.
    """
    dt = 0.2 * h / ((2 * order + 1) * speed_scale)
    factor = INTEGRATORS[integrator][2]
    if integrator == "rk4" and not snap_dt:
        return dt, round(t_final / dt)
    nt = round(t_final / (dt * factor))
    return t_final / nt, nt


def tableau_and_krylov(integrator: str):
    """The Butcher tableau and the Krylov method of an integrator."""
    build, krylov, _ = INTEGRATORS[integrator]
    return build(), krylov


def timed_solve(scheme, initial_condition: Callable, nt: int):
    """``(dofsl_init, dofsl_final, seconds)``: projection + ``nt`` steps.

    The time includes the compilation: every row builds its own scheme.
    """
    start = time.perf_counter()
    dofsl_init, dofsl_final = solve(scheme, initial_condition, nt)
    return dofsl_init, dofsl_final, time.perf_counter() - start


def timed_batch(solve_batch: Callable, mu_batch: scimba.xp.ndarray):
    """Run a ``scimba.vmap``-ed batch of solves; ``(outputs, seconds)``."""
    start = time.perf_counter()
    out = solve_batch(mu_batch)
    scimba.block_until_ready(out)
    return out, time.perf_counter() - start


def row(
    error: float,
    error_init: float = NAN,
    error_q: float = NAN,
    rate: float = NAN,
    solve_time: float = NAN,
    prior_train_time: float = 0.0,
    n_dofs: int = 0,
    nt: int = 0,
    n_runs: int = 1,
) -> dict:
    """One benchmark row, with the names ``Objective.evaluate_result`` takes."""
    return dict(
        error=float(error),
        error_init=float(error_init),
        error_q=float(error_q),
        rate=float(rate),
        solve_time=float(solve_time),
        prior_train_time=float(prior_train_time),
        n_dofs=int(n_dofs),
        nt=int(nt),
        n_runs=int(n_runs),
    )


def observed_rate(hs, errors) -> float:
    """Least-squares log-log slope of ``errors`` against ``hs``."""
    return float(np.polyfit(np.log(hs), np.log(errors), 1)[0])
