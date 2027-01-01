"""Pseudo-time marching to a steady state, with a local time step per cell.

Forward Euler on :meth:`FiniteVolumeScheme.spatial_rhs` with
``dt_K = cfl * sqrt(|K|) / (dim * S_K)``, ``S_K`` the max wave speed in ``K``.
"""

from __future__ import annotations

import functools
from typing import Any, Callable

import numpy as np

import scimba


def local_time_steps(
    scheme: Any, dofsl: scimba.xp.ndarray, wave_speed: Callable, cfl: float
) -> scimba.xp.ndarray:
    """``cfl sqrt(|K|) / (dim S_K)`` for every cell.

    Args:
        scheme: The spatial :class:`FiniteVolumeScheme`.
        dofsl: Cell states, shape ``(n_cells, n_variables)``.
        wave_speed: ``w -> S`` on one state, the largest signal speed.
        cfl: The Courant number.

    Returns:
        One step per cell, shape ``(n_cells,)``.
    """
    mesh = scheme.variables.mesh
    sizes = scimba.xp.sqrt(mesh.cell_measures())
    speeds = scimba.vmap(wave_speed)(dofsl)
    return cfl * sizes / (mesh.dim * speeds)


def _density_residual(scheme: Any, state: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """RMS of the density rate, ``||rhs_rho||_2 / sqrt(n_cells)``."""
    rhs = scheme.spatial_rhs(state)
    return scimba.xp.sqrt(scimba.xp.mean(rhs[:, 0] ** 2))


_density_residual_compiled = scimba.jit(_density_residual)


@functools.partial(scimba.jit, static_argnames=("wave_speed", "n_steps"))
def _march_chunk(
    scheme: Any, state: Any, cfl: Any, wave_speed: Callable, n_steps: int
) -> Any:
    """``n_steps`` forward Euler steps with local time steps, one program."""

    def body(current, _):
        steps = local_time_steps(scheme, current, wave_speed, cfl)
        return current + steps[:, None] * scheme.spatial_rhs(current), None

    return scimba.lax.scan(body, state, None, length=n_steps)[0]


def march_to_steady_state(
    scheme: Any,
    dofsl: scimba.xp.ndarray,
    wave_speed: Callable,
    cfl: float = 0.8,
    n_steps: int = 10000,
    report_every: int = 500,
    tolerance: float = 1e-8,
    verbose: bool = True,
) -> tuple[scimba.xp.ndarray, np.ndarray]:
    """Forward Euler in pseudo-time with local steps, until the residual stalls.

    Stops once the density residual drops below ``tolerance`` times its initial
    value, checked every ``report_every`` steps.

    Args:
        scheme: The spatial :class:`FiniteVolumeScheme`.
        dofsl: Initial cell states.
        wave_speed: ``w -> S`` on one state, the largest signal speed.
        cfl: The Courant number of the local step.
        n_steps: Maximum number of pseudo-time steps.
        report_every: Steps per compiled chunk, and between two residual
            checks.
        tolerance: Relative drop of the residual that counts as converged.
        verbose: Print the residual at every check.

    Returns:
        The converged states and the residual history, one entry per check
        (``(step, residual)`` rows).

    Raises:
        FloatingPointError: If the residual stops being finite.
    """

    # Module-level programs, the scheme an argument: a second march (or one
    # on an identical scheme) compiles nothing.
    def chunk(state):
        return _march_chunk(scheme, state, cfl, wave_speed, report_every)

    initial = float(_density_residual_compiled(scheme, dofsl))
    history = [(0, initial)]
    if verbose:
        print(f"  step {0:>7d}  residual {initial:.3e}")
    for start in range(0, n_steps, report_every):
        dofsl = chunk(dofsl)
        current = float(_density_residual_compiled(scheme, dofsl))
        history.append((start + report_every, current))
        if verbose:
            print(
                f"  step {start + report_every:>7d}  residual {current:.3e}"
                f"  ({current / initial:.1e} of initial)"
            )
        if not np.isfinite(current):
            raise FloatingPointError("the pseudo-time march diverged")
        if current < tolerance * initial:
            break
    return dofsl, np.array(history)
