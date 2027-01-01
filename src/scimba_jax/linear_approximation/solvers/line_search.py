"""Line searches for a Newton step, on the merit ``0.5*||F(u + alpha d)||^2``.

``"logarithmic_grid"`` is ``vmap``-able (fixed candidates); ``"armijo"``
backtracks. The default is ``"none"``.
"""

from __future__ import annotations

from collections.abc import Callable

import scimba

#: Candidate steps of the grid search, from a full step down.
GRID_STEPS = scimba.xp.array([1.0, 0.5, 0.25, 0.1, 0.05, 0.01])

#: Armijo sufficient-decrease constant.
ARMIJO_C1 = 1e-4
#: Armijo backtracking factor.
ARMIJO_SHRINK = 0.5
#: Armijo backtracking cap.
ARMIJO_MAX_STEPS = 20

LINE_SEARCHES = ("none", "logarithmic_grid", "armijo")


def apply_line_search(
    kind: str,
    residual_fn: Callable[[scimba.xp.ndarray], scimba.xp.ndarray],
    dofsl_flat: scimba.xp.ndarray,
    f_k: scimba.xp.ndarray,
    delta: scimba.xp.ndarray,
) -> tuple[scimba.xp.ndarray, scimba.xp.ndarray]:
    """Take the step ``alpha * delta``, with ``alpha`` chosen by ``kind``.

    Args:
        kind: One of :data:`LINE_SEARCHES`.
        residual_fn: ``dofsl_flat -> F``, flat in and out.
        dofsl_flat: Current iterate, flat.
        f_k: ``F`` at the current iterate, flat.
        delta: The step the linear solve produced, flat.

    Returns:
        ``(dofsl_new, f_new)``: the new iterate and its residual.

    Raises:
        ValueError: On an unknown strategy name.
    """
    if kind == "none":
        dofsl_new = dofsl_flat + delta
        return dofsl_new, residual_fn(dofsl_new)
    if kind == "logarithmic_grid":
        return _grid(residual_fn, dofsl_flat, f_k, delta)
    if kind == "armijo":
        return _armijo(residual_fn, dofsl_flat, f_k, delta)
    raise ValueError(f"Unknown line search '{kind}'. Expected one of {LINE_SEARCHES}.")


def _grid(
    residual_fn: Callable[[scimba.xp.ndarray], scimba.xp.ndarray],
    dofsl_flat: scimba.xp.ndarray,
    f_k: scimba.xp.ndarray,
    delta: scimba.xp.ndarray,
) -> tuple[scimba.xp.ndarray, scimba.xp.ndarray]:
    """Evaluate a fixed set of steps and keep the largest acceptable one."""
    phi_0 = 0.5 * scimba.xp.dot(f_k, f_k)
    candidates = scimba.vmap(lambda a: residual_fn(dofsl_flat + a * delta))(GRID_STEPS)
    phi = 0.5 * scimba.vmap(lambda f: scimba.xp.dot(f, f))(candidates)

    acceptable = scimba.xp.isfinite(phi) & (
        phi <= phi_0 * (1.0 - 2.0 * ARMIJO_C1 * GRID_STEPS)
    )
    # GRID_STEPS is decreasing, so the first acceptable entry is the largest
    # step; fall back on the shortest one when nothing passes.
    idx = scimba.xp.argmax(acceptable)
    idx = scimba.xp.where(
        scimba.xp.any(acceptable), idx, scimba.xp.size(GRID_STEPS) - 1
    )
    return dofsl_flat + GRID_STEPS[idx] * delta, candidates[idx]


def _armijo(
    residual_fn: Callable[[scimba.xp.ndarray], scimba.xp.ndarray],
    dofsl_flat: scimba.xp.ndarray,
    f_k: scimba.xp.ndarray,
    delta: scimba.xp.ndarray,
) -> tuple[scimba.xp.ndarray, scimba.xp.ndarray]:
    """Backtrack until the step gives a sufficient decrease of ``0.5*||F||^2``."""
    phi_0 = 0.5 * scimba.xp.dot(f_k, f_k)

    def phi(alpha):
        f_new = residual_fn(dofsl_flat + alpha * delta)
        return 0.5 * scimba.xp.dot(f_new, f_new), f_new

    def cond(state):
        alpha, phi_a, _, k = state
        insufficient = phi_a > phi_0 * (1.0 - 2.0 * ARMIJO_C1 * alpha)
        return insufficient & (k < ARMIJO_MAX_STEPS)

    def body(state):
        alpha, _, _, k = state
        alpha_new = alpha * ARMIJO_SHRINK
        phi_a, f_new = phi(alpha_new)
        return alpha_new, phi_a, f_new, k + 1

    phi_1, f_1 = phi(1.0)
    alpha, _, f_new, _ = scimba.lax.while_loop(
        cond, body, (scimba.xp.asarray(1.0), phi_1, f_1, scimba.xp.zeros((), dtype=int))
    )
    return dofsl_flat + alpha * delta, f_new
