"""Nonnegative least squares with a bounded support (Lawson-Hanson, traceable).

``min ||A x - b||_2`` subject to ``x >= 0`` and at most ``max_nonzeros``
nonzero entries. The active-set method of Lawson and Hanson (Solving Least
Squares Problems, 1974, chapter 23) grows the support one column at a time
(the largest entry of the negative gradient ``A^T (b - A x)``), solves the
least-squares problem on the support, and steps back towards the previous
iterate when an entry would turn negative. The support is held in
``max_nonzeros`` slots, so every shape is static and the loop is a
``while_loop``: it runs under ``jit`` and ``vmap``. It stops when the
relative residual reaches ``tol``, when the slots are full, when no column
decreases the residual, or after ``max_iter`` outer steps. A column that the
least-squares solve drops as soon as it is added (round-off on nearly
dependent columns) is not tried again: without it the loop picks it forever.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import scimba


class NNLSResult(NamedTuple):
    """What :func:`nnls` returns.

    Args:
        x: ``(n,)`` the nonnegative solution (at most ``max_nonzeros`` nonzero).
        support: ``(max_nonzeros,)`` the column of each slot (``-1`` if empty).
        residual: ``||A x - b|| / ||b||``.
        n_iter: Outer iterations performed.
    """

    x: Any
    support: Any
    residual: Any
    n_iter: Any


def _slot_solve(a: Any, b: Any, slots: Any, active: Any) -> Any:
    """The least-squares solution on the active slots (zero on the others)."""
    a_p = scimba.xp.take(a, scimba.xp.maximum(slots, 0), axis=1) * active[None, :]
    z, *_ = scimba.xp.linalg.lstsq(a_p, b)
    return scimba.xp.where(active, z, 0.0)


def nnls(
    a: Any,
    b: Any,
    max_nonzeros: int | None = None,
    tol: float = 0.0,
    max_iter: int | None = None,
) -> NNLSResult:
    """Nonnegative least squares, at most ``max_nonzeros`` nonzero entries.

    Args:
        a: ``(rows, n)``.
        b: ``(rows,)``.
        max_nonzeros: Size of the support (static); ``n`` if None.
        tol: Relative residual ``||A x - b|| / ||b||`` at which to stop.
        max_iter: Cap on the outer iterations (static); ``3 max_nonzeros``
            if None.

    Returns:
        The :class:`NNLSResult`.
    """
    n = int(a.shape[1])
    m = n if max_nonzeros is None else min(int(max_nonzeros), n)
    max_iter = 3 * m if max_iter is None else int(max_iter)
    b_norm = scimba.xp.maximum(scimba.xp.linalg.norm(b), 1e-300)
    # Only a positive gradient entry decreases the residual. A floor relative
    # to ||A^T b|| stopped measured ECSW fits at 2e-7 (columns with a fast
    # decaying spectrum have small gradients long before the residual is);
    # the ban below handles the round-off cases instead.
    floor = 0.0

    def full(slots, active, xs):
        out = scimba.xp.zeros(n, dtype=a.dtype)
        return scimba.at(out)[scimba.xp.maximum(slots, 0)].add(
            scimba.xp.where(active, xs, 0.0)
        )

    def residual_of(slots, active, xs):
        return b - a @ full(slots, active, xs)

    def inner(carry):
        # Lawson-Hanson's inner loop: solve on the support; while an entry is
        # not positive, step back to the boundary and drop it.
        slots, active, xs, _, count = carry
        z = _slot_solve(a, b, slots, active)
        bad = active & (z <= 0.0)
        ratio = scimba.xp.where(bad, xs / scimba.xp.maximum(xs - z, 1e-300), 1.0)
        alpha = scimba.xp.minimum(scimba.xp.min(ratio), 1.0)
        stepped = xs + alpha * (z - xs)
        any_bad = scimba.xp.any(bad)
        xs = scimba.xp.where(any_bad, stepped, z)
        keep = active & ~(any_bad & (xs <= 1e-14 * scimba.xp.max(scimba.xp.abs(xs))))
        keep = keep & ~(any_bad & bad & (ratio <= alpha))
        xs = scimba.xp.where(keep, xs, 0.0)
        slots = scimba.xp.where(keep, slots, -1)
        return slots, keep, xs, any_bad, count + 1

    def outer_cond(state):
        return (~state[5]) & (state[3] < max_iter)

    def outer(state):
        slots, active, xs, it, banned, _ = state
        r = residual_of(slots, active, xs)
        w = a.T @ r
        taken = scimba.at(scimba.xp.zeros(n, dtype=bool))[
            scimba.xp.maximum(slots, 0)
        ].max(active)
        w = scimba.xp.where(taken | banned, -scimba.xp.inf, w)
        j = scimba.xp.argmax(w)
        full_slots = scimba.xp.all(active)
        converged = scimba.xp.linalg.norm(r) <= tol * b_norm
        stop = full_slots | converged | (w[j] <= floor)
        free = scimba.xp.argmin(active)  # the first empty slot
        slots_new = scimba.at(slots)[free].set(j)
        active_new = scimba.at(active)[free].set(True)
        xs_new = scimba.at(xs)[free].set(0.0)
        carry = (slots_new, active_new, xs_new, scimba.xp.asarray(True), 0)
        slots_new, active_new, xs_new, _, _ = scimba.while_loop(
            lambda c: c[3] & (c[4] < m + 1), inner, carry, max_iter=m + 1
        )
        # A column dropped by the very solve that added it (round-off on
        # nearly dependent columns) would be picked again at once: banned.
        dropped = ~stop & ~scimba.xp.any(active_new & (slots_new == j))
        banned = scimba.at(banned)[j].set(banned[j] | dropped)
        slots = scimba.xp.where(stop, slots, slots_new)
        active = scimba.xp.where(stop, active, active_new)
        xs = scimba.xp.where(stop, xs, xs_new)
        return slots, active, xs, it + scimba.xp.where(stop, 0, 1), banned, stop

    init = (
        -scimba.xp.ones(m, dtype=int),
        scimba.xp.zeros(m, dtype=bool),
        scimba.xp.zeros(m, dtype=a.dtype),
        scimba.xp.asarray(0),
        scimba.xp.zeros(n, dtype=bool),
        scimba.xp.asarray(False),
    )
    slots, active, xs, it, _, _ = scimba.while_loop(
        outer_cond, outer, init, max_iter=max_iter
    )
    x = full(slots, active, xs)
    residual = scimba.xp.linalg.norm(a @ x - b) / b_norm
    return NNLSResult(x, scimba.xp.where(active, slots, -1), residual, it)
