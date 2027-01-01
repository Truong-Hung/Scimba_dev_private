"""Cardinal B-splines: the shapes of a particle code."""

from __future__ import annotations

import scimba
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE


def cardinal_bspline(u: NDARRAY_TYPE, order: int) -> NDARRAY_TYPE:
    """The centred cardinal B-spline of a given order, unit integral.

    ``order + 1`` boxes convolved together: 0 is the box, 1 the hat, 2 the
    quadratic and 3 the cubic spline -- the shapes of a particle code.
    Piecewise polynomials written with ``where``, no exponent under ``vmap``.
    The repeated factors ``1.5 - a`` and ``2 - a`` are computed once (two
    passes fewer over the ``n_points x n_particles`` offsets of a deposition
    in eager torch, the same bits on both backends). ``a * a`` is not shared:
    measured, XLA then contracts the cubic into other fused multiply-adds and
    the JAX energies move in the last bits.

    Args:
        u: the scaled distance, any shape.
        order: 0, 1, 2 or 3.

    Returns:
        The spline at ``u``, same shape.

    Raises:
        ValueError: for an order that is not 0, 1, 2 or 3.
    """
    a = scimba.xp.abs(u)
    if order == 0:
        return scimba.xp.where(a < 0.5, 1.0, 0.0)
    if order == 1:
        return scimba.xp.maximum(1.0 - a, 0.0)
    if order == 2:
        inner = 0.75 - a * a
        t = 1.5 - a
        outer = 0.5 * t * t
        return scimba.xp.where(a <= 0.5, inner, scimba.xp.where(a <= 1.5, outer, 0.0))
    if order == 3:
        inner = 2.0 / 3.0 - a * a + 0.5 * a * a * a
        t = 2.0 - a
        outer = t * t * t / 6.0
        return scimba.xp.where(a <= 1.0, inner, scimba.xp.where(a <= 2.0, outer, 0.0))
    raise ValueError(f"B-spline order must be 0, 1, 2 or 3, got {order}")
