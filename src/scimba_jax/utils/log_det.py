"""``log det`` of the Jacobian of a map, exact or with a barrier against folds.

One function for every map whose Jacobian enters a density or a volume, such
as a density flow trained by likelihood (``densityflow_approximation_spaces``).
Design and measurements: NOTES.md, "log_det".
"""

from __future__ import annotations

import scimba
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE


def determinant(jac: NDARRAY_TYPE) -> NDARRAY_TYPE:
    """``det jac``, closed form for ``m <= 2`` (a batched LU of tiny matrices costs).

    Args:
        jac: ``(m, m)``.

    Returns:
        A scalar.
    """
    m = jac.shape[0]
    if m == 1:
        return jac[0, 0]
    if m == 2:
        return jac[0, 0] * jac[1, 1] - jac[0, 1] * jac[1, 0]
    sign, logabs = scimba.xp.linalg.slogdet(jac)
    return sign * scimba.xp.exp(logabs)


def log_det(
    jac: NDARRAY_TYPE, floor: float | None = None, cap: float = 40.0
) -> NDARRAY_TYPE:
    """``log |det jac|``, or ``log det jac`` with a barrier against folds.

    ``floor=None``: ``log |det|``, the exact law of a map known to be a
    diffeomorphism (a flow step; a strong contraction, ``det < 0.1``, is
    legitimate there). With ``floor``: ``det`` itself, continued LINEARLY
    below ``floor`` (slope ``1 / floor``, ``C^1``) and bounded at ``-cap`` --
    for a TRAINED map, which can fold and must be pushed back to ``det > 0``
    (``log |det|`` rewards a fold, a clamp has a zero gradient below its
    floor, an unbounded barrier gives ``f e^{5000}``; NOTES.md).

    Args:
        jac: ``(m, m)``.
        floor: the determinant below which the log is continued linearly;
            None for the exact ``log |det|``.
        cap: the largest cost of a fold, ``-log det <= cap`` (barrier only).

    Returns:
        A scalar.
    """
    det = determinant(jac)
    if floor is None:
        return scimba.xp.log(scimba.xp.abs(det))
    barrier = scimba.xp.log(floor) + (det - floor) / floor
    return scimba.xp.where(
        det > floor,
        scimba.xp.log(scimba.xp.maximum(det, floor)),
        scimba.xp.maximum(barrier, -cap),
    )


__all__ = ["determinant", "log_det"]
