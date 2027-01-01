"""Complete elliptic integrals of the first and second kind, in JAX.

Arithmetic-geometric mean with a fixed number of steps (Abramowitz & Stegun
17.6). The argument is the modulus ``k``; ``scipy.special.ellipk`` takes ``k^2``.
"""

from __future__ import annotations

import scimba
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE

#: AGM steps (fixed, no convergence test).
_AGM_STEPS = 10


def complete_elliptic_integrals(k: NDARRAY_TYPE) -> tuple[NDARRAY_TYPE, NDARRAY_TYPE]:
    """``(K(k), E(k))``, complete elliptic integrals of modulus ``k``.

    ``K(k) = int_0^{pi/2} dt / sqrt(1 - k^2 sin^2 t)`` and
    ``E(k) = int_0^{pi/2} sqrt(1 - k^2 sin^2 t) dt``. Both from one AGM
    sequence, elementwise on any shape.

    Args:
        k: Modulus, ``0 <= k < 1``. ``K`` diverges logarithmically at ``k = 1``.

    Returns:
        ``(K, E)``, each shaped like ``k``.
    """
    k = scimba.xp.asarray(k)
    a = scimba.xp.ones_like(k)
    b = scimba.xp.sqrt((1.0 - k) * (1.0 + k))  # k', without cancelling 1 - k^2
    # sum_n 2^(n-1) c_n^2, the n = 0 term being k^2 / 2.
    c_sum = 0.5 * k * k
    weight = 0.5
    for _ in range(_AGM_STEPS):
        c = 0.5 * (a - b)
        a, b = 0.5 * (a + b), scimba.xp.sqrt(a * b)
        weight = 2.0 * weight
        c_sum = c_sum + weight * c * c
    ellip_k = 0.5 * scimba.xp.pi / a
    return ellip_k, ellip_k * (1.0 - c_sum)
