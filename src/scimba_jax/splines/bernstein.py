"""Bernstein polynomials on ``[0, 1]``: values, derivatives, changes of basis.

``B^p_k(s) = C(p, k) s^k (1 - s)^(p - k)``, ``k = 0..p``. Every polynomial
piece of a spline is written in this basis (Bezier extraction,
:mod:`~scimba_jax.splines.extraction`); Hermite-Bezier elements combine them
(``basis/hermite_bezier.py``); the Bernstein coefficients of ``det J`` bound
it (``meshes/cell_maps.py``).

Two evaluations, kept apart on purpose:

- :func:`bernstein` (``scimba.xp``, traced): powers by repeated
  multiplication, no ``x ** k`` under ``vmap``.
- :func:`bernstein_rows` (host ``numpy``): ``x ** k``. A scalar is evaluated
  in scalar arithmetic and an array in array arithmetic; the two differ in
  the last bit for some degrees (numpy's array power is not the C ``pow``),
  and the cached extraction rows are built from the scalar one.
"""

from __future__ import annotations

import functools
import math
from typing import Any

import numpy as np

import scimba


def bernstein_terms(t: Any, degree: int) -> list:
    """The ``p + 1`` Bernstein polynomials at ``t`` as a list (``scimba.xp``).

    Args:
        t: Points of ``[0, 1]``, any shape.
        degree: Degree ``p``.

    Returns:
        ``[B^p_0(t), ..., B^p_p(t)]``, each of ``t``'s shape.
    """
    powers_t = [scimba.xp.ones_like(t)]
    powers_1t = [scimba.xp.ones_like(t)]
    one_minus = 1.0 - t
    for _ in range(degree):
        powers_t.append(powers_t[-1] * t)
        powers_1t.append(powers_1t[-1] * one_minus)
    return [
        math.comb(degree, k) * powers_t[k] * powers_1t[degree - k]
        for k in range(degree + 1)
    ]


def bernstein(t: Any, degree: int) -> Any:
    """The Bernstein polynomials of degree ``p`` at ``t``, stacked last (``scimba.xp``).

    Args:
        t: Points of ``[0, 1]``, any shape.
        degree: Degree ``p``.

    Returns:
        ``t.shape + (p + 1,)``.
    """
    return scimba.xp.stack(bernstein_terms(t, degree), axis=-1)


def bernstein_rows(degree: int, t: Any, derivative: int = 0) -> np.ndarray:
    """The Bernstein polynomials (or their first derivative) at ``t`` (``numpy``).

    Args:
        degree: Degree ``p``.
        t: A scalar, or ``(m,)`` points of ``[0, 1]``.
        derivative: 0 for the values, 1 for the first derivative.

    Returns:
        ``(p + 1,)`` for a scalar ``t``, else ``(m, p + 1)``.
    """
    if np.ndim(t) == 0:
        t = np.asarray(t, dtype=float)[()]  # a numpy scalar: scalar arithmetic
    else:
        t = np.asarray(t, dtype=float)

    def b(n, k):
        if k < 0 or k > n:
            return np.zeros_like(t)
        return math.comb(n, k) * t**k * (1.0 - t) ** (n - k)

    if derivative == 0:
        return np.stack([b(degree, k) for k in range(degree + 1)], -1)
    return degree * np.stack(
        [b(degree - 1, k - 1) - b(degree - 1, k) for k in range(degree + 1)], -1
    )


def bernstein_to_monomial(degree: int) -> np.ndarray:
    """``(p + 1, p + 1)`` matrix ``M`` with ``B^p_k(s) = sum_j M[k, j] s^j``.

    Args:
        degree: Degree ``p``.

    Returns:
        The monomial coefficients (increasing powers) of each Bernstein
        polynomial.
    """
    p = int(degree)
    out = np.zeros((p + 1, p + 1))
    for k in range(p + 1):
        # B_k = C(p,k) s^k (1-s)^(p-k), expanded.
        for j in range(p - k + 1):
            out[k, k + j] = math.comb(p, k) * math.comb(p - k, j) * (-1.0) ** j
    return out


def chebyshev_points(n: int) -> np.ndarray:
    """``n`` Chebyshev points of ``[0, 1]`` (unisolvent and well conditioned).

    Args:
        n: Number of points.

    Returns:
        ``(1 - cos(pi (k + 1/2) / n)) / 2``, ``k = 0..n-1``, increasing.
    """
    return (1 - np.cos(np.pi * (np.arange(n) + 0.5) / n)) / 2


@functools.lru_cache(maxsize=32)
def bernstein_inverse(degree: int) -> tuple[np.ndarray, np.ndarray]:
    """Chebyshev samples of ``[0, 1]`` and the inverse Bernstein Vandermonde.

    The Bernstein coefficients of a degree-``p`` polynomial ``f`` are
    ``f(samples) @ inverse``. Cached, read-only.

    Args:
        degree: Degree ``p``.

    Returns:
        ``(samples (p + 1,), inverse (p + 1, p + 1))``.
    """
    samples = chebyshev_points(degree + 1)
    vandermonde = np.stack([bernstein_rows(degree, s) for s in samples], axis=1)
    inverse = np.linalg.inv(vandermonde)
    samples.setflags(write=False)
    inverse.setflags(write=False)
    return samples, inverse


def de_casteljau_halves(c: np.ndarray, axis: int = 0) -> tuple:
    """De Casteljau at 1/2 along ``axis``: the two halves' Bernstein coefficients.

    Args:
        c: Bernstein coefficients, the degree along ``axis``.
        axis: The direction cut in two.

    Returns:
        ``(left, right)`` coefficients on ``[0, 1/2]`` and ``[1/2, 1]``, each
        rescaled to ``[0, 1]``.
    """
    c = np.moveaxis(c, axis, 0)
    n = c.shape[0]
    rows = [c]
    for _ in range(n - 1):
        rows.append(0.5 * (rows[-1][:-1] + rows[-1][1:]))
    left = np.stack([r[0] for r in rows])
    right = np.stack([r[-1] for r in rows[::-1]])
    return np.moveaxis(left, 0, axis), np.moveaxis(right, 0, axis)


def degree_elevation_matrix(degree: int, times: int = 1) -> np.ndarray:
    """``(p + 1 + times, p + 1)``: Bernstein coefficients of degree ``p`` raised.

    ``c' = E c`` represents the same polynomial in the degree ``p + times``
    basis; one step is ``c'_i = i / (p + 1) c_(i-1) + (1 - i / (p + 1)) c_i``.

    Args:
        degree: Degree ``p``.
        times: How many degrees to add.

    Returns:
        The elevation matrix ``E``.
    """
    out = np.eye(int(degree) + 1)
    for q in range(int(degree), int(degree) + int(times)):
        step = np.zeros((q + 2, q + 1))
        i = np.arange(q + 2)
        a = i / (q + 1)
        step[i[1:], i[1:] - 1] = a[1:]
        step[i[:-1], i[:-1]] = 1.0 - a[:-1]
        out = step @ out
    return out
