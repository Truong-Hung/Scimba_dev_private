"""Bessel functions of order zero in JAX: ``J0``, ``Y0`` and ``H0^(1) = J0 + i Y0``.

Rational approximations of Numerical Recipes (``bessj0``/``bessy0``),
differentiable.
"""

from __future__ import annotations

import scimba

_P = (1.0, -0.1098628627e-2, 0.2734510407e-4, -0.2073370639e-5, 0.2093887211e-6)
_Q = (
    -0.1562499995e-1,
    0.1430488765e-3,
    -0.6911147651e-5,
    0.7621095161e-6,
    -0.934935152e-7,
)
_J0_NUM = (
    57568490574.0,
    -13362590354.0,
    651619640.7,
    -11214424.18,
    77392.33017,
    -184.9052456,
)
_J0_DEN = (57568490411.0, 1029532985.0, 9494680.718, 59272.64853, 267.8532712, 1.0)
_Y0_NUM = (
    -2957821389.0,
    7062834065.0,
    -512359803.6,
    10879881.29,
    -86327.92757,
    228.4622733,
)
_Y0_DEN = (40076544269.0, 745249964.8, 7189466.438, 47447.26470, 226.1030244, 1.0)
_TWO_OVER_PI = 0.636619772
_QUARTER_PI = 0.785398164


def _poly(coefficients: tuple[float, ...], y: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """``sum_i c_i y^i`` by Horner."""
    assert len(coefficients)
    out = coefficients[-1]
    for c in reversed(coefficients[:-1]):
        out = out * y + c
    return out


def _asymptotic(x: scimba.xp.ndarray) -> tuple[scimba.xp.ndarray, ...]:
    """The large-``x`` amplitude, phase and corrections, at ``max(x, 8)``."""
    ax = scimba.xp.maximum(x, 8.0)  # the branch stays finite where it is not used
    z = 8.0 / ax
    return (
        scimba.xp.sqrt(_TWO_OVER_PI / ax),
        ax - _QUARTER_PI,
        _poly(_P, z * z),
        z * _poly(_Q, z * z),
    )


def j0(x: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """``J0(x)``, ``x >= 0``.

    Args:
        x: The argument.

    Returns:
        ``J0(x)``.
    """
    y = x * x
    small = _poly(_J0_NUM, y) / _poly(_J0_DEN, y)
    amplitude, phase, p, zq = _asymptotic(x)
    large = amplitude * (scimba.xp.cos(phase) * p - scimba.xp.sin(phase) * zq)
    return scimba.xp.where(x < 8.0, small, large)


def y0(x: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """``Y0(x)``, ``x > 0`` (logarithmic at 0).

    Args:
        x: The argument.

    Returns:
        ``Y0(x)``.
    """
    xs = scimba.xp.maximum(x, 1e-300)
    y = xs * xs
    small = _poly(_Y0_NUM, y) / _poly(_Y0_DEN, y) + _TWO_OVER_PI * j0(
        xs
    ) * scimba.xp.log(xs)
    amplitude, phase, p, zq = _asymptotic(xs)
    large = amplitude * (scimba.xp.sin(phase) * p + scimba.xp.cos(phase) * zq)
    return scimba.xp.where(xs < 8.0, small, large)


def hankel1_0(x: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """``H0^(1)(x) = J0(x) + i Y0(x)``, ``x > 0``, complex.

    Args:
        x: The argument.

    Returns:
        ``H0^(1)(x)``.
    """
    return j0(x) + 1j * y0(x)
