"""Constant coefficients built once, so that two forms built alike stay equal.

A fresh ``lambda`` per form is a new object in the form's ``aux_data``: two
forms built identically then have different treedefs and never share a
compiled program. These factories return the same function for the same
arguments.
"""

import functools
from typing import Callable

import scimba


@functools.cache
def identity_matrix(dim: int) -> Callable:
    """``x -> I_dim``.

    Args:
        dim: The dimension.

    Returns:
        The coefficient function, one per ``dim``.
    """

    def coefficient(x: scimba.xp.ndarray) -> scimba.xp.ndarray:
        return scimba.xp.eye(dim)

    return coefficient


@functools.cache
def state_identity_matrix(dim: int) -> Callable:
    """``(x, u) -> I_dim``: the unit diffusion of a state-dependent form.

    What ``NLEllipticWeakForm(A=...)`` takes for a Laplacian (its ``A=None``
    is no diffusion, as for ``EllipticWeakForm``).

    Args:
        dim: The dimension.

    Returns:
        The coefficient function, one per ``dim``.
    """

    def coefficient(x: scimba.xp.ndarray, u: scimba.xp.ndarray) -> scimba.xp.ndarray:
        return scimba.xp.eye(dim)

    return coefficient


@functools.cache
def scaled_identity_matrix(dim: int, scale: float) -> Callable:
    """``x -> scale * I_dim``.

    Args:
        dim: The dimension.
        scale: The factor.

    Returns:
        The coefficient function, one per ``(dim, scale)``.
    """

    def coefficient(x: scimba.xp.ndarray) -> scimba.xp.ndarray:
        return scale * scimba.xp.eye(dim)

    return coefficient


@functools.cache
def zero_vector(dim: int) -> Callable:
    """``x -> 0`` in ``R^dim``.

    Args:
        dim: The dimension.

    Returns:
        The coefficient function, one per ``dim``.
    """

    def coefficient(x: scimba.xp.ndarray) -> scimba.xp.ndarray:
        return scimba.xp.zeros(dim)

    return coefficient


def zero_scalar(x: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """``x -> 0``, a scalar.

    Args:
        x: The point (unused).

    Returns:
        A scalar zero.
    """
    return scimba.xp.zeros(())


@functools.cache
def constant_array(values: tuple[float, ...]) -> Callable:
    """``x -> values`` as an array.

    Args:
        values: The constant values.

    Returns:
        The coefficient function, one per ``values``.
    """

    def coefficient(x: scimba.xp.ndarray) -> scimba.xp.ndarray:
        return scimba.xp.array(values)

    return coefficient
