"""Weak form of the weighted Hodge-Laplacians ``alpha d*d u + tau u = f`` of one member.

One form for the four members of a 2D de Rham sequence (``"h1"``: ``d`` the
gradient; ``"hcurl"``: the curl; ``"hdiv"``: the divergence; ``"l2"``: no
derivative), with a coefficient on each term:

    a(u, v) = (alpha d u, d v) + (tau u, v),     l(v) = (f, v).

``alpha`` and ``tau`` are a constant (a Python number: static, part of the
compiled program), a callable ``x -> (1,)`` or a
:class:`~scimba_jax.utils.functional_fields.ParametricField` (its parameters
are pytree leaves: new values or a ``vmap`` over a batch of coefficients
recompile nothing). ``alpha=None`` is the weighted mass alone: ``tau(x)`` a
density, a resistivity, or the axisymmetric measure ``R dR dZ`` of the
tokamak poloidal plane (:func:`axisymmetric_weight`). A large ``tau / alpha``
is an implicit time step (``tau = 1 / dt``). Spline solvers notes,
``spline_auxiliary_space.md`` (coefficient robustness) and
``linear_approximation/basis/doc_math`` (masses and Hodge operators).
"""

from __future__ import annotations

import functools
from typing import Any, Callable

from scimba_jax.physical_models.abstract_weak_form import AbstractWeakForm

#: The members, by the derivative their stiffness reads.
HODGE_KINDS = ("h1", "hcurl", "hdiv", "l2")


@functools.cache
def axisymmetric_weight(power: int = 1, axis: int = 0) -> Callable:
    """``x -> x[axis] ** power``: the axisymmetric measure of a meridian plane.

    ``power = 1`` is ``R dR dZ`` (the volume element of an axisymmetric field
    on the poloidal plane, ``R = x[0]``); ``-1`` the ``1 / R`` of the
    toroidal-field metric. One function per ``(power, axis)``, so two forms
    built alike share their compiled programs.

    Args:
        power: Exponent of the radius.
        axis: The radial coordinate.

    Returns:
        The weight, ``x -> (1,)``.
    """

    def weight(x: Any) -> Any:
        return (x[axis] ** power)[None]

    return weight


class HodgeWeakForm(AbstractWeakForm):
    """``a(u, v) = (alpha d u, d v) + (tau u, v)``, ``l(v) = (f, v)``.

    Args:
        dim: Physical dimension (2: the curl is a scalar).
        kind: The member, one of :data:`HODGE_KINDS`.
        alpha: Coefficient of the derivative term (number, callable
            ``x -> (1,)`` or ``ParametricField``); ``None``: no derivative
            term (a weighted mass). Ignored on ``"l2"``.
        tau: Coefficient of the mass term (same types); ``None``: no mass
            term (the stiffness alone).
        f: Source, ``x -> (1,)`` (scalar members) or ``(dim,)`` (vector
            members); ``None``: zero.

    Raises:
        ValueError: On an unknown member or two absent terms.
    """

    def __init__(
        self,
        dim: int,
        kind: str,
        alpha: Any = 1.0,
        tau: Any = 1.0,
        f: Callable | None = None,
    ):
        if kind not in HODGE_KINDS:
            raise ValueError(f"kind must be one of {HODGE_KINDS}, got {kind!r}.")
        if kind == "l2":
            alpha = None
        if alpha is None and tau is None:
            raise ValueError("HodgeWeakForm needs a derivative or a mass term.")
        super().__init__(dim=dim)
        self.kind = kind
        self.alpha = alpha
        self.tau = tau
        self.f = f

    def _derivative(self, u: Any) -> Any:
        if self.kind == "h1":
            return u.gradient("x")
        if self.kind == "hcurl":
            return u.curl("x")
        return u.divergence("x")

    def _product(self, a: Any, b: Any) -> Any:
        """``a . b`` of two function values (a scalar product for scalars)."""
        vector = self.kind == "h1" or (self.kind == "hcurl" and self.dim == 3)
        return a.dot(b) if vector else a * b

    def _scaled(self, name: str, term: Any, fields: dict) -> Any:
        value = getattr(self, name)
        if callable(value):
            return fields[name] * term
        return term if value == 1.0 else value * term

    def bilinear_form(self, u: Any, v: Any) -> Any:
        """``alpha d u . d v + tau u . v``.

        Args:
            u: The trial function.
            v: The test function.

        Returns:
            The integrand.
        """
        fields = self.get_fields()
        terms = []
        if self.tau is not None:
            mass = u * v if self.kind in ("h1", "l2") else u.dot(v)
            terms.append(self._scaled("tau", mass, fields))
        if self.alpha is not None:
            stiff = self._product(self._derivative(u), self._derivative(v))
            terms.append(self._scaled("alpha", stiff, fields))
        return sum(terms[1:], terms[0])

    def linear_form(self, v: Any) -> Any:
        """``(f, v)``.

        Args:
            v: The test function.

        Returns:
            The integrand (zero without a source).
        """
        if self.f is None:
            return 0.0 * (v * v if self.kind in ("h1", "l2") else v.dot(v))
        f = self.get_fields()["f"]
        return f * v if self.kind in ("h1", "l2") else v.dot(f)
