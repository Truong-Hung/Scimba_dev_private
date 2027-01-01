"""Jet probes: the trial and test functions of a weak form, known at one point.

A probe carries its value and derivatives at ``x_q`` (its jet) and is valid there
only; a derivative beyond the jet's order raises :class:`JetOrderError`.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import scimba
from scimba_jax.linear_approximation.galerkin.galerkin import as_param_function
from scimba_jax.physical_models.abstract_postprocessing_op import (
    apply_post_processing,
    wrap_post_processed,
)


class JetOrderError(NotImplementedError):
    """A weak form asked a jet probe for a derivative beyond the jet's order."""


class SecondDerivativeError(JetOrderError):
    """An order-1 probe (value and gradient) was asked for a second derivative."""


class ThirdDerivativeError(JetOrderError):
    """An order-2 probe (value, gradient, Hessian) was asked for a third one."""


#: Depth of the :func:`relaxed_probes` blocks running (0: strict probes).
_RELAXED = [0]


@contextlib.contextmanager
def relaxed_probes() -> Iterator[None]:
    """Plain-autodiff probes asked for inside the block (see :func:`probes_relaxed`).

    A caller that knows the point ``x`` it evaluates at then makes its probes
    with ``x_q=x``: :func:`affine_probe` (:func:`quadratic_probe`), the same
    value, derivatives up to the jet's order and derivatives with respect to
    the jet, without a custom rule. A derivative beyond the jet's order is
    zero instead of raising :class:`JetOrderError`, so the block is for a
    form already probed at its order (see :func:`strict_probes`). On torch a
    custom rule under vmap is rebuilt at every call: measured 2.9 -> 1.6 s
    on a FAS solve.

    Yields:
        None: plain probes are asked for in the block.
    """
    _RELAXED[0] += 1
    try:
        yield
    finally:
        _RELAXED[0] -= 1


@contextlib.contextmanager
def strict_probes() -> Iterator[None]:
    """The raising probes inside the block, even within :func:`relaxed_probes`.

    Yields:
        None: the probes made in the block raise beyond their order.
    """
    depth, _RELAXED[0] = _RELAXED[0], 0
    try:
        yield
    finally:
        _RELAXED[0] = depth


def probes_relaxed() -> bool:
    """Whether plain-autodiff probes are asked for (see :func:`relaxed_probes`).

    Returns:
        True inside a :func:`relaxed_probes` block not reset by
        :func:`strict_probes`.
    """
    return _RELAXED[0] > 0


def _too_far(order: int) -> JetOrderError:
    cls = SecondDerivativeError if order == 1 else ThirdDerivativeError
    return cls(
        f"the weak form needs a derivative of order {order + 1} of the unknown: "
        f"the jet carries derivatives up to order {order}. The scheme assembles "
        "this form by its general path (assembly='general' does it explicitly)."
    )


def _terminal(order: int) -> Any:
    """``f(y, d) = d``: a derivative a jet of ``order`` knows; ``d/dy`` raises."""

    @scimba.custom_jvp
    def last(y: scimba.xp.ndarray, d: scimba.xp.ndarray) -> scimba.xp.ndarray:
        return d

    def rule(primals: tuple, tangents: tuple) -> tuple:
        (_, d), (dy, dd) = primals, tangents
        if not isinstance(dy, scimba.custom_derivatives.SymbolicZero):
            raise _too_far(order)
        if isinstance(dd, scimba.custom_derivatives.SymbolicZero):
            return d, scimba.xp.zeros_like(d)
        return d, dd

    last.defjvp(rule, symbolic_zeros=True)
    return last


def _chained(derivative: Any) -> Any:
    """``f(y, value, *rest) = value``, of derivative ``derivative(y, *rest)`` in ``y``.

    The derivative of ``rest`` times ``(y - x_q)`` is zero at the point: dropped.
    """

    @scimba.custom_jvp
    def probe(y: scimba.xp.ndarray, value: scimba.xp.ndarray, *rest: Any) -> Any:
        return value

    def rule(primals: tuple, tangents: tuple) -> tuple:
        (y, value, *rest), (dy, dvalue, *_) = primals, tangents
        terms = []
        if not isinstance(dvalue, scimba.custom_derivatives.SymbolicZero):
            terms.append(dvalue)
        if not isinstance(dy, scimba.custom_derivatives.SymbolicZero):
            terms.append(derivative(y, *rest) @ dy)
        if not terms:
            return value, scimba.xp.zeros_like(value)
        return value, terms[0] if len(terms) == 1 else terms[0] + terms[1]

    probe.defjvp(rule, symbolic_zeros=True)
    return probe


#: ``jet_probe(y, value, slope)``: a function of ``y`` (``(dim,)``) with value
#: ``value`` (``(size,)``) and derivative ``slope`` (``(size, dim)``), meaningful
#: at the point the jet was taken at only.
jet_probe = _chained(_terminal(1))
#: ``jet_probe2(y, value, slope, hess)``: the same with the Hessian
#: ``(size, dim, dim)`` (symmetric) as the derivative of ``slope``.
jet_probe2 = _chained(_chained(_terminal(2)))


def affine_probe(
    y: scimba.xp.ndarray,
    value: scimba.xp.ndarray,
    slope: scimba.xp.ndarray,
    x_q: scimba.xp.ndarray,
) -> scimba.xp.ndarray:
    """The affine function ``value + slope @ (y - x_q)``, plain autodiff.

    The reference for :func:`jet_probe`: equal to it at ``x_q``.

    Args:
        y: The evaluation point.
        value: The value at ``x_q``.
        slope: The derivative.
        x_q: The point the jet was taken at.

    Returns:
        The affine function at ``y``.
    """
    return value + slope @ (y - x_q)


def quadratic_probe(
    y: scimba.xp.ndarray,
    value: scimba.xp.ndarray,
    slope: scimba.xp.ndarray,
    hess: scimba.xp.ndarray,
    x_q: scimba.xp.ndarray,
) -> scimba.xp.ndarray:
    """The quadratic ``value + slope dy + dy^T hess dy / 2``, plain autodiff.

    The reference for :func:`jet_probe2`.

    Args:
        y: The evaluation point.
        value: The value at ``x_q``.
        slope: The derivative.
        hess: The Hessian.
        x_q: The point the jet was taken at.

    Returns:
        The quadratic at ``y``.
    """
    dy = y - x_q
    return value + slope @ dy + 0.5 * scimba.xp.einsum("sij,i,j->s", hess, dy, dy)


def probe_param_function(
    basis: Any,
    space_dim: int,
    value: scimba.xp.ndarray,
    slope: scimba.xp.ndarray,
    x_q: scimba.xp.ndarray | None = None,
    hess: scimba.xp.ndarray | None = None,
    post_processing: Any = None,
) -> Any:
    """A jet probe as the ParamFunction a weak form expects for ``basis``.

    The type follows the space, as :func:`as_param_function` decides it.

    Args:
        basis: The space's basis, or anything with ``basis_type`` and ``out_dim``.
        space_dim: Dimension of the mesh.
        value: The value, shape ``(size,)``.
        slope: The derivative, shape ``(size, space_dim)``.
        x_q: If given, the reference probe (affine or quadratic) taken at ``x_q``.
        hess: The Hessian ``(size, dim, dim)``: an order-2 probe.
        post_processing: ``(op, accessor)`` of a post-processed space, or
            ``(op, accessor, weak_form)`` (see ``apply_post_processing``).

    Returns:
        The probe, called as ``(pytree, x)``; ``freeze("dofsl")`` stops its gradient.
    """

    def make(stop: bool) -> Any:
        jet = (value, slope) if hess is None else (value, slope, hess)
        if stop:
            jet = tuple(scimba.lax.stop_gradient(a) for a in jet)
        if x_q is None:
            probe = jet_probe if hess is None else jet_probe2

            def fn(_pytree: Any, y: scimba.xp.ndarray) -> scimba.xp.ndarray:
                return probe(y, *jet)

        else:
            probe = affine_probe if hess is None else quadratic_probe

            def fn(_pytree: Any, y: scimba.xp.ndarray) -> scimba.xp.ndarray:
                return probe(y, *jet, x_q)

        if post_processing is None:
            return fn
        # As in local_variables: the operator receives the typed expansion.
        op, accessor, *weak_form = post_processing
        return apply_post_processing(
            op, basis, space_dim, fn, accessor, None, *weak_form
        )

    if post_processing is not None:
        (fn, raw), (frozen, _) = make(False), make(True)
        return wrap_post_processed(
            post_processing[0], basis, space_dim, fn, frozen, raw
        )
    probe = as_param_function(basis, space_dim, make(False))
    probe._register_frozen_variant("dofsl", make(True))
    return probe


def space_kind(basis_type: str, out_dim: int) -> Any:
    """A stand-in for a basis, carrying only what the probes read.

    Args:
        basis_type: ``"scalar"``, ``"field"`` or ``"vector"``.
        out_dim: Number of components.

    Returns:
        An object with ``basis_type`` and ``out_dim``.
    """
    return SimpleNamespace(basis_type=basis_type, out_dim=out_dim)
