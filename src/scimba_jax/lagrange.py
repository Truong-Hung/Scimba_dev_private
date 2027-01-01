"""Equispaced Lagrange polynomials on ``[0, 1]``: the one place for nodes and bases.

Every nodal ``Q_p`` object in scimba reads its 1D Lagrange functions here:
the finite-element bases (``basis/analytic_bases.py``, sum-factorisation
tensor factors), the Lagrange mappings (``mapping/quad_mappings.py``), the
mesh hierarchies and macro-meshes (``mapping/``), the nodal transfers
(``transfer/nested.py``, ``transfer/tensor.py``, the Lagrange-to-Hermite-Bezier
level) and the field mappings. ``scimba_jax.splines`` plays the same role for
B-splines and Bernstein polynomials.

One node family: ``x_j = j / p``, ``j = 0..p``. Tensor objects are in
``itertools.product`` order, first axis slowest.

Host (``numpy``, set-up): :func:`nodes`, :func:`lattice`,
:func:`multi_indices`, :func:`barycentric_weights`,
:func:`monomial_coefficients`, :func:`rows` and :func:`tensor_rows` (the
interpolation matrices and their derivatives). Traced: :func:`values` in the
two :data:`FORMS`, :func:`tensor_table`, :func:`node_values` (on given,
possibly traced, nodes), :func:`derivatives` and :func:`horner`.

Traced functions run on ``scimba.xp`` (JAX or torch) with repeated products
only, never ``t ** p`` (its derivative is ``nan`` at 0 under ``vmap``). Host
functions are ``numpy``, for set-up (structure, computed once). The
mathematics is in ``splines/doc_math/01_splines_core.html`` (section 9).
"""

from __future__ import annotations

import functools
import itertools
from typing import Any

import numpy as np

import scimba
from scimba_jax.utils.tensor_product import outer_table, row_kron_all

# -- host: nodes and coefficients ----------------------------------------------


def _frozen(array: np.ndarray) -> np.ndarray:
    """A cached table, read-only so that no caller edits the shared copy."""
    array.flags.writeable = False
    return array


@functools.lru_cache(maxsize=32)
def nodes(order: int) -> np.ndarray:
    """The ``order + 1`` equispaced nodes ``linspace(0, 1, order + 1)``.

    Args:
        order: Polynomial degree ``p``.

    Returns:
        ``(p + 1,)`` (cached, read-only).
    """
    return _frozen(np.linspace(0.0, 1.0, int(order) + 1))


@functools.lru_cache(maxsize=32)
def multi_indices(order: int, dim: int) -> np.ndarray:
    """Integer node indices of the tensor grid, first axis slowest.

    Args:
        order: Polynomial degree ``p``.
        dim: Number of directions.

    Returns:
        ``((p + 1)^dim, dim)`` integers (cached, read-only).
    """
    return _frozen(
        np.array(list(itertools.product(range(int(order) + 1), repeat=int(dim))))
    )


@functools.lru_cache(maxsize=32)
def lattice(order: int, dim: int) -> np.ndarray:
    """The tensor node grid ``nodes(p)^dim``, first axis slowest.

    Args:
        order: Polynomial degree ``p``.
        dim: Number of directions.

    Returns:
        ``((p + 1)^dim, dim)`` (cached, read-only).
    """
    return _frozen(np.array(list(itertools.product(nodes(order), repeat=int(dim)))))


@functools.lru_cache(maxsize=32)
@scimba.constant_function
def barycentric_weights(order: int) -> np.ndarray:
    """``w_j = 1 / prod_{m != j} (x_j - x_m)`` (1 when ``p = 0``).

    Args:
        order: Polynomial degree ``p``.

    Returns:
        ``(p + 1,)``.
    """
    x = nodes(order)
    return np.array(
        [
            1.0 / np.prod(x[j] - np.delete(x, j)) if order > 0 else 1.0
            for j in range(order + 1)
        ]
    )


@functools.lru_cache(maxsize=32)
@scimba.constant_function
def monomial_coefficients(order: int) -> np.ndarray:
    """Row ``j``: the coefficients of ``L_j`` in increasing powers.

    Args:
        order: Polynomial degree ``p``.

    Returns:
        ``(p + 1, p + 1)``.
    """
    x = nodes(order)
    coeffs = np.zeros((order + 1, order + 1))
    for j in range(order + 1):
        roots = np.delete(x, j)
        # np.poly: monic polynomial with these roots, coefficients descending
        poly = np.poly(roots) if order > 0 else np.array([1.0])
        w = 1.0 / np.prod(x[j] - roots) if order > 0 else 1.0
        coeffs[j] = (w * poly)[::-1]
    return coeffs


@functools.lru_cache(maxsize=64)
@scimba.constant_function
def _coefficients_tuple(order: int, k: int = 0) -> tuple:
    """Monomial coefficients of ``L_j^{(k)}`` as Python floats (trace constants)."""
    rows_ = monomial_coefficients(order)
    if k:
        rows_ = [np.polynomial.polynomial.polyder(r, k) for r in rows_]
    return tuple(tuple(float(v) for v in np.atleast_1d(r)) for r in rows_)


# -- traced: 1D values ---------------------------------------------------------


def _values_axpy(t: Any, order: int) -> Any:
    """Monomial form, contraction unrolled into elementwise multiply-adds."""
    coeffs = _coefficients_tuple(order)
    tpow = scimba.xp.ones_like(t)
    acc = [scimba.xp.full_like(t, coeffs[j][0]) for j in range(order + 1)]
    for p in range(1, order + 1):
        tpow = tpow * t
        for j in range(order + 1):
            if coeffs[j][p] != 0.0:
                acc[j] = acc[j] + coeffs[j][p] * tpow
    return scimba.xp.stack(acc, axis=-1)


def _values_dot(t: Any, order: int) -> Any:
    """Monomial form, contraction left to XLA as a ``dot_general``."""
    cols = [scimba.xp.ones_like(t)]
    for _ in range(order):
        cols.append(cols[-1] * t)
    return (
        scimba.xp.stack(cols, axis=-1) @ scimba.xp.asarray(_coefficients_tuple(order)).T
    )


#: The two evaluations of the 1D functions: same values, different graphs.
FORMS = {"axpy": _values_axpy, "dot": _values_dot}


@functools.lru_cache(maxsize=1)
def default_form() -> str:
    """Which 1D evaluation to use by default: per device.

    Returns:
        ``"dot"`` on CPU under JAX, ``"axpy"`` otherwise.
    """
    # BACKEND DIFFERENCE: under torch, Inductor leaves the ``"dot"`` contraction
    # as an external, unfused ``mm`` ([N, k+1] @ [k+1, k+1]); ``"axpy"`` fuses
    # (compiled FEM solve 28.7 -> 10.6 ms, eager unchanged).
    if scimba.get_backend() == "torch":
        return "axpy"
    return "dot" if scimba.default_backend() == "cpu" else "axpy"


def checked_form(form: str | None) -> str:
    """``form``, or :func:`default_form` when None, checked against :data:`FORMS`.

    Args:
        form: A form name or None.

    Returns:
        The form name.

    Raises:
        ValueError: On an unknown form.
    """
    form = form or default_form()
    if form not in FORMS:
        raise ValueError(f"unknown eval_form {form!r}, expected one of {sorted(FORMS)}")
    return form


def values(t: Any, order: int, form: str | None = None) -> Any:
    """The ``p + 1`` functions ``L_j(t)``, traced.

    Args:
        t: Points of ``[0, 1]``, any shape.
        order: Polynomial degree ``p``.
        form: ``"axpy"`` or ``"dot"``; :func:`default_form` when None.

    Returns:
        ``t.shape + (p + 1,)``.

    """
    return FORMS[checked_form(form)](t, int(order))


@functools.partial(scimba.jit, static_argnames=("order", "dim", "out_dim", "form"))
def tensor_table(y: Any, order: int, dim: int, out_dim: int, form: str) -> Any:
    """The tensor functions at a unit-cell point, ``((p+1)^dim, out_dim)``.

    One compiled program per ``(order, dim, out_dim, form)`` and input shape
    when called eagerly; inlined inside a trace.

    Args:
        y: Unit-cell coordinates of one point, ``(dim,)``.
        order: Polynomial degree ``p``.
        dim: Number of directions.
        out_dim: Number of PDE unknowns (the table is repeated).
        form: One of :data:`FORMS`.

    Returns:
        ``((p+1)^dim, out_dim)``, in ``itertools.product`` order.
    """
    return outer_table(FORMS[form](y, order), out_dim)  # (dim, p+1) factors


def node_values(t: Any, x: Any) -> Any:
    """``L_j(t)`` on given nodes ``x`` (possibly traced), one scalar ``t``.

    ``prod_{m != j} (t - x_m) / prod_{m != j} (x_j - x_m)``, both products
    masked by the identity.

    Args:
        t: One point (scalar).
        x: The nodes, ``(p + 1,)``.

    Returns:
        ``(p + 1,)``.
    """
    eye = scimba.xp.eye(x.shape[0], dtype=bool)
    num = scimba.xp.prod(scimba.xp.where(eye, 1.0, t - x[None, :]), axis=1)
    den = scimba.xp.prod(scimba.xp.where(eye, 1.0, x[:, None] - x[None, :]), axis=1)
    return num / den


def horner(coefficients: tuple, t: Any, full: Any) -> Any:
    """``sum_i c_i t^i`` by Horner's rule (products only, no power).

    Args:
        coefficients: ``c_0 .. c_k`` in increasing powers (Python floats).
        t: The points, any shape.
        full: ``full_like`` of the array namespace of ``t`` (``np`` or
            ``scimba.xp``).

    Returns:
        The values, shape of ``t``.
    """
    value = full(t, coefficients[-1])
    for c in coefficients[-2::-1]:
        value = value * t + c
    return value


def derivatives(t: Any, order: int, k: int = 1) -> Any:
    """``L_j^{(k)}(t)``, traced (Horner on the differentiated monomials).

    Args:
        t: Points of ``[0, 1]``, any shape.
        order: Polynomial degree ``p``.
        k: Derivative order (0 gives the values).

    Returns:
        ``t.shape + (p + 1,)``.
    """
    table = _coefficients_tuple(int(order), int(k))
    return scimba.xp.stack([horner(c, t, scimba.xp.full_like) for c in table], axis=-1)


# -- host: interpolation matrices ----------------------------------------------


def rows(order: int, t: Any, k: int = 0) -> np.ndarray:
    """``L_j^{(k)}(t_i)``, host ``numpy``: the interpolation matrix for ``k = 0``.

    Values by the masked product of :func:`node_values` (exact 0 and 1 at the
    nodes), derivatives by Horner.

    Args:
        order: Polynomial degree ``p``.
        t: Points of ``[0, 1]``, any shape.
        k: Derivative order.

    Returns:
        ``t.shape + (p + 1,)``.
    """
    t = np.asarray(t, dtype=float)
    if k:
        table = _coefficients_tuple(int(order), int(k))
        return np.stack([horner(c, t, np.full_like) for c in table], axis=-1)
    x = nodes(order)
    eye = np.eye(order + 1, dtype=bool)
    num = np.prod(np.where(eye, 1.0, t[..., None, None] - x), axis=-1)
    den = np.prod(np.where(eye, 1.0, x[:, None] - x[None, :]), axis=1)
    return num / den


def tensor_rows(order: int, points: Any, k: Any = 0) -> np.ndarray:
    """Tensor functions (or their partial derivatives) at points, host ``numpy``.

    Args:
        order: Polynomial degree ``p``.
        points: ``(n, dim)`` points of the unit cell.
        k: Derivative order per direction (an int for all).

    Returns:
        ``(n, (p + 1)^dim)``, columns in ``itertools.product`` order.
    """
    points = np.asarray(points, dtype=float)
    dim = points.shape[-1]
    ks = (k,) * dim if np.ndim(k) == 0 else tuple(k)
    return row_kron_all([rows(order, points[:, d], ks[d]) for d in range(dim)])
