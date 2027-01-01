"""Hermite-Bezier (HB) C^n elements: vertex DOFs are derivatives up to order n.

Order ``n >= 1``, degree ``N = 2n + 1`` per direction. On ``[0, 1]`` with the
Bernstein polynomials ``B_k`` of degree ``N``::

    H^p_0(s) = (N - p)! / (N! p!) * sum_{k=p}^{n} k! / (k - p)! B_k(s)
    H^p_1(s) = (-1)^p H^p_0(1 - s),           p = 0..n

with ``d^q H^p_0 / ds^q (0) = delta_qp``, ``d^q H^p_0 / ds^q (1) = 0`` and the
mirror relations for ``H^p_1``. On a cell of size ``h`` the local function
``h^p H^p_k((x - x_0) / h)`` has ``d^q / dx^q = delta_qp`` at its vertex ``k``,
so a global DOF is the physical derivative ``d^q u / dx^q`` at a mesh vertex,
shared by every cell around it: the space is C^n (the spline space
``S^{N, n}`` per direction, in its Hermite basis).

Two frames. ``"physical"`` (phase 1): cells that are axis-aligned boxes in
the physical frame (Cartesian and rectilinear meshes, block-structured
meshes whose patches are such boxes in any parametric orientation);
derivatives along the physical axes, so two patches whose parametric frames
differ by a permutation or a flip still name the same DOF; other cells are
refused. ``"parametric"``: any structured patch, curved included; the DOFs
are the derivatives along the patch's logical axes ``Y`` in ``[0, 1]^d`` (a
cell has logical size ``1 / n_cells``), the space is the pull-back of
``S^{N, n}`` per logical direction. Gluing parametric patches across an
interface needs an extraction operator (``basis.continuity``).
"""

from __future__ import annotations

import functools
import itertools
import math
from typing import Any, Callable

import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import LocalBasis, _unit_point
from scimba_jax.linear_approximation.basis.dof_map import (
    BlockDofTable,
    BlockStructuredNodalDofMap,
    DofMap,
    DofTable,
    _entity_dofs,
    _glued_table,
    _sides,
)
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.splines.bernstein import bernstein_terms, bernstein_to_monomial
from scimba_jax.utils.tensor_product import outer_table

# ── The 1D basis ────────────────────────────────────────────────────────────


@functools.lru_cache(maxsize=16)
def hermite_bezier_coefficients(order: int) -> tuple:
    """Bernstein coefficients of ``H^p_0``: ``a[p][k]``, ``k = 0..N`` (Python floats).

    Args:
        order: The order ``n`` (degree ``N = 2n + 1``).

    Returns:
        ``n + 1`` tuples of ``N + 1`` floats; ``H^p_0 = sum_k a[p][k] B_k``.

    Raises:
        ValueError: If ``order < 1``.
    """
    if order < 1:
        raise ValueError(f"Hermite-Bezier order must be >= 1, got {order}.")
    n, degree = order, 2 * order + 1
    rows = []
    for p in range(n + 1):
        scale = math.factorial(degree - p) / (
            math.factorial(degree) * math.factorial(p)
        )
        rows.append(
            tuple(
                scale * math.factorial(k) / math.factorial(k - p)
                if p <= k <= n
                else 0.0
                for k in range(degree + 1)
            )
        )
    return tuple(rows)


def hermite_bezier_1d(t: scimba.xp.ndarray, order: int) -> scimba.xp.ndarray:
    """The ``2(n + 1)`` 1D HB functions at ``t``, elementwise.

    Index ``k (n + 1) + p``: ``H^p_k(t)``, vertex ``k`` in ``{0, 1}`` (left,
    right), derivative order ``p``. Powers by repeated multiplication (no
    ``x ** p``, see the basis NOTES): :func:`~scimba_jax.splines.bernstein_terms`.

    Args:
        t: Reference coordinates, any shape.
        order: The order ``n``.

    Returns:
        ``t.shape + (2 (n + 1),)``.
    """
    coeffs = hermite_bezier_coefficients(order)
    degree = 2 * order + 1
    bernstein = bernstein_terms(t, degree)
    left, right = [], []
    for p in range(order + 1):
        lhs = coeffs[p][p] * bernstein[p]
        rhs = coeffs[p][p] * bernstein[degree - p]
        for k in range(p + 1, order + 1):
            lhs = lhs + coeffs[p][k] * bernstein[k]
            rhs = rhs + coeffs[p][k] * bernstein[degree - k]
        left.append(lhs)
        # H^p_1(t) = (-1)^p H^p_0(1 - t), and B_k(1 - t) = B_{N-k}(t).
        right.append(rhs if p % 2 == 0 else -rhs)
    return scimba.xp.stack(left + right, axis=-1)


@functools.lru_cache(maxsize=16)
def _monomial_coefficients(order: int) -> np.ndarray:
    """``(2(n+1), N+1)`` monomial coefficients (increasing powers) of the 1D HB."""
    degree = 2 * order + 1
    coeffs = np.asarray(hermite_bezier_coefficients(order))
    bernstein = bernstein_to_monomial(degree)
    left = coeffs @ bernstein
    mirrored = coeffs[:, ::-1] @ bernstein
    signs = np.array([(-1.0) ** p for p in range(order + 1)])[:, None]
    return np.concatenate([left, signs * mirrored], axis=0)


def hermite_bezier_1d_numpy(t: Any, order: int, derivative: int = 0) -> np.ndarray:
    """The 1D HB functions or their derivative at ``t``, in numpy (setup code).

    Args:
        t: Points of ``[0, 1]``, any shape.
        order: The order ``n``.
        derivative: Derivative order with respect to ``t``.

    Returns:
        ``np.shape(t) + (2 (n + 1),)``, same index as :func:`hermite_bezier_1d`.
    """
    coeffs = _monomial_coefficients(order)
    t = np.asarray(t, dtype=float)
    out = [
        np.polynomial.polynomial.polyval(
            t, np.polynomial.polynomial.polyder(c, derivative)
        )
        for c in coeffs
    ]
    return np.stack(out, axis=-1)


# ── The local basis on one cell ─────────────────────────────────────────────


def _cell_box(i: Any, mesh: Mesh) -> tuple:
    """``(lo, h)``: the physical box of cell ``i`` (axis-aligned, checked)."""
    forward = mesh._cell_forward(i)
    first = forward(scimba.xp.zeros((mesh.dim,)))
    last = forward(scimba.xp.ones((mesh.dim,)))
    return scimba.xp.minimum(first, last), scimba.xp.abs(last - first)


def _hermite_bezier_on_box(
    x: scimba.xp.ndarray, lo: Any, h: Any, order: int, out_dim: int, dim: int
) -> scimba.xp.ndarray:
    """``prod_a h_a^{q_a} H^{q_a}_{k_a}((x_a - lo_a) / h_a)``, C-order over the axes."""
    values = hermite_bezier_1d((x - lo) / h, order)  # (dim, 2(n+1))
    powers = [scimba.xp.ones_like(h)]
    for _ in range(order):
        powers.append(powers[-1] * h)
    scale = scimba.xp.stack(powers + powers, axis=-1)  # (dim, 2(n+1))
    return outer_table(values * scale, out_dim)


def local_hermite_bezier_basis(
    coords: scimba.xp.ndarray, i: int, mesh: Mesh, order: int, out_dim: int
) -> scimba.xp.ndarray:
    """Tensor-product HB shape functions of order ``n`` at a physical point.

    Local index: C-order over the physical axes of ``j_a = k_a (n + 1) + q_a``,
    ``k_a`` the lower (0) or upper (1) side of the cell along axis ``a`` and
    ``q_a`` the derivative order; ``(2n + 2)^dim`` functions. The global
    numbering is :class:`HermiteBezierDofMap`'s.

    Args:
        coords: Physical coordinates of one point, ``(dim,)``.
        i: Cell index; may be traced.
        mesh: The mesh; its cells must be axis-aligned boxes.
        order: The order ``n``.
        out_dim: Number of PDE unknowns.

    Returns:
        ``((2n + 2)^dim, out_dim)``.
    """
    lo, h = _cell_box(i, mesh)
    return _hermite_bezier_on_box(coords, lo, h, order, out_dim, mesh.dim)


def local_hermite_bezier_basis_by_logical(
    y: scimba.xp.ndarray, i: int, mesh: Mesh, order: int, out_dim: int
) -> scimba.xp.ndarray:
    """The same at a unit-cell point: ``y`` goes forward through the (affine) cell map.

    Args:
        y: Unit-cell coordinates of one point, ``(dim,)``.
        i: Cell index; may be traced.
        mesh: The mesh.
        order: The order ``n``.
        out_dim: Number of PDE unknowns.

    Returns:
        ``((2n + 2)^dim, out_dim)``.
    """
    x = mesh._cell_forward(i)(y)
    lo, h = _cell_box(i, mesh)
    return _hermite_bezier_on_box(x, lo, h, order, out_dim, mesh.dim)


def _logical_cell_sizes(mesh: Mesh) -> tuple:
    """Logical size ``1 / n_cells`` of a cell per axis, Python floats (dynamo)."""
    return tuple(1.0 / float(n) for n in np.atleast_1d(mesh.n_cells_static))


def local_hermite_bezier_parametric_by_logical(
    y: scimba.xp.ndarray, i: int, mesh: Mesh, order: int, out_dim: int
) -> scimba.xp.ndarray:
    """Parametric-frame HB shape functions at a unit-cell point.

    ``prod_a h_a^{q_a} H^{q_a}_{k_a}(y_a)``, ``h_a = 1 / n_cells_a`` the logical
    cell size: the global DOF is ``d^q u / dY^q`` along the patch's logical
    axes. Local index as :func:`local_hermite_bezier_basis` (parametric axes).

    Args:
        y: Unit-cell coordinates of one point, ``(dim,)``.
        i: Cell index; may be traced (unused: every cell has the same size).
        mesh: The mesh.
        order: The order ``n``.
        out_dim: Number of PDE unknowns.

    Returns:
        ``((2n + 2)^dim, out_dim)``.
    """
    values = hermite_bezier_1d(y, order)  # (dim, 2(n+1))
    factors = []
    for d, h in enumerate(_logical_cell_sizes(mesh)):
        scale = [h**q for q in range(order + 1)] * 2  # Python floats
        factors.append(scimba.xp.stack([values[d, j] * c for j, c in enumerate(scale)]))
    return outer_table(factors, out_dim)


class HermiteBezierCells:
    """The cells of :func:`local_hermite_bezier_parametric_by_logical` as one family.

    A cell's data are its derivative scales ``(dim, 2(n + 1))``, ``h_a^q``
    with ``h_a = 1 / n_cells_a``: every cell of every patch of one order is
    then evaluated by :meth:`evaluate_cell` (meshes/cell_family.py).
    """

    @staticmethod
    def key(mesh: Mesh, order: int, out_dim: int) -> tuple:
        """``(HermiteBezierCells, dim, n, out_dim)``."""
        return (HermiteBezierCells, int(mesh.dim), int(order), int(out_dim))

    @staticmethod
    def parameters(mesh: Mesh, order: int, out_dim: int) -> np.ndarray:
        """``(n_cells, dim, 2(n + 1))``: each cell's derivative scales."""
        del out_dim
        scales = [
            [h**q for q in range(order + 1)] * 2 for h in _logical_cell_sizes(mesh)
        ]
        n = int(np.prod(np.atleast_1d(mesh.n_cells_static)))
        return np.broadcast_to(np.array(scales), (n, len(scales), 2 * order + 2))

    @staticmethod
    def evaluate_cell(key: tuple, params: Any, y: Any) -> Any:
        """The cell's functions at a unit-cell point, ``((2n + 2)^dim, out_dim)``."""
        _, dim, order, out_dim = key
        return outer_table(hermite_bezier_1d(y, order) * params, out_dim)


local_hermite_bezier_parametric_by_logical.cell_family = HermiteBezierCells


def local_hermite_bezier_parametric_basis(
    coords: scimba.xp.ndarray, i: int, mesh: Mesh, order: int, out_dim: int
) -> scimba.xp.ndarray:
    """The same at a physical point (through the mesh's inverse map).

    Args:
        coords: Physical coordinates of one point, ``(dim,)``.
        i: Cell index; may be traced.
        mesh: The mesh.
        order: The order ``n``.
        out_dim: Number of PDE unknowns.

    Returns:
        ``((2n + 2)^dim, out_dim)``.
    """
    y, _ = _unit_point(coords, i, mesh)
    return local_hermite_bezier_parametric_by_logical(y, i, mesh, order, out_dim)


_FRAMES = ("physical", "parametric")


def hermite_bezier_basis(
    mesh: Mesh, order: int, out_dim: int = 1, frame: str = "physical"
) -> AnalyticBasis:
    """The HB basis of order ``n`` on a structured mesh (or one patch of a block mesh).

    Glue it with :class:`HermiteBezierDofMap` (``VariablesFE(...,
    dof_map=HermiteBezierDofMap)``); a block container finds the map itself
    (physical frame; a parametric one needs an extraction).

    Args:
        mesh: A structured ``Mesh``; its cells must be axis-aligned boxes in
            the physical frame.
        order: The order ``n >= 1`` (``n = 1`` bicubic, ``2`` quintic, ...).
        out_dim: Number of PDE unknowns.
        frame: ``"physical"`` (derivatives along the physical axes) or
            ``"parametric"`` (along the patch's logical axes, any patch).

    Returns:
        The basis, ``(2n + 2)^dim`` functions per cell.

    Raises:
        ValueError: For an unknown frame.
    """
    order = int(order)
    hermite_bezier_coefficients(order)  # validates the order
    if frame not in _FRAMES:
        raise ValueError(f"unknown Hermite-Bezier frame {frame!r}, expected {_FRAMES}")
    if frame == "parametric":
        return AnalyticBasis(
            nb_basis=(2 * order + 2) ** mesh.dim,
            out_dim=out_dim,
            mesh=mesh,
            local_basis=LocalBasis(
                local_hermite_bezier_parametric_basis, order=order, out_dim=out_dim
            ),
            local_basis_by_logical=LocalBasis(
                local_hermite_bezier_parametric_by_logical,
                order=order,
                out_dim=out_dim,
            ),
            basis_type="scalar" if out_dim == 1 else "vec",
            hermite_order=order,
            hermite_frame="parametric",
        )
    return AnalyticBasis(
        nb_basis=(2 * order + 2) ** mesh.dim,
        out_dim=out_dim,
        mesh=mesh,
        local_basis=LocalBasis(
            local_hermite_bezier_basis, order=order, out_dim=out_dim
        ),
        local_basis_by_logical=LocalBasis(
            local_hermite_bezier_basis_by_logical, order=order, out_dim=out_dim
        ),
        basis_type="scalar" if out_dim == 1 else "vec",
        hermite_order=order,
        hermite_frame="physical",
    )


# ── Derivatives of a datum ──────────────────────────────────────────────────


def _partial(fn: Callable, axis: int) -> Callable:
    """``x -> d fn / d x_axis``, by forward mode."""

    def derivative(x):
        return scimba.jacfwd(fn)(x)[..., axis]

    return derivative


def partial_derivative(fn: Callable, multi_index: tuple) -> Callable:
    """``x -> d^q fn / dx^q`` for a multi-index ``q`` (nested forward mode).

    Args:
        fn: A function of one point ``(dim,)``.
        multi_index: Derivative order per axis.

    Returns:
        The derivative, a function of one point with ``fn``'s output shape.
    """
    out = fn
    for axis, count in enumerate(multi_index):
        for _ in range(int(count)):
            out = _partial(out, axis)
    return out


def _derivative_tensors(fn: Callable, depth: int) -> Callable:
    """``x -> (D^0 fn(x), ..., D^depth fn(x))`` from ONE nested forward chain."""

    def level(x):
        return fn(x), ()

    for _ in range(int(depth)):

        def level(x, inner=level):
            def lifted(z):
                top, lower = inner(z)
                return top, lower + (top,)

            return scimba.jacfwd(lifted, has_aux=True)(x)

    def out(x):
        top, lower = level(x)
        return lower + (top,)

    return out


def _entry(tensors: tuple, key: tuple) -> Any:
    """``d^key`` read from the tensors of :func:`_derivative_tensors`."""
    axes = tuple(a for a, c in enumerate(key) for _ in range(int(c)))
    return tensors[len(axes)][(Ellipsis, *axes)]


def _derivatives_at(
    fn: Callable,
    positions: scimba.xp.ndarray,
    slots: np.ndarray,
    orders: tuple,
    width: int,
) -> scimba.xp.ndarray:
    """``d^{q_r} fn(x_r)`` row by row, ``q_r`` the multi-index of slot ``slots[r]``."""
    n_rows = int(positions.shape[0])
    if n_rows == 0:
        return scimba.xp.zeros((0, width))
    keys = list(itertools.product(*(range(int(o) + 1) for o in orders)))
    chain = _derivative_tensors(fn, sum(int(o) for o in orders))

    def one(x):
        tensors = chain(x)
        return scimba.xp.stack(
            [scimba.xp.reshape(_entry(tensors, key), (-1,)) for key in keys]
        )

    values = scimba.vmap(one)(positions)  # (n_rows, n_keys, width)
    return values[np.arange(n_rows), slots]


@functools.lru_cache(maxsize=16)
def _taylor_tables(dim: int, order: int) -> tuple:
    """Static tables of truncated Taylor arithmetic in ``dim`` variables."""
    keys = list(itertools.product(range(order + 1), repeat=dim))
    slot = {k: i for i, k in enumerate(keys)}
    size = len(keys)
    product = np.zeros((size, size, size))
    for i, a in enumerate(keys):
        for j, b in enumerate(keys):
            c = tuple(x + y for x, y in zip(a, b))
            if c in slot:
                product[i, j, slot[c]] = 1.0
    top = dim * order
    gammas = [
        g
        for total in range(top + 1)
        for g in itertools.product(range(total + 1), repeat=dim)
        if sum(g) == total
    ]
    factorials = np.array([math.prod(math.factorial(x) for x in k) for k in keys])
    return product, tuple(gammas), factorials


def _map_taylor(mapping: Any, y: Any, order: int, dim: int) -> Any:
    """``D^a F(y) / a!`` for ``a <= order`` per axis, ``(P, D)``, one point."""
    from scimba_jax.mapping.field_mapping import FieldPatchMapping

    _, _, factorials = _taylor_tables(dim, order)
    keys = list(itertools.product(range(order + 1), repeat=dim))
    inner = getattr(mapping, "mappings", None)
    single = inner[0] if isinstance(inner, (list, tuple)) and len(inner) == 1 else None
    if isinstance(single, FieldPatchMapping):
        jets = single.jets(y[scimba.xp.newaxis, :], order)  # (order+1,)*d + (1, D)
        flat = scimba.xp.reshape(jets, (len(keys), -1))
    else:

        def forward(z):
            return mapping.local_mapping(z[scimba.xp.newaxis, :])[0]

        tensors = _derivative_tensors(forward, dim * order)(y)
        flat = scimba.xp.stack([_entry(tensors, key) for key in keys])
    return flat / scimba.xp.asarray(factorials)[:, None]


def _composed_derivatives(fn: Callable, mapping: Any, y: Any, order: int) -> Any:
    """``d^a (fn o F)(y)`` for ``a <= order`` per axis, ``(P, width)``, one point."""
    xp = scimba.xp
    dim = int(y.shape[0])
    product, gammas, factorials = _taylor_tables(dim, order)
    taylor = _map_taylor(mapping, y, order, dim)  # (P, D)
    x = taylor[0]
    delta = xp.concatenate([xp.zeros_like(taylor[:1]), taylor[1:]], axis=0)
    n_out = int(delta.shape[1])
    top = max(sum(g) for g in gammas)
    tensors = _derivative_tensors(fn, top)(x)
    mult = xp.asarray(product)
    unit = xp.asarray(np.eye(product.shape[0])[0])
    powers = []
    for c in range(n_out):
        row = [unit]
        for _ in range(top):
            row.append(xp.einsum("i,j,ijk->k", row[-1], delta[:, c], mult))
        powers.append(row)
    terms, coefficients = [], []
    for gamma in itertools.product(range(top + 1), repeat=n_out):
        if sum(gamma) > top:
            continue
        term = powers[0][gamma[0]]
        for c in range(1, n_out):
            term = xp.einsum("i,j,ijk->k", term, powers[c][gamma[c]], mult)
        scale = 1.0 / math.prod(math.factorial(int(g)) for g in gamma)
        terms.append(term)
        coefficients.append(xp.reshape(_entry(tensors, gamma), (-1,)) * scale)
    out = xp.einsum("gk,gw->kw", xp.stack(terms), xp.stack(coefficients))
    return out * xp.asarray(factorials)[:, None]


def _pulled_back_derivatives(
    owner: Any,
    function: Any,
    mapping: Any,
    y: scimba.xp.ndarray,
    rows: scimba.xp.ndarray,
    slots: scimba.xp.ndarray,
    orders: tuple,
    width: int,
) -> scimba.xp.ndarray:
    """:func:`_derivatives_at` of ``g o F`` at logical points, ``g`` rebuilt."""
    fn = function.value if owner is None else function.value.__get__(owner)
    return _composed_at(fn, mapping, y, rows, slots, orders, width)


def _composed_at(
    fn: Callable,
    mapping: Any,
    y: scimba.xp.ndarray,
    rows: Any,
    slots: Any,
    orders: tuple,
    width: int,
) -> scimba.xp.ndarray:
    """``d^{q_r} (fn o F)(y_{p_r})`` row by row (see :func:`_derivatives_at`)."""
    n_rows = int(np.shape(rows)[0])
    if n_rows == 0:
        return scimba.xp.zeros((0, width))
    order = int(max(orders))
    values = scimba.vmap(lambda z: _composed_derivatives(fn, mapping, z, order))(y)
    return values.reshape(int(y.shape[0]), -1, width)[rows, slots]


def _distinct_points(keys: Any) -> tuple:
    """``(first, inverse)``: one row per distinct key, and each row's point."""
    _, first, inverse = np.unique(
        np.asarray(keys), return_index=True, return_inverse=True
    )
    return first, inverse.reshape(-1)


#: One trace per (datum, map structure, shapes): the jets of a field map are
#: Python Horner loops, 0.18 s of tracing per call on a cubic patch, and a
#: container asks for the same data three times per residual (NOTES).
_jitted_pulled_back_derivatives = scimba.jit(
    _pulled_back_derivatives, static_argnums=(1, 6, 7)
)


def _cached_datum(value_fn: Callable, mapping: Any) -> tuple | None:
    """``(owner, StaticRef(function))`` for the cached trace, or ``None``."""
    from scimba_jax.utils.scimba_pytree import ScimbaPytree, StaticRef

    if scimba.get_backend() != "jax" or not isinstance(mapping, ScimbaPytree):
        # BACKEND DIFFERENCE (torch): no trace to reuse (eager reruns the
        # jets, a compiled site inlines a nested jit)
        return None
    owner = getattr(value_fn, "__self__", None)
    if owner is not None and isinstance(owner, ScimbaPytree):
        return owner, StaticRef(value_fn.__func__)
    try:
        hash(value_fn)
    except TypeError:
        return None
    return None, StaticRef(value_fn)


# ── Cell geometry (setup, numpy) ────────────────────────────────────────────


@scimba.jit
def _points_and_jacobians(mapping: Any, points: scimba.xp.ndarray) -> tuple:
    """Mapped points and the mapping's Jacobian, ``(n, dim)``, ``(n, dim, dim)``."""

    def one(y):
        def forward(z):
            return mapping.local_mapping(z[scimba.xp.newaxis, :])[0]

        return forward(y), scimba.jacfwd(forward)(y)

    return scimba.vmap(one)(points)


_PHASE_2 = (
    "Hermite-Bezier elements (phase 1) need every cell to be an axis-aligned "
    "box in the physical frame, so that a vertex DOF (a physical derivative) "
    "means the same in every cell around the vertex. A curved, sheared or "
    "rotated cell needs per-vertex frames and geometric continuity G^nu with "
    "scaling factors beta (isoparametric HB, phase 2), which is not "
    "implemented."
)


@functools.lru_cache(maxsize=64)
def _sample_points(dim: int) -> np.ndarray:
    """Interior unit-cell points where the cell Jacobian is compared."""
    base = np.array([0.5, 0.21, 0.83])
    return np.stack([np.roll(base, -d) for d in range(dim)], axis=1)  # (3, dim)


class _ParametricGeometry:
    """Vertex numbering of a structured mesh in its own logical frame (no check).

    Same attributes as :class:`_CellGeometry` that the DOF map reads, with the
    parametric axes as the frame: ``perm`` is the identity, ``sign`` +1 and
    ``vertex_of_corner`` the parametric corner order.

    Args:
        mesh: A structured ``Mesh``.
    """

    def __init__(self, mesh: Mesh):
        dim = int(mesh.dim)
        n_cells = tuple(int(x) for x in np.atleast_1d(mesh.n_cells))
        n_total = int(np.prod(n_cells))
        cell_midx = np.array(np.unravel_index(np.arange(n_total), n_cells)).T
        corners = np.array(list(itertools.product((0, 1), repeat=dim)))
        n_vertices = tuple(n + 1 for n in n_cells)
        self.dim = dim
        self.n_cells = n_cells
        self.cell_midx = cell_midx
        # Logical boxes: what the HB transfer reads (it is then the logical
        # embedding, exact for nested logical refinement).
        counts = np.array(n_cells, dtype=float)
        self.lo = cell_midx / counts
        self.h = np.tile(1.0 / counts, (n_total, 1))
        self.perm = np.tile(np.arange(dim), (n_total, 1))
        self.sign = np.ones((n_total, dim), dtype=np.int64)
        self.vertex_of_corner = np.ravel_multi_index(
            tuple(cell_midx[:, None, d] + corners[None, :, d] for d in range(dim)),
            n_vertices,
        )
        self.n_vertices = n_vertices
        self.vertex_logical = np.array(
            np.unravel_index(np.arange(int(np.prod(n_vertices))), n_vertices)
        ).T / np.array(n_cells, dtype=float)
        with scimba.ensure_compile_time_eval():
            positions, _ = _points_and_jacobians(
                mesh.mapping, scimba.xp.asarray(self.vertex_logical)
            )
        # Traced when the map is (a map rebuilt inside a trace: the section
        # space of a product's Dirichlet data); the topology above is numpy.
        self.vertex_positions = (
            positions if scimba.is_tracing(positions) else np.asarray(positions)
        )


class _CellGeometry:
    """Per-cell box, orientation and vertex numbering of a structured mesh.

    Args:
        mesh: A structured ``Mesh``.
        tol: Relative tolerance of the box checks.

    Raises:
        ValueError: If a cell is not an axis-aligned box.
    """

    def __init__(self, mesh: Mesh, tol: float = 1e-9):
        dim = int(mesh.dim)
        n_cells = tuple(int(x) for x in np.atleast_1d(mesh.n_cells))
        n_total = int(np.prod(n_cells))
        cell_midx = np.array(np.unravel_index(np.arange(n_total), n_cells)).T
        corners = np.array(list(itertools.product((0, 1), repeat=dim)))
        samples = _sample_points(dim)
        counts = np.array(n_cells, dtype=float)
        logical_corners = (cell_midx[:, None, :] + corners[None]) / counts
        logical_samples = (cell_midx[:, None, :] + samples[None]) / counts
        with scimba.ensure_compile_time_eval():
            x_corners, _ = _points_and_jacobians(
                mesh.mapping, scimba.xp.asarray(logical_corners.reshape(-1, dim))
            )
            _, jac = _points_and_jacobians(
                mesh.mapping, scimba.xp.asarray(logical_samples.reshape(-1, dim))
            )
        x_corners = np.asarray(x_corners).reshape(n_total, 2**dim, dim)
        jac = np.asarray(jac).reshape(n_total, samples.shape[0], dim, dim)

        scale = np.max(np.abs(jac), axis=(1, 2, 3))[:, None, None, None]
        if np.any(np.abs(jac - jac[:, :1]) > tol * scale):
            bad = int(np.argmax(np.max(np.abs(jac - jac[:, :1]), axis=(1, 2, 3))))
            raise ValueError(f"cell {bad} is not affine. " + _PHASE_2)
        j0 = np.abs(jac[:, 0])  # (n_cells, dim_phys, dim_param)
        perm = np.argmax(j0, axis=1)  # physical axis of each parametric axis
        off = j0.copy()
        np.put_along_axis(off, perm[:, None, :], 0.0, axis=1)
        if np.any(off > tol * scale[:, 0]) or np.any(
            np.sort(perm, axis=1) != np.arange(dim)[None]
        ):
            raise ValueError(
                "a cell's parametric directions are not the physical axes up "
                "to a permutation and a flip. " + _PHASE_2
            )

        lo = x_corners.min(axis=1)
        hi = x_corners.max(axis=1)
        centre = 0.5 * (lo + hi)
        bits = (x_corners > centre[:, None, :]).astype(np.int64)  # physical bits
        phys_corner = np.ravel_multi_index(
            tuple(bits[..., a] for a in range(dim)), (2,) * dim
        )  # (n_cells, 2^dim)
        if np.any(np.sort(phys_corner, axis=1) != np.arange(2**dim)[None]):
            raise ValueError("a cell is degenerate. " + _PHASE_2)

        n_vertices = tuple(n + 1 for n in n_cells)
        vertex = np.ravel_multi_index(
            tuple(cell_midx[:, None, d] + corners[None, :, d] for d in range(dim)),
            n_vertices,
        )  # (n_cells, 2^dim), parametric corner order
        vertex_of_corner = np.zeros_like(vertex)
        np.put_along_axis(vertex_of_corner, phys_corner, vertex, axis=1)

        self.dim = dim
        self.n_cells = n_cells
        self.cell_midx = cell_midx
        self.lo = lo
        self.h = hi - lo
        self.perm = perm  # physical axis of each parametric axis
        # +1 when the parametric axis runs along its physical axis, -1 against
        self.sign = np.sign(
            np.take_along_axis(jac[:, 0], perm[:, None, :], axis=1)[:, 0]
        ).astype(np.int64)
        self.vertex_of_corner = vertex_of_corner  # physical corner -> vertex
        self.n_vertices = n_vertices
        vertex_logical = (
            np.array(
                np.unravel_index(np.arange(int(np.prod(n_vertices))), n_vertices)
            ).T
            / counts
        )
        with scimba.ensure_compile_time_eval():
            positions, _ = _points_and_jacobians(
                mesh.mapping, scimba.xp.asarray(vertex_logical)
            )
        self.vertex_positions = np.asarray(positions)


# ── DOF maps ─────────────────────────────────────────────────────────────────


class HermiteBezierDofMap(DofMap):
    """C^n vertex numbering of an HB space on a structured mesh.

    Global DOF ``v (n + 1)^dim + flat(q)``: the derivative ``d^q u / dx^q``
    (physical axes, C-order multi-index) at vertex ``v`` of the parametric
    vertex grid (C-order); in the parametric frame, ``d^q u / dY^q`` along the
    logical axes. Dirichlet: on a side, the vertices of that side and the
    multi-indices with no derivative along the side's normal (the value and
    the tangential derivatives, which the datum determines); the normal
    derivatives stay unknown. In the parametric frame the datum's derivatives
    are those of ``g o F`` (``F`` the patch map) along the logical axes.

    Args:
        basis: An HB basis (:func:`hermite_bezier_basis`).

    Raises:
        ValueError: If the basis does not declare ``hermite_order``, or the
            mesh is not a structured ``Mesh``.
    """

    def __init__(self, basis: Any):
        super().__init__(basis)
        self.order = getattr(basis, "hermite_order", None)
        if self.order is None:
            raise ValueError(
                "HermiteBezierDofMap needs a basis that declares `hermite_order` "
                "(see hermite_bezier_basis)."
            )
        if not hasattr(self.mesh, "_cell_forward") or not hasattr(self.mesh, "n_cells"):
            raise ValueError(
                f"HermiteBezierDofMap needs a structured Mesh, got "
                f"{type(self.mesh).__name__}."
            )
        self.dim = int(self.mesh.dim)
        self.per_vertex = (self.order + 1) ** self.dim
        self.frame = getattr(basis, "hermite_frame", None) or "physical"

    @property
    def parametric(self) -> bool:
        """Whether the DOFs are derivatives along the logical axes."""
        return self.frame == "parametric"

    @property
    def geometry(self) -> Any:
        """The cell boxes and vertex numbering, computed once (numpy).

        Returns:
            The geometry (``_CellGeometry``, or ``_ParametricGeometry``).
        """
        cached = self.__dict__.get("_geometry")
        if cached is None:
            cached = (
                _ParametricGeometry(self.mesh)
                if self.parametric
                else _CellGeometry(self.mesh)
            )
            self.__dict__["_geometry"] = cached
        return cached

    def _logical_vertices(self, dofs: Any) -> scimba.xp.ndarray:
        """The logical position of each DOF's vertex, ``(n, dim)``."""
        # Python ints (a static value): numpy of them is traced by torch.compile
        n_cells = tuple(int(n) for n in self.mesh.n_cells_static)
        n_vertices = tuple(n + 1 for n in n_cells)
        vertices = np.asarray(dofs, dtype=np.int64) // self.per_vertex
        # C-order multi-index by division and remainder: torch.compile traces
        # this numpy and has no `unravel_index`
        columns = []
        for n in reversed(n_vertices):
            columns.insert(0, vertices % n)
            vertices = vertices // n
        midx = np.stack(columns, -1).reshape(-1, self.dim)
        return scimba.xp.asarray(midx / np.asarray(n_cells, dtype=float))

    def build(self) -> DofTable:
        """Build the DOF table.

        Returns:
            The global DOF table.
        """
        geo = self.geometry
        dim, n = self.dim, self.order
        local = np.array(list(itertools.product(range(2 * n + 2), repeat=dim)))
        corner = np.ravel_multi_index(
            tuple(local[:, a] // (n + 1) for a in range(dim)), (2,) * dim
        )
        derivative = np.ravel_multi_index(
            tuple(local[:, a] % (n + 1) for a in range(dim)), (n + 1,) * dim
        )
        connectivity = (
            geo.vertex_of_corner[:, corner] * self.per_vertex + derivative[None, :]
        )
        return DofTable(
            connectivity=np.asarray(connectivity, dtype=np.int64),
            signs=None,  # one frame per mesh: every cell reads the same value
            n_dofs_total=int(np.prod(geo.n_vertices)) * self.per_vertex,
            n_coeff_per_dof=self.basis.out_dim,
        )

    @property
    def derivative_orders(self) -> tuple:
        """The highest derivative order along each axis, ``(n,) * dim``.

        Returns:
            One int per axis.
        """
        return (self.order,) * self.dim

    def derivative_slots(self, dofs: Any) -> np.ndarray:
        """Flat C-order index of each DOF's multi-index (``dof % (n + 1)^dim``).

        Plain arithmetic, traceable by torch.compile.

        Args:
            dofs: Global DOF indices.

        Returns:
            The slots.
        """
        return np.asarray(dofs) % self.per_vertex

    def multi_indices(self, dofs: Any) -> np.ndarray:
        """The derivative multi-index of each global DOF.

        Args:
            dofs: Global DOF indices.

        Returns:
            ``(len(dofs), dim)`` integer orders, physical axes.
        """
        flat = np.asarray(dofs, dtype=np.int64) % self.per_vertex
        return np.array(np.unravel_index(flat, (self.order + 1,) * self.dim)).T.reshape(
            -1, self.dim
        )

    def _side_dofs(self, axis: int, is_max: bool) -> np.ndarray:
        """Constrained DOFs of one parametric side."""
        geo = self.geometry
        on_side = geo.cell_midx[:, axis] == (geo.n_cells[axis] - 1 if is_max else 0)
        normals = np.unique(geo.perm[on_side, axis])
        if len(normals) != 1:
            raise ValueError(
                "a side of the mesh is not normal to one physical axis. " + _PHASE_2
            )
        vmidx = np.unravel_index(
            np.arange(int(np.prod(geo.n_vertices))), geo.n_vertices
        )
        vertices = np.where(vmidx[axis] == (geo.n_vertices[axis] - 1 if is_max else 0))[
            0
        ]
        q = np.array(list(itertools.product(range(self.order + 1), repeat=self.dim)))
        tangential = np.where(q[:, int(normals[0])] == 0)[0]
        return (vertices[:, None] * self.per_vertex + tangential[None, :]).reshape(-1)

    def boundary_dofs(self, name: str = "boundary") -> np.ndarray:
        """DOFs a Dirichlet datum on that side determines (value, tangential ones).

        Args:
            name: ``"boundary"``/``"all"``, or a side name (``"left"``, ...).

        Returns:
            Sorted global DOF indices.
        """
        sides = _sides(name, self.dim)
        return np.unique(np.concatenate([self._side_dofs(*s) for s in sides]))

    def boundary_dof_positions(self, bnd_indices: np.ndarray) -> np.ndarray:
        """The vertex of each DOF, where the datum's derivatives are taken.

        Args:
            bnd_indices: Global DOF indices from :meth:`boundary_dofs`.

        Returns:
            Physical points, ``(n_bnd, dim)``.
        """
        vertices = np.asarray(bnd_indices, dtype=np.int64) // self.per_vertex
        return self.geometry.vertex_positions[vertices]

    def dirichlet_values(
        self, value_fn: Callable, positions: scimba.xp.ndarray, indices: Any
    ) -> scimba.xp.ndarray:
        """``d^q g`` at the vertex of each constrained DOF (forward-mode autodiff).

        Args:
            value_fn: The Dirichlet datum ``g``, a function of one point.
            positions: The DOFs' vertices, ``(n_bnd, dim)`` (may be traced).
            indices: The DOFs' global indices (numpy), giving each ``q``.

        Returns:
            ``(n_bnd, out_dim)``.
        """
        if self.parametric:
            # d^q (g o F) / dY^q at the logical vertex (F read from the mesh,
            # traced along with it), once per vertex.
            first, inverse = _distinct_points(np.asarray(indices) // self.per_vertex)
            y = self._logical_vertices(np.asarray(indices)[first])
            slots = self.derivative_slots(indices)
            cached = _cached_datum(value_fn, self.mesh.mapping)
            if cached is not None and np.size(indices) > 0:
                return _jitted_pulled_back_derivatives(
                    cached[0],
                    cached[1],
                    self.mesh.mapping,
                    y,
                    scimba.xp.asarray(inverse),
                    scimba.xp.asarray(slots),
                    self.derivative_orders,
                    int(self.basis.out_dim),
                )
            return _composed_at(
                value_fn,
                self.mesh.mapping,
                y,
                inverse,
                slots,
                self.derivative_orders,
                int(self.basis.out_dim),
            )
        return _derivatives_at(
            value_fn,
            positions,
            self.derivative_slots(indices),
            self.derivative_orders,
            self.basis.out_dim,
        )

    def dirichlet_point_keys(self, indices: Any) -> tuple:
        """Per constrained DOF, its point (the vertex) and its slot in the jets.

        With :meth:`dirichlet_point_coordinates` and
        :meth:`dirichlet_point_jets`, the protocol a container uses to take
        the data of many sites in one batched call: the jets of a point are
        taken once, every row reads its slot.

        Args:
            indices: The constrained DOFs' global indices (numpy).

        Returns:
            ``(keys, slots)``, numpy: equal keys are the same point.
        """
        indices = np.asarray(indices, dtype=np.int64)
        return indices // self.per_vertex, self.derivative_slots(indices)

    def dirichlet_point_coordinates(self, positions: Any, indices: Any) -> Any:
        """Where :meth:`dirichlet_point_jets` reads each row's point.

        Args:
            positions: The DOFs' vertices, ``(n_bnd, dim)`` (may be traced).
            indices: The DOFs' global indices (numpy).

        Returns:
            ``(n_bnd, dim)``: the logical vertex in the parametric frame,
            else ``positions``.
        """
        if self.parametric:
            return self._logical_vertices(indices)
        return positions

    def dirichlet_point_jets(self, value_fn: Callable, point: Any) -> Any:
        """Every derivative a Dirichlet row of a vertex can ask, at one point.

        Args:
            value_fn: The datum ``g``, a function of one point.
            point: One point of :meth:`dirichlet_point_coordinates`.

        Returns:
            ``((n + 1)^dim, out_dim)``, C-order multi-indices (the slots of
            :meth:`derivative_slots`): of ``g o F`` along the logical axes in
            the parametric frame, of ``g`` otherwise.
        """
        width = int(self.basis.out_dim)
        if self.parametric:
            return scimba.xp.reshape(
                _composed_derivatives(
                    value_fn, self.mesh.mapping, point, int(self.order)
                ),
                (-1, width),
            )
        keys = list(itertools.product(range(self.order + 1), repeat=self.dim))
        tensors = _derivative_tensors(value_fn, self.order * self.dim)(point)
        return scimba.xp.stack(
            [scimba.xp.reshape(_entry(tensors, key), (width,)) for key in keys]
        )

    def interpolate(self, f: Callable) -> scimba.xp.ndarray:
        """The HB interpolant of ``f``: its derivatives at the vertices.

        Args:
            f: A function of one point, ``(dim,) -> (out_dim,)``.

        Returns:
            DOFs, ``(n_dofs, out_dim)``.
        """
        n_dofs = int(np.prod(self.geometry.n_vertices)) * self.per_vertex
        dofs = np.arange(n_dofs)
        if self.parametric:
            # the jets once per vertex, each DOF reading its vertex and slot
            first, inverse = _distinct_points(dofs // self.per_vertex)
            return _composed_at(
                f,
                self.mesh.mapping,
                self._logical_vertices(dofs[first]),
                scimba.xp.asarray(inverse),
                self.derivative_slots(dofs),
                self.derivative_orders,
                int(self.basis.out_dim),
            )
        positions = scimba.xp.asarray(self.boundary_dof_positions(dofs))
        return _derivatives_at(
            f,
            positions,
            self.derivative_slots(dofs),
            self.derivative_orders,
            self.basis.out_dim,
        )


def hermite_bezier_interpolation(variables: Any, f: Callable) -> scimba.xp.ndarray:
    """The HB interpolant of ``f`` on a space: ``d^q f`` at every vertex.

    Exact for every polynomial of degree ``<= N`` per direction; the
    derivatives come from forward-mode autodiff of ``f``.

    Args:
        variables: A ``VariablesFE`` on an HB basis.
        f: A function of one point, ``(dim,) -> (out_dim,)``.

    Returns:
        DOFs shaped like ``variables.dofsl``.
    """
    return variables._dof_map.interpolate(f)


def hermite_bezier_tensor_space(
    mesh_a: Mesh, mesh_b: Mesh, order: int, product: Any = None
) -> Any:
    """An HB space on ``mesh_a x mesh_b`` as a tensor product, for sum factorisation.

    The same space as :func:`hermite_bezier_basis` on the product mesh (a
    tensor product of HB factors is HB, with the product of the factors'
    DOFs), numbered ``g_a N_b + g_b``: the sum-factorised assembly
    (``tensor_assembly``) computes its volume rows factor by factor, and
    ``KroneckerTransfer`` its multigrid prolongation. A 3D space is typically
    a 2D section times a 1D factor.

    Args:
        mesh_a: First factor (structured, axis-aligned boxes).
        mesh_b: Second factor.
        order: The HB order ``n``.
        product: The product mesh, ``tensor_mesh(mesh_a, mesh_b)`` by default.

    Returns:
        A ``VariablesFE``.
    """
    from scimba_jax.linear_approximation.basis.tensor_basis import TensorBasis
    from scimba_jax.linear_approximation.basis.tensor_dof_map import (
        glued_tensor_dof_map,
    )
    from scimba_jax.linear_approximation.meshes.tensor_mesh import tensor_mesh
    from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE

    product = tensor_mesh(mesh_a, mesh_b) if product is None else product
    basis = TensorBasis(
        hermite_bezier_basis(mesh_a, order),
        hermite_bezier_basis(mesh_b, order),
        product,
    )
    return VariablesFE(
        basis=basis,
        nb_variables=1,
        dof_map=glued_tensor_dof_map(HermiteBezierDofMap, HermiteBezierDofMap),
    )


class BlockStructuredHermiteDofMap:
    """C^n numbering of HB spaces on a block-structured mesh.

    The vertices are glued as the Q1 nodes of :class:`BlockStructuredNodalDofMap`
    (orientation, transitivity, conformity checks), each carrying its
    ``(n + 1)^dim`` physical derivatives. A patch's DOF ``v (n + 1)^dim + q``
    (:class:`HermiteBezierDofMap`) is global ``V (n + 1)^dim + q`` with ``V``
    the global vertex: derivatives along the physical axes need no sign or
    permutation between patches.

    Args:
        block_mesh: The block-structured mesh.
        order: The HB order ``n``.
    """

    def __init__(self, block_mesh: Any, order: int):
        self.block_mesh = block_mesh
        self.order = int(order)

    def build(self) -> BlockDofTable:
        """Build the table.

        Returns:
            The :class:`BlockDofTable`.
        """
        dim = int(self.block_mesh.macro.dim)
        per_vertex = (self.order + 1) ** dim
        vertices = BlockStructuredNodalDofMap(self.block_mesh, 1, poles=None).build()
        return _glued_table(
            [_entity_dofs(g, per_vertex) for g in vertices.patch_to_global]
        )


__all__ = [
    "BlockStructuredHermiteDofMap",
    "HermiteBezierDofMap",
    "hermite_bezier_1d",
    "hermite_bezier_1d_numpy",
    "hermite_bezier_basis",
    "hermite_bezier_coefficients",
    "hermite_bezier_interpolation",
    "local_hermite_bezier_basis",
    "local_hermite_bezier_basis_by_logical",
    "local_hermite_bezier_parametric_basis",
    "local_hermite_bezier_parametric_by_logical",
    "partial_derivative",
]
