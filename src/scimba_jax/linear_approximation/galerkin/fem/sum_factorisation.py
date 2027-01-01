"""Sum-factorised volume operators of tensor-product FE spaces.

A space whose local basis is a C-order outer product of 1D factors (Lagrange,
B-spline, Hermite-Bezier: ``basis/tensor_factors.py``), scalar or with
several components sharing that basis, on a structured mesh whose cells are
the images of the boxes of a logical grid, with a tensor Gauss rule, is read
factor by factor: per axis, tables of the 1D functions and their derivatives
at the 1D points of every 1D cell. A cell's jets (value, gradient and, for a
form that reads it, the Hessian) at its ``q^d`` points come from successive
1D contractions (``O(n^d q)`` each instead of a dense ``(q^d, n^d)``
table), the weak form is read point by point as the fast engine reads it
(``_point_flux``), and a row is the transposed contractions of the weighted
flux.

On axis-aligned boxes the tables are physical (derivatives divided by the
cell's extent). On other cells (a curved or rotated map) they are the unit
cell's, and the geometry enters pointwise: the physical jets are ``M``
times the reference ones (``M`` holds ``J^-T`` and, at order 2, the second
derivatives of the map), so the flux and its tangent ``D`` are folded as
``M^T N det J`` and ``M^T D M det J``.

The linearised operator is a :class:`SumFactorisedOperator`, which a block
linearisation stores in place of the element matrices: the folded tangent
``D`` at every point (``"points"``), or, for a form and a geometry whose
``D`` is the same at every point, that ``D`` and the global 1D matrices of
the axes (``"kronecker"``: a sum of Kronecker products, applied on the
tensor grid of the DOFs with no gather). Its diagonal, element matrices and
patch blocks come from the same data.

Anything else (another basis, several spaces, a form reading a third
derivative, a post-processed space) keeps the existing path; see the NOTES.
"""

from __future__ import annotations

import dataclasses
import functools
import itertools
import math
from typing import Any, NamedTuple

import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.tensor_factors import (
    TensorFactor,
    tensor_factor_of,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.utils.bounded_cache import BoundedCache
from scimba_jax.utils.padded_batch import pad_axis
from scimba_jax.utils.scimba_pytree import (
    ScimbaPytree,
    _HashableArray,
    dynamic,
    static,
)

#: Quadrature points per batch of the point program (its intermediates).
POINTS_PER_BATCH = 1 << 16

#: Relative gap under which two tables, or two values of ``D``, are equal.
TOLERANCE = 1e-11

#: Patches per batch when patch blocks are computed (their intermediates).
PATCHES_PER_BATCH = 1024

#: Quadrature points up to which a constant ``D`` is verified at every point.
POINT_CHECK_LIMIT = 100_000

#: Points of the random sample that verifies a structurally constant ``D``
#: beyond :data:`POINT_CHECK_LIMIT`.
POINT_CHECK_SAMPLE = 100_000

#: A ``"points"`` operator of a mapped layout, a vector field or an order-2
#: form replaces the element matrices when an element matrix holds at least
#: this many times the entries of ``D`` per cell (kept entries times
#: ``q^d``); below, its small contractions lose to the fast engine's dense
#: products. Measured (NOTES): ratio 7.1 wins (3D tricubic Laplacian 1.9x,
#: Q3 elasticity 1.5x), 3.0 loses (Q2 2x, Q2 elasticity 1.5x), below 1 loses
#: by 4x (mapped biharmonic).
POINTS_DENSE_RATIO = 5.0

#: BACKEND DIFFERENCE (torch): whether the extensions (mapped layouts, vector
#: fields, order-2 forms, container patches) are used on torch. Off: torch's
#: contractions of these small permuted tensors are 5x JAX's (three of them
#: 2.1 against 0.43 ms at 16^3, tricubic), so a mapped tricubic product was
#: 14.1 against 7.2 ms for the element matrices at 16^3, a box biharmonic
#: Kronecker one 1.7 against 0.8 ms at 8^3 (NOTES). Same results either way.
EXTENDED_ON_TORCH = False

_CELLS = "ABCDEF"
_ROWS = "ijklmn"
_COLS = "opqrst"
_QUAD = "uvwxyz"


# ----------------------------------------------------------------------------
# Static description: the tensor layout of a space, and the plan of a scheme
# ----------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class TensorLayout:
    """The tensor structure of a space, checked (frozen: it sits in the aux_data).

    Args:
        dim: The dimension.
        n_cells: Cells per axis.
        n_local: Local 1D functions per axis.
        n_global: Global 1D functions per axis.
        n_q: Gauss points per axis.
        factor: The basis's 1D factors.
        local_1d: Per axis, ``(n_cells_a, n_local_a)``: the global 1D index of
            each local 1D function.
        tensor_to_flat: ``(prod n_global,)``: the flat DOF of each tensor index.
        flat_to_tensor: ``(n_dofs,)``: its inverse.
        band: Per axis, the largest ``|g - g'|`` of two coupled 1D functions.
        mapped: The cells are not axis-aligned boxes: unit-cell tables and
            the geometry at every point.
    """

    dim: int
    n_cells: tuple
    n_local: tuple
    n_global: tuple
    n_q: int
    factor: TensorFactor
    local_1d: tuple
    tensor_to_flat: _HashableArray
    flat_to_tensor: _HashableArray
    band: tuple
    mapped: bool = False

    @property
    def n_elements(self) -> int:
        """Number of cells."""
        return math.prod(self.n_cells)

    @property
    def nb(self) -> int:
        """Local functions per cell."""
        return math.prod(self.n_local)

    @functools.cached_property
    def identity_order(self) -> bool:
        """Whether the flat DOFs are the tensor indices in C order."""
        flat = self.tensor_to_flat.array
        return bool(np.array_equal(flat, np.arange(flat.size)))


@dataclasses.dataclass(frozen=True)
class SumFactorisationPlan:
    """What a scheme's volume operator is made of (frozen: aux_data).

    Args:
        layout: The space's :class:`TensorLayout`.
        kronecker: Whether ``D`` is the same at every point (probed with the
            model's coefficients perturbed and random jets, at every cell).
        kept: The entries ``(test component, test jet, trial component, trial
            jet)`` of ``D`` ever non-zero (after the geometry is folded in).
        n_comp: Components of the field (one scalar basis for all).
        order: Highest derivative of the jets: 1 or 2.
    """

    layout: TensorLayout
    kronecker: bool
    kept: tuple
    n_comp: int = 1
    order: int = 1


def _chunker(n: int, batch: int) -> tuple:
    """``(split, n_chunks)``: ``split`` pads a leading axis of ``n`` to full batches."""
    n_chunks = -(-n // batch)
    pad = n_chunks * batch - n

    def split(a):
        if pad:
            a = scimba.xp.concatenate([a, a[:pad]])
        return a.reshape((n_chunks, batch) + tuple(a.shape[1:]))

    return split, n_chunks


def jet_orders(dim: int, order: int) -> tuple:
    """Per jet entry, its derivative order along each axis.

    Entry 0 is the value, ``1 + a`` the derivative along ``a``, then (order 2)
    the Hessian's upper triangle in ``np.triu_indices`` order, the fast
    engine's convention.

    Args:
        dim: The dimension.
        order: 1 or 2.

    Returns:
        A tuple of ``dim``-tuples.
    """
    out = [(0,) * dim]
    for a in range(dim):
        out.append(tuple(int(b == a) for b in range(dim)))
    if order == 2:
        for i, j in _upper_pairs(dim):
            out.append(tuple(int(b == i) + int(b == j) for b in range(dim)))
    return tuple(out)


def _upper_pairs(dim: int) -> list:
    """``np.triu_indices(dim)`` as Python pairs (read in compiled code too)."""
    return [(i, j) for i in range(dim) for j in range(i, dim)]


# ----------------------------------------------------------------------------
# Detection (concrete, at the scheme's preparation)
# ----------------------------------------------------------------------------


def _tensor_numbering(conn: np.ndarray, n_cells: tuple, n_local: tuple) -> tuple:
    """Per axis the 1D numbering of the local functions, and the tensor-to-flat map."""
    dim = len(n_cells)
    local_1d, n_global = [], []
    for axis in range(dim):
        unit = [0] * dim
        cells, slots = [], []
        for c in range(n_cells[axis]):
            unit[axis] = c
            cells.append(int(np.ravel_multi_index(tuple(unit), n_cells)))
        unit = [0] * dim
        for i in range(n_local[axis]):
            unit[axis] = i
            slots.append(int(np.ravel_multi_index(tuple(unit), n_local)))
        dofs = conn[np.asarray(cells)][:, np.asarray(slots)]  # (C_a, n_a)
        _, first, inverse = np.unique(dofs.reshape(-1), True, True)
        rank = np.empty_like(first)
        rank[np.argsort(first, kind="stable")] = np.arange(first.size)
        local_1d.append(rank[inverse.reshape(-1)].reshape(dofs.shape))
        n_global.append(int(first.size))
    n_elements, nb = conn.shape
    cell_idx = np.unravel_index(np.arange(n_elements), n_cells)
    slot_idx = np.unravel_index(np.arange(nb), n_local)
    tensor = np.zeros((n_elements, nb), dtype=np.int64)
    for axis in range(dim):
        g = local_1d[axis][cell_idx[axis][:, None], slot_idx[axis][None, :]]
        tensor = tensor * n_global[axis] + g
    size = math.prod(n_global)
    flat = np.full(size, -1, dtype=np.int64)
    flat[tensor.reshape(-1)] = conn.reshape(-1)
    n_dofs = int(conn.max()) + 1
    if (
        np.any(flat < 0)
        or not np.array_equal(flat[tensor.reshape(-1)], conn.reshape(-1))
        or size != n_dofs
        or not np.array_equal(np.sort(flat), np.arange(n_dofs))
    ):
        return None
    return tuple(local_1d), tuple(n_global), flat


def _axis_cells(n_cells: tuple, axis: int) -> np.ndarray:
    """The flat cells of the axis line through the origin, ``(n_cells_a,)``."""
    unit = np.zeros((n_cells[axis], len(n_cells)), dtype=np.int64)
    unit[:, axis] = np.arange(n_cells[axis])
    return np.ravel_multi_index(tuple(unit.T), n_cells)


def _cell_geometry(mesh: Any, cells: Any) -> tuple:
    """Corner ``F(0)`` and the Jacobian at three unit-cell points, per cell."""
    dim = int(mesh.dim)
    probes = scimba.xp.asarray(
        np.stack([np.full(dim, 0.5), np.full(dim, 0.2), np.linspace(0.1, 0.9, dim)])
    )

    def one(cell):
        forward = mesh._cell_forward(cell)
        corner = forward(scimba.xp.zeros(dim))
        jacobians = scimba.vmap(scimba.jacfwd(forward))(probes)
        return corner, jacobians

    return scimba.vmap(one)(cells)


_jitted_cell_geometry = scimba.jit(_cell_geometry)


def _boxes(mesh: Any, n_cells: tuple) -> bool:
    """Whether every cell is an axis-aligned box of extent ``c_a`` along ``a``."""
    dim = len(n_cells)
    cells = scimba.xp.arange(math.prod(n_cells))
    corner, jac = (np.asarray(a) for a in _jitted_cell_geometry(mesh, cells))
    scale = max(float(np.max(np.abs(jac))), 1e-300)
    if np.max(np.abs(jac - jac[:, :1])) > TOLERANCE * scale:
        return False
    j0 = jac[:, 0]
    diag = np.einsum("caa->ca", j0)
    off = j0 - np.einsum("ca,ab->cab", diag, np.eye(dim))
    if np.max(np.abs(off)) > TOLERANCE * scale or np.any(diag <= 0):
        return False
    grid_h = diag.reshape(n_cells + (dim,))
    grid_lo = corner.reshape(n_cells + (dim,))
    for axis in range(dim):
        for grid in (grid_h, grid_lo):
            values = np.moveaxis(grid[..., axis], axis, 0)
            ref = values.reshape(n_cells[axis], -1)[:, :1]
            gap = np.max(np.abs(values.reshape(n_cells[axis], -1) - ref))
            if gap > TOLERANCE * max(1.0, float(np.max(np.abs(grid)))):
                return False
    return True


def _tensor_rule(quad: Any, dim: int) -> int | None:
    """The 1D point count when ``quad`` is the C-order product of one Gauss rule."""
    if not isinstance(quad, UnitSquareTensorized) or int(quad.dim) != dim:
        return None
    t = np.asarray(quad.points_1d).reshape(-1)
    w = np.asarray(quad.weights_1d).reshape(-1)
    grid = np.stack(np.meshgrid(*([t] * dim), indexing="ij"), -1).reshape(-1, dim)
    weights = np.ones(1)
    for _ in range(dim):
        weights = (weights[:, None] * w[None, :]).reshape(-1)
    points = np.asarray(quad.volumic_points).reshape(-1, dim)
    if points.shape != grid.shape or np.max(np.abs(points - grid)) > 1e-13:
        return None
    if np.max(np.abs(np.asarray(quad.volumic_weights).reshape(-1) - weights)) > 1e-13:
        return None
    return int(t.size)


def _local_values(basis: Any, y: Any, cell: Any, mesh: Any) -> Any:
    """The local functions at one point, ``(nb, o)``."""
    local = getattr(basis, "local_basis", None)
    if local is None:
        return basis._local(cell, y)
    return local(y, cell, mesh)


def _check_cells(layout: TensorLayout) -> np.ndarray:
    """The cells the basis is checked on: every axis line, the corners, a few more."""
    n_cells = layout.n_cells
    cells = [_axis_cells(n_cells, a) for a in range(layout.dim)]
    corners = itertools.product(*[(0, n - 1) for n in n_cells])
    cells.append(np.ravel_multi_index(tuple(np.asarray(list(corners)).T), n_cells))
    rng = np.random.default_rng(0)
    cells.append(rng.integers(0, layout.n_elements, size=4))
    return np.unique(np.concatenate(cells))


def _basis_at(basis: Any, cells: Any, x: Any) -> tuple:
    """Basis and gradient at ``x[k]`` in ``cells[k]``, ``(K, q^d, nb, o[, d])``."""

    def at_point(cell, xq):
        def f(y):
            return _local_values(basis, y, cell, basis.mesh)

        return f(xq), scimba.jacfwd(f)(xq)

    def one(cell, xc):
        return scimba.vmap(lambda xq: at_point(cell, xq))(xc)

    return scimba.lax.map(lambda args: one(*args), (cells, x))


_jitted_basis_at = scimba.jit(_basis_at)


def _mapped_basis_at(basis: Any, cells: Any, y: Any) -> tuple:
    """The basis at ``F(y[k])`` in ``cells[k]``: values, physical gradients, ``J``."""
    mesh = basis.mesh
    unit = bool(getattr(mesh, "wants_unit_cell_points", False))

    def at_point(cell, yq):
        forward = mesh._cell_forward(cell)
        jac = scimba.jacfwd(forward)(yq)
        if unit:

            def g(z):
                return basis.local_basis_by_logical(z, cell, mesh)

            values = g(yq)
            ref = scimba.jacfwd(g)(yq)  # (nb, o, d) along the unit axes
            inv = scimba.xp.linalg.inv(jac)
            grads = scimba.xp.einsum("noi,ik->nok", ref, inv)
            return values, grads, jac

        def f(x):
            return _local_values(basis, x, cell, mesh)

        x = forward(yq)
        return f(x), scimba.jacfwd(f)(x), jac

    def one(cell, yc):
        return scimba.vmap(lambda yq: at_point(cell, yq))(yc)

    return scimba.lax.map(lambda args: one(*args), (cells, y))


_jitted_mapped_basis_at = scimba.jit(_mapped_basis_at)


def _basis_gap(variables: Any, layout: TensorLayout, cells: np.ndarray) -> float:
    """Largest relative gap between the basis and the products of its factors."""
    basis = variables.trial_basis
    tables = _jitted_axis_tables(basis.mesh, layout, 1)
    tables = scimba.tree_util.tree_map(np.asarray, tables)
    sub = np.unravel_index(cells, layout.n_cells)
    x = np.stack(
        [_cell_points(tables, tuple(int(s[k]) for s in sub)) for k in range(len(cells))]
    )
    if layout.mapped:
        values, grads, jac = (
            np.asarray(a)[None]
            for a in _jitted_mapped_basis_at(
                basis, scimba.xp.asarray(cells), scimba.xp.asarray(x)
            )
        )
    else:
        values, grads = (
            np.asarray(a)[None]
            for a in _jitted_basis_at(
                basis, scimba.xp.asarray(cells), scimba.xp.asarray(x)
            )
        )
        jac = None
    one = tuple(t[None] for t in tables.values), tuple(t[None] for t in tables.slopes)
    return float(_gaps(values, grads, jac, *one, layout, sub)[0])


def _gaps(values, grads, jac, factor_values, factor_slopes, layout, sub) -> np.ndarray:
    """Per member (leading axis ``P``), the gap of :func:`_basis_gap`."""
    dim = layout.dim
    if values.ndim == 4:
        values, grads = values[..., None], grads[..., None, :]
    inv = None if jac is None else np.linalg.inv(jac)  # (P, K, q, d, d)
    gaps = np.zeros(values.shape[0])
    for k in range(values.shape[1]):
        b = [factor_values[a][:, sub[a][k]] for a in range(dim)]  # (P, q, n_a)
        g = [factor_slopes[a][:, sub[a][k]] for a in range(dim)]
        expected_value = _outer(b)  # (P, q^d, nb)
        expected = np.stack(
            [
                _outer([g[e] if e == a else b[e] for e in range(dim)])
                for a in range(dim)
            ],
            -1,
        )  # (P, q^d, nb, d)
        if inv is not None:
            expected = np.einsum("pqni,pqik->pqnk", expected, inv[:, k])
        for o in range(values.shape[-1]):
            v = values[:, k][..., o]  # (P, q^d, nb)
            scale = np.maximum(1.0, np.max(np.abs(v), axis=(1, 2)))
            gaps = np.maximum(
                gaps, np.max(np.abs(v - expected_value), axis=(1, 2)) / scale
            )
            gr = grads[:, k][..., o, :]  # (P, q^d, nb, d)
            scale = np.maximum(1.0, np.max(np.abs(gr), axis=(1, 2, 3)))
            gaps = np.maximum(
                gaps, np.max(np.abs(gr - expected), axis=(1, 2, 3)) / scale
            )
    return gaps


def _group_mapped_basis(bases: Any, cells: Any, y: Any):
    """:func:`_mapped_basis_at` of stacked bases, ``y`` the same for all."""
    return scimba.lax.map(lambda basis: _mapped_basis_at(basis, cells, y), bases)


_jitted_group_mapped_basis = scimba.jit(_group_mapped_basis)


def _outer(factors: list) -> np.ndarray:
    """``(..., q^d, n^d)``: the C-order product of ``(..., q, n_a)`` factors."""
    out = factors[0]
    for f in factors[1:]:
        *lead, q0, n0 = out.shape
        q1, n1 = f.shape[-2:]
        out = (out[..., :, None, :, None] * f[..., None, :, None, :]).reshape(
            *lead, q0 * q1, n0 * n1
        )
    return out


def _cell_points(tables: Any, sub: tuple) -> np.ndarray:
    """The Gauss points of the cell of multi-index ``sub``, ``(q^d, d)``."""
    coords = [np.asarray(tables.coords[a][sub[a]]) for a in range(len(sub))]
    grid = np.stack(np.meshgrid(*coords, indexing="ij"), -1)
    return grid.reshape(-1, len(sub))


def _components(variables: Any) -> int | None:
    """The components of a nodal space sharing its scalar basis, or ``None``."""
    from scimba_jax.linear_approximation.galerkin.fem.fast_assembly import (
        _nodal_contract,
    )
    from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE

    if not isinstance(variables, VariablesFE) or not _nodal_contract(variables):
        return None
    if variables.post_processing is not None:
        return None
    n_comp = int(variables.dofsl.shape[-1])
    if int(variables.trial_basis.out_dim) not in (1, n_comp):
        return None
    return n_comp


def tensor_layout(variables: Any, stable: bool = False) -> TensorLayout | None:
    """The checked tensor layout of a space, or ``None`` if it is not one.

    Concrete only (it evaluates the basis and the mesh). A mesh evaluated at
    unit-cell points (a patch of a block mesh) and a stable plan (a patch of
    a container: the plan must not depend on the patch's geometry) take the
    mapped layout, boxes included.

    Args:
        variables: A ``VariablesFE``.
        stable: Whether the plan is a container patch's stable one.

    Returns:
        The layout, or ``None``.
    """
    layout = _unchecked_layout(variables, stable)
    if layout is None or _basis_gap(variables, layout, _check_cells(layout)) > 1e-10:
        return None
    return layout


def _unchecked_group_layout(variables: list, stable: bool) -> TensorLayout | None:
    """The layout every space of a group shares, before the check of the bases."""
    layouts = [_unchecked_layout(v, stable) for v in variables]
    layout = layouts[0]
    if layout is None or any(other != layout for other in layouts[1:]):
        return None
    return layout


def _group_layout_checks(variables: list, layout: TensorLayout) -> bool:
    """Whether every basis of a group is the tensor product of the layout's factors."""
    cells = _check_cells(layout)
    gaps = None
    if layout.mapped and len(variables) > 1:
        gaps = _group_gaps(variables, layout, cells)
    if gaps is None:
        gaps = [_basis_gap(v, layout, cells) for v in variables]
    return max(gaps) <= 1e-10


def _group_gaps(variables: list, layout: TensorLayout, cells: np.ndarray) -> Any:
    """:func:`_basis_gap` of every space of a mapped layout, one compiled call."""
    from scimba_jax.utils.scimba_pytree import stack_pytrees

    bases = stack_pytrees(*[v.trial_basis for v in variables], host=True)
    tables = scimba.tree_util.tree_map(
        np.asarray, _jitted_group_axis_tables(bases.mesh, layout, 1)
    )
    if any(not np.array_equal(c, c[:1].repeat(c.shape[0], 0)) for c in tables.coords):
        return None
    first = scimba.tree_util.tree_map(lambda a: a[0], tables)
    sub = np.unravel_index(cells, layout.n_cells)
    y = np.stack(
        [_cell_points(first, tuple(int(s[k]) for s in sub)) for k in range(len(cells))]
    )
    values, grads, jac = (
        np.asarray(a)
        for a in _jitted_group_mapped_basis(
            bases, scimba.xp.asarray(cells), scimba.xp.asarray(y)
        )
    )
    return _gaps(values, grads, jac, tables.values, tables.slopes, layout, sub)


def _unchecked_layout(variables: Any, stable: bool) -> TensorLayout | None:
    """:func:`tensor_layout` without the check of the basis against its factors."""
    if _components(variables) is None:
        return None
    basis = variables.trial_basis
    factor = tensor_factor_of(basis)
    mesh = getattr(basis, "mesh", None)
    if factor is None or not isinstance(mesh, Mesh):
        return None
    from scimba_jax.linear_approximation.meshes.mesh import _mapping_is_trainable

    if _mapping_is_trainable(mesh.mapping):
        return None  # a moving geometry: the plan would freeze it
    dim = int(mesh.dim)
    if int(getattr(mesh, "ambient_dim", None) or dim) != dim:
        return None  # a surface: the jets are ambient derivatives
    n_cells = tuple(int(n) for n in np.atleast_1d(mesh.n_cells))
    if len(n_cells) != dim:
        return None
    n_q = _tensor_rule(mesh.ref_quad, dim)
    n_local = tuple(factor.size(a, dim) for a in range(dim))
    if n_q is None or math.prod(n_local) != int(basis.nb_basis):
        return None
    conn = np.asarray(variables.connectivity)
    numbering = _tensor_numbering(conn, n_cells, n_local)
    if numbering is None:
        return None
    mapped = stable or mesh.wants_unit_cell_points or not _boxes(mesh, n_cells)
    local_1d, n_global, flat = numbering
    band = tuple(int(np.max(t.max(1) - t.min(1))) for t in local_1d)
    inverse = np.empty_like(flat)
    inverse[flat] = np.arange(flat.size)
    layout = TensorLayout(
        dim=dim,
        n_cells=n_cells,
        n_local=n_local,
        n_global=n_global,
        n_q=n_q,
        factor=factor,
        local_1d=tuple(_HashableArray(t) for t in local_1d),
        tensor_to_flat=_HashableArray(flat),
        flat_to_tensor=_HashableArray(inverse),
        band=band,
        mapped=mapped,
    )
    return layout


def plan_for(
    scheme: Any, group: list | None = None, shared: Any = None
) -> SumFactorisationPlan | None:
    """The plan of a scheme's sum-factorised volume operator, or ``None``.

    One space and one equation, a tensor layout, a form readable with jets of
    order 1 or 2 that reads no known field of another space. Concrete (run
    at the scheme's preparation, on a concrete copy).

    Args:
        scheme: An ``EllipticFEscheme`` (concrete).
        group: Stable plans only: the concrete schemes of a group of patches
            of one structure (``scheme`` among them). The plan is theirs:
            one layout, checked on every patch, and the union of the zero
            patterns probed on every patch (:func:`_group_kept`).
        shared: With ``group``: a dict memo of :func:`_shared_kept` over every
            patch of the container (``"schemes"``, the candidates), filled on
            first use; ``None``: the group's own probe.

    Returns:
        The plan, or ``None`` (the existing path then serves).

    Raises:
        ValueError: For a group of schemes without a stable plan.
    """
    from scimba_jax.linear_approximation.galerkin.fem.fast_assembly import (
        _form_order,
    )
    from scimba_jax.linear_approximation.galerkin.jet_probe import JetOrderError

    members = [scheme] if group is None else list(group)
    for member in members:
        variables = getattr(member, "variables_list", None)
        if variables is None or len(variables) != 1 or member.n_equations != 1:
            return None
        if getattr(member, "_nonlocal", ()):
            return None
    variables = scheme.variables_list
    stable = bool(getattr(scheme, "_stable_plan", False))
    if group is not None and not all(
        getattr(member, "_stable_plan", False) for member in members
    ):
        raise ValueError("a group plan is a stable plan (use_stable_plan).")
    # The layout unchecked first: the probe and the cost test below refuse
    # many plans, and the check of the bases against the factors is one
    # compiled program per patch structure (NOTES, "Cheap refusals first").
    spaces = [m.variables_list[0] for m in members]
    if group is None:
        layout = _unchecked_layout(variables[0], stable)
    else:
        layout = _unchecked_group_layout(spaces, stable)
    if layout is None:
        return None
    n_comp = _components(variables[0])
    try:
        order = _form_order(scheme)
        if order is None:
            return None
        draft = SumFactorisationPlan(
            layout=layout, kronecker=False, kept=(), n_comp=n_comp, order=order
        )
        if not _known_fields_supported(scheme, variables[0], draft):
            return None
        if group is None:
            kronecker, kept = _probe_form(scheme, draft, stable)
        else:
            kronecker, kept = False, None
            if shared is not None:
                found = shared.get((draft.n_comp, draft.order, draft.layout.dim))
                if found is None and "schemes" in shared:
                    found = _shared_kept(shared["schemes"], draft) or ()
                    shared[(draft.n_comp, draft.order, draft.layout.dim)] = found
                kept = found or None
            if kept is None:
                kept = _group_kept(members, draft)
    except JetOrderError:
        return None
    extended = layout.mapped or n_comp > 1 or order == 2
    if extended and scimba.get_backend() == "torch" and not EXTENDED_ON_TORCH:
        # BACKEND DIFFERENCE (torch): the fast engine's element matrices
        return None
    dense = (layout.nb * n_comp) ** 2  # an element matrix per cell
    stored = len(kept) * layout.n_q**layout.dim  # D per cell
    if not kronecker and extended and dense < POINTS_DENSE_RATIO * stored:
        # the fast engine's element matrices are the faster there (NOTES)
        return None
    if group is None:
        checked = _basis_gap(variables[0], layout, _check_cells(layout)) <= 1e-10
    else:
        checked = _group_layout_checks(spaces, layout)
    if not checked:
        return None
    return dataclasses.replace(draft, kronecker=kronecker, kept=kept)


def _zero_field_jet(plan: SumFactorisationPlan, dtype: Any = None) -> Any:
    """A zero field jet of the space (``n_comp`` times the jet's length)."""
    from scimba_jax.linear_approximation.galerkin.fem.fast_assembly import jet_length

    n = jet_length(plan.layout.dim, plan.order)
    return scimba.xp.zeros(plan.n_comp * n, dtype=dtype)


def _known_fields_supported(scheme: Any, var: Any, plan: SumFactorisationPlan) -> bool:
    """Whether every known field the form reads is read off this space's tables."""
    from scimba_jax.linear_approximation.galerkin.fem.fast_assembly import (
        _order_key,
        _point_flux,
    )
    from scimba_jax.linear_approximation.galerkin.fem.tensor_assembly import (
        _same_space,
    )
    from scimba_jax.physical_models.abstract_field_model import (
        static_fields_as_zeros,
    )
    from scimba_jax.physical_models.abstract_weak_form import record_known_fields

    dim = int(var.mesh.dim)
    # A form that reads no known field reads none on any patch of the same
    # structure: the trace is skipped for the others (NOTES).
    key = (_order_key(scheme), plan.order)
    if key in _READS_NO_KNOWN_FIELD:
        return True

    def flux(x, jet):
        return _point_flux(scheme, 0, 0, x, None, (jet,), None)

    # traced, not run (an eager evaluation compiled op by op: 0.4 s)
    with record_known_fields() as record, static_fields_as_zeros():
        scimba.eval_shape(flux, scimba.xp.zeros(dim), _zero_field_jet(plan))
    if not record:
        _READS_NO_KNOWN_FIELD[key] = True
        return True
    if plan.order != 1:
        return False
    return all(_same_space(space, var) for space, _ in record)


#: The structures (``fast_assembly._order_key``, jet order) whose form reads
#: no known field.
_READS_NO_KNOWN_FIELD = BoundedCache(256)


def _physical_points(mesh: Any, cells: Any, y: Any) -> Any:
    """``F_c(y)`` per entry, ``(n, d)``."""
    return scimba.vmap(lambda c, yq: mesh._cell_forward(c)(yq))(cells, y)


_jitted_physical_points = scimba.jit(_physical_points)


def _host_physical_points(mesh: Any, cells: np.ndarray, y: np.ndarray) -> np.ndarray:
    """:func:`_physical_points` on concrete cells and points, numpy."""
    from scimba_jax.mapping.mapping import mapped_points

    n_cells = tuple(int(n) for n in np.atleast_1d(getattr(mesh, "n_cells_static", ())))
    if len(n_cells) == y.shape[1] and getattr(mesh, "mapping", None) is not None:
        index = np.stack(np.unravel_index(np.asarray(cells), n_cells), -1)
        logical = (index + y) / np.asarray(n_cells, dtype=float)
        return np.asarray(mapped_points(mesh.mapping, scimba.xp.asarray(logical)))
    return np.asarray(
        _jitted_physical_points(mesh, scimba.xp.asarray(cells), scimba.xp.asarray(y))
    )


def _probe_form(scheme: Any, plan: SumFactorisationPlan, stable: bool = False):
    """``(kronecker, kept)``: random draws, a structural test, then the points."""
    from scimba_jax.linear_approximation.galerkin.fem.fast_assembly import jet_length

    layout = plan.layout
    dim, k = layout.dim, plan.n_comp
    n = jet_length(dim, plan.order)
    mesh = scheme.variables_list[0].mesh
    found: list = []

    def axis_tables():  # only an unmapped layout or a constant D reads them
        if not found:
            found.append(_jitted_axis_tables(mesh, layout, 1))
        return found[0]

    rng = np.random.default_rng(1)
    hits, constant = np.zeros((k, n, k, n), bool), True
    keys = scimba.random.split(scimba.random.key(3), 3)
    cells = np.arange(layout.n_elements)
    sub = np.unravel_index(cells, layout.n_cells)
    for draw in range(3):
        y = rng.uniform(0.05, 0.95, size=(layout.n_elements, dim))
        if layout.mapped:
            x = _host_physical_points(mesh, cells, y)
        else:
            corner = [np.asarray(c) for c in axis_tables().corner]
            extent = [np.asarray(e) for e in axis_tables().extent]
            x = np.stack(
                [corner[a][sub[a]] + extent[a][sub[a]] * y[:, a] for a in range(dim)],
                -1,
            )
        jets = rng.normal(size=(layout.n_elements, k, n))
        d = np.asarray(
            _jitted_probe_draw(
                scheme,
                plan,
                keys[draw],
                scimba.xp.asarray(cells),
                scimba.xp.asarray(x),
                scimba.xp.asarray(y),
                scimba.xp.asarray(jets),
            )
        )  # (E, k, n, k, n)
        hits |= np.any(d != 0, axis=0)
        scale = max(float(np.max(np.abs(d))), 1e-300)
        if np.max(np.abs(d - d[:1])) > TOLERANCE * scale:
            constant = False
    support = None
    if stable:
        constant = False
        support = _structural_support(n, dim)
    elif layout.mapped:
        gap, support = (
            np.asarray(a) for a in _jitted_geometry_summary(mesh, layout, plan.order)
        )
        if float(gap) > TOLERANCE:
            constant = False
    n_points = layout.n_elements * layout.n_q**dim
    if constant:
        if n_points <= POINT_CHECK_LIMIT:
            n_check = n_points
        elif _structurally_constant(scheme, plan):
            n_check = POINT_CHECK_SAMPLE
        else:
            constant = False
    if constant:
        coords = [np.asarray(c) for c in axis_tables().coords]  # (n_cells_a, q)
        for draw in range(2):
            if n_check == n_points:
                flat = np.arange(n_points)
            else:
                flat = rng.integers(0, n_points, size=n_check)
            index = np.unravel_index(flat, layout.n_cells + (layout.n_q,) * dim)
            point_cells = np.ravel_multi_index(index[:dim], layout.n_cells)
            x = np.stack([coords[a][index[a], index[dim + a]] for a in range(dim)], -1)
            y = x
            if layout.mapped:
                x = _host_physical_points(mesh, point_cells, x)
            gap, scale, seen = (
                np.asarray(a)
                for a in _jitted_point_check(
                    scheme,
                    plan,
                    scimba.random.key(11 + draw),
                    scimba.xp.asarray(point_cells),
                    scimba.xp.asarray(x),
                    scimba.xp.asarray(y),
                )
            )
            hits |= seen
            if float(gap) > TOLERANCE * max(float(scale), 1e-300):
                constant = False
                break
    if support is not None:
        # the folded pattern: (M^T D M)[a, b] reads D[j, l] with M[j, a], M[l, b]
        s = support.astype(np.int64)
        hits = np.einsum("ja,fjgl,lb->fagb", s, hits.astype(np.int64), s) > 0
    kept = tuple(tuple(int(i) for i in e) for e in zip(*np.nonzero(hits)))
    return constant, kept


def _structural_support(n: int, dim: int) -> np.ndarray:
    """The structural support of ``M`` (jets to physical jets), ``(n, n)``."""
    support = np.zeros((n, n), bool)
    support[0, 0] = True
    support[1:, 1:] = True
    support[1 : 1 + dim, 1 + dim :] = False
    return support


def _group_kept(schemes: list, plan: SumFactorisationPlan) -> tuple:
    """The kept entries of a stable plan shared by a group of patches."""
    from scimba_jax.linear_approximation.galerkin.fem.fast_assembly import jet_length
    from scimba_jax.utils.scimba_pytree import stack_pytrees

    layout = plan.layout
    dim, k = layout.dim, plan.n_comp
    n = jet_length(dim, plan.order)
    rng = np.random.default_rng(1)
    keys = scimba.random.split(scimba.random.key(3), 3)
    cells = scimba.xp.asarray(np.arange(layout.n_elements))
    stacked = stack_pytrees(*schemes, host=True)
    hits = np.zeros((k, n, k, n), bool)
    for draw in range(3):
        y = rng.uniform(0.05, 0.95, size=(layout.n_elements, dim))
        jets = rng.normal(size=(layout.n_elements, k, n))
        hits |= np.asarray(
            _jitted_group_hits(
                stacked,
                plan,
                keys[draw],
                cells,
                scimba.xp.asarray(y),
                scimba.xp.asarray(jets),
            )
        )
    s = _structural_support(n, dim).astype(np.int64)
    hits = np.einsum("ja,fjgl,lb->fagb", s, hits.astype(np.int64), s) > 0
    return tuple(tuple(int(i) for i in e) for e in zip(*np.nonzero(hits)))


#: Points per call of :func:`_shared_kept` (one shape at every level).
SHARED_PROBE_CHUNK = 4096


def _shared_kept(schemes: list, plan: SumFactorisationPlan) -> tuple | None:
    """:func:`_group_kept` of every patch of a container in one program, or None."""
    from scimba_jax.linear_approximation.galerkin.fem.fast_assembly import (
        _point_flux,
        jet_length,
    )
    from scimba_jax.linear_approximation.meshes.cell_family import (
        cell_family,
        cell_points,
    )
    from scimba_jax.physical_models.abstract_field_model import (
        static_fields_as_zeros,
    )
    from scimba_jax.physical_models.abstract_weak_form import (
        record_cell_context_reads,
        record_known_fields,
    )

    first = schemes[0]
    spaces = [s.variables_list[0] for s in schemes]
    if any(s.pde is not first.pde for s in schemes) or cell_family(spaces) is None:
        return None
    dim, k = plan.layout.dim, plan.n_comp
    n = jet_length(dim, plan.order)

    def flux(x, jet):
        return _point_flux(first, 0, 0, x, None, (jet,), None)

    with (
        record_known_fields() as known,
        record_cell_context_reads() as reads,
        static_fields_as_zeros(),
    ):
        scimba.eval_shape(flux, scimba.xp.zeros(dim), _zero_field_jet(plan))
    if known or reads:
        return None
    y_ref = scimba.to_numpy(spaces[0].mesh.ref_quad.volumic_points)
    x_all = cell_points(spaces, y_ref)[0]  # (cells, q, D), the family's cache
    rng = np.random.default_rng(1)
    keys = scimba.random.split(scimba.random.key(3), 3)
    hits = np.zeros((k, n, k, n), bool)
    size = SHARED_PROBE_CHUNK
    for draw in range(3):
        q = rng.integers(0, y_ref.shape[0], size=x_all.shape[0])
        x = x_all[np.arange(x_all.shape[0]), q]
        y = y_ref[q]
        jets = rng.normal(size=(x.shape[0], k, n))
        for start in range(0, x.shape[0], size):
            part = [pad_axis(a[start : start + size], size) for a in (x, y, jets)]
            hits |= np.asarray(
                _jitted_shared_hits(
                    first, plan, keys[draw], *(scimba.xp.asarray(a) for a in part)
                )
            )
    s = _structural_support(n, dim).astype(np.int64)
    hits = np.einsum("ja,fjgl,lb->fagb", s, hits.astype(np.int64), s) > 0
    return tuple(tuple(int(i) for i in e) for e in zip(*np.nonzero(hits)))


def _shared_hits(scheme: Any, plan: Any, key: Any, x: Any, y: Any, jets: Any):
    """Entries of ``D`` non-zero at some point (the first patch's form, any cell)."""
    cells = scimba.xp.zeros(x.shape[0], dtype=int)
    d = _probe_draw(scheme, plan, key, cells, x, y, jets)
    return scimba.xp.any(d != 0, axis=0)


_jitted_shared_hits = scimba.jit(_shared_hits, static_argnums=1)


def _group_hits(stacked: Any, plan: Any, key: Any, cells: Any, y: Any, jets: Any):
    """Entries of ``D`` non-zero at one draw on some patch of a stacked group."""

    def one(scheme):
        mesh = scheme.variables_list[0].mesh
        x = _physical_points(mesh, cells, y)
        d = _probe_draw(scheme, plan, key, cells, x, y, jets)
        return scimba.xp.any(d != 0, axis=0)

    # a loop over the members: the one-patch program's compilation
    return scimba.xp.any(scimba.lax.map(one, stacked), axis=0)


_jitted_group_hits = scimba.jit(_group_hits, static_argnums=1)


def _structurally_constant(scheme: Any, plan: SumFactorisationPlan) -> bool:
    """Whether ``D`` reads neither the point, the jets, a field nor the cell."""
    from scimba_jax.linear_approximation.galerkin.fem.fast_assembly import jet_length
    from scimba_jax.physical_models.abstract_weak_form import record_known_fields

    layout = plan.layout
    dim = layout.dim
    n_jet = jet_length(dim, plan.order)
    n = layout.n_elements
    one = (
        scimba.xp.zeros((1,), dtype=int),
        scimba.xp.zeros((1, dim)),
        scimba.xp.zeros((1, dim)),
        scimba.xp.zeros((1, plan.n_comp, n_jet)),
    )
    with record_known_fields() as record:
        scimba.eval_shape(lambda *a: _tangents_at(scheme, plan, *a), *one)
    if record:
        return False
    try:
        d = np.asarray(
            _jitted_nan_tangents(
                scheme,
                plan,
                scimba.xp.asarray(np.arange(n)),
                scimba.xp.asarray(np.full((n, dim), np.nan)),
                scimba.xp.asarray(np.full((n, dim), 0.5)),
                scimba.xp.asarray(np.full((n, plan.n_comp, n_jet), np.nan)),
            )
        )
    except Exception:  # a form that cannot read a NaN point: not structural
        return False
    if not np.all(np.isfinite(d)):
        return False
    scale = max(float(np.max(np.abs(d))), 1e-300)
    return bool(np.max(np.abs(d - d[:1])) <= TOLERANCE * scale)


def _nan_tangents(scheme: Any, plan: Any, cells: Any, x: Any, y: Any, jets: Any):
    """:func:`_tangents_at` with the static fields read as NaN (in the trace)."""
    from scimba_jax.physical_models.abstract_field_model import static_fields_as_nan

    with static_fields_as_nan():
        return _tangents_at(scheme, plan, cells, x, y, jets)


_jitted_nan_tangents = scimba.jit(_nan_tangents, static_argnums=1)


def _point_check(scheme: Any, plan: Any, key: Any, cells: Any, x: Any, y: Any):
    """``D`` at the given quadrature points, model perturbed and jets random."""
    import copy

    from scimba_jax.linear_approximation.galerkin.fem.fast_assembly import (
        _perturbed,
        jet_length,
    )

    k_model, k_jets = scimba.random.split(key)
    probe = copy.copy(scheme)
    probe.pde = _perturbed(scheme.pde, k_model)
    n = cells.shape[0]
    n_jet = jet_length(x.shape[-1], plan.order)
    jets = scimba.random.normal(k_jets, (n, plan.n_comp, n_jet), x.dtype)
    d0 = _tangents_at(probe, plan, cells[:1], x[:1], y[:1], jets[:1])[0]
    batch = min(n, POINTS_PER_BATCH)
    split = _chunker(n, batch)[0]

    def chunk(args):
        d = _tangents_at(probe, plan, *args)
        return (
            scimba.xp.max(scimba.xp.abs(d - d0)),
            scimba.xp.max(scimba.xp.abs(d)),
            scimba.xp.any(d != 0, axis=0),
        )

    gaps, scales, seen = scimba.lax.map(
        chunk, (split(cells), split(x), split(y), split(jets))
    )
    return scimba.xp.max(gaps), scimba.xp.max(scales), scimba.xp.any(seen, axis=0)


_jitted_point_check = scimba.jit(_point_check, static_argnums=1)


def _probe_draw(
    scheme: Any, plan: Any, key: Any, cells: Any, x: Any, y: Any, jets: Any
) -> Any:
    """``D`` at one point per cell, the model's float leaves perturbed by ``key``."""
    import copy

    from scimba_jax.linear_approximation.galerkin.fem.fast_assembly import (
        _perturbed,
    )

    probe = copy.copy(scheme)
    probe.pde = _perturbed(scheme.pde, key)
    return _tangents_at(probe, plan, cells, x, y, jets)


_jitted_probe_draw = scimba.jit(_probe_draw, static_argnums=1)


def _tangents_at(scheme: Any, plan: Any, cells: Any, x: Any, y: Any, jets: Any):
    """The physical ``D`` at one point per entry: ``(n, k, n_jet, k, n_jet)``."""

    def one(cell, xq, yq, jq):
        return _physical_flux(scheme, plan, cell, xq, yq, jq, True)[1]

    return scimba.vmap(one)(cells, x, y, jets)


def _physical_flux(
    sp: Any, plan: Any, cell: Any, x: Any, y: Any, jets: Any, tangents: bool
) -> tuple:
    """``N (k, n_jet)`` and, when asked, ``D (k, n_jet, k, n_jet)`` at a point."""
    from scimba_jax.linear_approximation.galerkin.fem.fast_assembly import (
        _field_jet,
        _point_flux,
        _point_tangents,
        _split_trial,
        layout_of,
    )

    var = sp.variables_list[0]
    dim = plan.layout.dim
    lay = layout_of(var, dim, plan.order)
    field = _field_jet(lay, jets, dim)
    x_hat = y if var.mesh.wants_unit_cell_points else None
    if not tangents:
        return _point_flux(sp, 0, cell, x, x_hat, (field,), None), None
    n, (d,) = _point_tangents(sp, 0, cell, x, x_hat, (field,), None, (0,))
    return n, _split_trial(lay, d, dim)


# ----------------------------------------------------------------------------
# Tables and geometry (in the trace: the geometry may be traced)
# ----------------------------------------------------------------------------


class AxisTables(NamedTuple):
    """Per axis: values, derivatives, weights, coordinates, corners, extents.

    ``values[a]``, ``slopes[a]``, ``curvs[a]`` (order 2, else empty):
    ``(n_cells_a, q, n_a)``; ``weights[a]``, ``coords[a]``: ``(n_cells_a,
    q)``; ``corner[a]``, ``extent[a]``: ``(n_cells_a,)``. Physical on boxes;
    unit-cell on a mapped layout (weights and coordinates of the unit
    interval, corner 0, extent 1). A named tuple: a pytree, returned by a jit.
    """

    values: tuple
    slopes: tuple
    weights: tuple
    coords: tuple
    corner: tuple
    extent: tuple
    curvs: tuple = ()


def _axis_tables(mesh: Any, layout: TensorLayout, order: int = 1) -> AxisTables:
    """The 1D tables of every axis, from the mesh and the factors."""
    dim = layout.dim
    t = scimba.xp.asarray(mesh.ref_quad.points_1d).reshape(-1)
    w = scimba.xp.asarray(mesh.ref_quad.weights_1d).reshape(-1)
    factor = layout.factor
    out = ([], [], [], [], [], [], [])
    for axis in range(dim):
        # the flat cells (c e_axis): arithmetic, no numpy (traced by dynamo)
        c_axis = scimba.xp.arange(layout.n_cells[axis])
        cells = c_axis * math.prod(layout.n_cells[axis + 1 :])
        unit = scimba.xp.asarray(np.eye(dim)[axis])

        def per_cell(c, cell, _axis=axis, _unit=unit):
            def at(s):
                return factor(s.reshape(1), _axis, c, cell, mesh)[0]

            values = factor(t, _axis, c, cell, mesh)
            slopes = scimba.vmap(scimba.jacfwd(at))(t)
            curvs = (
                scimba.vmap(scimba.jacfwd(scimba.jacfwd(at)))(t)
                if order == 2
                else slopes[:0]
            )
            if layout.mapped:
                lo = scimba.xp.zeros((), dtype=t.dtype)
                return values, slopes, curvs, w, t, lo, lo + 1.0
            forward = mesh._cell_forward(cell)
            lo = forward(scimba.xp.zeros(dim))[_axis]
            h = forward(_unit)[_axis] - lo
            return values, slopes / h, curvs / (h * h), w * h, lo + h * t, lo, h

        for store, value in zip(out, scimba.vmap(per_cell)(c_axis, cells)):
            store.append(value)
    values, slopes, curvs, weights, coords, corner, extent = (tuple(v) for v in out)
    return AxisTables(
        values, slopes, weights, coords, corner, extent, curvs if order == 2 else ()
    )


_jitted_axis_tables = scimba.jit(_axis_tables, static_argnums=(1, 2))


def _group_axis_tables(meshes: Any, layout: TensorLayout, order: int = 1):
    """:func:`_axis_tables` of stacked meshes (a leading member axis), in a loop."""
    return scimba.lax.map(lambda mesh: _axis_tables(mesh, layout, order), meshes)


_jitted_group_axis_tables = scimba.jit(_group_axis_tables, static_argnums=(1, 2))


def _by_order(tables: Any) -> tuple:
    """Per axis, the tables by derivative order: ``(values, slopes[, curvs])``."""
    out = []
    for a in range(len(tables.values)):
        row = (tables.values[a], tables.slopes[a])
        if tables.curvs:
            row = row + (tables.curvs[a],)
        out.append(row)
    return tuple(out)


def _jet_map(jac: Any, second: Any, dim: int, order: int) -> Any:
    """``M`` with physical jet ``= M @`` reference jet, ``(n_jet, n_jet)``."""
    xp = scimba.xp
    inv = xp.linalg.inv(jac)  # inv[i, k] = dy_i / dx_k
    zeros_col = xp.zeros((dim, 1), dtype=jac.dtype)
    head = xp.concatenate(
        [xp.ones((1, 1), dtype=jac.dtype), xp.zeros((1, dim), dtype=jac.dtype)], 1
    )
    grad = xp.concatenate([zeros_col, inv.T], 1)
    if order == 1:
        return xp.concatenate([head, grad], 0)
    h = dim * (dim + 1) // 2
    pairs = _upper_pairs(dim)
    full = xp.einsum("ik,jl->klij", inv, inv)
    quad = xp.stack([full[a, b] for a, b in pairs])  # (h, d, d) over (i, j)
    hess = xp.stack(
        [quad[:, i, j] + quad[:, j, i] if i != j else quad[:, i, j] for i, j in pairs],
        -1,
    )  # (h, h)
    t = xp.einsum("mij,nm->ijn", second, inv)
    from_grad = -xp.einsum("pij,ijn->pn", quad, t)  # (h, d)
    zh = xp.zeros((1 + dim, h), dtype=jac.dtype)
    top = xp.concatenate([xp.concatenate([head, grad], 0), zh], 1)
    bottom = xp.concatenate([xp.zeros((h, 1), dtype=jac.dtype), from_grad, hess], 1)
    return xp.concatenate([top, bottom], 0)


def _reads_curvature(mesh: Any) -> bool:
    """Whether the general path's Hessians on ``mesh`` carry the map's curvature."""
    if not getattr(mesh, "wants_unit_cell_points", False):
        return True
    return int(getattr(mesh, "inverse_expansion_order", 1)) >= 2


def _geometry(mesh: Any, cell: Any, y: Any, order: int) -> tuple:
    """``(x, M, |det J|)`` at the unit-cell point ``y`` of ``cell``."""
    forward = mesh._cell_forward(cell)
    dim = int(y.shape[-1])
    jac = scimba.jacfwd(forward)(y)
    second = None
    if order == 2:
        if _reads_curvature(mesh):
            second = scimba.jacfwd(scimba.jacfwd(forward))(y)
        else:
            second = scimba.xp.zeros((dim, dim, dim), dtype=jac.dtype)
    # |det J|: the volume weight of the mesh, positive on a reflected cell.
    det = scimba.xp.abs(scimba.xp.linalg.det(jac))
    return forward(y), _jet_map(jac, second, dim, order), det


def _geometry_summary(mesh: Any, layout: TensorLayout, order: int) -> tuple:
    """``(relative gap of (M, det) to the first point, M's support)``, every point."""
    tables = _axis_tables(mesh, layout, 1)
    cells, y = _points(tables, layout)
    _, m0, det0 = _geometry(mesh, cells[0], y[0], order)

    def at(cell, yq):
        _, m, det = _geometry(mesh, cell, yq, order)
        return m, det

    n = cells.shape[0]
    batch = min(n, POINTS_PER_BATCH)
    split = _chunker(n, batch)[0]

    def chunk(args):
        m, det = scimba.vmap(at)(*args)
        return (
            scimba.xp.max(scimba.xp.abs(m - m0)),
            scimba.xp.max(scimba.xp.abs(det - det0)),
            scimba.xp.any(m != 0, axis=0),
        )

    gap_m, gap_det, seen = scimba.lax.map(chunk, (split(cells), split(y)))
    tiny = 1e-300
    gap = scimba.xp.maximum(
        scimba.xp.max(gap_m)
        / scimba.xp.maximum(scimba.xp.max(scimba.xp.abs(m0)), tiny),
        scimba.xp.max(gap_det) / scimba.xp.maximum(scimba.xp.abs(det0), tiny),
    )
    return gap, scimba.xp.any(seen, axis=0)


_jitted_geometry_summary = scimba.jit(_geometry_summary, static_argnums=(1, 2))


# ----------------------------------------------------------------------------
# 1D contractions
# ----------------------------------------------------------------------------


def _contract(t: Any, table: Any, axis: int, dim: int, forward: bool) -> Any:
    """Contract the local axis ``axis`` of a cell tensor with a 1D table."""
    cells = _CELLS[:dim]
    loc = list(_ROWS[:dim])
    other = "z"
    src, dst = loc.copy(), loc.copy()
    if forward:
        dst[axis] = other
    else:
        src[axis] = other
    spec = (
        f"{cells}{''.join(src)},{cells[axis]}{other}{loc[axis]}->{cells}{''.join(dst)}"
    )
    return scimba.xp.einsum(spec, t, table)


def interpolate(theta: Any, tables: tuple, outputs: tuple) -> dict:
    """The jets ``outputs`` (per-axis derivative orders) at the points.

    Partial contractions are shared between outputs with the same orders
    along the last axes.

    Args:
        theta: ``(C..., n...)`` cell coefficients.
        tables: Per axis, the tables by derivative order (:func:`_by_order`).
        outputs: Per-axis derivative orders, one ``dim``-tuple per jet.

    Returns:
        ``{orders: (C..., q...)}``.
    """
    dim = len(tables)
    tensors = {(): theta}
    for axis in reversed(range(dim)):
        new = {}
        for key in sorted({out[axis:] for out in outputs}):
            new[key] = _contract(
                tensors[key[1:]], tables[axis][key[0]], axis, dim, True
            )
        tensors = new
    return {out: tensors[out] for out in outputs}


def integrate(components: dict, tables: tuple) -> Any:
    """``sum_jet T_jet^T N_jet``: the transposed contractions, ``(C..., n...)``.

    Args:
        components: ``{orders: (C..., q...)}``, against the test function's
            derivative of those per-axis orders.
        tables: Per axis, the tables by derivative order.

    Returns:
        The rows, ``(C..., n...)``.
    """
    dim = len(tables)
    for axis in range(dim):
        new = {}
        for key, t in components.items():
            part = _contract(t, tables[axis][key[0]], axis, dim, False)
            rest = key[1:]
            new[rest] = new[rest] + part if rest in new else part
        components = new
    return components[()]


# ----------------------------------------------------------------------------
# The operator
# ----------------------------------------------------------------------------


class SumFactorisedOperator(ScimbaPytree):
    """The volume Jacobian of a tensor space, in factorised form.

    Stored by a block linearisation in place of the element matrices.

    Args:
        plan: The scheme's :class:`SumFactorisationPlan`.
        values: Per axis ``(C_a, q, n_a)`` (cells along the axis).
        slopes: Per axis ``(C_a, q, n_a)``, first derivatives.
        weights: Per axis ``(C_a, q)``, weights.
        tangents: ``"points"``: per kept entry, the folded ``D`` times the
            weight at every point, ``(C..., q...)``; ``"kronecker"``: the
            folded ``D`` at one point, ``(k, n_jet, k, n_jet)``.
        col_scale: ``(n_dofs, k)``: the Dirichlet lifting's slope (columns).
        extra_cells: Cells carrying dense extra blocks (flux conditions).
        extra_blocks: ``(n_extra, nb k, nb k)``.
        bands: The Kronecker form's banded 1D matrices, when known.
        curvs: Per axis ``(C_a, q, n_a)`` second derivatives (order 2).
    """

    extra_cells = dynamic()
    extra_blocks = dynamic()
    #: The global 1D matrices of the Kronecker form (``None`` otherwise).
    bands = dynamic()

    def __init__(
        self,
        plan: SumFactorisationPlan,
        values: tuple,
        slopes: tuple,
        weights: tuple,
        tangents: Any,
        col_scale: Any,
        extra_cells: Any = None,
        extra_blocks: Any = None,
        bands: Any = None,
        curvs: tuple = (),
    ):
        self.plan = plan
        self.values = tuple(values)
        self.slopes = tuple(slopes)
        self.curvs = tuple(curvs)
        self.weights = tuple(weights)
        self.tangents = tangents
        self.col_scale = col_scale
        self.extra_cells = extra_cells
        self.extra_blocks = extra_blocks
        # assembled once (every product reads them)
        if bands is None and plan.kronecker:
            bands = _band_matrices(plan, self._tables(), self.weights)
        self.bands = bands

    # -- small helpers --------------------------------------------------------

    @property
    def layout(self) -> TensorLayout:
        """The space's layout."""
        return self.plan.layout

    def _tables(self) -> tuple:
        """Per axis, the tables by derivative order (:func:`_by_order`)."""
        return _by_order(self)

    def _orders(self) -> tuple:
        return jet_orders(self.layout.dim, self.plan.order)

    def _flat_index(self, connectivity: Any) -> Any:
        """``(n_cells, nb k)``: the flat DOF ``node k + component`` of each entry."""
        k = self.plan.n_comp
        comp = scimba.xp.arange(k)
        return (connectivity[:, :, None] * k + comp).reshape(connectivity.shape[0], -1)

    def with_extra(self, cells: Any, blocks: Any) -> "SumFactorisedOperator":
        """A copy with ``blocks`` added to the element matrices of ``cells``.

        Args:
            cells: ``(n,)`` cell indices.
            blocks: ``(n, nb, k, nb, k)`` or ``(n, nb k, nb k)``.

        Returns:
            The operator with the extra blocks.
        """
        width = self.layout.nb * self.plan.n_comp
        blocks = blocks.reshape(blocks.shape[0], width, width)
        cells = scimba.xp.asarray(cells)
        if self.extra_cells is not None:
            cells = scimba.xp.concatenate([self.extra_cells, cells])
            blocks = scimba.xp.concatenate([self.extra_blocks, blocks])
        return SumFactorisedOperator(
            self.plan,
            self.values,
            self.slopes,
            self.weights,
            self.tangents,
            self.col_scale,
            cells,
            blocks,
            self.bands,
            self.curvs,
        )

    # -- products -------------------------------------------------------------

    def apply(self, x: Any, connectivity: Any) -> Any:
        """``A x`` (Dirichlet rows not blended), ``(n_dofs, k)``.

        Args:
            x: ``(n_dofs, k)``.
            connectivity: The space's ``(n_cells, nb)`` table.

        Returns:
            ``(n_dofs, k)``.
        """
        leaves = scimba.tree_util.tree_leaves((self, x, connectivity))
        if not any(scimba.is_tracing(leaf) for leaf in leaves):
            # an eager caller: one compiled call (op by op, a vector Kronecker
            # product was 31 ms against 0.6 compiled, elasticity Q2 12^3)
            return _jitted_apply(self, x, connectivity)
        return self._apply(x, connectivity)

    def _apply(self, x: Any, connectivity: Any) -> Any:
        """``A x`` in the trace (see ``apply``)."""
        xs = x * self.col_scale
        if self.plan.kronecker:
            out = self._kronecker_apply(xs)
        else:
            out = self._points_apply(xs, connectivity)
        if self.extra_cells is not None:
            # dense blocks of the flux conditions: their columns carry the slope
            flat = self._flat_index(connectivity[self.extra_cells])
            local = scimba.xp.einsum(
                "eij,ej->ei", self.extra_blocks, x.reshape(-1)[flat]
            )
            out = (
                scimba.at(out.reshape(-1))[flat.reshape(-1)]
                .add(local.reshape(-1))
                .reshape(out.shape)
            )
        return out

    def _points_apply(self, xs: Any, connectivity: Any) -> Any:
        lay = self.layout
        k = self.plan.n_comp
        orders = self._orders()
        tables = self._tables()
        theta = xs[connectivity]  # (n_cells, nb, k)
        kept = self.plan.kept
        jets = {}
        for g in sorted({e[2] for e in kept}):
            inputs = tuple(sorted({orders[e[3]] for e in kept if e[2] == g}))
            cell_g = theta[:, :, g].reshape(lay.n_cells + lay.n_local)
            jets[g] = interpolate(cell_g, tables, inputs)
        flux: dict = {}
        for (f, alpha, g, beta), d in zip(kept, self.tangents):
            per = flux.setdefault(f, {})
            key = orders[alpha]
            term = d * jets[g][orders[beta]]
            per[key] = per[key] + term if key in per else term
        zero = None
        rows = []
        for f in range(k):
            if f in flux:
                rows.append(integrate(flux[f], tables).reshape(lay.n_elements, lay.nb))
            else:
                if zero is None:
                    zero = scimba.xp.zeros((lay.n_elements, lay.nb), dtype=xs.dtype)
                rows.append(zero)
        local = scimba.xp.stack(rows, -1)  # (n_cells, nb, k)
        n_dofs = xs.shape[0]
        return scimba.at(scimba.xp.zeros((n_dofs, k), dtype=xs.dtype))[
            connectivity.reshape(-1)
        ].add(local.reshape(-1, k))

    # -- Kronecker form: global 1D matrices -----------------------------------

    def _bands(self) -> dict:
        """``{(axis, kind): (N_a, 2 w_a + 1)}``: the global 1D matrices in bands."""
        return dict(zip(_band_keys(self.plan), self.bands))

    def _kronecker_terms(self) -> list:
        """``[(coefficient, f, g, per-axis (test, trial) orders)]``, kept entries."""
        return _kronecker_terms(self.plan, self.tangents)

    def _kronecker_apply(self, xs: Any) -> Any:
        lay = self.layout
        k = self.plan.n_comp
        grids = {}
        for g in range(k):
            column = xs[:, g]
            if not lay.identity_order:
                column = column[_device(lay.tensor_to_flat)]
            grids[g] = column.reshape(lay.n_global)
        bands = self._bands()
        memo: dict = {}

        def partial(g: int, kinds: tuple):
            # kinds: the types of axes dim - len(kinds) .. dim - 1
            if not kinds:
                return grids[g]
            if (g, kinds) not in memo:
                axis = lay.dim - len(kinds)
                memo[(g, kinds)] = _banded(
                    partial(g, kinds[1:]),
                    bands[(axis, kinds[0])],
                    axis,
                    lay.band[axis],
                )
            return memo[(g, kinds)]

        out: dict = {}
        for coefficient, f, g, kinds in self._kronecker_terms():
            term = coefficient * partial(g, kinds)
            out[f] = term if f not in out else out[f] + term
        columns = []
        for f in range(k):
            if f not in out:
                columns.append(scimba.xp.zeros((xs.shape[0],), dtype=xs.dtype))
                continue
            column = out[f].reshape(-1)
            if not lay.identity_order:
                column = column[_device(lay.flat_to_tensor)]
            columns.append(column)
        return scimba.xp.stack(columns, -1)

    # -- diagonal, element matrices, patch blocks -----------------------------

    def diagonal(self, connectivity: Any) -> Any:
        """``diag(A)``, ``(n_dofs, k)``, columns scaled as in :meth:`apply`.

        Args:
            connectivity: The space's table.

        Returns:
            ``(n_dofs, k)``.
        """
        lay = self.layout
        k = self.plan.n_comp
        n_dofs = self.col_scale.shape[0]
        dtype = self.col_scale.dtype
        columns: dict = {}
        if self.plan.kronecker:
            bands = self._bands()
            for coefficient, f, g, kinds in self._kronecker_terms():
                if f != g:
                    continue
                term = None
                for axis, kind in enumerate(kinds):
                    d = bands[(axis, kind)][:, lay.band[axis]]
                    term = d if term is None else (term[..., None] * d)
                term = coefficient * term
                columns[f] = term if f not in columns else columns[f] + term
            for f, term in list(columns.items()):
                term = term.reshape(-1)
                if not lay.identity_order:
                    term = term[_device(lay.flat_to_tensor)]
                columns[f] = term
        else:
            orders = self._orders()
            tables = self._tables()
            local: dict = {}
            for (f, alpha, g, beta), d in zip(self.plan.kept, self.tangents):
                if f != g:
                    continue
                products = tuple(
                    (
                        tables[axis][orders[alpha][axis]]
                        * tables[axis][orders[beta][axis]],
                    )
                    for axis in range(lay.dim)
                )
                term = integrate({(0,) * lay.dim: d}, products)
                local[f] = term if f not in local else local[f] + term
            for f, term in local.items():
                columns[f] = scimba.at(scimba.xp.zeros((n_dofs,), dtype=term.dtype))[
                    connectivity.reshape(-1)
                ].add(term.reshape(-1))
        out = scimba.xp.stack(
            [
                columns[f] if f in columns else scimba.xp.zeros((n_dofs,), dtype=dtype)
                for f in range(k)
            ],
            -1,
        )
        out = out * self.col_scale
        if self.extra_cells is not None:
            flat = self._flat_index(connectivity[self.extra_cells])
            extra = scimba.xp.einsum("eii->ei", self.extra_blocks)
            out = (
                scimba.at(out.reshape(-1))[flat.reshape(-1)]
                .add(extra.reshape(-1))
                .reshape(out.shape)
            )
        return out

    def fast_diagonalisation(self, idx: np.ndarray, held: np.ndarray) -> Any:
        """Exact inverses of cell-closure patch blocks, by fast diagonalisation.

        For a scalar Kronecker operator of order 1 whose ``D`` is diagonal (a
        mass and an axis-aligned diffusion), the block of the closure of cell
        ``c`` is ``c_0 M (x) M (x) M + sum_a k_a M (x) .. K_a .. (x) M`` on
        the 1D windows of ``c``. With ``V_a^T M_a V_a = I`` and ``V_a^T K_a
        V_a = Lambda_a`` (one small generalised eigenproblem per axis), its
        inverse is ``(x) V_a diag(1 / (c_0 + sum_a k_a lambda_a)) (x) V_a^T``.
        Held (Dirichlet) DOFs must be whole 1D lines of the window: their 1D
        rows are set to the identity, which decouples them, and the block's
        identity rows give them back unchanged (see ``KroneckerInverse``).

        Args:
            idx: ``(n_patch, width)`` flat DOFs (concrete), sorted per patch.
            held: ``(n_dofs,)`` bool, the DOFs whose rows are identity rows.

        Returns:
            The per-patch data of ``KroneckerInverse``, or ``None`` when the
            patches, the form or the held DOFs do not have that structure.
        """
        plan, lay = self.plan, self.layout
        dim = lay.dim
        if not plan.kronecker or self.extra_cells is not None:
            return None
        if plan.n_comp != 1 or plan.order != 1:
            return None
        if any(a != b for _, a, _, b in plan.kept):
            return None
        idx = np.asarray(idx)
        n_dofs = int(lay.flat_to_tensor.array.size)
        if idx.shape[1] != lay.nb or np.any(idx >= n_dofs):
            return None
        n_patch = idx.shape[0]
        coords = np.unravel_index(lay.flat_to_tensor.array[idx], lay.n_global)
        cells = np.zeros((n_patch, dim), dtype=np.int64)
        position = np.zeros((n_patch, idx.shape[1]), dtype=np.int64)
        for axis in range(dim):
            table = lay.local_1d[axis].array  # (C_a, n_a)
            start = np.full(lay.n_global[axis], -1, dtype=np.int64)
            start[table.min(1)] = np.arange(table.shape[0])
            cells[:, axis] = start[coords[axis].min(1)]
            inverse = np.full((table.shape[0], lay.n_global[axis]), -1, dtype=np.int64)
            inverse[np.arange(table.shape[0])[:, None], table] = np.arange(
                table.shape[1]
            )
            pos = inverse[cells[:, axis][:, None], coords[axis]]
            if np.any(cells[:, axis] < 0) or np.any(pos < 0):
                return None
            position = position * lay.n_local[axis] + pos
        # each patch is exactly its cell's closure: every local slot once
        if not np.array_equal(
            np.sort(position, axis=1),
            np.broadcast_to(np.arange(lay.nb), position.shape),
        ):
            return None
        held_local = np.zeros((n_patch, lay.nb), dtype=bool)
        np.put_along_axis(held_local, position, np.asarray(held)[idx], axis=1)
        grid = held_local.reshape((n_patch,) + lay.n_local)
        lines, predicted = [], np.zeros_like(grid)
        for axis in range(dim):
            other = tuple(1 + a for a in range(dim) if a != axis)
            line = np.all(grid, axis=other)  # (n_patch, n_a)
            shape = [n_patch] + [1] * dim
            shape[1 + axis] = lay.n_local[axis]
            predicted = predicted | line.reshape(shape)
            lines.append(line)
        if not np.array_equal(predicted, grid):
            return None
        rows, safe, keep, hold = [], [], [], []
        for axis in range(dim):
            w = lay.band[axis]
            window = lay.local_1d[axis].array[cells[:, axis]]  # (P, n_a)
            off = window[:, None, :] - window[:, :, None] + w
            inside = (off >= 0) & (off <= 2 * w)
            line = lines[axis]
            rows.append(window[:, :, None] + 0 * off)
            safe.append(np.clip(off, 0, 2 * w))
            keep.append((~line[:, :, None] & ~line[:, None, :] & inside).astype(float))
            hold.append(line.astype(float))
        as_device = lambda arrays: tuple(scimba.xp.asarray(a) for a in arrays)  # noqa: E731
        vectors, values, coef = _jitted_fd_spectra(
            self, as_device(rows), as_device(safe), as_device(keep), as_device(hold)
        )
        free = scimba.xp.asarray((~held_local).astype(np.float64))
        return (
            scimba.xp.asarray(position),
            scimba.xp.asarray(np.argsort(position, axis=1)),
            free,
            tuple(vectors),
            tuple(values),
            coef,
        )

    def element_matrices(self, connectivity: Any) -> Any:
        """The element matrices this operator stands for, ``(n_cells, nb, k, nb, k)``.

        Columns scaled by the lifting's slope, as the block assembly gives them.

        Args:
            connectivity: The space's table.

        Returns:
            The blocks.
        """
        lay = self.layout
        dim = lay.dim
        k = self.plan.n_comp
        nb = lay.nb
        orders = self._orders()
        tables = self._tables()
        cells = _CELLS[:dim]
        rows, cols, quad = _ROWS[:dim], _COLS[:dim], _QUAD[:dim]
        per_pair: dict = {}
        for index, (f, alpha, g, beta) in enumerate(self.plan.kept):
            ops = []
            specs = []
            for axis in range(dim):
                test = tables[axis][orders[alpha][axis]]
                trial = tables[axis][orders[beta][axis]]
                if self.plan.kronecker:
                    test = test * self.weights[axis][:, :, None]
                ops.append(scimba.xp.einsum("cqi,cqj->cqij", test, trial))
                specs.append(f"{cells[axis]}{quad[axis]}{rows[axis]}{cols[axis]}")
            if self.plan.kronecker:
                # one 1D matrix per axis cell, then their Kronecker product
                mats = [scimba.xp.sum(op, axis=1) for op in ops]
                spec = (
                    ",".join(f"{cells[a]}{rows[a]}{cols[a]}" for a in range(dim))
                    + f"->{cells}{rows}{cols}"
                )
                term = self.tangents[f, alpha, g, beta] * scimba.xp.einsum(spec, *mats)
            else:
                spec = f"{cells}{quad}," + ",".join(specs) + f"->{cells}{rows}{cols}"
                term = scimba.xp.einsum(spec, self.tangents[index], *ops)
            term = term.reshape(lay.n_elements, nb, nb)
            per_pair[(f, g)] = (
                term if (f, g) not in per_pair else per_pair[(f, g)] + term
            )
        zero = None
        grid = []
        for f in range(k):
            row = []
            for g in range(k):
                if (f, g) in per_pair:
                    row.append(per_pair[(f, g)])
                else:
                    if zero is None:
                        zero = scimba.xp.zeros(
                            (lay.n_elements, nb, nb), dtype=self.col_scale.dtype
                        )
                    row.append(zero)
            grid.append(scimba.xp.stack(row, -1))  # (n, nb, nb, k_g)
        blocks = scimba.xp.stack(grid, 2)  # (n, nb, k_f, nb, k_g)
        blocks = blocks * self.col_scale[connectivity][:, None, None, :, :]
        if self.extra_cells is not None:
            blocks = scimba.at(blocks)[self.extra_cells].add(
                self.extra_blocks.reshape(-1, nb, k, nb, k)
            )
        return blocks

    def kronecker_patch_blocks(self, idx: Any) -> Any:
        """``A[I, I]`` for every patch, from the global 1D matrices (Kronecker only).

        Args:
            idx: ``(n_patch, width)`` flat DOFs (``node k + component``),
                padded with ``n_dofs``; may be traced.

        Returns:
            ``(n_patch, width, width)``, zero on the padding, columns scaled.
        """
        lay = self.layout
        k = self.plan.n_comp
        n_nodes = int(lay.flat_to_tensor.array.size)
        n_dofs = n_nodes * k
        idx = scimba.xp.asarray(idx)
        real = idx < n_dofs
        safe_idx = scimba.xp.where(real, idx, 0)
        node, comp = safe_idx // k, safe_idx % k
        tensor = _device(lay.flat_to_tensor)[node]
        coords = []
        for axis in reversed(range(lay.dim)):
            coords.insert(0, tensor % lay.n_global[axis])
            tensor = tensor // lay.n_global[axis]
        bands = self._bands()
        terms = self._kronecker_terms()
        flat_scale = self.col_scale.reshape(-1)
        col = scimba.xp.concatenate(
            [flat_scale, scimba.xp.zeros(1, dtype=flat_scale.dtype)]
        )[scimba.xp.where(real, idx, n_dofs)]
        weight = col[:, None, :] * real[:, :, None]

        def chunk(args):
            g, c, m = args
            out = None
            for coefficient, f, h, kinds in terms:
                term = coefficient
                if k > 1:
                    term = term * ((c[:, :, None] == f) & (c[:, None, :] == h))
                for axis, kind in enumerate(kinds):
                    w = lay.band[axis]
                    gi = g[axis][:, :, None]
                    off = g[axis][:, None, :] - gi + w
                    inside = (off >= 0) & (off <= 2 * w)
                    entry = bands[(axis, kind)][gi, scimba.xp.clip(off, 0, 2 * w)]
                    term = term * scimba.xp.where(inside, entry, 0.0)
                out = term if out is None else out + term
            return out * m

        n_patch = int(idx.shape[0])
        batch = max(1, min(n_patch, PATCHES_PER_BATCH))
        if n_patch <= batch:
            return chunk((tuple(coords), comp, weight))
        split, n_chunks = _chunker(n_patch, batch)

        blocks = scimba.lax.map(
            chunk, (tuple(split(c) for c in coords), split(comp), split(weight))
        )
        return blocks.reshape((n_chunks * batch,) + tuple(weight.shape[1:]))[:n_patch]

    def separable_model(self) -> tuple | None:
        """A Kronecker sum standing for this operator, and whether it is exact.

        ``c_0 (x)_a M_a + sum_a c_a M_0 (x) .. K_a .. (x) M_{d-1}``, the global
        1D mass ``M_a`` and stiffness ``K_a`` of the operator's own tables
        (physical on boxes, the unit cell's on a mapped layout). ``c`` is the
        diagonal of ``D``: the constant one of a Kronecker form (exact when
        ``D`` is diagonal and no flux condition adds blocks), its mean over the
        points otherwise. Scalar fields and first-order forms only.

        Returns:
            ``((mass, stiff, coef), exact)``, or ``None``.
        """
        plan = self.plan
        if plan.n_comp != 1 or plan.order != 1:
            return None
        exact = (
            plan.kronecker
            and all(e[1] == e[3] for e in plan.kept)
            and self.extra_cells is None
        )
        if any(scimba.is_tracing(leaf) for leaf in scimba.tree_util.tree_leaves(self)):
            return self._separable_model(), exact
        return _jitted_separable_model(self), exact

    def _separable_model(self) -> tuple:
        """``(mass, stiff, coef)`` of :meth:`separable_model`, in the trace."""
        plan, lay = self.plan, self.layout
        tables = self._tables()
        mass, stiff = [], []
        for axis in range(lay.dim):
            values, slopes = tables[axis][0], tables[axis][1]
            w = self.weights[axis]
            mass.append(
                _dense_1d(
                    scimba.xp.einsum("cq,cqi,cqj->cij", w, values, values), lay, axis
                )
            )
            stiff.append(
                _dense_1d(
                    scimba.xp.einsum("cq,cqi,cqj->cij", w, slopes, slopes), lay, axis
                )
            )
        dtype = self.col_scale.dtype
        kept = list(plan.kept)
        coef = []
        if plan.kronecker:
            for a in range(1 + lay.dim):
                coef.append(
                    self.tangents[0, a, 0, a]
                    if (0, a, 0, a) in kept
                    else scimba.xp.zeros((), dtype=dtype)
                )
        else:
            # the tangents carry D times the weights: the mean of D is their
            # sum over the measure of the (unit or physical) tables
            total = None
            for w in self.weights:
                s = scimba.xp.sum(w)
                total = s if total is None else total * s
            for a in range(1 + lay.dim):
                entry = (0, a, 0, a)
                coef.append(
                    scimba.xp.sum(self.tangents[kept.index(entry)]) / total
                    if entry in kept
                    else scimba.xp.zeros((), dtype=dtype)
                )
        return tuple(mass), tuple(stiff), scimba.xp.stack(coef)


_jitted_apply = scimba.jit(lambda op, x, conn: op._apply(x, conn))
_jitted_separable_model = scimba.jit(lambda op: op._separable_model())


def _dense_1d(local: Any, layout: TensorLayout, axis: int) -> Any:
    """``(N_a, N_a)``: the 1D element matrices ``(C_a, n_a, n_a)`` summed globally."""
    n = layout.n_global[axis]
    g = layout.local_1d[axis].array
    flat = (g[:, :, None] * n + g[:, None, :]).reshape(-1)
    out = scimba.at(scimba.xp.zeros((n * n,), dtype=local.dtype))[
        scimba.xp.asarray(flat)
    ].add(local.reshape(-1))
    return out.reshape(n, n)


def separable_model_from_element_matrices(
    layout: TensorLayout, tables: Any, blocks: Any, cells: Any
) -> tuple:
    """The Kronecker sum closest to dense element matrices (least squares).

    ``c`` minimises ``sum_e ||A_e - c_0 T_0^e - sum_a c_a T_a^e||_F`` over
    ``cells`` (those without Dirichlet blends), ``T^e`` the cell's
    1D element matrices of the tables in Kronecker product. For the levels
    that store dense blocks (Galerkin coarse levels of a ``"points"``
    operator, spaces whose element matrices the fast engine keeps).

    Args:
        layout: The space's tensor layout.
        tables: Its :class:`AxisTables` (order 1).
        blocks: ``(n_cells, nb, 1, nb, 1)`` element matrices (or ``(n, nb, nb)``).
        cells: The flat indices of the cells fitted (may be traced).

    Returns:
        ``((mass, stiff, coef), exact)``, ``exact`` False.
    """
    return kronecker_sum_fit(layout, tables, blocks, cells), False


def kronecker_sum_fit(
    layout: TensorLayout, tables: Any, blocks: Any, cells: Any, mask: Any = None
) -> tuple:
    """``(mass, stiff, coef)`` of the least-squares Kronecker sum over ``cells``.

    ``mask`` (one weight per fitted cell) weighs the cells' misfits; ``None``
    weighs them all one.
    """
    dim = layout.dim
    n_cells = layout.n_elements
    a = scimba.xp.asarray(blocks).reshape((n_cells,) + layout.n_local * 2)[cells]
    # the C-order cell index per axis, by arithmetic (``cells`` may be traced)
    sub = [
        (cells // math.prod(layout.n_cells[axis + 1 :])) % layout.n_cells[axis]
        for axis in range(dim)
    ]
    mass, stiff, local = [], [], []
    for axis in range(dim):
        values, slopes = tables.values[axis], tables.slopes[axis]
        w = tables.weights[axis]
        m = scimba.xp.einsum("cq,cqi,cqj->cij", w, values, values)
        k = scimba.xp.einsum("cq,cqi,cqj->cij", w, slopes, slopes)
        mass.append(_dense_1d(m, layout, axis))
        stiff.append(_dense_1d(k, layout, axis))
        local.append((m[sub[axis]], k[sub[axis]]))
    rows, cols = _ROWS[:dim], _COLS[:dim]

    def factors(j):
        # T_j: the stiffness along axis j - 1, the mass elsewhere
        return [local[axis][1 if j == axis + 1 else 0] for axis in range(dim)]

    def total(per_cell_spec, *operands):
        if mask is None:
            return scimba.xp.einsum(per_cell_spec + "->", *operands)
        return scimba.xp.sum(mask * scimba.xp.einsum(per_cell_spec + "->e", *operands))

    spec_b = f"e{rows}{cols}," + ",".join(f"e{rows[x]}{cols[x]}" for x in range(dim))
    rhs = scimba.xp.stack([total(spec_b, a, *factors(j)) for j in range(dim + 1)])
    gram = []
    for j in range(dim + 1):
        row = []
        for m in range(dim + 1):
            prod = None
            for fj, fm in zip(factors(j), factors(m)):
                term = scimba.xp.einsum("eij,eij->e", fj, fm)
                prod = term if prod is None else prod * term
            row.append(scimba.xp.sum(prod if mask is None else mask * prod))
        gram.append(scimba.xp.stack(row))
    coef = scimba.xp.linalg.solve(scimba.xp.stack(gram), rhs)
    return tuple(mass), tuple(stiff), coef


def separable_kronecker_fit(
    layout: TensorLayout,
    tables: Any,
    blocks: Any,
    cells: Any,
    mask: Any = None,
    sweeps: int = 6,
) -> tuple:
    """``(mass, stiff, coef)``: a Kronecker sum with weighted 1D matrices.

    The coefficients of :func:`kronecker_sum_fit`, fitted cell by cell
    (``c_j(e)``, a ``(d + 1) x (d + 1)`` least squares per cell), then each
    stiffness term's field made separable, ``c_j(e) ~ prod_a f_{j,a}(e_a)``
    (rank one, alternating least squares weighted by ``mask``), and folded
    into the 1D matrices: ``K_a = sum_e f_{a+1,a}(e) k_e`` and ``M_a = sum_e
    g_a(e) m_e`` (``g_a`` the other terms' factors along ``a``, normalised,
    their geometric mean in 3D). The model ``c_0 M + sum_a M_0 (x) .. K_a ..
    (x) M_{d-1}`` is then exact for a separable metric: the pulled-back
    Laplacian of a polar sector (radial coefficient ``r``, angular ``1/r``),
    which the constant coefficients of :func:`kronecker_sum_fit` only
    average (a negative mass term there). The coefficients carry the
    scale: ``coef = (c_0, 1, ..., 1)``.

    Args:
        layout: The tensor layout.
        tables: Its 1D tables.
        blocks: The element matrices.
        cells: Every cell, in C order (the fields are read on the grid).
        mask: One weight per cell (0: a cell left out of the fit).
        sweeps: Sweeps of the alternating least squares.

    Returns:
        ``(mass, stiff, coef)`` as :func:`kronecker_sum_fit`.
    """
    xp = scimba.xp
    dim = layout.dim
    n_cells = layout.n_elements
    a = xp.asarray(blocks).reshape((n_cells,) + layout.n_local * 2)[cells]
    sub = [
        (cells // math.prod(layout.n_cells[axis + 1 :])) % layout.n_cells[axis]
        for axis in range(dim)
    ]
    m1d, k1d, local = [], [], []
    for axis in range(dim):
        values, slopes = tables.values[axis], tables.slopes[axis]
        w = tables.weights[axis]
        m = xp.einsum("cq,cqi,cqj->cij", w, values, values)
        k = xp.einsum("cq,cqi,cqj->cij", w, slopes, slopes)
        m1d.append(m)
        k1d.append(k)
        local.append((m[sub[axis]], k[sub[axis]]))
    rows, cols = _ROWS[:dim], _COLS[:dim]

    def factors(j):
        return [local[axis][1 if j == axis + 1 else 0] for axis in range(dim)]

    # c_j(e): the least squares of each cell alone
    spec_b = f"e{rows}{cols}," + ",".join(f"e{rows[x]}{cols[x]}" for x in range(dim))
    rhs = xp.stack(
        [xp.einsum(spec_b + "->e", a, *factors(j)) for j in range(dim + 1)], axis=-1
    )
    gram = []
    for j in range(dim + 1):
        row = []
        for m in range(dim + 1):
            prod = None
            for fj, fm in zip(factors(j), factors(m)):
                term = xp.einsum("eij,eij->e", fj, fm)
                prod = term if prod is None else prod * term
            row.append(prod)
        gram.append(xp.stack(row, axis=-1))
    gram = xp.stack(gram, axis=-2)  # (e, d + 1, d + 1)
    coef = xp.linalg.solve(gram, rhs[..., None])[..., 0]
    grid = tuple(int(n) for n in layout.n_cells)
    weight = xp.ones(coef.shape[0], coef.dtype) if mask is None else xp.asarray(mask)
    weight = weight.reshape(grid)
    letters = "abcdefgh"[:dim]

    def rank_one(field):
        # field ~ prod_a f_a(e_a), weighted alternating least squares
        top = xp.max(xp.abs(field))
        field = xp.maximum(field, 1e-6 * top)
        f = [xp.ones((n,), field.dtype) for n in grid]
        ones = xp.ones_like(field)
        for _ in range(sweeps):
            for axis in range(dim):
                others = [b for b in range(dim) if b != axis]
                spec = ",".join([letters, letters] + [letters[b] for b in others])
                out = "->" + letters[axis]

                def solve(w):
                    num = xp.einsum(spec + out, w, field, *[f[b] for b in others])
                    den = xp.einsum(spec + out, w, ones, *[f[b] ** 2 for b in others])
                    return num, den

                num, den = solve(weight)
                # a slice without a fitted cell (a Dirichlet side's row): its
                # own unweighted fit, not a zero coefficient
                num_all, den_all = solve(ones)
                fitted = den > 1e-12 * xp.max(den)
                value = xp.where(
                    fitted,
                    num / xp.where(fitted, den, 1.0),
                    num_all / xp.maximum(den_all, 1e-300),
                )
                f[axis] = xp.maximum(value, 1e-6 * top)
        return f

    per_term = [rank_one(coef[:, j].reshape(grid)) for j in range(1, dim + 1)]
    stiff_w, mass_w = [], []
    for axis in range(dim):
        # the stiffness term of this axis, the scale of the other axes folded in
        f = per_term[axis]
        scale = 1.0
        for b in range(dim):
            if b != axis:
                scale = scale * xp.mean(f[b])
        stiff_w.append(f[axis] * scale)
        logs = [
            xp.log(per_term[j][axis] / xp.mean(per_term[j][axis]))
            for j in range(dim)
            if j != axis
        ]
        mass_w.append(xp.exp(sum(logs) / len(logs)))
    mass = tuple(
        _dense_1d(mass_w[axis][:, None, None] * m1d[axis], layout, axis)
        for axis in range(dim)
    )
    stiff = tuple(
        _dense_1d(stiff_w[axis][:, None, None] * k1d[axis], layout, axis)
        for axis in range(dim)
    )
    total = xp.sum(weight)
    c0 = xp.maximum(xp.sum(weight.reshape(-1) * coef[:, 0]) / total, 0.0)
    out = xp.concatenate([c0[None], xp.ones((dim,), coef.dtype)])
    return mass, stiff, out


def _global_fd_data(model: tuple, lines: tuple, diag: Any, scaled: bool) -> tuple:
    """Fast diagonalisation of a Kronecker sum on the free DOFs of a tensor grid."""
    mass, stiff, coef = model
    dim = len(mass)
    dtype = mass[0].dtype
    vectors, values, mdiag, kdiag = [], [], [], []
    for axis in range(dim):
        held = lines[axis]
        keep = (1.0 - held)[:, None] * (1.0 - held)[None, :]
        eye = scimba.xp.eye(held.shape[0], dtype=dtype) * held[:, None]
        # The held indices decoupled with the eigenvalue -1, apart from the
        # free spectrum (>= 0): with +1, a free eigenvalue near 1 (unit-cell
        # tables of a mapped patch span it) mixed held and free vectors in
        # `eigh`, and the inverse was indefinite on the free DOFs (NOTES).
        m = mass[axis] * keep + eye
        k = stiff[axis] * keep - eye
        v, lam = _generalised_eigh(k[None], m[None])
        vectors.append(v[0])
        values.append(lam[0])
        mdiag.append(scimba.xp.diagonal(m))
        kdiag.append(scimba.xp.diagonal(k))

    def outer(per_axis):
        out = None
        for axis, d in enumerate(per_axis):
            shape = [1] * dim
            shape[axis] = d.shape[0]
            d = d.reshape(shape)
            out = d if out is None else out * d
        return out

    denominator = coef[0] + 0.0 * outer(values)
    model_diag = coef[0] * outer(mdiag)
    for axis in range(dim):
        shape = [1] * dim
        shape[axis] = values[axis].shape[0]
        denominator = denominator + coef[1 + axis] * values[axis].reshape(shape)
        factors = list(mdiag)
        factors[axis] = kdiag[axis]
        model_diag = model_diag + coef[1 + axis] * outer(factors)
    free = outer([1.0 - held for held in lines])
    # In the eigenbasis the held modes are the eigenvalue -1 ones (unit
    # vectors on the held indices): their denominator is never read on a
    # free DOF, set to 1 so that every other one is checked positive.
    modes = outer([(lam > -0.5).astype(dtype) for lam in values])
    denominator = scimba.xp.where(modes > 0.5, denominator, 1.0)
    if scaled:
        ratio = scimba.xp.where(free > 0.5, model_diag / diag, 1.0)
        scale = scimba.xp.sqrt(scimba.xp.where(ratio > 0.0, ratio, 1.0))
    else:
        scale = scimba.xp.ones_like(free)
    return tuple(vectors), denominator, free, scale


_jitted_global_fd_data = scimba.jit(_global_fd_data, static_argnums=(3,))


def fitted_separable_model(
    scheme: Any, blocks: Any, held: np.ndarray, model: str = "constant"
) -> tuple | None:
    """``(layout, (model, exact))`` fitted to the dense blocks of a tensor space.

    Eager only (the layout is checked on the concrete space); ``None`` for a
    space that is not a scalar tensor one, a form that is not of order 1, or
    traced blocks.

    Args:
        scheme: A one-space scheme (concrete).
        blocks: Its element matrices, ``n_cells nb^2`` entries (one component).
        held: ``(n_dofs,)`` bool, the identity rows.
        model: ``"constant"`` coefficients (:func:`kronecker_sum_fit`) or
            ``"separable"`` weighted 1D matrices (:func:`separable_kronecker_fit`).

    Returns:
        The layout and the fitted model, or ``None``.
    """
    if scimba.is_tracing(blocks):
        return None
    fitted = fitted_plan(scheme, blocks, held)
    if fitted is None:
        return None
    layout, tables, cells = fitted
    return layout, (_fit(model)(layout, tables, blocks, cells), False)


def fitted_plan(scheme: Any, blocks: Any, held: np.ndarray) -> tuple | None:
    """``(layout, tables, cells)`` of :func:`fitted_separable_model` (host).

    Args:
        scheme: A one-space scheme (concrete).
        blocks: Its element matrices (their shape only is read).
        held: ``(n_dofs,)`` bool, the identity rows.

    Returns:
        The tensor layout, its 1D tables and the fitted cells, or ``None``.
    """
    from scimba_jax.linear_approximation.galerkin.fem.fast_assembly import (
        _form_order,
    )

    if getattr(scheme, "_assembly", None) == "general":
        return None
    variables = scheme.variables_list[0]
    layout = tensor_layout(variables)
    if layout is None or _components(variables) != 1:
        return None
    if math.prod(blocks.shape) != layout.n_elements * layout.nb**2:
        return None  # several components
    try:
        if _form_order(scheme) != 1:
            return None
    except Exception:  # a form the jet probe cannot read: no model
        return None
    conn = np.asarray(variables.connectivity)
    cells = np.nonzero(~np.any(np.asarray(held)[conn], axis=1))[0]
    if cells.size == 0:
        cells = np.arange(layout.n_elements)
    tables = _jitted_axis_tables(variables.mesh, layout, 1)
    return layout, tables, scimba.xp.asarray(cells)


_jitted_fit = scimba.jit(
    lambda layout, tables, blocks, cells: separable_model_from_element_matrices(
        layout, tables, blocks, cells
    )[0],
    static_argnums=(0,),
)


def _fitted_mask(layout: TensorLayout, cells: Any) -> Any:
    """One weight per cell: 1 on the fitted ``cells``, 0 elsewhere."""
    mask = scimba.xp.zeros((layout.n_elements,))
    return scimba.at(mask)[scimba.xp.asarray(cells)].set(1.0)


_jitted_separable_fit = scimba.jit(
    lambda layout, tables, blocks, cells: separable_kronecker_fit(
        layout,
        tables,
        blocks,
        np.arange(layout.n_elements),
        _fitted_mask(layout, cells),
    ),
    static_argnums=(0,),
)


def _fit(model: str) -> Any:
    """The jitted fit of ``model`` (``"constant"`` or ``"separable"``)."""
    if model not in ("constant", "separable"):
        raise ValueError(f"model={model!r}: expected 'constant' or 'separable'.")
    return _jitted_fit if model == "constant" else _jitted_separable_fit


def held_grid_lines(grid: np.ndarray) -> list | None:
    """Per axis the held 1D indices, when ``grid`` (bool) is a union of whole lines."""
    dim = grid.ndim
    lines, predicted = [], np.zeros_like(grid)
    for axis in range(dim):
        other = tuple(a for a in range(dim) if a != axis)
        line = np.all(grid, axis=other) if other else grid.copy()
        shape = [1] * dim
        shape[axis] = grid.shape[axis]
        predicted = predicted | line.reshape(shape)
        lines.append(line)
    return lines if np.array_equal(predicted, grid) else None


def _held_lines(layout: TensorLayout, held: np.ndarray) -> list | None:
    """:func:`held_grid_lines` of the held DOFs of a tensor layout."""
    grid = np.asarray(held, dtype=bool)[layout.tensor_to_flat.array]
    return held_grid_lines(grid.reshape(layout.n_global))


class GlobalFDPlan(ScimbaPytree):
    """The structure of a global fast diagonalisation, for its refresh.

    What :func:`global_fast_diagonalisation` reads on the host (the held
    lines, the grid order) and, for a model fitted to dense blocks, the 1D
    tables and the fitted cells; :func:`global_fd_refresh` recomputes the
    data from new blocks on it by array operations only (solvers NOTES,
    "Structure and values: the refresh").

    Args:
        layout: The space's tensor layout (static).
        exact: Whether the model is the operator itself (static).
        lines: Per axis the held 1D indices, as floats.
        order: ``(tensor_to_flat, flat_to_tensor)`` or ``None``.
        tables: The 1D tables of a fitted model, or ``None`` (factorised
            blocks give their own model).
        cells: The fitted cells, or ``None``.
        model: The fitted model's kind (``"constant"``, ``"separable"``).
    """

    layout: Any = static(None)
    exact: bool = static(False)
    model: str = static("constant")
    lines: Any = None
    order: Any = None
    tables: Any = None
    cells: Any = None

    def __init__(
        self,
        layout: TensorLayout,
        exact: bool,
        lines: tuple,
        order: Any,
        tables: Any = None,
        cells: Any = None,
        model: str = "constant",
    ):
        self.layout = layout
        self.exact = bool(exact)
        self.lines = lines
        self.order = order
        self.tables = tables
        self.cells = cells
        self.model = model


def global_fd_plan(
    layout: TensorLayout,
    exact: bool,
    held: np.ndarray,
    fitted: tuple | None,
    model: str = "constant",
) -> GlobalFDPlan | None:
    """The :class:`GlobalFDPlan` of a level (host, once).

    Args:
        layout: The space's tensor layout.
        exact: Whether the model is the operator itself.
        held: ``(n_dofs,)`` bool, the identity rows.
        fitted: ``(tables, cells)`` of a model fitted to dense blocks, or
            ``None`` for factorised blocks.
        model: ``"constant"`` or ``"separable"``, the model fitted.

    Returns:
        The plan, or ``None`` when the held DOFs are not whole grid lines.
    """
    lines = _held_lines(layout, held)
    if lines is None:
        return None
    as_float = tuple(scimba.xp.asarray(line.astype(np.float64)) for line in lines)
    order = None
    if not layout.identity_order:
        order = (_device(layout.tensor_to_flat), _device(layout.flat_to_tensor))
    tables, cells = (None, None) if fitted is None else fitted
    return GlobalFDPlan(layout, exact, as_float, order, tables, cells, model)


def global_fd_refresh(plan: GlobalFDPlan, block: Any, diag: Any) -> tuple:
    """The data of :func:`global_fast_diagonalisation` for new blocks (traceable).

    The positivity checks of the set-up are not redone (no branch on
    values): the refreshed operator is assumed to keep the set-up's
    stiffness along every axis.

    Args:
        plan: What :func:`global_fd_plan` returned.
        block: The level's block (a :class:`SumFactorisedOperator`, or dense
            element matrices for a fitted model).
        diag: The operator's diagonal, flat.

    Returns:
        The data of :func:`global_fd_apply`.
    """
    layout = plan.layout
    if plan.tables is None:
        model = block._separable_model()
    elif plan.model == "separable":
        model = separable_kronecker_fit(
            layout,
            plan.tables,
            block,
            np.arange(layout.n_elements),
            _fitted_mask(layout, plan.cells),
        )
    else:
        model = separable_model_from_element_matrices(
            layout, plan.tables, block, plan.cells
        )[0]
    dtype = model[0][0].dtype
    lines = tuple(line.astype(dtype) for line in plan.lines)
    diag_grid = scimba.xp.reshape(diag, (-1,))
    if plan.order is not None:
        diag_grid = diag_grid[plan.order[0]]
    diag_grid = diag_grid.reshape(layout.n_global)
    vectors, denominator, free, scale = _global_fd_data(
        model, lines, diag_grid, not plan.exact
    )
    return vectors, denominator, free, scale, plan.order


def global_fast_diagonalisation(
    layout: TensorLayout, model: tuple, exact: bool, held: np.ndarray, diag: Any
) -> tuple | None:
    """The data of the global fast-diagonalisation smoother of a tensor level.

    Args:
        layout: The space's tensor layout.
        model: ``(mass, stiff, coef)`` of a separable model.
        exact: Whether the model is the operator itself (no scaling then).
        held: ``(n_dofs,)`` bool (concrete): the identity rows.
        diag: The operator's diagonal, flat (``n_dofs``).

    Returns:
        ``(data, sizes)`` for :func:`global_fd_apply`, or ``None`` when the
        held DOFs are not whole lines of the grid, the model is not positive
        or it is traced (eager only).
    """
    coef = model[2]
    if scimba.is_tracing(coef):
        return None  # the positivity of the model is checked on its values
    c = np.asarray(coef)
    # a mass alone (c_a = 0, a Runge-Kutta stage with a_ii = 0) is a Kronecker
    # product: the 1D generalised eigenvectors still diagonalise it (the
    # denominator is then c_0, checked positive below)
    if np.iscomplexobj(c) or not np.all(np.isfinite(c)):
        return None
    # a fitted mass alone has stiffness coefficients at rounding level (1e-18)
    tiny = 1e-12 * float(np.abs(c).max())
    if not np.all(c[1:] >= -tiny):
        return None  # a negative stiffness along an axis
    if np.any(c[1:] < 0.0):
        c = np.where(np.arange(c.size) > 0, np.maximum(c, 0.0), c)
        model = (model[0], model[1], scimba.xp.asarray(c, dtype=model[2].dtype))
    lines = _held_lines(layout, held)
    if lines is None:
        return None  # Dirichlet on part of a side: not a tensor sub-grid
    dtype = model[0][0].dtype
    as_float = tuple(
        scimba.xp.asarray(line.astype(np.float64)).astype(dtype) for line in lines
    )
    diag_grid = scimba.xp.asarray(diag).reshape(-1)
    if not layout.identity_order:
        diag_grid = diag_grid[_device(layout.tensor_to_flat)]
    diag_grid = diag_grid.reshape(layout.n_global)
    vectors, denominator, free, scale = _jitted_global_fd_data(
        model, as_float, diag_grid, not exact
    )
    # SPD: positive on the free DOFs (a fitted c_0 may be a rounding below 0)
    if not float(scimba.xp.min(denominator)) > 0.0:
        return None
    order = None
    if not layout.identity_order:
        order = (_device(layout.tensor_to_flat), _device(layout.flat_to_tensor))
    return (vectors, denominator, free, scale, order), tuple(layout.n_global)


def global_fd_apply(data: tuple, sizes: tuple):
    """``r -> S K^-1 S r`` on the free DOFs, ``r`` on the held ones (flat).

    Args:
        data: What :func:`global_fast_diagonalisation` returned first.
        sizes: The grid's shape.

    Returns:
        The action, flat to flat.
    """
    vectors, denominator, free, scale, order = data
    dim = len(vectors)
    letters = "abcdef"[:dim]

    def apply(r):
        grid = r if order is None else r[order[0]]
        grid = grid.reshape(sizes)
        t = grid.astype(vectors[0].dtype) * scale
        for axis in range(dim):
            dst = letters.replace(letters[axis], "z")
            t = scimba.xp.einsum(f"{letters[axis]}z,{letters}->{dst}", vectors[axis], t)
        t = t / denominator
        for axis in range(dim):
            src = letters.replace(letters[axis], "z")
            t = scimba.xp.einsum(f"{letters[axis]}z,{src}->{letters}", vectors[axis], t)
        out = (t * scale * free + grid * (1.0 - free)).reshape(-1).astype(r.dtype)
        return out if order is None else out[order[1]]

    return apply


def _kronecker_terms(plan: SumFactorisationPlan, tangents: Any) -> list:
    """``[(D entry, f, g, per-axis (test, trial) orders)]`` of the kept entries."""
    orders = jet_orders(plan.layout.dim, plan.order)
    return [
        (
            tangents[f, alpha, g, beta],
            f,
            g,
            tuple((orders[alpha][a], orders[beta][a]) for a in range(plan.layout.dim)),
        )
        for f, alpha, g, beta in plan.kept
    ]


def _fd_spectra(operator: Any, rows: tuple, safe: tuple, keep: tuple, hold: tuple):
    """Per patch and axis, the generalised eigenpairs of the 1D window matrices."""
    plan = operator.plan
    dim = plan.layout.dim
    dtype = operator.col_scale.dtype
    bands = operator._bands()
    vectors, values = [], []
    for axis in range(dim):
        eye = (
            scimba.xp.eye(rows[axis].shape[-1], dtype=dtype)[None]
            * hold[axis][:, :, None]
        )
        mats = []
        for kind in ((0, 0), (1, 1)):
            band = bands.get((axis, kind))
            mats.append(
                None
                if band is None
                else band[rows[axis], safe[axis]] * keep[axis] + eye
            )
        mass, stiff = mats
        v, lam = _generalised_eigh(eye if stiff is None else stiff, mass)
        vectors.append(v.astype(dtype))
        values.append(lam.astype(dtype))
    n_patch = rows[0].shape[0]
    coef = [
        operator.tangents[0, a, 0, a]
        if (0, a, 0, a) in plan.kept
        else scimba.xp.zeros((), dtype)
        for a in range(1 + dim)
    ]
    coef = scimba.xp.broadcast_to(scimba.xp.stack(coef), (n_patch, 1 + dim))
    return tuple(vectors), tuple(values), coef


_jitted_fd_spectra = scimba.jit(_fd_spectra)


def _generalised_eigh(stiff: Any, mass: Any) -> tuple:
    """``V``, ``lambda`` with ``K V = M V diag(lambda)``, ``V^T M V = I``, stacked."""
    d = scimba.xp.einsum("pii->pi", mass)
    s = 1.0 / scimba.xp.sqrt(d)
    m = mass * s[:, :, None] * s[:, None, :]
    k = stiff * s[:, :, None] * s[:, None, :]
    lower_inv = scimba.xp.linalg.inv(scimba.xp.linalg.cholesky(m))
    c = scimba.xp.einsum("pij,pjk,plk->pil", lower_inv, k, lower_inv)
    lam, w = scimba.xp.linalg.eigh(0.5 * (c + scimba.xp.swapaxes(c, 1, 2)))
    v = scimba.xp.einsum("pji,pjk->pik", lower_inv, w) * s[:, :, None]
    return v, lam


def as_element_matrices(blocks: Any, connectivity: Any) -> Any:
    """The element matrices of ``blocks``, factorised or already dense.

    For code that combines stored blocks arithmetically (a time scheme's
    ``M + a dt A``).

    Args:
        blocks: A :class:`SumFactorisedOperator` or element matrices.
        connectivity: The space's table.

    Returns:
        ``(n_cells, nb, k, nb, k)`` (or ``blocks`` itself when dense).
    """
    if isinstance(blocks, SumFactorisedOperator):
        return blocks.element_matrices(connectivity)
    return blocks


def coarse_layout(fine: TensorLayout, variables: Any) -> TensorLayout | None:
    """The layout of a coarse level's space, from the fine level's (or ``None``).

    The same 1D factors (by value) and rule; the coarse cells boxes (a
    mapped fine layout has no factorised coarse level); the DOFs a tensor
    grid. The basis itself is not checked again: its family was, on the fine
    level, and its factors are the same functions.

    Args:
        fine: The fine level's layout.
        variables: The coarse level's space.

    Returns:
        The coarse layout, or ``None``.
    """
    basis = getattr(variables, "trial_basis", None)
    mesh = getattr(basis, "mesh", None)
    if (
        fine.mapped
        or not isinstance(mesh, Mesh)
        or mesh.wants_unit_cell_points
        or tensor_factor_of(basis) != fine.factor
        or _tensor_rule(mesh.ref_quad, fine.dim) != fine.n_q
    ):
        return None
    n_cells = tuple(int(n) for n in np.atleast_1d(mesh.n_cells))
    numbering = _tensor_numbering(
        np.asarray(variables.connectivity), n_cells, fine.n_local
    )
    if numbering is None or not _boxes(mesh, n_cells):
        return None
    local_1d, n_global, flat = numbering
    inverse = np.empty_like(flat)
    inverse[flat] = np.arange(flat.size)
    return TensorLayout(
        dim=fine.dim,
        n_cells=n_cells,
        n_local=fine.n_local,
        n_global=n_global,
        n_q=fine.n_q,
        factor=fine.factor,
        local_1d=tuple(_HashableArray(t) for t in local_1d),
        tensor_to_flat=_HashableArray(flat),
        flat_to_tensor=_HashableArray(inverse),
        band=tuple(int(np.max(t.max(1) - t.min(1))) for t in local_1d),
    )


class KroneckerCoarsening(ScimbaPytree):
    """Galerkin coarsening of a Kronecker operator, without element matrices.

    With ``D`` constant on boxes and a rule exact on the products of the
    basis, ``P^T A_h P`` is the coarse space's operator with the same ``D``:
    the coarse 1D tables and ``D``, the coarse lifting's slope on the columns
    (the coarse level re-imposes its Dirichlet rows, as for element
    matrices).

    Args:
        coarse_scheme: The coarse level's scheme (one space).
        plan: The coarse plan (:func:`coarse_layout`, the fine ``kept``).
    """

    def __init__(self, coarse_scheme: Any, plan: SumFactorisationPlan):
        self.coarse_scheme = coarse_scheme
        self.plan = plan

    def set_dense_fallback(self, make: Any) -> None:
        """How dense fine element matrices are projected (built on first use).

        Kept outside the pytree (``_scimba_`` attributes).

        Args:
            make: ``dense fine blocks -> projector``.
        """
        self.__dict__["_scimba_dense_make"] = make
        self.__dict__["_scimba_dense_projector"] = None

    def __call__(self, fine_blocks: Any) -> Any:
        """The coarse operator.

        Args:
            fine_blocks: The fine level's Kronecker ``SumFactorisedOperator``,
                or dense element matrices (then projected by the fallback).

        Returns:
            The coarse one.

        Raises:
            ValueError: For dense fine blocks without a fallback.
        """
        if not isinstance(fine_blocks, SumFactorisedOperator):
            make = self.__dict__.get("_scimba_dense_make")
            if make is None:
                raise ValueError(
                    "a Kronecker coarsening was handed dense element matrices "
                    "and has no fallback projector."
                )
            if self.__dict__.get("_scimba_dense_projector") is None:
                self.__dict__["_scimba_dense_projector"] = make(fine_blocks)
            return self.__dict__["_scimba_dense_projector"](fine_blocks)
        leaves = scimba.tree_util.tree_leaves((self.coarse_scheme, fine_blocks))
        if any(scimba.is_tracing(leaf) for leaf in leaves):
            return _coarse_operator(self.coarse_scheme, self.plan, fine_blocks.tangents)
        # one compiled call at setup (eager, the tables compiled op by op)
        return _jitted_coarse_operator(
            self.coarse_scheme, self.plan, fine_blocks.tangents
        )


def _coarse_operator(scheme: Any, plan: SumFactorisationPlan, tangents: Any) -> Any:
    """The Kronecker operator of ``scheme``'s space with the given ``D``."""
    from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
        _dirichlet_slopes,
    )

    variables = scheme.variables_list[0]
    tables = _axis_tables(variables.mesh, plan.layout, plan.order)
    slope = _dirichlet_slopes(scheme, [tuple(variables.dofsl.shape)])[0]
    return SumFactorisedOperator(
        plan,
        tables.values,
        tables.slopes,
        tables.weights,
        tangents,
        slope,
        curvs=tables.curvs,
    )


_jitted_coarse_operator = scimba.jit(_coarse_operator, static_argnums=1)


def kronecker_coarsening(fine_blocks: Any, coarse_scheme: Any) -> Any:
    """A :class:`KroneckerCoarsening` from fine Kronecker blocks, or ``None``.

    Args:
        fine_blocks: The fine level's blocks.
        coarse_scheme: The coarse scheme.

    Returns:
        The projector, or ``None`` (dense element matrices are projected).
    """
    if (
        not isinstance(fine_blocks, SumFactorisedOperator)
        or not fine_blocks.plan.kronecker
        or fine_blocks.layout.mapped
        or fine_blocks.extra_cells is not None
        or getattr(coarse_scheme, "_nonlocal", ())
        or len(getattr(coarse_scheme, "variables_list", ())) != 1
    ):
        return None
    layout = coarse_layout(fine_blocks.layout, coarse_scheme.variables_list[0])
    if layout is None:
        return None
    plan = dataclasses.replace(fine_blocks.plan, layout=layout)
    # the level's own copy, never prepared (it assembles nothing)
    level_scheme = type(coarse_scheme).galerkin_level_scheme(coarse_scheme)
    return KroneckerCoarsening(level_scheme, plan)


class MaterialisingProjector(ScimbaPytree):
    """A Galerkin projector fed with the element matrices of factorised blocks.

    Args:
        projector: The ``CellProjector`` of the element matrices.
        connectivity: The fine space's table.
    """

    def __init__(self, projector: Any, connectivity: Any):
        self.projector = projector
        self.connectivity = connectivity

    def __call__(self, fine_blocks: Any) -> Any:
        """The coarse element matrices.

        Args:
            fine_blocks: A :class:`SumFactorisedOperator` (or element matrices).

        Returns:
            The projected blocks.
        """
        if isinstance(fine_blocks, SumFactorisedOperator):
            fine_blocks = fine_blocks.element_matrices(self.connectivity)
        return self.projector(fine_blocks)


def _device(table: _HashableArray) -> Any:
    """An index table as a ``scimba.xp`` array (made once on torch)."""
    tensor = getattr(table, "tensor", None)
    return scimba.xp.asarray(table.array) if tensor is None else tensor


def _band_keys(plan: SumFactorisationPlan) -> tuple:
    """The 1D matrices ``(axis, (test order, trial order))`` read."""
    orders = jet_orders(plan.layout.dim, plan.order)
    needed = set()
    for _, alpha, _, beta in plan.kept:
        for axis in range(plan.layout.dim):
            needed.add((axis, (orders[alpha][axis], orders[beta][axis])))
    return tuple(sorted(needed))


def _band_matrices(plan: SumFactorisationPlan, tables: tuple, weights: tuple) -> tuple:
    """The global 1D matrices of the Kronecker form, ``(N_a, 2 w_a + 1)`` bands."""
    lay = plan.layout
    out = []
    for axis, kind in _band_keys(plan):
        test = tables[axis][kind[0]]
        trial = tables[axis][kind[1]]
        local = scimba.xp.einsum("cq,cqi,cqj->cij", weights[axis], test, trial)
        w = lay.band[axis]
        band = scimba.at(
            scimba.xp.zeros((lay.n_global[axis] * (2 * w + 1),), dtype=local.dtype)
        )[scimba.xp.asarray(_band_scatter(lay, axis))].add(local.reshape(-1))
        out.append(band.reshape(lay.n_global[axis], 2 * w + 1))
    return tuple(out)


@functools.lru_cache(maxsize=64)
@scimba.constant_function
def _band_scatter(layout: TensorLayout, axis: int) -> np.ndarray:
    """Where each 1D element entry ``(c, i, j)`` lands in the flat bands."""
    g = layout.local_1d[axis].array
    w = layout.band[axis]
    rows = np.broadcast_to(g[:, :, None], g.shape + (g.shape[1],)).reshape(-1)
    offsets = (g[:, None, :] - g[:, :, None] + w).reshape(-1)
    return rows * (2 * w + 1) + offsets


def _banded(x: Any, band: Any, axis: int, w: int) -> Any:
    """``y[.., g, ..] = sum_o band[g, o] x[.., g + o - w, ..]`` along ``axis``."""
    n = x.shape[axis]
    if not scimba.is_torch_compiling():
        pad = [(0, 0)] * x.ndim
        pad[axis] = (w, w)
        padded = scimba.xp.pad(x, pad)
    else:
        # BACKEND DIFFERENCE (torch, compiled): zeros concatenated, Inductor
        # lowered `pad` inside a compiled while_loop (a Krylov site) with
        # data-dependent sizes (on JAX `pad` is the faster: 0.29 against
        # 0.45 ms for a tricubic HB product at 16^3)
        rim = list(x.shape)
        rim[axis] = w
        zeros = scimba.xp.zeros(tuple(rim), dtype=x.dtype)
        padded = scimba.xp.concatenate([zeros, x, zeros], axis=axis) if w else x
    shape = [1] * x.ndim
    shape[axis] = n
    out = None
    for o in range(2 * w + 1):
        index = (slice(None),) * axis + (slice(o, o + n),)
        term = band[:, o].reshape(shape) * padded[index]
        out = term if out is None else out + term
    return out


# ----------------------------------------------------------------------------
# Assembly entry points (in the trace)
# ----------------------------------------------------------------------------


def applies(scheme: Any) -> bool:
    """Whether the scheme's volume terms are sum-factorised (its plan is set).

    Args:
        scheme: A scheme (possibly a traced pytree).

    Returns:
        True when :func:`volume_rows` and :func:`volume_operator` serve it.
    """
    if getattr(scheme, "_assembly", "general") == "general":
        return False
    if not getattr(scheme, "_prepared", True) and not getattr(
        scheme, "_skip_preparation", False
    ):
        scheme.prepare()
    return getattr(scheme, "_sumfact_plan", None) is not None


def _points(tables: AxisTables, layout: TensorLayout) -> tuple:
    """Flat cells and points of every Gauss point, C order over (cell, q)."""
    dim = layout.dim
    full = layout.n_cells + (layout.n_q,) * dim
    coords = []
    for axis in range(dim):
        shape = [1] * (2 * dim)
        shape[axis] = layout.n_cells[axis]
        shape[dim + axis] = layout.n_q
        coords.append(scimba.xp.broadcast_to(tables.coords[axis].reshape(shape), full))
    x = scimba.xp.stack(coords, -1).reshape(-1, dim)
    cells = scimba.xp.broadcast_to(
        scimba.xp.arange(layout.n_elements).reshape(layout.n_cells + (1,) * dim), full
    ).reshape(-1)
    return cells, x


def _point_weights(tables: AxisTables, layout: TensorLayout) -> Any:
    """``(C..., q...)``: the weight of every point (unit-cell on a mapped layout)."""
    dim = layout.dim
    out = None
    for axis in range(dim):
        shape = [1] * (2 * dim)
        shape[axis] = layout.n_cells[axis]
        shape[dim + axis] = layout.n_q
        w = tables.weights[axis].reshape(shape)
        out = w if out is None else out * w
    return out


def _over_points(fn: Any, *args: Any) -> Any:
    """``vmap(fn)`` over the leading axis of ``args``, in batches of points."""
    n = args[0].shape[0]
    if n <= POINTS_PER_BATCH:
        return scimba.vmap(fn)(*args)
    batch = POINTS_PER_BATCH
    split, n_chunks = _chunker(n, batch)

    out = scimba.lax.map(
        lambda chunk: scimba.vmap(fn)(*chunk),
        scimba.tree_util.tree_map(split, args),
    )
    return scimba.tree_util.tree_map(
        lambda a: a.reshape((n_chunks * batch,) + tuple(a.shape[2:]))[:n], out
    )


def stored_geometry(mesh: Any, plan: SumFactorisationPlan) -> tuple:
    """``(x (P, d), M (P, n_jet, n_jet), det J (P,))`` at every quadrature point.

    Args:
        mesh: The space's mesh.
        plan: Its plan (a mapped layout).

    Returns:
        The point geometry, C order over (cell, q).
    """
    tables = _axis_tables(mesh, plan.layout, plan.order)
    cells, y = _points(tables, plan.layout)
    return _over_points(lambda c, p: _geometry(mesh, c, p, plan.order), cells, y)


_jitted_stored_geometry = scimba.jit(stored_geometry, static_argnums=1)


def geometry_for(scheme: Any, plan: SumFactorisationPlan | None) -> tuple | None:
    """What a prepared scheme keeps of its geometry (``None`` on boxes).

    Args:
        scheme: The concrete scheme.
        plan: Its plan, or ``None``.

    Returns:
        :func:`stored_geometry`, or ``None``.
    """
    if plan is None or not plan.layout.mapped:
        return None
    return tuple(_jitted_stored_geometry(scheme.variables_list[0].mesh, plan))


def _all_jets(theta: Any, tables: AxisTables, plan: SumFactorisationPlan) -> Any:
    """``(P, k, n_jet)``: every jet of every component at every point."""
    layout = plan.layout
    orders = jet_orders(layout.dim, plan.order)
    by_order = _by_order(tables)
    out = []
    for g in range(theta.shape[-1]):
        cell_g = theta[..., g].reshape(layout.n_cells + layout.n_local)
        jets = interpolate(cell_g, by_order, orders)
        out.append(
            scimba.xp.stack([jets[o] for o in orders], -1).reshape(-1, len(orders))
        )
    return scimba.xp.stack(out, 1)


def _known_point_jets(sp: Any, var: Any, tables: AxisTables, plan: Any) -> tuple:
    """The known fields of the space as point jets ``(P, k, n_jet)``, and their DOFs."""
    from scimba_jax.linear_approximation.galerkin.fem.fast_assembly import (
        _probes_for,
    )
    from scimba_jax.linear_approximation.galerkin.fem.tensor_assembly import (
        _known_fields_of,
    )

    # the engine's probes: a custom rule (the strict probe) cannot run while
    # torch compiles
    with _probes_for(sp):
        known = _known_fields_of(sp, var, jet=_zero_field_jet(plan))
    jets = [_all_jets(d[var.connectivity], tables, plan) for d in known]
    return known, jets


def _flux_and_tangents(
    sp: Any, var: Any, plan: SumFactorisationPlan, theta: Any, tangents: str
) -> tuple:
    """``(tables, N (C..., q..., k, n_jet), D)`` at the jets of ``theta``."""
    from scimba_jax.linear_approximation.galerkin.fem.fast_assembly import (
        _probes_for,
    )
    from scimba_jax.linear_approximation.galerkin.jet_probe import probes_relaxed
    from scimba_jax.physical_models.abstract_weak_form import known_jets

    layout = plan.layout
    dim = layout.dim
    mesh = var.mesh
    tables = _axis_tables(mesh, layout, plan.order)
    jets = _all_jets(theta, tables, plan)
    cells, points = _points(tables, layout)
    known, known_all = _known_point_jets(sp, var, tables, plan)
    mapped = layout.mapped
    # (x, M, det J) at every point, stored at the preparation; else recomputed
    stored = getattr(sp, "_sumfact_geometry", None) if mapped else None
    geometry = () if stored is None else tuple(stored)

    def context(xq, kq):
        x_q = xq if probes_relaxed() else None
        table = {id(d): (k[:, 0], k[:, 1 : 1 + dim], x_q) for d, k in zip(known, kq)}
        return known_jets(table if known else None)

    def at(cell, pq, jq, kq, gq, with_tangents):
        if mapped:
            if gq:
                xq, m, det = gq
            else:
                xq, m, det = _geometry(mesh, cell, pq, plan.order)
            jq = scimba.xp.einsum("ij,gj->gi", m, jq)
            kq = [scimba.xp.einsum("ij,gj->gi", m, k) for k in kq]
        else:
            xq = pq
        with context(xq, kq):
            n, d = _physical_flux(sp, plan, cell, xq, pq, jq, with_tangents)
        if mapped:
            n = scimba.xp.einsum("ji,fj->fi", m, n) * det
            if d is not None:
                d = scimba.xp.einsum("ja,fjgl,lb->fagb", m, d, m) * det
        return n, d

    with _probes_for(sp):
        args = (cells, points, jets, known_all, geometry)
        if tangents == "points":
            n, d = _over_points(lambda *a: at(*a, True), *args)
        else:
            n = _over_points(lambda *a: at(*a, False)[0], *args)
            d = None
            if tangents == "one":
                first = [a[0] for a in known_all], tuple(g[0] for g in geometry)
                _, d = at(cells[0], points[0], jets[0], *first, True)
    full = layout.n_cells + (layout.n_q,) * dim
    return tables, n.reshape(full + tuple(n.shape[-2:])), d


def _rows(n: Any, tables: AxisTables, plan: SumFactorisationPlan) -> Any:
    """The rows of the weighted flux, ``(n_cells, nb, k)``."""
    layout = plan.layout
    orders = jet_orders(layout.dim, plan.order)
    by_order = _by_order(tables)
    w = _point_weights(tables, layout)
    out = []
    for f in range(plan.n_comp):
        components = {o: n[..., f, j] * w for j, o in enumerate(orders)}
        local = integrate(components, by_order)
        out.append(local.reshape(layout.n_elements, layout.nb))
    return scimba.xp.stack(out, -1)


def volume_rows(sp: Any, theta_global: Any) -> Any:
    """The volume rows ``a(u, phi) - l(phi)`` at the lifted DOFs.

    Args:
        sp: The scheme, ``applies(sp)``.
        theta_global: The lifted DOFs, ``(n_dofs, k)``.

    Returns:
        ``(n_cells, nb, k)``.
    """
    plan = sp._sumfact_plan
    var = sp.variables_list[0]
    theta = theta_global[var.connectivity]
    tables, n, _ = _flux_and_tangents(sp, var, plan, theta, "none")
    return _rows(n, tables, plan)


def volume_operator(sp: Any, theta_global: Any, slope_global: Any) -> tuple:
    """The volume operator and rows at the lifted DOFs.

    Args:
        sp: The scheme, ``applies(sp)``.
        theta_global: The lifted DOFs, ``(n_dofs, k)``.
        slope_global: The lifting's slope, ``(n_dofs, k)``.

    Returns:
        ``(operator, rows)``: a :class:`SumFactorisedOperator` and
        ``(n_cells, nb, k)``.
    """
    plan = sp._sumfact_plan
    layout = plan.layout
    var = sp.variables_list[0]
    theta = theta_global[var.connectivity]
    mode = "one" if plan.kronecker else "points"
    tables, n, d = _flux_and_tangents(sp, var, plan, theta, mode)
    rows = _rows(n, tables, plan)
    if plan.kronecker:
        tangents = d
    else:
        full = layout.n_cells + (layout.n_q,) * layout.dim
        d = d.reshape(full + tuple(d.shape[-4:]))
        w = _point_weights(tables, layout)
        tangents = tuple(d[..., f, a, g, b] * w for f, a, g, b in plan.kept)
    operator = SumFactorisedOperator(
        plan,
        tables.values,
        tables.slopes,
        tables.weights,
        tangents,
        slope_global,
        curvs=tables.curvs,
    )
    return operator, rows
