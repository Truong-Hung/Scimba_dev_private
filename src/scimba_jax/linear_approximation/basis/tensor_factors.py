"""The 1D factors of the tensor-product local bases.

The Lagrange, B-spline (Bezier extraction) and Hermite-Bezier local bases are
C-order outer products of one 1D vector per axis, each a function of the
unit-cell coordinate along that axis and of the cell's index along it. This
module gives those 1D factors, for a sum-factorised assembly
(``galerkin/fem/sum_factorisation.py``), which checks them against the full
local basis before using them.
"""

from __future__ import annotations

from typing import Any, Callable

import scimba
from scimba_jax import lagrange, splines
from scimba_jax.linear_approximation.basis.analytic_bases import (
    LocalBasis,
    bspline_per_direction,
    local_bspline_basis,
    local_bspline_basis_by_logical,
    local_lagrange_basis,
    local_lagrange_basis_by_logical,
)
from scimba_jax.linear_approximation.basis.hermite_bezier import (
    _cell_box,
    _logical_cell_sizes,
    hermite_bezier_1d,
    local_hermite_bezier_basis,
    local_hermite_bezier_basis_by_logical,
    local_hermite_bezier_parametric_basis,
    local_hermite_bezier_parametric_by_logical,
)
from scimba_jax.linear_approximation.basis.spline_patch import (
    effective_regularity,
    mesh_axis_rows,
)
from scimba_jax.mapping.reparametrised import mesh_break_leaves
from scimba_jax.splines.bernstein import bernstein
from scimba_jax.splines.extraction import uniform_bezier_rows
from scimba_jax.utils.scimba_pytree import ValueEquality


def _lagrange_factor(
    t: Any,
    axis: int,
    c_axis: Any,
    cell: Any,
    mesh: Any,
    order: int,
    eval_form: str | None = None,
    **_: Any,
) -> Any:
    """Equispaced 1D Lagrange of degree ``order`` at ``t``, ``(n_q, k + 1)``."""
    return lagrange.values(t, order, eval_form)


def _lagrange_size(axis: int, dim: int, order: int, **_: Any) -> int:
    return int(order) + 1


def _bspline_factor(
    t: Any,
    axis: int,
    c_axis: Any,
    cell: Any,
    mesh: Any,
    order: Any,
    regularity: Any,
    **_: Any,
) -> Any:
    """The span's B-splines along ``axis``: Bernstein times the extraction row."""
    p = bspline_per_direction(order, mesh.dim, "order")[axis]
    r = bspline_per_direction(regularity, mesh.dim, "regularity")[axis]
    n_cells = int(mesh.n_cells_static[axis])
    leaves = mesh_break_leaves(mesh)
    if leaves is not None:
        # breaks are leaves (possibly traced): Cox-de Boor on the traced knots,
        # one program for every patch of one knot pattern (spline_patch.py)
        reg = effective_regularity(mesh, axis, r)
        return splines.cell_rows(leaves[axis], c_axis, t, p, reg).T
    rows = mesh_axis_rows(mesh, axis, p, r, False, False)
    if rows is None:  # a uniform axis without caps: the cached rows
        rows = uniform_bezier_rows(n_cells, p, r)
    extraction = scimba.xp.asarray(rows)[c_axis]
    return bernstein(t, p) @ extraction.T


def _bspline_size(axis: int, dim: int, order: Any, **_: Any) -> int:
    return bspline_per_direction(order, dim, "order")[axis] + 1


def _hermite_bezier_factor(
    t: Any, axis: int, c_axis: Any, cell: Any, mesh: Any, order: int, **_: Any
) -> Any:
    """``h^q H^q_k(t)`` along ``axis``, ``h`` the cell's extent there."""
    _lo, h = _cell_box(cell, mesh)
    h_axis = h[axis]
    powers = [scimba.xp.ones_like(h_axis)]
    for _p in range(order):
        powers.append(powers[-1] * h_axis)
    scale = scimba.xp.stack(powers + powers)
    return hermite_bezier_1d(t, order) * scale


def _hermite_bezier_parametric_factor(
    t: Any, axis: int, c_axis: Any, cell: Any, mesh: Any, order: int, **_: Any
) -> Any:
    """``h^q H^q_k(t)`` along ``axis``, ``h = 1 / n_cells_a`` the logical size."""
    h = _logical_cell_sizes(mesh)[axis]
    scale = [h**q for q in range(order + 1)] * 2  # Python floats
    values = hermite_bezier_1d(t, order)
    return scimba.xp.stack([values[..., j] * c for j, c in enumerate(scale)], -1)


def _hermite_bezier_size(axis: int, dim: int, order: int, **_: Any) -> int:
    return 2 * int(order) + 2


#: Local basis function -> (1D factor, its size). Both the physical-point and
#: the unit-cell evaluators of a family map to the same factor.
_FACTORS: dict = {
    local_lagrange_basis: (_lagrange_factor, _lagrange_size),
    local_lagrange_basis_by_logical: (_lagrange_factor, _lagrange_size),
    local_bspline_basis: (_bspline_factor, _bspline_size),
    local_bspline_basis_by_logical: (_bspline_factor, _bspline_size),
    local_hermite_bezier_basis: (_hermite_bezier_factor, _hermite_bezier_size),
    local_hermite_bezier_basis_by_logical: (
        _hermite_bezier_factor,
        _hermite_bezier_size,
    ),
    local_hermite_bezier_parametric_basis: (
        _hermite_bezier_parametric_factor,
        _hermite_bezier_size,
    ),
    local_hermite_bezier_parametric_by_logical: (
        _hermite_bezier_parametric_factor,
        _hermite_bezier_size,
    ),
}


class TensorFactor(ValueEquality):
    """The 1D factors of a tensor-product local basis, equal by value.

    ``factor(t, axis, c_axis, cell, mesh)`` is ``(n_q, n_axis)``: the
    functions along ``axis`` of the cells whose index there is ``c_axis``
    (``cell`` one such flat cell, for a factor reading the cell's geometry),
    at the unit-cell coordinates ``t``.

    Args:
        function: The family's 1D evaluator.
        size: ``(axis, dim, **params) -> n_axis``.
        **params: The local basis's parameters.
    """

    def __init__(self, function: Callable, size: Callable, **params: Any):
        self.function = function
        self.size_fn = size
        self.params = params

    def __call__(self, t: Any, axis: int, c_axis: Any, cell: Any, mesh: Any) -> Any:
        """The factor's values, ``(n_q, n_axis)``.

        Args:
            t: Unit-cell coordinates along ``axis``, ``(n_q,)``.
            axis: The axis.
            c_axis: The cell index along ``axis``; may be traced.
            cell: A flat cell index with that index along ``axis``.
            mesh: The mesh.

        Returns:
            The 1D functions at ``t``.
        """
        return self.function(t, axis, c_axis, cell, mesh, **self.params)

    def size(self, axis: int, dim: int) -> int:
        """The number of 1D functions along ``axis``.

        Args:
            axis: The axis.
            dim: The dimension.

        Returns:
            ``n_axis``.
        """
        return int(self.size_fn(axis, dim, **self.params))


def tensor_factor_of(basis: Any) -> TensorFactor | None:
    """The 1D factors of ``basis``, when it is one of the known tensor families.

    Args:
        basis: A basis.

    Returns:
        Its :class:`TensorFactor`, or ``None`` (not a known tensor basis, a
        Taylor-expanded reference element, or a lambda local basis).
    """
    if getattr(basis, "reference_taylor_order", None) is not None:
        return None
    factors = getattr(basis, "basis_a", None), getattr(basis, "basis_b", None)
    if factors[0] is not None and factors[1] is not None:
        # a product (``TensorBasis``) of one family with the same parameters:
        # the family's factor on every axis of the product (the layout is
        # then checked against the product's own values)
        first, second = (tensor_factor_of(f) for f in factors)
        return first if first is not None and first == second else None
    local = getattr(basis, "local_basis", None)
    if not isinstance(local, LocalBasis):
        return None
    entry = _FACTORS.get(local.function)
    if entry is None:
        return None
    # the families repeat one scalar basis on every component (checked
    # against the basis by the sum-factorised assembly); the factor is that
    # scalar, whatever ``out_dim``
    params = {k: v for k, v in local.params.items() if k != "out_dim"}
    return TensorFactor(entry[0], entry[1], **params)
