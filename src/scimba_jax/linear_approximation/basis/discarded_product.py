"""What a product projection throws away, cell by cell, and its energy.

``product_projection(rule="average")`` takes the target's moments of
``product(x, u_h)`` in every cell and averages the values the cells around a
shared entity disagree on. The part it discards,

    (R u)_K = moments_K(product(., u_h)) - (P u)|_K,

has one value per cell and per local function: an element of the *broken*
target space. ``u_h -> P u`` may miss a whole family of discontinuous fields
(the alternating ones average to zero); ``R`` sees exactly those, and is small
on a smooth field.

An energy ``c / 2 int h^power |R u|^2`` (:func:`broken_mass`) gives them a
stiffness again. The power is a choice without a good answer at ``k = 0``: the
interpolant of a smooth field has jumps, ``R u = O(h)``, so ``h^-2`` (a missing
derivative, ``|R u| / h``) adds an ``O(1)`` energy that does not vanish with the
mesh, and a constant (``power=0``) is consistent but does not follow the grid.
From ``k = 1`` on, ``R u`` is of higher order. A product projected on a space of
one degree more needs no such term (``ProductDeRham.operator(source=...)``).

Everything is sparse and per mode of the product sequence
(:mod:`~.product_derham`): the row blocks are the broken members, the factor's
symbols are the ones of ``P``.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import scipy.sparse

import scimba
from scimba_jax.linear_approximation.basis.derham import SparseIncidence
from scimba_jax.linear_approximation.basis.mode_operator import ModeOperator
from scimba_jax.linear_approximation.basis.moment_projection import (
    BATCH,
    _member,
    _Pattern,
    _product_moments,
    _signed_basis,
    dof_functionals,
)
from scimba_jax.linear_approximation.basis.product_derham import (
    MASS_POWERS,
    MEMBERS,
)


def product_defect(
    source: Any,
    target: Any,
    product: Callable,
    *args: Any,
    n_gauss: int | None = None,
    tol: float = 1e-14,
) -> SparseIncidence:
    """The matrix of ``u_h -> moments_K(product(x, u_h)) - (P u)|_K``.

    Args:
        source: The space of ``u`` (a member of the sequence, one field).
        target: The space projected on (one field).
        product: As for :func:`~.moment_projection.product_projection`.
        *args: What ``product`` reads besides ``x`` and ``u``.
        n_gauss: Gauss points per direction of the moments, ``k + 5`` by default.
        tol: Entries at most ``tol`` times the largest are dropped.

    Returns:
        ``(n_cells * n_local, n_source)``, rows ordered cell by cell (concrete
        values: built on the host).
    """
    kind, order = _member(target)
    points, weights = dof_functionals(
        kind, order, int(target.mesh.dim), order + 5 if n_gauss is None else n_gauss
    )
    local = _product_moments(
        source, target, product, args, scimba.xp.asarray(points),
        scimba.xp.asarray(weights), kind=kind,
    )  # fmt: skip
    averaged = _Pattern(target, source).assemble(local, True)
    conn_t, conn_s = np.asarray(target.connectivity), np.asarray(source.connectivity)
    values = np.asarray(local)
    n_rows = conn_t.size
    rows = np.repeat(np.arange(n_rows), conn_s.shape[1])
    cols = np.repeat(conn_s, conn_t.shape[1], axis=0).reshape(-1)
    shape = (n_rows, averaged.shape[1])
    own = scipy.sparse.csr_matrix((values.reshape(-1), (rows, cols)), shape=shape)
    gathered = scipy.sparse.csr_matrix(
        (np.asarray(averaged.values), (averaged.rows, averaged.cols)),
        shape=averaged.shape,
    )[conn_t.reshape(-1)]
    defect = scipy.sparse.coo_matrix(own - gathered)
    # relative to the moments: a product the target holds exactly leaves no row
    keep = np.abs(defect.data) > tol * max(np.abs(values).max(initial=0.0), 1e-300)
    return SparseIncidence(
        defect.data[keep], defect.row[keep], defect.col[keep], defect.shape
    )


def cell_masses(space: Any, weight: Callable | None, scale: Any) -> SparseIncidence:
    """The block diagonal ``scale_K (w phi_i, phi_j)_K`` of a broken member.

    Args:
        space: A space of the sequence (one field).
        weight: ``x -> scalar``, or ``None`` (1).
        scale: ``(n_cells,)``.

    Returns:
        ``(n_cells * n_local, n_cells * n_local)``, the numbering and the signs of
        :func:`product_defect`.
    """
    from scimba_jax.linear_approximation.meshes.unstructured_mesh import (
        unit_cell_quad_points,
    )

    mesh = space.mesh
    unit = unit_cell_quad_points(mesh)
    if unit is None:
        unit = scimba.xp.asarray(mesh.ref_quad.volumic_points)

    def one(cell):
        w, x = mesh._local_weights_points(cell)
        phi = scimba.vmap(lambda a, b: _signed_basis(space, cell, a, b))(x, unit)
        if weight is not None:
            w = w * scimba.vmap(lambda a: scimba.xp.reshape(weight(a), ()))(x)
        return scimba.xp.einsum("q,qic,qjc->ij", w, phi, phi)

    blocks = scimba.lax.map(one, scimba.xp.arange(mesh.n_cells_total), batch_size=BATCH)
    values = np.asarray(blocks) * np.asarray(scale)[:, None, None]
    n_cells, n_local = values.shape[:2]
    index = np.arange(n_cells * n_local).reshape(n_cells, n_local)
    rows = np.repeat(index, n_local, axis=1).reshape(-1)
    cols = np.tile(index, (1, n_local)).reshape(-1)
    return SparseIncidence(
        values.reshape(-1), rows, cols, (n_cells * n_local, n_cells * n_local)
    )


def cell_sizes(mesh: Any) -> np.ndarray:
    """``h_K = |K|^(1/d)`` of every cell.

    Args:
        mesh: The mesh.

    Returns:
        ``(n_cells,)``.
    """
    measure = scimba.lax.map(
        lambda cell: mesh._local_weights_points(cell)[0].sum(),
        scimba.xp.arange(mesh.n_cells_total),
        batch_size=BATCH,
    )
    return np.asarray(measure) ** (1.0 / int(mesh.dim))


def broken_sizes(sequence: Any, kind: str) -> tuple[int, ...]:
    """2D sizes of the blocks of a broken member of a product sequence.

    Args:
        sequence: The :class:`~.product_derham.ProductDeRham`.
        kind: The member.

    Returns:
        One integer per block.
    """
    return tuple(
        int(np.asarray(sequence.spaces[a].connectivity).size) for a, _ in MEMBERS[kind]
    )


def discarded_product(sequence: Any, rows: str, cols: str, terms: list) -> ModeOperator:
    """``R``, the discarded part of ``sum_t P_t x B_t``.

    Args:
        sequence: The :class:`~.product_derham.ProductDeRham`.
        rows: The member projected on.
        cols: The member of the argument.
        terms: ``[(row block, column block, product, args, symbol)]``, the
            products of the projection and the names of the factor's symbols.

    Returns:
        The operator, of the broken member.
    """
    spaces, factor = sequence.spaces, sequence.factor
    return ModeOperator(
        [
            (
                i,
                j,
                product_defect(
                    spaces[MEMBERS[cols][j][0]], spaces[MEMBERS[rows][i][0]],
                    product, *args,
                ),
                factor.real_symbol(symbol),
            )
            for i, j, product, args, symbol in terms
        ],
        broken_sizes(sequence, rows),
        sequence.sizes(cols),
        factor.n_fields,
    )  # fmt: skip


def broken_mass(sequence: Any, kind: str, power: float = -2.0) -> ModeOperator:
    """``int h_K^power d . e`` over a broken member, with its metric.

    Args:
        sequence: The :class:`~.product_derham.ProductDeRham`.
        kind: The member.
        power: The power of the cell's size.

    Returns:
        The (symmetric, block diagonal) mass.
    """
    scale = cell_sizes(sequence.mesh) ** power
    axis, terms = sequence.radius_axis, []
    for i, ((a, member), p) in enumerate(zip(MEMBERS[kind], MASS_POWERS[kind])):
        weight = None if axis is None or p == 0 else _radius_power(axis, p)
        matrix = cell_masses(sequence.spaces[a], weight, scale)
        symbol = sequence.factor.real_symbol(f"mass_{member}")
        terms.append((i, i, matrix, symbol))
    sizes = broken_sizes(sequence, kind)
    return ModeOperator(terms, sizes, sizes, sequence.factor.n_fields)


def _radius_power(axis: int, power: int) -> Callable:
    return lambda x: x[axis] ** power
