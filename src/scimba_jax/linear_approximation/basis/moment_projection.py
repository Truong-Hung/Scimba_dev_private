"""Interpolation and product projections by the DOF functionals (moments).

The DOFs of every member of the sequence (:mod:`~.derham_sequence`) are
tensor products of 1D functionals: the value at an end of the cell, or the
moment against a shifted Legendre polynomial. Applied to a smooth field pulled
back to the unit cell they give the commuting interpolation ``Pi_k``
(:func:`interpolate`): ``G Pi0 = Pi1 grad``, ``C Pi1 = Pi2 curl``,
``Dv Pi2 = Pi3 div``. Applied to the product of a weight and the functions of
another member they give a sparse matrix (:func:`product_projection`): a field
of the source space is discontinuous across faces, so the cells around a
shared entity may disagree and their values are averaged.

The function ``f`` (or the product) is evaluated in its cell: one that reads
``current_cell_context()`` sees the cell and the unit-cell point (a weight made
of a finite element field, one-sided at the faces, without point location).
"""

from __future__ import annotations

import functools
import itertools
from typing import Any, Callable

import numpy as np

import scimba
from scimba_jax import lagrange
from scimba_jax.linear_approximation.basis.analytic_bases import (
    _cell_jacobian,
    _shifted_legendre,
    nedelec_moments,
    rt_moments,
)
from scimba_jax.linear_approximation.basis.derham import (
    SparseIncidence,
    _signed,
    _values_at,
)
from scimba_jax.physical_models.abstract_weak_form import (
    CellContext,
    evaluate_in_cell,
)

#: Cells per batch of the set-up programs.
BATCH = 4096


# -- the functionals, host side ------------------------------------------------


def _functionals_1d(degree: int, n_gauss: int) -> tuple[np.ndarray, np.ndarray]:
    """Points ``(0, 1, Gauss)`` and rows: value at 0, at 1, moments ``P_0..``."""
    x, w = np.polynomial.legendre.leggauss(n_gauss)
    x, w = 0.5 * (x + 1.0), 0.5 * w
    rows = np.zeros((2 + degree + 1, n_gauss + 2))
    rows[0, 0] = rows[1, 1] = 1.0
    for j in range(degree + 1):
        rows[2 + j, 2:] = w * np.polynomial.polynomial.polyval(x, _shifted_legendre(j))
    return np.concatenate([[0.0, 1.0], x]), rows


def _nodal_moments(order: int, dim: int) -> list:
    """H1: per axis the two end values, then the moments of degree below ``k``."""
    choices = [({"at": 0.0}), ({"at": 1.0})] + [{"deg": j} for j in range(order)]
    out = []
    for pick in itertools.product(choices, repeat=dim):
        fixed = {d: c["at"] for d, c in enumerate(pick) if "at" in c}
        degrees = {d: c["deg"] for d, c in enumerate(pick) if "deg" in c}
        out.append((0, fixed, degrees, 1.0))
    return out


def _density_moments(order: int, dim: int) -> list:
    """L2: every tensor moment of degree at most ``k``."""
    return [
        (0, {}, dict(enumerate(j)), 1.0)
        for j in itertools.product(range(order + 1), repeat=dim)
    ]


@functools.lru_cache(maxsize=32)
def dof_functionals(
    kind: str, order: int, dim: int, n_gauss: int
) -> tuple[np.ndarray, np.ndarray]:
    """The DOFs of a member as weights on points of the unit cell.

    ``dof_i(v_hat) = sum_{q, c} W[i, q, c] v_hat_c(y_q)``, exact on the member
    itself (the canonical basis is dual to them).

    Args:
        kind: A member of the sequence.
        order: Its order ``k``.
        dim: 2 or 3.
        n_gauss: Gauss points per direction.

    Returns:
        ``(points, W)``: ``(n_points, dim)`` and ``(n_dofs, n_points, n_comp)``.
    """
    t, rows = _functionals_1d(order, n_gauss)
    grid = np.stack(
        [g.reshape(-1) for g in np.meshgrid(*([t] * dim), indexing="ij")], axis=-1
    )
    rotated = kind == "hcurl" and dim == 2
    moments = {
        "h1": lambda: _nodal_moments(order, dim),
        "l2": lambda: _density_moments(order, dim),
        "hdiv": lambda: list(rt_moments(order, dim)),
        "hcurl": lambda: list((rt_moments if rotated else nedelec_moments)(order, dim)),
    }[kind]()
    n_comp = 1 if kind in ("h1", "l2") else dim
    weights = np.zeros((len(moments), grid.shape[0], n_comp))
    for i, (component, fixed, degrees, scale) in enumerate(moments):
        factors = [
            rows[int(fixed[d])] if d in fixed else rows[2 + degrees[d]]
            for d in range(dim)
        ]
        row = functools.reduce(np.multiply.outer, factors).reshape(-1)
        weights[i, :, component] = scale * row
    if rotated:
        # n_hat = R rt_hat, R(a, b) = (-b, a): the moments read R^-1 v_hat.
        weights = np.stack([-weights[..., 1], weights[..., 0]], axis=-1)
    if kind in ("h1", "l2"):
        degree = order + 1 if kind == "h1" else order
        values = lagrange.tensor_rows(degree, grid)  # (n_points, n_dofs)
        gram = weights[..., 0] @ values
        weights = np.linalg.solve(gram, weights[..., 0])[..., None]
    used = np.abs(weights).max(axis=(0, 2)) > 0.0
    return grid[used], weights[:, used]


def _member(space: Any) -> tuple[str, int]:
    """``(kind, order)`` of a space of the sequence."""
    basis = space.trial_basis
    kind = getattr(basis, "derham_kind", None)
    if kind is None:
        raise ValueError(
            "the basis declares no `derham_kind`: build the space with "
            "derham_sequence.derham_space."
        )
    return kind, int(basis.derham_order)


def _pulled_back(v: Any, jac: Any, kind: str) -> Any:
    """The reference components ``v_hat`` of a physical value, ``(n_comp,)``."""
    if kind == "h1":
        return v
    det = scimba.xp.abs(scimba.xp.linalg.det(jac))
    if kind == "l2":
        return det * v
    if kind == "hcurl":
        return jac.T @ v
    return det * scimba.xp.linalg.solve(jac, v)


# -- interpolation ----------------------------------------------------------------


@functools.partial(scimba.jit, static_argnames=("f", "kind", "n_fields"))
def _interpolated(
    space: Any, f: Callable, args: Any, points: Any, weights: Any, kind: str,
    n_fields: int,
) -> Any:  # fmt: skip
    mesh = space.mesh
    rule = (points, scimba.xp.ones(points.shape[0]))

    def one(cell):
        _, x = mesh._local_weights_points(cell, rule)

        def at(x_q, y_q):
            jac = _cell_jacobian(y_q, cell, mesh)
            here = CellContext(cell, y_q, mesh)
            values = evaluate_in_cell(here, f, x_q, *args).reshape(n_fields, -1)
            return scimba.vmap(lambda v: _pulled_back(v, jac, kind))(values)

        hat = scimba.vmap(at)(x, points)  # (q, F, c)
        local = scimba.xp.einsum("iqc,qfc->if", weights, hat)
        signs = _signed(space, cell)
        return local if signs is None else local * signs[:, None]

    local = scimba.lax.map(one, scimba.xp.arange(mesh.n_cells_total), batch_size=BATCH)
    return _averaged(space.connectivity, local, int(space.dofsl.shape[0]))


def _averaged(connectivity: Any, local: Any, n_dofs: int) -> Any:
    """The cells' values of each DOF averaged, ``(n_dofs, F)``."""
    flat = connectivity.reshape(-1)
    total = scimba.ops.segment_sum(
        local.reshape(flat.shape[0], -1), flat, num_segments=n_dofs
    )
    count = scimba.ops.segment_sum(
        scimba.xp.ones(flat.shape[0]), flat, num_segments=n_dofs
    )
    return total / count[:, None]


def interpolate(space: Any, f: Callable, *args: Any, n_gauss: int | None = None) -> Any:
    """``Pi f``: the DOFs of a smooth field by the member's own functionals.

    Args:
        space: A space of the sequence (:func:`~.derham_sequence.derham_space`),
            any number of fields.
        f: ``f(x, *args)``, the value at one point: ``(n_fields,)`` for the
            scalar members, ``(n_fields * dim,)`` for the vector ones. A static
            function; the data it needs go in ``args`` (pytrees: new values
            recompile nothing).
        *args: What ``f`` reads besides the point.
        n_gauss: Gauss points per direction of the moments, ``k + 5`` by default.

    Returns:
        The DOFs, shaped like ``space.dofsl``.
    """
    kind, order = _member(space)
    dim = int(space.mesh.dim)
    points, weights = dof_functionals(
        kind, order, dim, order + 5 if n_gauss is None else n_gauss
    )
    n_fields = int(space.dofsl.shape[1])
    return _interpolated(
        space, f, args, scimba.xp.asarray(points), scimba.xp.asarray(weights),
        kind=kind, n_fields=n_fields,
    )  # fmt: skip


# -- product projections -------------------------------------------------------------


def _signed_basis(space: Any, cell: Any, x: Any, y: Any) -> Any:
    """The global basis functions of a cell at one point, ``(nb_basis, comp)``."""
    values = _values_at(space.trial_basis, cell, x, y)[0]
    signs = _signed(space, cell)
    return values if signs is None else values * signs[:, None]


@functools.partial(scimba.jit, static_argnames=("product", "kind"))
def _product_moments(
    source: Any, target: Any, product: Callable, args: Any, points: Any,
    weights: Any, kind: str,
) -> Any:  # fmt: skip
    """Per cell, the target's functionals of ``product(x, phi_j)``."""
    mesh = target.mesh
    rule = (points, scimba.xp.ones(points.shape[0]))

    def one(cell):
        _, x = mesh._local_weights_points(cell, rule)

        def at(x_q, y_q):
            jac = _cell_jacobian(y_q, cell, mesh)
            phi = _signed_basis(source, cell, x_q, y_q)
            here = CellContext(cell, y_q, mesh)

            def image(u):
                value = evaluate_in_cell(here, product, x_q, u, *args)
                return _pulled_back(value.reshape(-1), jac, kind)

            return scimba.vmap(image)(phi)

        hat = scimba.vmap(at)(x, points)  # (q, j, c)
        local = scimba.xp.einsum("iqc,qjc->ij", weights, hat)
        signs = _signed(target, cell)
        return local if signs is None else local * signs[:, None]

    return scimba.lax.map(one, scimba.xp.arange(mesh.n_cells_total), batch_size=BATCH)


@functools.partial(scimba.jit, static_argnames=("product",))
def _product_loads(source: Any, target: Any, product: Callable, args: Any) -> tuple:
    """Per cell, the target's mass and ``(product(x, phi_j), psi_i)``."""
    mesh = target.mesh
    from scimba_jax.linear_approximation.meshes.unstructured_mesh import (
        unit_cell_quad_points,
    )

    unit = unit_cell_quad_points(mesh)
    if unit is None:
        unit = scimba.xp.asarray(mesh.ref_quad.volumic_points)

    def one(cell):
        w, x = mesh._local_weights_points(cell)
        psi = scimba.vmap(lambda a, b: _signed_basis(target, cell, a, b))(x, unit)
        phi = scimba.vmap(lambda a, b: _signed_basis(source, cell, a, b))(x, unit)

        def images(a, y, row):
            here = CellContext(cell, y, mesh)
            return scimba.vmap(
                lambda u: evaluate_in_cell(here, product, a, u, *args).reshape(-1)
            )(row)

        image = scimba.vmap(images)(x, unit, phi)
        mass = scimba.xp.einsum("q,qic,qjc->ij", w, psi, psi)
        return mass, scimba.xp.einsum("q,qic,qjc->ij", w, psi, image)

    return scimba.lax.map(one, scimba.xp.arange(mesh.n_cells_total), batch_size=BATCH)


class _Pattern:
    """The sparsity of a cell-local matrix: one slot per (row, column) pair."""

    def __init__(self, target: Any, source: Any):
        conn_t, conn_s = (
            np.asarray(target.connectivity),
            np.asarray(source.connectivity),
        )
        self.shape = (int(target.dofsl.shape[0]), int(source.dofsl.shape[0]))
        rows = np.repeat(conn_t, conn_s.shape[1], axis=1).reshape(-1)
        cols = np.tile(conn_s, (1, conn_t.shape[1])).reshape(-1)
        keys = rows.astype(np.int64) * self.shape[1] + cols
        unique, self.slots = np.unique(keys, return_inverse=True)
        self.rows, self.cols = unique // self.shape[1], unique % self.shape[1]
        multiplicity = np.bincount(conn_t.reshape(-1), minlength=self.shape[0])
        self.share = 1.0 / multiplicity[rows]

    def assemble(self, local: Any, average: bool) -> SparseIncidence:
        """The global matrix of the cells' ``(n_t, n_s)`` blocks."""
        flat = local.reshape(-1)
        values = scimba.ops.segment_sum(
            flat * self.share if average else flat,
            scimba.xp.asarray(self.slots.reshape(-1)),
            num_segments=len(self.rows),
        )
        return SparseIncidence(values, self.rows, self.cols, self.shape)


def product_projection(
    source: Any,
    target: Any,
    product: Callable,
    *args: Any,
    rule: str = "average",
    n_gauss: int | None = None,
) -> Any:
    """The matrix of ``u_h -> Pi_target(product(x, u_h))``.

    Args:
        source: The space of ``u`` (a member of the sequence, one field).
        target: The space projected on (one field).
        product: ``product(x, u, *args)``, linear in the value ``u`` of the
            source at the point ``x``; a static function. Its data go in
            ``args`` (pytrees: new values recompile nothing).
        *args: What ``product`` reads besides ``x`` and ``u``.
        rule: ``"average"``: the target's functionals cell by cell, shared
            DOFs averaged (sparse, exact transpose). ``"l2"``: the L2
            projection (dense inverse of the mass: the oracle of small cases).
        n_gauss: Gauss points per direction of the moments, ``k + 5`` by default.

    Returns:
        A :class:`~.derham.SparseIncidence`.

    Raises:
        ValueError: On an unknown rule.
    """
    if rule not in ("average", "l2"):
        raise ValueError(f"rule must be 'average' or 'l2', got {rule!r}.")
    pattern = _Pattern(target, source)
    if rule == "l2":
        mass, load = _product_loads(source, target, product, args)
        mass = _Pattern(target, target).assemble(mass, False).todense()
        dense = np.linalg.solve(mass, pattern.assemble(load, False).todense())
        rows, cols = np.indices(dense.shape)
        return SparseIncidence(
            dense.reshape(-1), rows.reshape(-1), cols.reshape(-1), dense.shape
        )
    kind, order = _member(target)
    points, weights = dof_functionals(
        kind, order, int(target.mesh.dim), order + 5 if n_gauss is None else n_gauss
    )
    local = _product_moments(
        source, target, product, args, scimba.xp.asarray(points),
        scimba.xp.asarray(weights), kind=kind,
    )  # fmt: skip
    return pattern.assemble(local, True)
