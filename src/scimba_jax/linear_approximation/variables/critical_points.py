"""Critical points of a piecewise-polynomial field (FEM, DG), cell by cell.

Inside a cell the field is a polynomial of the unit-cell coordinates
``x_hat``; the cell map is invertible, so ``grad_x u = 0`` iff
``grad_x_hat u = 0``, with the same Hessian signature. A Newton in ``x_hat``,
exact and cheap (no point location, no inverse map), runs in every cell at
once from its centre; a cell keeps its point when it converges inside it.

A critical point on a face (an edge, a vertex) is a special case: the gradient
of a continuous field jumps there, so each cell's polynomial has its own
critical point, and all of them may fall slightly OUTSIDE their cells. A point
that lands less than ``outside`` beyond its cell is therefore kept, moved back
onto the cell, and the points several cells give for one are merged. A global
Newton on such a field (its gradient jumps across cells) lands next to
a critical point or oscillates between two cells.
"""

from typing import Any

import numpy as np

import scimba
from scimba_jax.utils.critical_points import CriticalPoints

#: How far beyond its cell (in unit-cell lengths) a cell's critical point still
#: counts, for a point on a face: the gap between the polynomials' own points.
OUTSIDE = 0.05

#: Candidates compared pairwise when merging (a field has a few critical points).
MERGED = 64


def _merged(x: Any, found: Any, saddle: Any, distance: Any, size: Any) -> Any:
    """``found`` with one candidate kept per critical point.

    Two candidates of one type (extremum or saddle) closer than the cells'
    tolerance are the same point; the one least beyond its cell is kept, the
    first in order on a tie.
    """
    xp = scimba.xp
    count = min(MERGED, int(found.shape[0]))
    _, index = scimba.lax.top_k(found.astype(float), count)
    there, position, reach = found[index], x[index], size[index]
    rank = distance[index] + 1e-12 * xp.arange(count)
    gap = xp.linalg.norm(position[:, None] - position[None, :], axis=-1)
    kind = saddle[index]
    same = (kind[:, None] == kind[None, :]) & (
        gap <= 2.0 * OUTSIDE * xp.maximum(reach[:, None], reach[None, :])
    )
    better = same & there[None, :] & (rank[None, :] < rank[:, None])
    keep = there & ~xp.any(better, axis=1)
    return scimba.at(found)[index].set(keep)


def cellwise_critical_points(
    variables: Any,
    dofsl: Any,
    cells: Any = None,
    n_newton: int = 8,
    tol: float = 1e-6,
    component: int = 0,
    outside: float = OUTSIDE,
) -> CriticalPoints:
    """The critical points of a FE or DG field, one Newton per cell.

    Differentiable in ``dofsl`` through the values only: the positions are
    held fixed (``grad u = 0`` there, so they carry no first-order change).

    Args:
        variables: The space (``local_expansion_pure``, a mesh with
            ``_cell_forward``).
        dofsl: The DOFs.
        cells: The cells to search (a region), or None for all.
        n_newton: Newton iterations per cell.
        tol: How far outside the unit cell a point may land and still be inside.
        component: Which component of a vector field.
        outside: How far beyond its cell a point is still kept (a critical point
            on a face); it is moved back onto the cell.

    Returns:
        Per cell searched: the candidate, its value, whether it is a critical
        point inside the cell, a saddle or not, its Hessian in ``x_hat``, its
        cell and ``x_hat``.
    """
    xp = scimba.xp
    mesh = variables.mesh
    expansion = type(variables).local_expansion_pure
    dim = mesh.dim
    if cells is None:
        cells = np.arange(mesh.n_cells_total)
    cells = xp.asarray(cells)

    # Through the logical basis when there is one: a polynomial of x_hat, no
    # cell map (measured 0.7 ms against 4.5 ms on 412 Q2 cells); else the
    # expansion at the mapped point.
    by_logical = getattr(variables.trial_basis, "local_basis_by_logical", None)

    def one(cell):
        theta = type(variables).cell_coefficients(variables, dofsl, cell)

        def value(x_hat):
            if by_logical is not None:
                values = by_logical(x_hat, cell, variables.trial_basis.mesh)
                return xp.einsum("iv,iv->v", theta, values)[component]
            x = mesh._cell_forward(cell)(x_hat)
            return expansion(variables, dofsl, cell, x, x_hat)[component]

        gradient, hessian = scimba.grad(value), scimba.hessian(value)

        def step(x_hat, _):
            # Clipped to a band around the cell: no critical point, no blow-up.
            move = xp.linalg.solve(hessian(x_hat), gradient(x_hat))
            return xp.clip(x_hat - move, -1.0, 2.0), None

        x_hat, _ = scimba.lax.scan(step, xp.full((dim,), 0.5), None, length=n_newton)
        x_hat = scimba.lax.stop_gradient(x_hat)
        h = hessian(x_hat)
        on_cell = xp.clip(x_hat, 0.0, 1.0)
        beyond = xp.max(xp.abs(x_hat - on_cell))
        near = beyond <= xp.maximum(outside, tol)
        scale = 1.0 + xp.max(xp.abs(dofsl))
        converged = xp.linalg.norm(gradient(x_hat)) <= 1e-8 * scale
        # a point kept although beyond the cell is moved back onto it
        x_hat = xp.where(beyond <= tol, x_hat, on_cell)
        forward = mesh._cell_forward(cell)
        corners = forward(xp.zeros(dim)), forward(xp.ones(dim))
        return (
            # Physical: `_unit_hypercube_to_cell` stops at the logical box on a
            # structured mesh with a mapping.
            forward(x_hat),
            value(x_hat),
            near & converged,
            xp.linalg.det(h) < 0.0,
            h,
            x_hat,
            xp.where(beyond <= tol, 0.0, beyond),
            scimba.lax.stop_gradient(xp.linalg.norm(corners[1] - corners[0])),
        )

    x, value, found, saddle, hess, x_hat, beyond, size = scimba.vmap(one)(cells)
    found = _merged(scimba.lax.stop_gradient(x), found, saddle, beyond, size)
    return CriticalPoints(x, value, found, saddle, hess, cells, x_hat)
