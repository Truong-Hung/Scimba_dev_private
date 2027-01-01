"""RT_k on the reference square: the element is dual to its own DOFs.

The sharpest and cheapest test of the high-order construction, because
unisolvence is *defined* on the reference cell and needs no mesh, no Piola and
no solve. ``_rt_coefficients`` builds the shape functions by inverting the
matrix of every DOF applied to every member of a spanning set; that this
matrix is invertible and that the result is dual to the DOFs is the whole
content of "RT_k is a finite element", and it is checked here rather than
assumed.
"""

import numpy as np
import pytest
from numpy.polynomial import Legendre, Polynomial

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    _reference_vector_shape_functions,
    nedelec_dof_layout,
    rt_dof_layout,
)

ORDERS = [0, 1, 2, 3]


def _weight(degree):
    """Shifted Legendre on [0, 1], the moment weight the DOFs use."""
    return Legendre.basis(degree, domain=[0.0, 1.0]).convert(kind=Polynomial)


def _gauss(n=14):
    nodes, weights = np.polynomial.legendre.leggauss(n)
    return 0.5 * (nodes + 1.0), 0.5 * weights


def _shape(order, point):
    return np.asarray(
        _reference_vector_shape_functions(scimba.xp.asarray(point), order)
    )


def _shape_batch(order, points):
    """``_shape`` for a whole batch of points, in a single JAX dispatch.

    ``_dof_matrix`` below moments the SAME handful of quadrature points
    against every mode/component; the shape functions at a point do not
    depend on which mode is being moment-tested, so evaluating them once per
    point (vmapped) and reusing them, instead of once per (point, mode) pair,
    turns O(n^2) individual dispatches into O(n). Each point is still
    evaluated independently, so the floating-point result is the same --
    only the number of dispatches drops, which is what made ``order=3``
    disproportionately expensive: cheap on CPU (dispatch is a function call),
    but each dispatch is a kernel launch + host/device sync on GPU.
    """
    return np.asarray(
        scimba.vmap(lambda p: _reference_vector_shape_functions(p, order))(
            scimba.xp.asarray(points)
        )
    )


def _dof_matrix(order):
    """``M[i, j] = sigma_i(phi_j)``, which must be the identity."""
    n = rt_dof_layout(order).nb_local_dofs(2)
    # Exact for the integrand's degree (<= 2*order + 1) as soon as
    # n >= order + 1; a couple of extra points keep this comfortably exact
    # without paying for the 14-point rule's much higher exactness margin.
    nodes, weights = _gauss(order + 3)
    matrix = np.zeros((n, n))
    row = 0

    for axis, coord, normal in (
        (0, 0.0, -1.0),
        (0, 1.0, 1.0),
        (1, 0.0, -1.0),
        (1, 1.0, 1.0),
    ):
        points = (
            np.stack([np.full_like(nodes, coord), nodes], axis=1)
            if axis == 0
            else np.stack([nodes, np.full_like(nodes, coord)], axis=1)
        )
        shapes = _shape_batch(order, points)[:, :, axis]  # (n_nodes, n)
        for j in range(order + 1):
            poly = _weight(j)
            matrix[row] = (weights * normal * poly(nodes)) @ shapes
            row += 1

    grid = np.array([[tx, ty] for tx in nodes for ty in nodes])
    shapes_grid = _shape_batch(order, grid).reshape(len(nodes), len(nodes), n, 2)

    for component, (n_a, n_b) in ((0, (order, order + 1)), (1, (order + 1, order))):
        shapes = shapes_grid[:, :, :, component]  # (n_tx, n_ty, n)
        for a in range(n_a):
            poly_a = _weight(a)
            wa = weights * poly_a(nodes)
            for b in range(n_b):
                poly_b = _weight(b)
                wb = weights * poly_b(nodes)
                matrix[row] = np.einsum("i,j,ijk->k", wa, wb, shapes)
                row += 1

    return matrix


@pytest.mark.parametrize("order", ORDERS)
def test_shape_functions_are_dual_to_the_dofs(order):
    """sigma_i(phi_j) = delta_ij -- unisolvence, to machine precision.

    The tolerance grows with the order because the matrix being inverted does:
    ``cond(V)`` is 2.6 at k=0 and 8e5 at k=3, which is why the moments use
    shifted Legendre weights rather than monomials (3e8 at k=3). Dropping the
    transpose when inverting -- an easy slip -- yields polynomials of the right
    space that are dual to nothing, and this test is what catches it.
    """
    n = rt_dof_layout(order).nb_local_dofs(2)
    matrix = _dof_matrix(order)
    np.testing.assert_allclose(matrix, np.eye(n), atol=1e-10 * 10**order)


@pytest.mark.parametrize("order", ORDERS)
def test_dimension_matches_the_theory(order):
    """dim RT_k = 2(k+1)(k+2), split k+1 per face and 2k(k+1) inside."""
    layout = rt_dof_layout(order)
    assert layout.per_face == order + 1
    assert layout.per_cell == 2 * order * (order + 1)
    assert layout.nb_local_dofs(2) == 2 * (order + 1) * (order + 2)
    # Nédélec is the same element rotated, so it splits its DOFs identically
    assert nedelec_dof_layout(order) == layout


@pytest.mark.parametrize("order", ORDERS)
def test_normal_trace_of_a_face_function_vanishes_on_the_other_faces(order):
    """What makes the space conforming: a face's DOFs own that face alone.

    A shape function belonging to face F has zero normal component on the three
    others, so gluing the DOFs of F glues the normal trace there and nothing
    else. Without it, sharing a DOF would couple unrelated faces.
    """
    per_face = order + 1
    nodes, _ = _gauss(8)

    for face, (axis, coord) in enumerate(((0, 0.0), (0, 1.0), (1, 0.0), (1, 1.0))):
        owned = slice(face * per_face, (face + 1) * per_face)
        for t in nodes:
            point = np.array([coord, t]) if axis == 0 else np.array([t, coord])
            normal_trace = _shape(order, point)[:, axis]
            others = np.delete(
                np.arange(4 * per_face), np.arange(owned.start, owned.stop)
            )
            np.testing.assert_allclose(normal_trace[others], 0.0, atol=1e-9)
