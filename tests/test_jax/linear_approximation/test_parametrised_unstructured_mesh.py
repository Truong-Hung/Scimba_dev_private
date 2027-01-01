"""Unstructured meshes whose cells are images of parameter-space cells.

With a ``parametrisation`` the cell map is ``X(sum_j N_j(x_ref) Q_j)``: the
geometry is the exact one, and the Q_k space holds every polynomial of degree
``k`` in the parameters. Both are checked on a quarter annulus in polar
coordinates, where the plain isoparametric mesh (the same nodes) has neither.
"""

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.basis.dof_map import UnstructuredLagrangeDofMap
from scimba_jax.linear_approximation.error_analysis import l2_error
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.unstructured_mesh import UnstructuredMesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers.newton import LinearSolve
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)

R_IN, R_OUT, ANGLE = 1.0, 2.0, 0.5 * np.pi


class _Polar:
    """``(r, theta) -> (r cos theta, r sin theta)``."""

    def forward(self, q):
        return q[0] * scimba.xp.array([scimba.xp.cos(q[1]), scimba.xp.sin(q[1])])


_POLAR = _Polar()


def _annulus(n, order):
    """``n x n`` cells of the quarter annulus: parameters and physical nodes."""
    side = n * order + 1
    r = np.linspace(R_IN, R_OUT, side)
    theta = np.linspace(0.0, ANGLE, side)
    params = np.stack(np.meshgrid(r, theta, indexing="ij"), -1).reshape(-1, 2)
    a, b = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    di, dj = np.divmod(np.arange((order + 1) ** 2), order + 1)
    cells = (order * a.reshape(-1, 1) + di) * side + order * b.reshape(-1, 1) + dj
    nodes = np.stack(
        [params[:, 0] * np.cos(params[:, 1]), params[:, 0] * np.sin(params[:, 1])], -1
    )
    return nodes, cells, params[cells]


def _mesh(n, order, parametrised, quad_order=4):
    nodes, cells, cell_parameters = _annulus(n, order)
    extra = (
        {"parametrisation": _POLAR, "cell_parameters": cell_parameters}
        if parametrised
        else {}
    )
    return UnstructuredMesh(
        nodes=nodes,
        cells=cells,
        ref_quad=UnitSquareTensorized(dim=2, order=quad_order),
        order=order,
        **extra,
    )


@pytest.mark.parametrize("parametrised", [True, False])
def test_straight_cells_in_the_parameters_give_the_exact_area(parametrised):
    """Q1 cells of the polar grid: exact area through the parametrisation,
    the area of the inscribed polygon without it."""
    mesh = _mesh(2, 1, parametrised)
    area = float(scimba.xp.sum(mesh.evaluate_mesh_weights_points()[0]))
    exact = 0.5 * ANGLE * (R_OUT**2 - R_IN**2)
    if parametrised:
        assert abs(area - exact) < 1e-12, area  # measured 4e-16
    else:
        assert abs(area - exact) > 1e-2  # measured 0.23: the chords cut the arcs off


def test_parameters_that_miss_the_nodes_are_refused():
    nodes, cells, cell_parameters = _annulus(2, 1)
    with pytest.raises(ValueError, match="away from the nodes"):
        UnstructuredMesh(
            nodes=nodes,
            cells=cells,
            ref_quad=UnitSquareTensorized(dim=2, order=2),
            order=1,
            parametrisation=_POLAR,
            cell_parameters=cell_parameters + 0.1,
        )


def _r_squared(x):
    return scimba.xp.atleast_1d(x[0] ** 2 + x[1] ** 2)


def _source(x):
    return -4.0 + 0.0 * x[0]


@pytest.mark.parametrize("parametrised", [True, False])
def test_q2_in_the_parameters_holds_r_squared(parametrised):
    """``u = r^2`` (``-Laplacian u = -4``) is of degree 2 in ``(r, theta)``:
    solved to round-off on the parametrised mesh, to the geometry's
    interpolation error on the isoparametric one."""
    mesh = _mesh(2, 2, parametrised, quad_order=6)
    variables = lagrange_space(mesh, 2, dof_map=UnstructuredLagrangeDofMap)
    model = AbstractPhysicalWeakModel.from_weak_form(
        LaplacianWeakForm(dim=2, f=_source), dirichlet=_r_squared
    )
    scheme = EllipticFEscheme.solve(
        EllipticFEscheme(model, variables), solver=LinearSolve()
    )
    error = float(l2_error(scheme, lambda x: _r_squared(x)[0], relative=True))
    if parametrised:
        assert error < 1e-10, error  # measured 9e-16
    else:
        assert error > 1e-5, error  # measured 9.5e-4: the Q2 arcs are not circles
