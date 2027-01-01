# ruff: noqa: F821
"""Convergence studies moved from tests/test_jax/linear_approximation/test_vector_elements_3d.py (rates under refinement)."""

import numpy as np
import pytest
import test_jax.linear_approximation.test_vector_elements_3d as _src
from test_jax.linear_approximation.test_vector_elements_3d import (
    DIM,
    N_DERHAM,
    _field,
    _mesh,
    _projection_gap,
    _random_dofs,
    _sample_points,
    _smooth_field,
    _space,
)

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    LocalBasis,
    bspline_derham_nb_basis,
    lagrange_space,
    local_bspline_derham_basis,
)
from scimba_jax.linear_approximation.basis.dof_map import (
    BSplineDerhamDofMap,
    LagrangeDofMap,
)
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.linear_approximation.variables.variables_vector_element import (
    VariablesVectorElement,
)

globals().update(
    {
        k: v
        for k, v in vars(_src).items()
        if not k.startswith("__") and not k.startswith("test_")
    }
)


@pytest.mark.parametrize("kind", ["rt", "nedelec"])
@pytest.mark.parametrize("order", [0, 1])
def bench_projection_converges_at_order_k_plus_1(kind, order):
    """Measured on 2 -> 4 cells per direction: RT 1.00 / 2.02, Nédélec 0.94 /
    1.98 (k = 0 / 1). Threshold ``k + 1 - 0.25`` (smallest margin 0.19)."""
    errors = []
    for n in (2, 4):
        variables = _space(kind, order, _mesh((n,) * DIM, order + 3))
        variables.project(_smooth_field)
        errors.append(_relative_l2(variables, _smooth_field, n))
    assert _rate(errors) > order + 1 - 0.25, errors


@pytest.mark.parametrize("kind", ["rt", "nedelec"])
@pytest.mark.parametrize("order", [0, 1])
def bench_solve_converges_at_order_k_plus_1(kind, order):
    """``u - grad div u = f`` (RT) and ``curl curl u + u = f`` (Nédélec), with a
    homogeneous strong trace, through ``EllipticFEscheme``.

    Measured on 2 -> 4 cells per direction: RT 0.97 / 2.03, Nédélec 1.07 / 2.11
    (k = 0 / 1; 4 -> 8 gives 0.99 / 2.00 and 1.02 / 2.02). Threshold
    ``k + 1 - 0.25`` (smallest margin 0.22).
    """
    u_exact, weak_form = _hdiv_problem() if kind == "rt" else _hcurl_problem()
    errors = []
    for n in (2, 4):
        variables = _space(kind, order, _mesh((n,) * DIM, order + 2))
        model = AbstractPhysicalWeakModel.from_weak_form(
            weak_form, dirichlet=lambda x: xp.zeros(DIM)
        )
        scheme = EllipticFEscheme(model, variables)
        solved = EllipticFEscheme.solve(
            scheme, max_iter=1, tol=1e-10, cg_solver="lax", max_iter_linear=4000
        )
        errors.append(_relative_l2(solved.variables, u_exact, n))
    assert _rate(errors) > order + 1 - 0.25, errors


@pytest.mark.parametrize("order", [0, 1])
def bench_gradient_of_lagrange_lies_in_nedelec(order):
    """``grad Q_{k+1} = N_k`` restricted to gradients, through the glued spaces.

    The gradient of a continuous field has a continuous tangential trace; if
    an edge or face DOF is glued wrongly, it is not in the discrete N_k and the
    projection misses it by O(1). Measured 2e-15 (k = 0) and 1e-13 (k = 1).
    """
    mesh = _mesh(N_DERHAM, order + 3)
    lagrange = lagrange_space(
        mesh, order + 1, by_logical=False, value_equal=True, dof_map=LagrangeDofMap
    )
    potential = _field(lagrange, _random_dofs(lagrange))
    gradient = scimba.jacfwd(lambda x: potential(x)[0])
    gap = _projection_gap(_space("nedelec", order, mesh), gradient, N_DERHAM)
    assert gap < 1e-9


@pytest.mark.parametrize("kind", ["rt", "nedelec"])
@pytest.mark.parametrize("order", [0, 1])
def bench_same_space_as_splines_of_zero_regularity(kind, order):
    """RT_k and N_k are the spline spaces of degree ``k+1``, regularity 0.

    Same space in another basis, so the L2 projections of one field are the
    same function. Measured relative gaps: RT 4e-16 / 5e-14, Nédélec 5e-15 /
    1.3e-13 (k = 0 / 1).
    """
    n_cells = (2, 3, 2)
    mesh = _mesh(n_cells, order + 3)
    element = _space(kind, order, mesh)
    spline_kind = "hdiv" if kind == "rt" else "hcurl"
    p, r = order + 1, 0
    spline = VariablesVectorElement(
        basis=AnalyticBasis(
            nb_basis=bspline_derham_nb_basis(p, r, DIM, spline_kind),
            out_dim=DIM,
            mesh=mesh,
            local_basis=LocalBasis(
                local_bspline_derham_basis,
                order=p,
                regularity=r,
                out_dim=DIM,
                kind=spline_kind,
            ),
            basis_type="field",
            spline_order=p,
            spline_regularity=r,
            spline_kind=spline_kind,
        ),
        nb_variables=DIM,
        dof_map=BSplineDerhamDofMap,
    )
    assert element.n_nodes_total == spline.n_nodes_total

    element.project(_smooth_field)
    spline.project(_smooth_field)
    points = _sample_points(n_cells)
    a, b = np.asarray(element.evaluate(points)), np.asarray(spline.evaluate(points))
    assert np.abs(a - b).max() / np.abs(b).max() < 1e-10
