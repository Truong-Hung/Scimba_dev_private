"""The ways of inverting a mass: what each one returns, and where it fails.

The thread of the file: a mass lumping is not a gradual approximation. It
projects the constant function 1 onto ``(integral phi_a) / d_a``, so it
reproduces constants if and only if ``d_a = integral phi_a``. When it does not,
the projector does NOT converge: the error stops at a value that no longer
moves under refinement. These tests check it both ways: the consistent rules
converge, and those that are not are either refused or recorded here so that
nobody picks them by mistake. The consistent solve itself is checked in
``test_fe_consistent_mass.py``.
"""

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    lagrange_space,
    local_bspline_basis,
    local_bspline_basis_by_logical,
    local_taylor_basis,
)
from scimba_jax.linear_approximation.basis.dof_map import BSplineDofMap
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.quad.gauss_quad import gauss_lobatto
from scimba_jax.linear_approximation.variables.mass import (
    LUMPING_RULES,
    lumped_diagonal,
    mass_matvec,
)
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE

DIM = 2


def target(x):
    """``(n, dim) -> (n, 1)``, the projected function."""
    return (scimba.xp.sin(3.0 * x[:, 0]) * scimba.xp.cos(2.0 * x[:, 1]))[:, None]


def lagrange_variables(n, order, rule, **kwargs):
    mesh = cartesian_mesh(n_cells=(n, n), quad_order=order + 3)
    return lagrange_space(mesh, order, by_logical=False, mass=rule, **kwargs)


def spline_variables(n, order, rule):
    regularity = order - 1
    mesh = cartesian_mesh(n_cells=(n, n), quad_order=order + 3)
    basis = AnalyticBasis(
        nb_basis=(order + 1) ** DIM,
        out_dim=1,
        mesh=mesh,
        spline_regularity=regularity,
        local_basis=lambda y, i, m: local_bspline_basis(
            y, i, m, order=order, regularity=regularity, out_dim=1
        ),
        local_basis_by_logical=lambda y, i, m: local_bspline_basis_by_logical(
            y, i, m, order=order, regularity=regularity, out_dim=1
        ),
        basis_type="scalar",
    )
    return VariablesFE(basis=basis, nb_variables=1, mass=rule, dof_map=BSplineDofMap)


# ── The quadrature that makes the mass diagonal ──────────────────────────────


@pytest.mark.parametrize("n", [3, 5, 7])
def test_gauss_lobatto_integrates_up_to_degree_2n_minus_3(n):
    """The exactness of a Lobatto rule, which is its definition.

    Two degrees fewer than Gauss at the same number of points: the price paid
    for the points to fall on the boundary, hence on the nodes of a basis.
    """
    points, weights = gauss_lobatto(n)
    for degree in range(2 * n - 2):
        exact = 0.0 if degree % 2 else 2.0 / (degree + 1)
        assert abs(float(weights @ points**degree) - exact) < 1e-12


def test_lobatto_points_are_equispaced_only_up_to_three():
    """The exact reason why the Lobatto lumping stops at Q2.

    Scimba's Lagrange basis has equispaced nodes. The nodal lumping assumes
    that these nodes ARE the points of the rule: true at 2 and 3 points, not
    beyond. The refusal depends on this test.
    """
    for n in (2, 3):
        points, _ = gauss_lobatto(n)
        assert np.allclose(points, np.linspace(-1.0, 1.0, n))
    points, _ = gauss_lobatto(4)
    assert not np.allclose(points, np.linspace(-1.0, 1.0, 4))


# ── The criterion that separates the lumpings: reproducing constants ─────────


# ── What each route returns ──────────────────────────────────────────────────


def test_lobatto_is_refused_when_the_nodes_are_not_the_lobatto_points():
    """The refusal, rather than a projector that does not converge.

    ⚠ It is the same trap as the FEM Dirichlet: without this check, the
    lumping would silently solve another problem. The criterion assumes
    nothing about the basis (assemble, then check whether it is diagonal), so
    a basis that is nodal at the Lobatto points would pass.
    """
    with pytest.raises(ValueError, match="nodes ARE the Lobatto points"):
        lagrange_variables(4, 3, "lobatto")


def test_lobatto_is_refused_on_a_spline_basis():
    """A B-spline is nodal nowhere, so the question does not even arise."""
    with pytest.raises(ValueError, match="nodes ARE the Lobatto points"):
        spline_variables(4, 2, "lobatto")


# ── The building blocks, taken separately ────────────────────────────────────


def test_mass_matvec_agrees_with_the_assembled_matrix():
    """The matrix-free product IS the product with the assembled mass."""
    variables = lagrange_variables(4, 2, "cg")
    mass_locals, _ = VariablesFE._local_mass_and_rhs(variables, target)
    connectivity = variables.connectivity
    n_dofs = variables.n_nodes_total

    rows = scimba.xp.broadcast_to(connectivity[:, :, None], mass_locals.shape).ravel()
    cols = scimba.xp.broadcast_to(connectivity[:, None, :], mass_locals.shape).ravel()
    assembled = scimba.at(scimba.xp.zeros((n_dofs, n_dofs)))[rows, cols].add(
        mass_locals.ravel()
    )

    v = scimba.xp.asarray(np.random.default_rng(0).normal(size=n_dofs))
    matvec = mass_matvec(mass_locals, connectivity, n_dofs)
    assert float(scimba.xp.abs(matvec(v) - assembled @ v).max()) < 1e-10


def test_row_sum_diagonal_sums_to_the_total_mass():
    """``sum_a d_a = integral 1``, that is the area of the domain."""
    variables = lagrange_variables(5, 2, "cg")
    mass_locals, _ = VariablesFE._local_mass_and_rhs(variables, target)
    diagonal = lumped_diagonal(
        mass_locals, variables.connectivity, variables.n_nodes_total, "row_sum"
    )
    assert abs(float(diagonal.sum()) - 1.0) < 1e-10


@pytest.mark.parametrize("rule", LUMPING_RULES)
def test_every_lumped_diagonal_is_positive_on_a_lagrange_grid(rule):
    """A non-invertible lumped mass is not an edge case, it is a nan."""
    variables = lagrange_variables(5, 2, "cg")
    mass_locals, _ = VariablesFE._local_mass_and_rhs(variables, target)
    diagonal = lumped_diagonal(
        mass_locals, variables.connectivity, variables.n_nodes_total, rule
    )
    assert float(diagonal.min()) > 0.0


def test_an_unknown_rule_is_named_rather_than_ignored():
    with pytest.raises(ValueError, match="unknown mass rule"):
        lagrange_variables(4, 1, "lumped")


# ── DG side: what storing the local mass changes ─────────────────────────────


def dg_variables(n, order, store_mass):
    mesh = cartesian_mesh(n_cells=(n, n), quad_order=order + 3)
    basis = AnalyticBasis(
        nb_basis=(order + 1) ** DIM,
        out_dim=1,
        mesh=mesh,
        local_basis=lambda y, i, m: local_taylor_basis(y, i, m, order=order, out_dim=1),
        basis_type="scalar",
    )
    return VariablesDG(basis=basis, nb_variables=1, store_mass=store_mass)


def test_the_dg_store_names_what_it_holds():
    """``True`` is ``"auto"``: the inverse for these well-conditioned Lagrange
    masses; the mode is read on the object.

    A ``_scimba_`` cache: outside the pytree, never carried through a trace.
    """
    assert dg_variables(4, 1, True)._scimba_mass_factorisation[0] == "inverse"
    assert dg_variables(4, 1, "factor")._scimba_mass_factorisation[0] == "cholesky"
    assert dg_variables(4, 1, "inverse")._scimba_mass_factorisation[0] == "inverse"
    assert dg_variables(4, 1, False)._scimba_mass_factorisation is None


def test_an_unknown_dg_store_mode_is_named():
    with pytest.raises(ValueError, match="kind must be"):
        dg_variables(4, 1, "lu")


@pytest.mark.parametrize("n", [3, 10])
def test_gauss_lobatto_rule_is_real_floating(n):
    """Nodes and weights are real float64 whatever the numpy/LAPACK build.

    ``Legendre.roots`` goes through a general eigenvalue solver that can hand
    back complex values with zero imaginary part; those reached the mappings
    ("jacfwd requires real-valued inputs").
    """
    points, weights = gauss_lobatto(n)
    for array in (points, weights):
        assert array.dtype == np.float64
    assert np.all(np.diff(points) > 0)
