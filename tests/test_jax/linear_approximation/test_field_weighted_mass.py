"""Tests of the field-weighted mass matrix (a callable weight).

A constant weight gives the plain scheme (the feature's acceptance check);
a non-constant field weight changes the cell masses and the stored
factorisation, and flows into an explicit DG step through ``mass_weight=``.
"""

import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import local_taylor_basis
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.galerkin.dg.flux import SIPGFlux
from scimba_jax.linear_approximation.galerkin.dg.time_discrete_dg_scheme import (
    ExplicitTimeDiscreteDGscheme,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from scimba_jax.time_discrete.butcher_tableau import build_rk4_tableau

DIM = 1
_MAPPING_ID = InvertibleFunction(lambda x: x, lambda y: y)


def _variables(n_cells=6, order=2, quad_order=4) -> VariablesDG:
    mesh = Mesh(
        dim=DIM,
        n_cells=[n_cells],
        ref_quad=UnitSquareTensorized(dim=DIM, order=quad_order),
        mapping=Mapping(mappings=[_MAPPING_ID]),
    )
    basis = AnalyticBasis(
        nb_basis=order + 1,
        out_dim=1,
        mesh=mesh,
        local_basis=lambda y, i, m, k=order: local_taylor_basis(
            y, i, m, order=k, out_dim=1
        ),
        basis_type="scalar",
    )
    return VariablesDG(basis=basis, nb_variables=1)


def _u0(x):
    return scimba.xp.sin(scimba.xp.pi * x[..., 0])


def _heat_explicit(n_cells=6, order=2, dt=2e-4, mass_weight=None):
    variables = _variables(n_cells, order, 4)
    return ExplicitTimeDiscreteDGscheme(
        LaplacianWeakForm(dim=DIM, f=lambda x: scimba.xp.zeros(())),
        variables,
        SIPGFlux(sigma=(order + 1) * (order + 2), h=1.0 / n_cells),
        build_rk4_tableau(),
        dt,
        dirichlet=lambda x: scimba.xp.zeros(1),
        mass_weight=mass_weight,
    )


def test_constant_weight_gives_the_plain_mass():
    """A constant callable weight scales the mass by that constant."""
    variables = _variables()
    plain = np.asarray(VariablesDG._local_mass_matrices(variables))
    for constant in (1.0, 2.5):
        weighted = np.asarray(
            VariablesDG._local_mass_matrices(
                variables,
                weight=lambda x, c=constant: c * scimba.xp.ones(x.shape[0]),
            )
        )
        assert np.allclose(weighted, constant * plain, rtol=1e-12)


def test_field_weight_changes_the_mass():
    """A non-constant field weight changes the cell masses."""
    variables = _variables()
    plain = np.asarray(VariablesDG._local_mass_matrices(variables))
    weighted = np.asarray(
        VariablesDG._local_mass_matrices(variables, weight=lambda x: 1.0 + x[..., 0])
    )
    ratio = weighted / plain
    assert not np.allclose(ratio, 1.0)
    assert ratio.min() < 1.0 < ratio.max()


def test_factorise_mass_with_constant_weight_equals_plain():
    """``factorise_mass(weight=lambda x: 1.0)`` gives the plain factorisation."""
    v = _variables()
    v.factorise_mass()
    kind_plain, factors_plain = v.mass_factorisation
    v.factorise_mass(weight=lambda x: scimba.xp.ones(x.shape[0]))
    kind_w, factors_w = v.mass_factorisation
    assert kind_w == kind_plain
    assert np.allclose(np.asarray(factors_w), np.asarray(factors_plain), rtol=1e-10)


def test_explicit_dg_with_constant_mass_weight_matches_plain():
    """``ExplicitTimeDiscreteDGscheme(mass_weight=lambda x: 1.0)`` steps identically."""
    plain = _heat_explicit()
    state_plain = plain.initialize(_u0)
    out_plain, _ = plain.solve(state_plain, 0.0, 3, no_tqdm=True)

    weighted = _heat_explicit(mass_weight=lambda x: scimba.xp.ones(x.shape[0]))
    state_w = weighted.initialize(_u0)
    out_w, _ = weighted.solve(state_w, 0.0, 3, no_tqdm=True)

    assert np.allclose(np.asarray(out_plain), np.asarray(out_w), rtol=1e-10, atol=1e-12)


def test_explicit_dg_with_field_mass_weight_differs():
    """A non-constant ``mass_weight`` changes the explicit DG step."""
    plain = _heat_explicit()
    state_plain = plain.initialize(_u0)
    out_plain, _ = plain.solve(state_plain, 0.0, 3, no_tqdm=True)

    weighted = _heat_explicit(mass_weight=lambda x: 1.0 + 0.5 * x[..., 0])
    state_w = weighted.initialize(_u0)
    out_w, _ = weighted.solve(state_w, 0.0, 3, no_tqdm=True)

    assert not np.allclose(np.asarray(out_plain), np.asarray(out_w), rtol=1e-6)
