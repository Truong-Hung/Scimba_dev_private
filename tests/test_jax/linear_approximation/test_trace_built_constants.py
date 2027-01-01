"""Constants made inside a trace must not outlive it.

A quadrature rule compares by value and sits in the mesh's ``aux_data``; a
memoised mapping outlives every call. Built inside ``jit`` (a mesh made in a
jitted or vmapped function), they held tracers, and the next eager call on an
equal mesh read them: ``UnexpectedTracerError`` from the mesh storage of a DG
time scheme (``_volume_geometry_batched``), found on the parametric 1D
shallow-water benchmark (``jit(vmap(solve_one))`` then ``solve_one``).
"""

import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import local_taylor_basis
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.galerkin.dg.flux import SIPGFlux
from scimba_jax.linear_approximation.galerkin.dg.time_discrete_dg_scheme import (
    TimeDiscreteDGscheme,
)
from scimba_jax.linear_approximation.meshes import cartesian_mesh as cm
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.mapping import quad_mappings
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from scimba_jax.time_discrete.butcher_tableau import build_implicit_euler_tableau


def _concrete(array) -> bool:
    """Whether ``array`` is a plain value (``np.asarray`` reads it)."""
    try:
        np.asarray(array)
    except Exception:
        return False
    return True


def test_quadrature_built_in_a_trace_is_concrete():
    held = []

    @scimba.jit
    def f(c):
        quad = UnitSquareTensorized(dim=2, order=3)
        held.append(quad)
        return c * scimba.xp.sum(quad.volumic_weights)

    f(1.0)
    quad = held[0]
    for name in (
        "points_1d",
        "weights_1d",
        "volumic_points",
        "volumic_weights",
        "surfacic_points",
        "surfacic_weights",
    ):
        assert _concrete(getattr(quad, name)), name


def test_memoised_mappings_built_in_a_trace_are_concrete():
    cm._affine_mapping.cache_clear()
    quad_mappings._equispaced_nodes.cache_clear()

    @scimba.jit
    def f(c):
        mesh = cm.cartesian_mesh(n_cells=[2], quad_order=2, bounds=[(0.0, 3.0)])
        return c * mesh.cell_measures() + quad_mappings._equispaced_nodes(1)

    f(1.0)
    mesh = cm.cartesian_mesh(n_cells=[2], quad_order=2, bounds=[(0.0, 3.0)])
    assert np.allclose(np.asarray(mesh.cell_measures()), 1.5)
    assert _concrete(quad_mappings._equispaced_nodes(1))


def _heat_solve(c):
    """One implicit Euler step of the DG heat equation, from ``c sin(pi x)``."""
    mesh = cm.cartesian_mesh(n_cells=[2], quad_order=3)
    basis = AnalyticBasis(
        nb_basis=2,
        out_dim=1,
        mesh=mesh,
        local_basis=lambda y, i, m: local_taylor_basis(y, i, m, order=1, out_dim=1),
        basis_type="scalar",
    )
    scheme = TimeDiscreteDGscheme(
        spatial_weak_form_factory=LaplacianWeakForm(
            dim=1, f=lambda x: scimba.xp.zeros(())
        ),
        variables=VariablesDG(basis=basis, nb_variables=1),
        flux=SIPGFlux(sigma=6.0, h=0.5),
        butcher_tableau=build_implicit_euler_tableau(),
        dt=0.01,
        dirichlet=lambda x: scimba.xp.zeros(1),
    )
    dofsl = scheme.initialize(lambda x: c * scimba.xp.sin(scimba.xp.pi * x))
    return scheme.solve(dofsl, t0=0.0, nt=1)[0]
