"""A scheme that declares a non-symmetric Jacobian does not default to CG."""

import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import local_taylor_basis
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
    EllipticDGscheme,
)
from scimba_jax.linear_approximation.galerkin.dg.flux import NLSIPGFlux
from scimba_jax.linear_approximation.galerkin.galerkin import default_solver_for
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers.newton import NewtonKrylov
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.nl_diffusion_advection_reaction_weak_form import (  # noqa: E501
    NLEllipticWeakForm,
)


def _scheme(n_cells=4):
    pde = NLEllipticWeakForm(
        dim=1,
        A=lambda x, u: (1.0 + u[0] ** 2) * scimba.xp.eye(1),
        f=lambda x: scimba.xp.sin(scimba.xp.pi * x[0]),
    )
    ident = InvertibleFunction(lambda x: x, lambda y: y)
    mesh = Mesh(
        dim=1,
        n_cells=[n_cells],
        ref_quad=UnitSquareTensorized(dim=1, order=3),
        mapping=Mapping(mappings=[ident]),
    )
    basis = AnalyticBasis(
        nb_basis=2,
        out_dim=1,
        mesh=mesh,
        local_basis=lambda c, i, m: local_taylor_basis(c, i, m, order=1, out_dim=1),
        basis_type="scalar",
    )
    model = AbstractPhysicalWeakModel.from_weak_form(
        pde, dirichlet=lambda x: scimba.xp.zeros(1)
    )
    return EllipticDGscheme(
        model,
        VariablesDG(basis=basis, nb_variables=1),
        NLSIPGFlux(sigma=2.0, h=1.0 / n_cells),
    )


def test_default_solver_is_gmres_for_a_declared_nonsymmetric_jacobian():
    solver = default_solver_for(_scheme(), None, True, {"max_iter": 5})
    assert solver.cg_solver == "gmres" and solver.max_iter == 5
    # An explicit choice is kept.
    explicit = default_solver_for(_scheme(), None, True, {"cg_solver": "bicgstab"})
    assert explicit.cg_solver == "bicgstab"


def test_explicit_cg_on_a_declared_nonsymmetric_jacobian_warns():
    with pytest.warns(UserWarning, match="non-symmetric"):
        default_solver_for(_scheme(), NewtonKrylov(cg_solver="lax"), True, {})
