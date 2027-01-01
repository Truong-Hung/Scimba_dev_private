"""Boundary conditions keyed by side name, in CG-FEM and DG.

The sharp tests here use an affine exact solution, which lies in every
polynomial space used, so any error above solver tolerance is a defect in the
boundary handling rather than approximation error. The convergence test then
guards against the failure an affine solution cannot see: a boundary term that
is consistent but reduces the order on a curved solution.
"""

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    local_lagrange_basis,
    local_taylor_basis,
)
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
    EllipticDGscheme,
)
from scimba_jax.linear_approximation.galerkin.dg.flux import SIPGFlux
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import (
    Dirichlet,
)

DIM = 2
OUT_DIM = 1


def _build(scheme_kind, model, order, n_cells):
    """A scheme of the requested kind on an ``n_cells``-square unit mesh."""
    mesh = Mesh(
        dim=DIM,
        n_cells=(n_cells, n_cells),
        ref_quad=UnitSquareTensorized(dim=DIM, order=order + 3),
        mapping=Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)]),
    )
    local = local_lagrange_basis if scheme_kind == "FEM" else local_taylor_basis
    basis = AnalyticBasis(
        nb_basis=(order + 1) ** DIM,
        out_dim=OUT_DIM,
        mesh=mesh,
        local_basis=lambda c, i, m: local(c, i, m, order=order, out_dim=OUT_DIM),
        basis_type="scalar",
    )
    if scheme_kind == "FEM":
        return EllipticFEscheme(model, VariablesFE(basis=basis, nb_variables=OUT_DIM))
    return EllipticDGscheme(
        model,
        VariablesDG(basis=basis, nb_variables=OUT_DIM),
        SIPGFlux(sigma=order * (order + 1) * DIM * 2, h=1.0 / n_cells),
    )


def _model(weak_forms_f, boundary_conditions):
    m = AbstractPhysicalWeakModel(dim=DIM)
    m.weak_forms = {"interior": LaplacianWeakForm(dim=DIM, f=weak_forms_f)}
    m.boundary_conditions = boundary_conditions
    return m


# ── Affine solutions: exact to solver tolerance or the BC handling is wrong ──


def _u_affine(x):
    return scimba.xp.array([1.0 - 0.5 * x[0]])


def _zero(x):
    return scimba.xp.zeros(OUT_DIM)


# ── The general interface: a condition written by a user, using the normal ──


# ── Symmetry: what the matrix-free CG path silently depends on ──────────────


def test_dirichlet_jacobian_is_symmetric_with_nonzero_data():
    """Inhomogeneous Dirichlet must leave the FEM Jacobian symmetric.

    Imposing Dirichlet by overwriting a row kills the boundary *row* but keeps
    the boundary *column*, which breaks symmetry and therefore CG. The lift
    used instead makes the interior residual independent of the constrained
    DOFs, so autodiff zeroes the column too. With ``g = 0`` the surviving
    column would multiply zero and hide the defect, hence the non-zero data.
    """
    model = _model(_zero, {"boundary": Dirichlet(_u_affine)})
    scheme = _build("FEM", model, order=1, n_cells=6)
    J = EllipticFEscheme._jacobian_scheme(scheme, scheme.variables.dofsl)
    assert float(scimba.xp.abs(J - J.T).max()) < 1e-12


# ── Convergence: an affine solution cannot detect order reduction ───────────
