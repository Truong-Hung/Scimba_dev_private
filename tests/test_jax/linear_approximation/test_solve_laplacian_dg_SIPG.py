import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import local_taylor_basis
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
    EllipticDGscheme,
)
from scimba_jax.linear_approximation.galerkin.dg.flux import SIPGFlux
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from tests.test_jax.helpers.linear_approximation import identity_mapping

xp = scimba.xp


def test_sipg_reproduces_a_quadratic_solution_with_taylor_p2():
    """``-u'' = 1``, ``u(0) = u(1) = 0``: ``u = x (1 - x) / 2`` is in the P2
    Taylor space, so SIPG gives it to rounding on 3 cells."""
    n, degree = 3, 2
    mesh = Mesh(
        dim=1,
        n_cells=[n],
        ref_quad=UnitSquareTensorized(dim=1, order=3),
        mapping=identity_mapping(),
    )
    basis = AnalyticBasis(
        nb_basis=degree + 1,
        out_dim=1,
        mesh=mesh,
        local_basis=lambda coords, i, m: local_taylor_basis(
            coords, i, m, order=degree, out_dim=1
        ),
        basis_type="scalar",
    )
    variables = VariablesDG(basis=basis, nb_variables=1)
    model = AbstractPhysicalWeakModel.from_weak_form(
        LaplacianWeakForm(dim=1, f=lambda x: xp.ones(1)),
        dirichlet=lambda x: xp.zeros(1),
    )
    scheme = EllipticDGscheme(model, variables, SIPGFlux(sigma=6, h=1 / n))
    residual = scimba.jit(lambda d: EllipticDGscheme._assembly_scheme_pure(scheme, d))
    assert residual(variables.dofsl).shape == (n * (degree + 1),)

    solved = EllipticDGscheme.solve(scheme, max_iter=3)
    x = xp.linspace(0.05, 0.3, 5)[:, None]  # inside cell 0
    local = solved.local_variables(0, solved.variables.dofsl)
    u_h = scimba.vmap(lambda p: local(solved, p))(x)
    assert xp.allclose(u_h.reshape(-1), 0.5 * x[:, 0] * (1 - x[:, 0]), atol=1e-9)
