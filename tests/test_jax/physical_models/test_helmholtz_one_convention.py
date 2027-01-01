"""One Helmholtz convention: ``Δu + k²u = f`` for the PINN residual and the FEM form.

The same ``f`` must describe the same solution whatever the method. The PINN
residuals used to be written for ``-Δu - k²u = f`` while ``HelmholtzWeakForm``
is written for ``Δu + κu = f``: one ``f`` gave ``u`` in one and ``-u`` in the
other. Checked on one manufactured solution: the PINN residual of the exact
``u`` equals ``f``, and the CG-FEM solve with that ``f`` (and ``g = u``)
recovers ``u``.
"""

import numpy as np

import scimba
from scimba_jax.domains.meshless_domains.domains_2d import Square2D
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers.newton import LinearSolve
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.nonlinear_approximation.model_class.funcparam_scalar import (
    ParamScalarFunction,
)
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.helmholtz_weak_form import (
    HelmholtzWeakForm,
)
from scimba_jax.physical_models.elliptic_pde.helmholtz import (
    HelmholtzInteriorResidual,
)

KAPPA = 4.0  # k² < pi² + pi²/4: the Dirichlet problem on the unit square is well posed


def _u_re(x):
    return scimba.xp.sin(scimba.xp.pi * x[0]) * (1.0 + x[1])


def _u_im(x):
    return x[0] * x[1] * x[1]


def _exact(x):
    return scimba.xp.stack([_u_re(x), _u_im(x)])


def _source(x):
    """``f = Δu + κ u``, from the closed-form Laplacians."""
    lap_re = -(scimba.xp.pi**2) * _u_re(x)
    lap_im = 2.0 * x[0]
    return scimba.xp.stack([lap_re + KAPPA * _u_re(x), lap_im + KAPPA * _u_im(x)])


def test_pinn_residual_of_the_exact_solution_is_f():
    residual = HelmholtzInteriorResidual(
        Square2D([(0.0, 1.0), (0.0, 1.0)], is_main_domain=True),
        model_type="x",
        k_sq_re=KAPPA,
    )
    dims = {"x": 2}
    u_r = ParamScalarFunction(dims, lambda theta, x: _u_re(x)[None], "x")
    u_i = ParamScalarFunction(dims, lambda theta, x: _u_im(x)[None], "x")
    res = scimba.vmap(residual.construct_residual(u_r, u_i), in_axes=(None, 0))
    x = scimba.random.uniform(scimba.random.key(0), (16, 2))
    np.testing.assert_allclose(
        np.asarray(res(None, x)), np.asarray(scimba.vmap(_source)(x)), atol=1e-10
    )


def test_fem_with_the_same_f_recovers_the_solution():
    mesh = Mesh(
        dim=2,
        n_cells=(6, 6),
        ref_quad=UnitSquareTensorized(dim=2, order=5),
        mapping=Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)]),
    )
    model = AbstractPhysicalWeakModel.from_weak_form(
        HelmholtzWeakForm(2, KAPPA, _source), dirichlet=_exact
    )
    space = lagrange_space(mesh, 2, 2, basis_type="vec", by_logical=False)
    scheme = EllipticFEscheme(model, space)
    scheme = EllipticFEscheme.solve(scheme, solver=LinearSolve())
    _, x_all = mesh.evaluate_mesh_weights_points()
    u_h = np.asarray(scheme.variables.evaluate_quad(x_all)).reshape(-1, 2)
    u_ex = np.asarray(scimba.vmap(scimba.vmap(_exact))(x_all)).reshape(-1, 2)
    # Q2 on 6x6: measured ~1e-4; the opposite sign of f gives an O(1) error
    assert np.max(np.abs(u_h - u_ex)) < 5e-3
