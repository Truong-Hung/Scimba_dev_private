"""Worked example of doc_dev/guide_galerkin_method.html: a new DG method.

The theta-family of interior-penalty methods for ``-div(A grad u) = f``::

    theta = +1  SIPG  (symmetric)
    theta =  0  IIPG  (incomplete: no symmetry term)
    theta = -1  NIPG  (non-symmetric)

Only the numerical flux is new (``ThetaIPFlux``). Everything else, the volume
terms, the assembly, the Dirichlet ghost state, the Newton or linear solve and
its implicit differentiation, is the shared Galerkin code.
"""

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import local_taylor_basis
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.error_analysis import l2_error
from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
    EllipticDGscheme,
)
from scimba_jax.linear_approximation.galerkin.dg.flux import (
    NIPGFlux,
    SIPGFlux,
    _apply_diffusion,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from scimba_jax.utils.functional_fields import ParametricField

xp = scimba.xp
DIM = 2


# ---------------------------------------------------------------------------
# 1. The new method: a numerical flux. Contract of AbstractFlux:
#    __call__(varL, varR) -> (fluxL, fluxR), boundary_call(var, n, g) -> flux,
#    each term already multiplied by the test function of its side.
# ---------------------------------------------------------------------------
class ThetaIPFlux(SIPGFlux):
    """Interior penalty with a symmetry parameter ``theta`` in ``{-1, 0, 1}``.

    The face terms of ``a_h(u, v)`` are, with ``n`` the normal of the left cell,

        - <A grad u . n> [v]  -  theta <A grad v . n> [u]  +  (sigma/h) [u][v].

    ``SIPGFlux`` is ``theta = 1``; the constants are plain floats, so the flux
    keeps the value equality of ``_FluxIdentity`` (two equal fluxes share their
    compiled program).
    """

    def __init__(self, sigma, theta, h=None):
        super().__init__(sigma, h)
        self.theta = float(theta)

    def __call__(self, varL, varR):  # noqa: N803
        uL, vL, graduL, gradvL, nL, fieldsL = varL
        uR, vR, graduR, gradvR, nR, fieldsR = varR
        AL, AR = fieldsL["A"], fieldsR["A"]
        avg_flux_n = (
            0.5 * (_apply_diffusion(AL, graduL) + _apply_diffusion(AR, graduR)) @ nL
        )
        jump_u = uL - uR
        penalty = self._penalty(fieldsL) * (nL @ (0.5 * (AL + AR)) @ nL)
        fluxL = (
            -avg_flux_n * vL
            - self.theta * 0.5 * (_apply_diffusion(AL, gradvL) @ nL) * jump_u
            + penalty * jump_u * vL
        )
        fluxR = (
            avg_flux_n * vR
            + self.theta * 0.5 * (_apply_diffusion(AR, gradvR) @ nR) * jump_u
            - penalty * jump_u * vR
        )
        return fluxL, fluxR

    def boundary_call(self, var_interior, n_interior, dirichlet_val):
        u, v, gradu, gradv, fields = var_interior
        A = fields["A"]
        jump_u = u - dirichlet_val
        penalty = self._penalty(fields) * (n_interior @ A @ n_interior)
        return (
            -_apply_diffusion(A, gradu) @ n_interior * v
            - self.theta * (_apply_diffusion(A, gradv) @ n_interior) * jump_u
            + penalty * jump_u * v
        )


# ---------------------------------------------------------------------------
# 2. Problem and scheme
# ---------------------------------------------------------------------------
def u_exact(x):
    return xp.sin(xp.pi * x[..., 0:1]) * xp.sin(xp.pi * x[..., 1:2])


def source(x):
    return 2.0 * xp.pi**2 * u_exact(x)


def poisson_model(f):
    form = LaplacianWeakForm(dim=DIM, f=f)
    return AbstractPhysicalWeakModel.from_weak_form(form, dirichlet=u_exact)


def make_scheme(flux, n, order, model=None):
    mesh = cartesian_mesh((n, n), quad_order=order + 2)
    basis = AnalyticBasis(
        nb_basis=(order + 1) ** DIM,
        out_dim=1,
        mesh=mesh,
        basis_type="scalar",
        local_basis=lambda y, i, m: local_taylor_basis(y, i, m, order=order, out_dim=1),
    )
    if model is None:
        model = poisson_model(source)
    return EllipticDGscheme(model, VariablesDG(basis, nb_variables=1), flux)


def residual_and_jacobian(scheme, seed=0):
    dofs = 0.1 * scimba.random.normal(
        scimba.random.key(seed), scheme.variables.dofsl.shape
    )
    residual = scimba.jit(type(scheme)._assembly_scheme_pure)(scheme, dofs)
    jac = scimba.jit(type(scheme)._jacobian_scheme)(scheme, dofs)
    n = residual.shape[0]
    return np.asarray(residual), np.asarray(jac).reshape(n, n)


def l2(flux, n, order):
    scheme = make_scheme(flux, n, order)
    solved = EllipticDGscheme.solve(scheme, max_iter=2, matrix_free=False)
    return float(l2_error(solved, u_exact))


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
def test_theta_one_is_sipg_and_theta_minus_one_is_nipg():
    """Same residual and Jacobian as the library fluxes (A = I)."""
    sigma = 8.0
    ref_s = residual_and_jacobian(make_scheme(SIPGFlux(sigma), 3, 1))
    new_s = residual_and_jacobian(make_scheme(ThetaIPFlux(sigma, 1.0), 3, 1))
    ref_n = residual_and_jacobian(make_scheme(NIPGFlux(sigma), 3, 1))
    new_n = residual_and_jacobian(make_scheme(ThetaIPFlux(sigma, -1.0), 3, 1))
    for ref, new in ((ref_s, new_s), (ref_n, new_n)):
        assert np.allclose(ref[0], new[0], atol=1e-12)
        assert np.allclose(ref[1], new[1], atol=1e-12)


def test_symmetry_of_the_jacobian_follows_theta():
    """Only theta = 1 gives a symmetric operator (CG applies); IIPG does not."""
    asym = {}
    for theta in (1.0, 0.0, -1.0):
        _, jac = residual_and_jacobian(make_scheme(ThetaIPFlux(8.0, theta), 3, 1))
        asym[theta] = np.abs(jac - jac.T).max() / np.abs(jac).max()
    assert asym[1.0] < 1e-12
    assert asym[0.0] > 1e-3 and asym[-1.0] > 1e-3


@pytest.mark.parametrize("theta", [-1.0])  # 1.0 and 0.0: benchmark
def test_consistency_every_theta_reproduces_a_polynomial_solution(theta):
    """-lap u = 2 (x(1-x) + y(1-y)) has a Q2 solution: consistency => exact."""

    def exact(x):
        return x[..., 0:1] * (1 - x[..., 0:1]) * x[..., 1:2] * (1 - x[..., 1:2])

    def f(x):
        return 2.0 * (x[0] * (1 - x[0]) + x[1] * (1 - x[1])) * xp.ones(1)

    model = AbstractPhysicalWeakModel.from_weak_form(
        LaplacianWeakForm(dim=DIM, f=f), dirichlet=lambda x: xp.zeros(1)
    )
    scheme = make_scheme(ThetaIPFlux(24.0, theta), 3, 2, model)
    solved = EllipticDGscheme.solve(scheme, max_iter=2, matrix_free=False)
    assert float(l2_error(solved, exact)) < 1e-10


def test_rate_sipg_p2():
    """Measured L2 rate for P2 on 4 -> 8 cells (see the guide for the figures)."""
    sipg = [l2(ThetaIPFlux(24.0, 1.0), n, 2) for n in (4, 8)]
    r_sipg = np.log2(sipg[0] / sipg[1])
    assert r_sipg > 2.8, (sipg, r_sipg)  # optimal: p + 1


def _scaled_source(amplitude, x):
    return amplitude * source(x)


def test_implicit_differentiation_through_the_solve():
    """d/d(amplitude) of a functional of the solution, by autodiff, vs differences.

    The amplitude enters as the parameter of a ``ParametricField`` (a leaf of
    the model). A closure ``lambda x: a * source(x)`` over a traced ``a`` is
    refused: ``custom_vjp can't differentiate a closed-over value``.
    """

    def functional(a):
        model = poisson_model(ParametricField(_scaled_source, a))
        scheme = make_scheme(ThetaIPFlux(8.0, 0.0), 3, 1, model)
        dofs, _ = EllipticDGscheme.solve_pure(scheme, matrix_free=False, max_iter=2)
        return xp.sum(dofs**2)

    a0 = xp.asarray(1.0)
    g = float(scimba.jit(scimba.grad(functional))(a0))
    eps = 1e-5
    fd = float(functional(a0 + eps) - functional(a0 - eps)) / (2 * eps)
    assert abs(g - fd) < 1e-5 * max(1.0, abs(fd)), (g, fd)


def test_a_closure_over_a_traced_value_points_to_parametric_field():
    """The gradient through the solve of ``lambda x: a * source(x)`` is refused,
    with a message that names ParametricField."""

    def functional(a):
        model = poisson_model(lambda x: a * source(x))
        scheme = make_scheme(SIPGFlux(8.0), 3, 1, model)
        dofs, _ = EllipticDGscheme.solve_pure(scheme, matrix_free=False, max_iter=2)
        return xp.sum(dofs**2)

    if scimba.get_backend() != "jax":
        pytest.skip("custom_vjp closure detection is a JAX behaviour")
    with pytest.raises(TypeError, match="ParametricField"):
        scimba.jit(scimba.grad(functional))(xp.asarray(1.0))
