"""Matern kernels: exact derivatives everywhere, including at ``x = y``."""

import pytest

import scimba
from scimba_jax.domains.meshless_domains.domains_1d import Segment1D
from scimba_jax.linear_approximation.basis.kernel_basis import KernelBasis
from scimba_jax.linear_approximation.basis.kernel_function import (
    Matern32Kernel,
    Matern52Kernel,
    _matern32,
    _matern52,
)
from scimba_jax.linear_approximation.collocation.collocation_elliptic import (
    EllipticCollocationScheme,
)
from scimba_jax.linear_approximation.collocation.collocation_solve import (
    LinearLeastSquares,
)
from scimba_jax.linear_approximation.variables.collocation_variables import (
    CollocationVariables,
)
from scimba_jax.physical_models.elliptic_pde.laplacians import LaplacianDirichletND

_SIGMA = 0.7


def _ref32(d, a):
    s = a * scimba.xp.linalg.norm(d)
    return (1.0 + s) * scimba.xp.exp(-s)


def _ref52(d, a):
    s = a * scimba.xp.linalg.norm(d)
    return (1.0 + s + s**2 / 3.0) * scimba.xp.exp(-s)


# (kernel class, raw function, plain reference, nu factor, Laplacian at 0 / dim)
_CASES = [
    (Matern32Kernel, _matern32, _ref32, 3.0, -3.0),
    (Matern52Kernel, _matern52, _ref52, 5.0, -5.0 / 3.0),
]


@pytest.mark.parametrize("cls, raw, ref, nu, lap0", _CASES)
@pytest.mark.parametrize("dim", [1, 3])
def test_derivatives_match_plain_autodiff_and_are_finite_at_zero(
    cls, raw, ref, nu, lap0, dim
):
    kernel = cls(_SIGMA)
    a = scimba.xp.sqrt(nu) / _SIGMA
    y = scimba.xp.linspace(0.1, 0.3, dim)
    x = y + scimba.xp.linspace(0.2, -0.1, dim)

    def k(z):
        return kernel(z, y)

    assert scimba.xp.allclose(k(x), ref(x - y, a), rtol=1e-14)
    assert scimba.xp.allclose(
        scimba.grad(k)(x), scimba.grad(lambda z: ref(z - y, a))(x)
    )
    assert scimba.xp.allclose(
        scimba.hessian(k)(x), scimba.hessian(lambda z: ref(z - y, a))(x)
    )
    # dk/da, through the a-tangent of the rules.
    assert scimba.xp.allclose(
        scimba.grad(raw, argnums=1)(x - y, a), scimba.grad(ref, argnums=1)(x - y, a)
    )

    # At x = y the plain formula gives nan; the true values are finite.
    assert scimba.xp.all(scimba.grad(k)(y) == 0.0)
    assert scimba.xp.allclose(
        scimba.xp.trace(scimba.hessian(k)(y)), lap0 * dim / _SIGMA**2
    )


# Measured at 21 centers: 0.143 (3/2) and 6.9e-3 (5/2), decreasing as h^2 and
# h^2.7 under refinement and the same with points off the centers; Matern-3/2
# is less accurate because its Laplacian is only continuous.
@pytest.mark.parametrize("cls, bound", [(Matern32Kernel, 0.3), (Matern52Kernel, 2e-2)])
def test_collocation_solve_with_points_on_centers(cls, bound):
    # -u'' = pi^2 sin(pi x) on (0, 1), u = 0 at both ends: every collocation
    # point is a center, so the Laplacian is taken at r = 0.
    domain = Segment1D((0.0, 1.0), is_main_domain=True)
    centers = scimba.xp.linspace(0.0, 1.0, 21)[:, None]
    interior, boundary = centers[1:-1], centers[scimba.xp.array([0, -1])]
    basis = KernelBasis(
        dim=1,
        output_dim=1,
        kernel_function=cls(0.2),
        centers=centers,
        basis_type="scalar",
    )
    pde = LaplacianDirichletND(
        domain,
        lambda x, mu: scimba.xp.pi**2 * scimba.xp.sin(scimba.xp.pi * x),
        bc="weak",
        f_bc_rhs=lambda x, n, mu: scimba.xp.zeros(1),
    )
    scheme = EllipticCollocationScheme(
        pde, CollocationVariables(basis=basis), interior, boundary
    )
    solved = EllipticCollocationScheme.solve(scheme, solver=LinearLeastSquares())
    x = scimba.xp.linspace(0.0, 1.0, 101)[:, None]
    u = scimba.vmap(solved.variables.evaluate)(x)[:, 0]
    err = scimba.xp.max(scimba.xp.abs(u - scimba.xp.sin(scimba.xp.pi * x[:, 0])))
    assert scimba.xp.isfinite(err) and err < bound
