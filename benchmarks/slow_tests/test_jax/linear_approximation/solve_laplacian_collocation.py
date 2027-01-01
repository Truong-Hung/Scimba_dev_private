"""Slow runs moved from tests/test_jax/linear_approximation/test_solve_laplacian_collocation.py (each over 5 s); run by hand, not by pytest."""

import pytest
from test_jax.linear_approximation.test_solve_laplacian_collocation import (
    _BC_1D,
    _INTERIOR_1D,
    _SEGMENT,
    _f_bc_1d,
    _f_rhs_1d,
    _make_rectangular_learnable_scheme,
    _make_square_scheme,
)

import scimba
from scimba_jax.linear_approximation.basis.kernel_basis import KernelBasis
from scimba_jax.linear_approximation.basis.kernel_function import GaussianKernel
from scimba_jax.linear_approximation.collocation.collocation_elliptic import (
    CollocationScheme,
    EllipticCollocationScheme,
)
from scimba_jax.linear_approximation.collocation.collocation_solve import (
    GaussNewton,
    LinearLeastSquares,
)
from scimba_jax.linear_approximation.variables.collocation_variables import (
    CollocationVariables,
)
from scimba_jax.physical_models.elliptic_pde.laplacians import LaplacianDirichletND


@pytest.mark.parametrize("reg", [0.0, 1e-6])
@pytest.mark.parametrize("gauss_newton_adjoint", [True, False])
def bench_linear_least_squares_matches_one_gauss_newton_step(reg, gauss_newton_adjoint):
    # The residual is affine: one factorised solve == one Gauss-Newton step,
    # value and gradient (the adjoint reuses the forward factors).
    scheme = _make_rectangular_learnable_scheme()
    kw = dict(matrix_regularization=reg, gauss_newton_adjoint=gauss_newton_adjoint)

    def loss(sp, solver):
        sol = EllipticCollocationScheme.solve(sp, solver=solver, **kw)
        return scimba.xp.sum(sol.variables.dofsl**2)

    v_lin, g_lin = scimba.value_and_grad(loss)(scheme, LinearLeastSquares())
    v_gn, g_gn = scimba.value_and_grad(loss)(scheme, GaussNewton(max_iter=1))
    assert scimba.xp.allclose(v_lin, v_gn, rtol=1e-12)
    leaves_lin = scimba.tree_util.tree_leaves(g_lin)
    leaves_gn = scimba.tree_util.tree_leaves(g_gn)
    assert any(scimba.xp.any(a != 0) for a in leaves_gn)
    for a, b in zip(leaves_lin, leaves_gn):
        assert scimba.xp.allclose(a, b, rtol=1e-9, atol=1e-12)


def bench_linearize_jacobian_matches_autodiff():
    # ``_jacobian_scheme`` (one reverse pass per collocation point) and a bare
    # ``scimba.jacobian`` of the residual must agree to machine precision.
    scheme = _make_square_scheme()
    key = scimba.random.key(0)
    dofsl = 0.1 * scimba.random.normal(key, scheme.variables.dofsl.shape)

    J_local = EllipticCollocationScheme._jacobian_scheme(scheme, dofsl)

    def _res(d):
        return EllipticCollocationScheme._assembly_scheme_pure(scheme, d).reshape(-1)

    n_dof = scimba.xp.size(dofsl)
    J_ref = scimba.jacobian(_res)(dofsl).reshape(-1, n_dof)
    assert float(scimba.xp.max(scimba.xp.abs(J_local - J_ref))) < 1e-10

    v_rand = scimba.random.normal(scimba.random.key(1), (n_dof,))

    jv_local = EllipticCollocationScheme._jacobian_vector_product(scheme, dofsl, v_rand)
    assert (
        float(scimba.xp.max(scimba.xp.abs(jv_local.reshape(-1) - J_ref @ v_rand)))
        < 1e-10
    )


def bench_per_point_jacobian_matches_forward_mode_weighted_with_moments():
    # The per-point reverse Jacobian of EllipticCollocationScheme against the
    # generic forward-mode one of CollocationScheme: boundary weight, moment
    # rows, under jit and vmap over two coefficient arrays.
    centers = scimba.xp.concatenate([_INTERIOR_1D, _BC_1D], axis=0)
    basis = KernelBasis(
        dim=1,
        output_dim=1,
        kernel_function=GaussianKernel(sigma=0.3),
        centers=centers,
        basis_type="scalar",
    )
    variables = CollocationVariables(basis=basis, nb_variables=1, poly_degree=1)
    pde = LaplacianDirichletND(_SEGMENT, _f_rhs_1d, bc="weak", f_bc_rhs=_f_bc_1d)
    scheme = EllipticCollocationScheme(
        pde,
        variables,
        _INTERIOR_1D,
        _BC_1D,
        weights={"interior": [1.0], "boundary": [10.0]},
    )
    dofsl = scimba.random.normal(
        scimba.random.key(0), (2, *scheme.variables.dofsl.shape)
    )
    per_point = scimba.jit(
        scimba.vmap(EllipticCollocationScheme._jacobian_scheme, in_axes=(None, 0))
    )(scheme, dofsl)
    for k in range(2):
        generic = CollocationScheme._jacobian_scheme(scheme, dofsl[k])
        assert per_point[k].shape == generic.shape == (7, 7)
        assert float(scimba.xp.max(scimba.xp.abs(per_point[k] - generic))) < 1e-12


def bench_residual_shape():
    scheme = _make_square_scheme()
    res = scheme.assembly_scheme()
    assert res.shape == (_INTERIOR_1D.shape[0] + _BC_1D.shape[0], 1)


def bench_polynomial_moment_conditions_extend_residual():
    # With poly_degree augmentation the residual gains n_poly extra
    # (moment-condition) rows, on top of the interior+boundary ones.
    centers = scimba.xp.concatenate([_INTERIOR_1D, _BC_1D], axis=0)
    basis = KernelBasis(
        dim=1,
        output_dim=1,
        kernel_function=GaussianKernel(sigma=0.3),
        centers=centers,
        basis_type="scalar",
    )
    variables = CollocationVariables(basis=basis, nb_variables=1, poly_degree=1)
    pde = LaplacianDirichletND(_SEGMENT, _f_rhs_1d, bc="weak", f_bc_rhs=_f_bc_1d)
    scheme = EllipticCollocationScheme(pde, variables, _INTERIOR_1D, _BC_1D)

    assert variables.n_poly == 2  # {1, x} in 1D
    res = scheme.assembly_scheme()
    assert res.shape == (
        _INTERIOR_1D.shape[0] + _BC_1D.shape[0] + variables.n_poly,
        1,
    )
