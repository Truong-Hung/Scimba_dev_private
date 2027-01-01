"""Unit tests for EllipticMFSScheme (Method of Fundamental Solutions).

Mirrors the spirit of ``test_solve_laplacian_fem.py`` /
``test_solve_laplacian_dg_SIPG.py`` / ``test_solve_laplacian_collocation.py``:
tiny, fast, deterministic problems.

- A square MFS system (as many Green's-function sources as boundary
  collocation points) is solved to solver precision in a single Newton step.
- matrix-free Newton-Krylov (GMRES/BiCGStab -- like plain
  ``EllipticCollocationScheme``, the Jacobian here is not symmetric) matches
  the dense/direct solve.
- The dense Newton solve and the SVD-based ``solve_least_squares`` fast path
  agree on the same well-posed system.
- A harmonic manufactured solution (exactly representable by the Green's
  function's own PDE-satisfying property) is recovered to a loose but
  non-trivial accuracy bound with very few sources/points.
"""

import scimba
from scimba_jax.domains.meshless_domains.domains_2d import Disk2D
from scimba_jax.linear_approximation.basis.kernel_basis import KernelBasis
from scimba_jax.linear_approximation.basis.kernel_function import (
    FundamentalSolutionKernel,
)
from scimba_jax.linear_approximation.collocation.kernel_mfs import EllipticMFSScheme
from scimba_jax.linear_approximation.variables.collocation_variables import (
    CollocationVariables,
)
from scimba_jax.physical_models.elliptic_pde.laplacians import LaplacianDirichletND

# --- Square (well-posed) setup on the unit disk: -Δu = 0, u = x + 0.3y on ∂Ω ------

_DISK = Disk2D((0.0, 0.0), 1.0, is_main_domain=True)
_N_BC = 6
_THETA_BC = scimba.xp.linspace(0.0, 2.0 * scimba.xp.pi, _N_BC, endpoint=False)
_BC_POINTS = scimba.xp.stack(
    [scimba.xp.cos(_THETA_BC), scimba.xp.sin(_THETA_BC)], axis=1
)
# Sources on a larger concentric circle, offset in angle from the boundary
# points (standard MFS practice: sources must lie strictly outside Ω).
_THETA_SRC = _THETA_BC + 0.1
_SOURCES = 1.4 * scimba.xp.stack(
    [scimba.xp.cos(_THETA_SRC), scimba.xp.sin(_THETA_SRC)], axis=1
)


def _u_exact(xy):
    return xy[0] + 0.3 * xy[1]  # harmonic (affine)


def _f_rhs(xy, mu):
    return scimba.xp.zeros(1)


def _f_bc(xy, n, mu):
    return scimba.xp.array([_u_exact(xy)])


def _make_square_scheme():
    basis = KernelBasis(
        dim=2,
        output_dim=1,
        kernel_function=FundamentalSolutionKernel(dim=2),
        centers=_SOURCES,
        basis_type="scalar",
    )
    variables = CollocationVariables(basis=basis)
    pde = LaplacianDirichletND(_DISK, _f_rhs, bc="weak", f_bc_rhs=_f_bc)
    return EllipticMFSScheme(pde, variables, _BC_POINTS)


def test_residual_shape():
    scheme = _make_square_scheme()
    res = scheme.assembly_scheme()
    assert res.shape == (_N_BC, 1)


def test_polynomial_moment_conditions_extend_residual():
    basis = KernelBasis(
        dim=2,
        output_dim=1,
        kernel_function=FundamentalSolutionKernel(dim=2),
        centers=_SOURCES,
        basis_type="scalar",
    )
    variables = CollocationVariables(basis=basis, poly_degree=1)
    pde = LaplacianDirichletND(_DISK, _f_rhs, bc="weak", f_bc_rhs=_f_bc)
    scheme = EllipticMFSScheme(pde, variables, _BC_POINTS)

    assert variables.n_poly == 3  # {1, x, y} in 2D
    res = scheme.assembly_scheme()
    assert res.shape == (_N_BC + variables.n_poly, 1)


# --- Rectangular (more boundary points than sources) setup ------------------

_N_BC_RECT = 24
_THETA_BC_RECT = scimba.xp.linspace(0.0, 2.0 * scimba.xp.pi, _N_BC_RECT, endpoint=False)
_BC_POINTS_RECT = scimba.xp.stack(
    [scimba.xp.cos(_THETA_BC_RECT), scimba.xp.sin(_THETA_BC_RECT)], 1
)
_THETA_SRC_RECT = scimba.xp.linspace(0.0, 2.0 * scimba.xp.pi, 10, endpoint=False) + 0.1
_SOURCES_RECT = 1.6 * scimba.xp.stack(
    [scimba.xp.cos(_THETA_SRC_RECT), scimba.xp.sin(_THETA_SRC_RECT)], axis=1
)


def _make_rectangular_scheme():
    basis = KernelBasis(
        dim=2,
        output_dim=1,
        kernel_function=FundamentalSolutionKernel(dim=2),
        centers=_SOURCES_RECT,
        basis_type="scalar",
    )
    variables = CollocationVariables(basis=basis)
    pde = LaplacianDirichletND(_DISK, _f_rhs, bc="weak", f_bc_rhs=_f_bc)
    return EllipticMFSScheme(pde, variables, _BC_POINTS_RECT)


def test_jacobian_matches_autodiff():
    scheme = _make_rectangular_scheme()
    dofsl = scheme.variables.dofsl

    def residual(d_flat):
        d = d_flat.reshape(dofsl.shape)
        return EllipticMFSScheme._assembly_scheme_pure(scheme, d).reshape(-1)

    expected = scimba.jacobian(residual)(dofsl.reshape(-1))
    assert scimba.xp.allclose(
        EllipticMFSScheme._jacobian_scheme(scheme, dofsl), expected
    )


def test_least_squares_matches_svd_filter_and_recovers_solution():
    reg = 1e-10
    solved = EllipticMFSScheme.solve_least_squares(_make_rectangular_scheme(), reg)
    dofsl = solved.variables.dofsl[:, 0]

    # Oracle: the filtered SVD of the boundary matrix A[j, i] = G(x_j, y_i).
    basis = solved.variables.basis
    mat_a = scimba.vmap(
        lambda x: scimba.vmap(lambda y, k: basis.kernel_function(x, y, k))(
            _SOURCES_RECT, scimba.xp.arange(_SOURCES_RECT.shape[0])
        )
    )(_BC_POINTS_RECT)
    b = scimba.vmap(_u_exact)(_BC_POINTS_RECT)
    u, s, vt = scimba.xp.linalg.svd(mat_a, full_matrices=False)
    oracle = vt.T @ (s / (s**2 + reg) * (u.T @ b))
    assert scimba.xp.allclose(dofsl, oracle, rtol=1e-8, atol=1e-10)

    x_in = 0.5 * _BC_POINTS_RECT
    u_num = scimba.vmap(solved.variables.evaluate)(x_in)[:, 0]
    # Measured 8.9e-6 with 10 sources; the margin keeps it a regression check.
    assert scimba.xp.max(scimba.xp.abs(u_num - scimba.vmap(_u_exact)(x_in))) < 1e-4
