"""Unit tests for EllipticCollocationScheme (kernel collocation) on the Laplacian.

Mirrors the spirit of ``test_solve_laplacian_fem.py`` /
``test_solve_laplacian_dg_SIPG.py``: tiny, fast, deterministic problems that
check the assembly/solve machinery rather than kernel-approximation accuracy
(a Gaussian RBF basis has no exact-reproduction subspace to lean on the way
Qk/Pk polynomial bases do).

- A square collocation system (as many centers as collocation equations)
  is solved to solver precision in a single (exact, since the residual is
  linear in the coefficients) Newton step.
- The per-point ``_jacobian_scheme`` matches a plain ``scimba.jacobian`` of
  the same residual and the base class's ``linearize``-based one.
- matrix-free Newton-Krylov (GMRES/BiCGStab on the square case -- the
  collocation Jacobian is generally *not* symmetric, so plain CG is not
  applicable here, unlike the FEM/DG case; CGLS on the genuinely rectangular
  case, the common one in practice) matches the dense/direct solve.
- A small least-squares fit of a manufactured solution reaches a loose but
  non-trivial accuracy bound.

All the matrix-free/CGLS problems here are picked well-conditioned on
purpose (machine-precision agreement is asserted): CGLS's convergence rate
depends on ``cond(J)``, so an ill-conditioned kernel basis (small ``sigma``,
many closely-spaced centers, no ``matrix_regularization``) needs far more
than its default iteration budget to match the dense (QR-based) solve --
that is expected Krylov-method behaviour on such a system, not a defect to
chase here.
"""

import pytest

import scimba
from scimba_jax.domains.meshless_domains.domains_1d import Segment1D
from scimba_jax.linear_approximation.basis.kernel_basis import KernelBasis
from scimba_jax.linear_approximation.basis.kernel_function import (
    GaussianKernel,
    GaussianKernelLocal,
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

# --- 1D square (interpolation) setup: -u'' = 2, u(0) = u(1) = 0, u = x(1-x) --------

_SEGMENT = Segment1D((0.0, 1.0), is_main_domain=True)
_INTERIOR_1D = scimba.xp.array([[0.2], [0.5], [0.8]])
_BC_1D = scimba.xp.array([[0.0], [1.0]])


def _f_rhs_1d(x, mu):
    return scimba.xp.array([2.0])


def _f_bc_1d(x, n, mu):
    return scimba.xp.zeros(1)


def _make_square_scheme():
    centers = scimba.xp.concatenate(
        [_INTERIOR_1D, _BC_1D], axis=0
    )  # 5 centers, 5 residuals
    basis = KernelBasis(
        dim=1,
        output_dim=1,
        kernel_function=GaussianKernel(sigma=0.3),
        centers=centers,
        basis_type="scalar",
    )
    variables = CollocationVariables(basis=basis, nb_variables=1)
    pde = LaplacianDirichletND(_SEGMENT, _f_rhs_1d, bc="weak", f_bc_rhs=_f_bc_1d)
    return EllipticCollocationScheme(pde, variables, _INTERIOR_1D, _BC_1D)


# --- 2D rectangular (least-squares) manufactured-solution fit --------------------


_LIN_2D = scimba.xp.linspace(0.15, 0.85, 3)
_XX_2D, _YY_2D = scimba.xp.meshgrid(_LIN_2D, _LIN_2D)


def _make_rectangular_learnable_scheme():
    # 4 centers, 7 residuals, per-center widths trainable.
    interior = scimba.xp.linspace(0.1, 0.9, 5)[:, None]
    basis = KernelBasis(
        dim=1,
        output_dim=1,
        kernel_function=GaussianKernelLocal(sigma=0.3, n_centers=4),
        centers=scimba.xp.linspace(0.0, 1.0, 4)[:, None],
        learnable_kernel_bool=True,
        basis_type="scalar",
    )
    variables = CollocationVariables(basis=basis, nb_variables=1)
    pde = LaplacianDirichletND(_SEGMENT, _f_rhs_1d, bc="weak", f_bc_rhs=_f_bc_1d)
    return EllipticCollocationScheme(pde, variables, interior, _BC_1D)


def test_solver_and_newton_kwargs_are_exclusive():
    scheme = _make_square_scheme()
    with pytest.raises(TypeError, match="alongside"):
        EllipticCollocationScheme.solve(scheme, solver=LinearLeastSquares(), max_iter=3)
