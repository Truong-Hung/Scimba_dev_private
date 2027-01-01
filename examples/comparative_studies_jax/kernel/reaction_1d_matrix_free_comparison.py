"""Where matrix-free collocation actually wins: reaction, not diffusion.

Solves a trivial 1D reaction equation by kernel collocation, at growing sizes,
comparing the dense (QR/lstsq) solve against the matrix-free Newton-Krylov
solve (``matrix_free=True, cg_solver="cgls"``):

    c(x)*u(x) = f(x)  in [-1, 1],  u = 0 on the boundary
    u(x) = sin(pi*x),  c(x) = 2   =>   f(x) = 2*sin(pi*x)

Why *reaction* and not the advection-diffusion-reaction problem in
``1d_advection_reaction_diffusion.py``: that example was tried with
``matrix_free=True`` and came back ~10^4 times less accurate than the dense
solve. Investigating why (see the collocation_solve.py / krylov.py history)
found the cause is structural, not a bug -- collocating a *differential*
operator (especially a second derivative, i.e. diffusion) with a smooth
Gaussian-RBF basis produces a Jacobian whose condition number explodes with
the number of points (verified: cond ~ 1e17-1e19 at a few hundred to a few
thousand points, regardless of the kernel-width/spacing ratio tried), and
CGLS -- like any unpreconditioned Krylov method -- needs a number of
iterations comparable to the problem size on a spectrum that ill-conditioned,
erasing any speed advantage over a single dense QR factorization.

A *reaction* term needs no derivative of the kernel at all: the Jacobian is
essentially the kernel's own Gram matrix. With the kernel width tied to the
point spacing (``sigma = spacing``, so each basis function overlaps only its
near neighbours) that Gram matrix's condition number stays *flat* as the
number of points grows (verified: ~70, unchanged from 200 to 2000 points),
so CGLS converges in a small, size-independent number of iterations while
its accuracy matches the dense solve. Dense's O(N^3) QR factorization does
not enjoy the same luxury, so the gap widens quickly:

    N=2000: dense 1.1s   / matrix-free 0.5s   (~2x)
    N=4000: dense 8.1s   / matrix-free 1.8s   (~5x)
    N=8000: dense 65.8s  / matrix-free 6.3s   (~10x)

(measured on this machine; exact numbers will vary) -- at matching accuracy,
and with the dense Jacobian's O(N^2) memory (0.5 GB already at N=8000, and
growing quadratically) never allocated at all on the matrix-free side.
"""

import time

import jax
import jax.numpy as jnp

from scimba_jax.domains.meshless_domains.base import VolumetricDomain
from scimba_jax.domains.meshless_domains.domains_1d import Segment1D
from scimba_jax.linear_approximation.basis.kernel_basis import KernelBasis
from scimba_jax.linear_approximation.basis.kernel_function import GaussianKernel
from scimba_jax.linear_approximation.collocation.collocation_elliptic import (
    EllipticCollocationScheme,
)
from scimba_jax.linear_approximation.variables.collocation_variables import (
    CollocationVariables,
)
from scimba_jax.physical_models.abstract_physical_model import (
    PHYSICAL_RESIDUALS_TYPE,
    AbstractPhysicalModel,
)
from scimba_jax.physical_models.abstract_residuals import (
    NDARRAYS_FUNC_TYPE,
    PARAM_FUNC_TYPE,
    InteriorResidual,
)
from scimba_jax.physical_models.boundary_residuals import DirichletResidual

jax.config.update("jax_enable_x64", True)

_REACTION_COEFF = 2.0


def u_exact(x: jnp.ndarray) -> jnp.ndarray:
    return jnp.sin(jnp.pi * x)


def c_fn(x: jnp.ndarray, mu=None) -> jnp.ndarray:
    return _REACTION_COEFF


def f_rhs(x: jnp.ndarray, mu=None) -> jnp.ndarray:
    xv = x[0:1] if x.ndim > 0 else x
    return _REACTION_COEFF * jnp.sin(jnp.pi * xv)


def f_bc(x: jnp.ndarray, n, mu=None) -> jnp.ndarray:
    xv = x[0:1] if x.ndim > 0 else x
    return jnp.zeros_like(xv)


class ReactionResidual(InteriorResidual):
    """``c(x)*u(x) = f(x)``: no kernel derivative anywhere in this residual."""

    def __init__(
        self,
        domain: VolumetricDomain,
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
        c_fn: NDARRAYS_FUNC_TYPE | None = None,
    ):
        super().__init__(domain=domain, size=1, model_type="x_mu", f_rhs=f_rhs)
        self.c = c_fn

    def construct_residual(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        rho = vars[0]
        return rho * self.c


class ReactionND(AbstractPhysicalModel):
    def __init__(
        self,
        main_domain: VolumetricDomain,
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
        f_bc_rhs: NDARRAYS_FUNC_TYPE | None = None,
        c: NDARRAYS_FUNC_TYPE | None = None,
    ):
        super().__init__(main_domain=main_domain)
        self.physical_residuals: PHYSICAL_RESIDUALS_TYPE = {
            self.main_domain.get_label(): ReactionResidual(main_domain, f_rhs, c),
        }
        for boundary in self.boundaries:
            self.physical_residuals[boundary] = DirichletResidual(
                domain=self.boundaries[boundary], model_type="x_mu", f_rhs=f_bc_rhs
            )


def _build_scheme(n_points: int) -> EllipticCollocationScheme:
    spacing = 2.0 / (n_points - 1)
    sigma = 1.0 * spacing  # kernel width tied to spacing -> flat conditioning
    x_centers = jnp.linspace(-1.0, 1.0, n_points).reshape(-1, 1)
    x_centers_bc = jnp.array([[-1.0], [1.0]])

    domain = Segment1D(jnp.array([[-1.0, 1.0]]), is_main_domain=True)
    pde = ReactionND(domain, f_rhs=f_rhs, f_bc_rhs=f_bc, c=c_fn)
    basis = KernelBasis(
        dim=1,
        output_dim=1,
        kernel_function=GaussianKernel(sigma=sigma),
        centers=x_centers,
        basis_type="scalar",
    )
    variables = CollocationVariables(basis=basis, nb_variables=1)
    return EllipticCollocationScheme(
        pde=pde,
        variables=variables,
        collocation_points=x_centers,
        bc_collocation_points=x_centers_bc,
    )


def _l2_error(scheme: EllipticCollocationScheme, x_eval: jnp.ndarray) -> float:
    u_num = jax.vmap(lambda x: scheme.variables.evaluate(x))(x_eval)[:, 0]
    u_ref = jax.vmap(u_exact)(x_eval[:, 0])
    return float(jnp.linalg.norm(u_num - u_ref) / jnp.linalg.norm(u_ref))


if __name__ == "__main__":
    x_eval = jnp.linspace(-1.0, 1.0, 300).reshape(-1, 1)

    print(
        f"{'N':>6} | {'dense err':>10} {'dense t':>9} {'J mem':>8} |"
        f" {'cgls err':>10} {'cgls t':>9} | speedup"
    )
    print("-" * 78)

    for n_points in (2000, 4000, 8000):
        scheme_dense = _build_scheme(n_points)
        t0 = time.perf_counter()
        scheme_dense = EllipticCollocationScheme.solve(scheme_dense, max_iter=1)
        jax.block_until_ready(scheme_dense.variables.dofsl)
        t_dense = time.perf_counter() - t0
        err_dense = _l2_error(scheme_dense, x_eval)
        jac_mem_mb = (n_points + 2) * n_points * 8 / 1e6  # (n_res, n_dofs) float64

        scheme_mf = _build_scheme(n_points)
        t0 = time.perf_counter()
        scheme_mf = EllipticCollocationScheme.solve(
            scheme_mf, max_iter=1, matrix_free=True, cg_solver="cgls", tol=1e-10
        )
        jax.block_until_ready(scheme_mf.variables.dofsl)
        t_mf = time.perf_counter() - t0
        err_mf = _l2_error(scheme_mf, x_eval)

        print(
            f"{n_points:>6} | {err_dense:>10.2e} {t_dense:>8.2f}s "
            f"{jac_mem_mb:>6.0f}MB | {err_mf:>10.2e} {t_mf:>8.2f}s | "
            f"{t_dense / t_mf:>5.1f}x"
        )
