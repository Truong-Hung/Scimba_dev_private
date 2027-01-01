r"""1D nonlinear reaction-diffusion, with TimeDiscreteCollocationScheme.

.. math::

    \partial_t u - \partial_{xx} u + u^2 = f(x, t) \quad \text{on } (0, 1),
    \qquad u = 0 \text{ on the boundary},

with :math:`f = (\pi^2 - 1)\,u + u^2` manufactured from the exact solution
:math:`u(x, t) = e^{-t} \sin(\pi x)` (zero on the boundary, equal to the initial
condition :math:`\sin(\pi x)` at :math:`t = 0`).

The residual ``-u_xx + u^2`` is written in the file (``rho * rho``, never
``rho ** 2``, which gives NaN under vmap). Time integration is Crank-Nicolson,
each stage a Newton solve. The Gaussian kernel basis is the one of
``heat_1d_segment.py``: 20 points, kernel width ``sigma_factor * spacing`` with
``sigma_factor = 2.0``, which stays well conditioned with the reaction term.
"""

import time

import matplotlib.pyplot as plt
import numpy as np

import scimba
from scimba_jax.domains.meshless_domains.domains_1d import Segment1D
from scimba_jax.linear_approximation.basis.kernel_basis import KernelBasis
from scimba_jax.linear_approximation.basis.kernel_function import GaussianKernel
from scimba_jax.linear_approximation.collocation.collocation_solve import GaussNewton
from scimba_jax.linear_approximation.collocation.time_discrete_collocation_scheme import (
    TimeDiscreteCollocationScheme,
)
from scimba_jax.linear_approximation.variables.collocation_variables import (
    CollocationVariables,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamScalarFunction,
)
from scimba_jax.physical_models.abstract_residuals import (
    NDARRAYS_FUNC_TYPE,
    PARAM_FUNC_TYPE,
    InteriorResidual,
)
from scimba_jax.time_discrete.butcher_tableau import build_crank_nicolson_tableau

# ── Manufactured solution and its forcing term ────────────────────────────────


def u0(x, mu=None):
    """Initial condition u(x, 0) = sin(pi x)."""
    return scimba.xp.sin(scimba.xp.pi * x)


def u_exact(t, x):
    """Exact solution u(x, t) = exp(-t) sin(pi x)."""
    return scimba.xp.exp(-t) * scimba.xp.sin(scimba.xp.pi * x)


def f_source(x: scimba.xp.ndarray, mu, t: float) -> scimba.xp.ndarray:
    """RHS of du/dt + A(u) = f, with A(u) = -u_xx + u^2 (see module docstring).

    With u = exp(-t) sin(pi x):
        du/dt = -u
        -u_xx = pi^2 u
        u^2 = exp(-2t) sin(pi x)^2
    """
    u = scimba.xp.exp(-t) * scimba.xp.sin(scimba.xp.pi * x)
    du_dt = -u
    diffusion_term = (scimba.xp.pi**2) * u
    reaction_term = u * u
    return du_dt + diffusion_term + reaction_term


# ── Residual: dU/dt + A(U) = f, A(u) = -u_xx + u^2 ────────────────────────────


class NonlinearReactionDiffusionResidual(InteriorResidual):
    r"""``A(u) = -u_xx + u^2`` such that :math:`\partial_t u + A(u) = f`.

    Written directly (no bilinear/linear split: collocation is strong-form,
    test-function-free), the nonlinear analogue of the library's
    ``LaplacianResidual`` (``-lap``, reused unchanged by
    ``heat_1d_segment.py``): the reaction term is the only addition, and it
    is written ``rho * rho``, never ``rho ** 2`` (see module docstring).
    """

    def __init__(
        self, domain, f_rhs: NDARRAYS_FUNC_TYPE | None = None, model_type: str = "x_mu"
    ):
        super().__init__(domain=domain, size=1, model_type=model_type, f_rhs=f_rhs)

    def construct_residual(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        rho = vars[0]
        assert isinstance(rho, ParamScalarFunction)
        lap = rho.laplacian("x")
        return -lap + rho * rho


# ── Kernel collocation space and solve ────────────────────────────────────────


def make_variables(n_points: int, sigma_factor: float = 3.0):
    """Build a Gaussian-kernel collocation space on ``n_points`` centers over [0, 1].

    Same construction as ``heat_1d_segment.py``: the kernel width is tied to
    the point spacing (``sigma = sigma_factor * spacing``).
    """
    spacing = 1.0 / (n_points - 1)
    sigma = sigma_factor * spacing
    x_centers = scimba.xp.linspace(0.0, 1.0, n_points).reshape(-1, 1)
    x_centers_bc = scimba.xp.array([[0.0], [1.0]])
    domain = Segment1D(scimba.xp.array([[0.0, 1.0]]), is_main_domain=True)
    basis = KernelBasis(
        dim=1,
        output_dim=1,
        kernel_function=GaussianKernel(sigma=sigma),
        centers=x_centers,
        basis_type="scalar",
    )
    variables = CollocationVariables(basis=basis, nb_variables=1)
    return variables, domain, x_centers, x_centers_bc


def solve(n_points: int, dt: float, nt: int, sigma_factor: float = 3.0):
    variables, domain, x_centers, x_centers_bc = make_variables(n_points, sigma_factor)
    spatial_residual_factory = lambda t: NonlinearReactionDiffusionResidual(  # noqa: E731
        domain=domain,
        f_rhs=lambda x, mu: f_source(x, mu, t),
    )
    scheme = TimeDiscreteCollocationScheme(
        spatial_residual_factory=spatial_residual_factory,
        variables=variables,
        collocation_points=x_centers,
        bc_collocation_points=x_centers_bc,
        main_domain=domain,
        butcher_tableau=build_crank_nicolson_tableau(),
        dt=dt,
        dirichlet_factory=lambda t: (lambda x, n, mu: scimba.xp.zeros(1)),
        solver=GaussNewton(max_iter=20, tol=1e-10),
    )
    dofsl_init = scheme.initialize(u0)
    dofsl_final, history = scheme.solve(dofsl_init, t0=0.0, nt=nt)
    return variables, dofsl_final, history


# ── Evaluation against the manufactured exact solution ────────────────────────


def profile(variables, dofsl, xs):
    """u_h(xs) for a given DOF array, xs shape (n,) -> values shape (n,)."""
    variables.dofsl = dofsl
    return np.asarray(
        scimba.vmap(lambda x: variables.evaluate(x[None]))(scimba.xp.asarray(xs))
    ).reshape(-1)


def u_exact_profile(t, xs):
    """u_exact(t, .) sampled at xs, xs shape (n,) -> values shape (n,)."""
    return np.asarray(scimba.vmap(lambda x: u_exact(t, x))(scimba.xp.asarray(xs)))


if __name__ == "__main__":
    N_POINTS = 20
    SIGMA_FACTOR = 2.0
    NT = 100
    T_FINAL = 0.1
    DT = T_FINAL / NT

    print(
        f"Solving the nonlinear reaction-diffusion equation with kernel collocation: "
        f"n_points={N_POINTS}, sigma_factor={SIGMA_FACTOR}, "
        f"dt={DT:.1e}, nt={NT} (T_final={T_FINAL:.4f}) -- Crank-Nicolson, Dirichlet"
    )
    t0 = time.time()
    variables, dofsl_final, _history = solve(N_POINTS, DT, NT, SIGMA_FACTOR)
    # block_until_ready: the solve is dispatched asynchronously, so a plain
    # time.time() delta here would just measure dispatch, not compute.
    scimba.block_until_ready(dofsl_final)
    print(f"Collocation solve done in {time.time() - t0:.1f}s")

    n_eval = 400
    xs_eval = scimba.xp.linspace(0.0, 1.0, n_eval)
    u_h = profile(variables, dofsl_final, xs_eval)
    u_ex = u_exact_profile(T_FINAL, xs_eval)
    err = np.abs(u_h - u_ex)
    rel_l2 = np.linalg.norm(err) / np.linalg.norm(u_ex)
    print(f"rel. L2 error vs. exact = {rel_l2:.3e}, max abs = {err.max():.3e}")

    # ── Plot: collocation vs. exact profile, and the pointwise error ─────────
    fig, (ax_u, ax_err) = plt.subplots(1, 2, figsize=(11, 4.5))
    xs_np = np.asarray(xs_eval)
    ax_u.plot(xs_np, u_ex, "-", label="exact", linewidth=2)
    ax_u.plot(xs_np, u_h, "--", label="collocation")
    ax_u.set_xlabel("x")
    ax_u.set_ylabel("u")
    ax_u.set_title(f"$u(x, t={T_FINAL:.3f})$")
    ax_u.legend()

    ax_err.plot(xs_np, err)
    ax_err.set_xlabel("x")
    ax_err.set_ylabel(r"$|u_h - u_\mathrm{exact}|$")
    ax_err.set_title(f"pointwise error (rel. L2 = {rel_l2:.2e})")

    fig.suptitle(
        r"Nonlinear reaction-diffusion, $\partial_t u - \partial_{xx} u + u^2 = f$, "
        f"kernel collocation (Crank-Nicolson, {N_POINTS} points, Dirichlet)"
    )
    fig.tight_layout()
    plt.show()
