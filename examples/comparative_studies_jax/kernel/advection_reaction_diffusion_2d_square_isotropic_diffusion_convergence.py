"""2D advection-diffusion-reaction with TimeDiscreteCollocationScheme.

    du/dt - div(d*grad(u)) + b.grad(u) + c*u = f(x, y, t)   in Omega = [-1,1]^2
    u = 0 on the boundary
with
    d = I (isotropic diffusion), b = (1, 0) (advection), c = 1 (reaction).

Manufactured (time-dependent) solution:
    u(x, y, t) = exp(-alpha*t) * sin(pi*x) * sin(pi*y)
which is zero on the whole boundary for every t (so the boundary condition
stays homogeneous, as in the stationary example below), and f is whatever
makes the PDE exact for that u -- same "compute f from u_exact" idea as
``2d_advection_reaction_diffusion_isotropic_diffusion.py`` (the stationary
kernel example this one time-extends), with a du/dt term added.

Collocation counterpart of ``examples_jax/kernel/time_dependent/
1d_heat_equation.py``, but for the full ADR spatial operator (diffusion +
advection + reaction, not just a Laplacian) of ``examples_jax/kernel/
2d_advection_reaction_diffusion_isotropic_diffusion.py`` instead of
``LaplacianResidual``: the spatial operator is
``GeneralEllipticResidual(A=d_fn, b=b_fn, c=c_fn)`` (the same library residual
that stationary example now uses too, via
``GeneralEllipticDirichletCollocation``) -- only the manufactured solution
grows a time factor and the collocation points become a structured grid, for
the reasons below. ``TimeDiscreteCollocationScheme`` needs only the spatial
``InteriorResidual`` (``GeneralEllipticResidual``), not a full stationary
model/BC wiring: ``dirichlet_factory`` plays that role here, exactly as in
the 1D heat example.

Differences from that 1D example, both consequences of going to 2D:

- Collocation points form a structured ``n_points_per_dim x n_points_per_dim``
  grid over ``[-1, 1]^2`` (not random samples, unlike the stationary 2D ADR
  examples): a *deterministic* point set is needed to sweep spatial
  resolution for the convergence checks below, the same reason the 1D
  example uses ``linspace`` instead of random sampling. The kernel width is
  still tied to the grid spacing (``sigma = sigma_factor * spacing``).
- Conditioning is markedly less forgiving than in 1D: with the differential
  (diffusion) operator collocated by a Gaussian-RBF basis on a tensor-product
  2D grid, ``sigma_factor`` around 2 (well-behaved in 1D, see
  ``1d_heat_equation.py``) was found to make the fit ill-conditioned and
  *non-monotone* in ``n_points_per_dim`` (error going back up as the grid is
  refined); ``sigma_factor`` in ``{3.0, 3.5}`` on *even*
  ``n_points_per_dim`` (odd grids were found comparatively less
  well-conditioned here) was checked to converge monotonically instead --
  same "checked to be well-behaved, not derived" spirit as the 1D example.
- Explicit Euler's temporal error is swamped by this spatial floor almost
  everywhere: only a narrow band of ``dt`` (below the diffusion CFL limit,
  above where the RBF spatial floor takes over) shows the expected ~1st
  order trend, narrower than 1D's -- the time-convergence sweep below is
  kept inside that band deliberately.

All Newton solves use the dense (``matrix_free=False``, the default) path,
for the same reason as the 1D example: collocating the diffusion term with a
Gaussian-RBF basis makes the Jacobian's condition number grow with the point
count, which erases any matrix-free speed advantage (see
``1d_reaction_matrix_free.py``'s docstring).
"""

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from scimba_jax.domains.meshless_domains.domains_2d import Square2D
from scimba_jax.linear_approximation.basis.kernel_basis import KernelBasis
from scimba_jax.linear_approximation.basis.kernel_function import GaussianKernel
from scimba_jax.linear_approximation.collocation.time_discrete_collocation_scheme import (
    TimeDiscreteCollocationScheme,
)
from scimba_jax.linear_approximation.variables.collocation_variables import (
    CollocationVariables,
)
from scimba_jax.physical_models.elliptic_pde.general_elliptic import (
    GeneralEllipticResidual,
)
from scimba_jax.time_discrete.butcher_tableau import (
    build_explicit_euler_tableau,
    build_implicit_euler_tableau,
    build_pareschi_russo_tableau,
)

jax.config.update("jax_enable_x64", True)

T_FINAL = 0.1
ALPHA = 1.0  # decay rate of the manufactured solution's time factor


def d_fn(x: jnp.ndarray, mu=None) -> jnp.ndarray:
    """Diffusion coefficient: d(x, y) = I (isotropic)."""
    return jnp.eye(x.shape[0])


def b_fn(x: jnp.ndarray, mu=None) -> jnp.ndarray:
    """Advection velocity: b = (1, 0)."""
    return jnp.array([1.0, 0.0])


def c_fn(x: jnp.ndarray, mu=None) -> jnp.ndarray:
    """Reaction coefficient: c = 1."""
    return 1.0


def u0(xy, mu=None):
    """Initial condition u(x, y, 0) = sin(pi*x) * sin(pi*y)."""
    x, y = xy[0:1], xy[1:2]
    return jnp.sin(jnp.pi * x) * jnp.sin(jnp.pi * y)


def u_exact(t, xy):
    """Exact solution u(x, y, t) = exp(-alpha*t) * sin(pi*x) * sin(pi*y)."""
    x, y = xy[0:1], xy[1:2]
    return (jnp.exp(-ALPHA * t) * jnp.sin(jnp.pi * x) * jnp.sin(jnp.pi * y)).squeeze()


def f_source(xy: jnp.ndarray, mu, t: float) -> jnp.ndarray:
    """RHS of du/dt + A(u) = f, with A(u) = -div(d*grad(u)) + b.grad(u) + c*u.

    With u = exp(-alpha*t)*sin(pi*x)*sin(pi*y), d = I, b = (1, 0), c = 1:
        du/dt = -alpha*u
        -div(d*grad(u)) = 2*pi^2*u   (laplacian(u) = -2*pi^2*u)
        b.grad(u) = du/dx = exp(-alpha*t)*pi*cos(pi*x)*sin(pi*y)
        c*u = u
    """
    x, y = xy[0:1], xy[1:2]
    decay = jnp.exp(-ALPHA * t)
    u = decay * jnp.sin(jnp.pi * x) * jnp.sin(jnp.pi * y)
    du_dt = -ALPHA * u
    du_dx = decay * jnp.pi * jnp.cos(jnp.pi * x) * jnp.sin(jnp.pi * y)
    diffusion_term = 2 * jnp.pi**2 * u
    advection_term = du_dx
    reaction_term = u
    return du_dt + diffusion_term + advection_term + reaction_term


def make_variables(n_points_per_dim, sigma_factor=3.0):
    """Build a Gaussian-kernel collocation space on a structured grid over [-1,1]^2.

    The grid (including its boundary points, like ``1d_heat_equation.py``'s
    ``linspace``) is used both as the kernel centers and as the interior
    collocation points; the boundary points of that same grid are extracted
    separately as the boundary collocation points, so the differential
    residual and the Dirichlet residual are both enforced there (an
    overdetermined, least-squares collocation system, same as the 1D case).
    """
    spacing = 2.0 / (n_points_per_dim - 1)
    sigma = sigma_factor * spacing
    xs = jnp.linspace(-1.0, 1.0, n_points_per_dim)
    xx, yy = jnp.meshgrid(xs, xs, indexing="ij")
    xy_centers = jnp.stack([xx.ravel(), yy.ravel()], axis=-1)
    on_boundary = ((xx == -1.0) | (xx == 1.0) | (yy == -1.0) | (yy == 1.0)).ravel()
    xy_centers_bc = xy_centers[on_boundary]

    domain = Square2D([(-1.0, 1.0), (-1.0, 1.0)], is_main_domain=True)
    basis = KernelBasis(
        dim=2,
        output_dim=1,
        kernel_function=GaussianKernel(sigma=sigma),
        centers=xy_centers,
        basis_type="scalar",
    )
    variables = CollocationVariables(basis=basis, nb_variables=1)
    return variables, domain, xy_centers, xy_centers_bc


def solve(butcher_tableau, n_points_per_dim, dt, nt, sigma_factor=3.0):
    variables, domain, xy_centers, xy_centers_bc = make_variables(
        n_points_per_dim, sigma_factor
    )
    spatial_residual_factory = lambda t: GeneralEllipticResidual(  # noqa: E731
        domain=domain,
        model_type="x_mu",
        f_rhs=lambda x, mu: f_source(x, mu, t),
        A=d_fn,
        b=b_fn,
        c=c_fn,
    )
    scheme = TimeDiscreteCollocationScheme(
        spatial_residual_factory=spatial_residual_factory,
        variables=variables,
        collocation_points=xy_centers,
        bc_collocation_points=xy_centers_bc,
        main_domain=domain,
        butcher_tableau=butcher_tableau,
        dt=dt,
        dirichlet_factory=lambda t: (lambda x, n, mu: jnp.zeros(1)),
    )
    dofsl_init = scheme.initialize(u0)
    dofsl_final, history = scheme.solve(dofsl_init, t0=0.0, nt=nt)
    return variables, dofsl_final, history


def profile(variables, dofsl, xy_eval):
    """u_h(xy_eval) for a given DOF array, xy_eval shape (n,2) -> values shape (n,)."""
    variables.dofsl = dofsl
    return np.asarray(
        jax.vmap(lambda xy: variables.evaluate(xy))(jnp.asarray(xy_eval))
    ).reshape(-1)


def u_exact_profile(t, xy_eval):
    """u_exact(t, .) sampled at xy_eval, xy_eval shape (n,2) -> values shape (n,)."""
    return np.asarray(jax.vmap(lambda xy: u_exact(t, xy))(jnp.asarray(xy_eval)))


def relative_l2_vs_exact(variables, dofsl_final, t_final, n_eval=60):
    """Relative L2 error against u_exact(., t_final), by 2D trapezoidal quadrature.

    Collocation has no mesh/quadrature machinery, so (as in the 1D example)
    the error is estimated on a plain dense evaluation grid instead.
    """
    xs = jnp.linspace(-1.0, 1.0, n_eval)
    xx, yy = jnp.meshgrid(xs, xs, indexing="ij")
    xy_eval = jnp.stack([xx.ravel(), yy.ravel()], axis=-1)
    u_h = jnp.asarray(profile(variables, dofsl_final, xy_eval)).reshape(n_eval, n_eval)
    u_ex = jnp.asarray(u_exact_profile(t_final, xy_eval)).reshape(n_eval, n_eval)
    err = jnp.sqrt(jnp.trapezoid(jnp.trapezoid((u_h - u_ex) ** 2, xs, axis=1), xs))
    norm = jnp.sqrt(jnp.trapezoid(jnp.trapezoid(u_ex**2, xs, axis=1), xs))
    return float(err / norm)


def plot_convergence_line(ax, xs, errors, label, order):
    """loglog plot of errors vs. xs, with a dashed reference line of given slope."""
    ax.loglog(xs, errors, "o-", label=label)
    ax.set_ylabel("relative L2 error vs. exact")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)


def check_time_convergence(name, config):
    n_points_per_dim, sigma_factor = config["n_points_per_dim"], config["sigma_factor"]
    nts = config["nt"]
    dts = [T_FINAL / nt for nt in nts]
    errors = []
    for nt, dt in zip(nts, dts):
        variables, dofsl_final, _ = solve(
            config["tableau"], n_points_per_dim, dt, nt, sigma_factor
        )
        err = relative_l2_vs_exact(variables, dofsl_final, T_FINAL)
        errors.append(err)
        print(f"  {name}  nt={nt:5d}  dt={dt:.3e}  rel. L2 error={err:.3e}")

    rate = np.polyfit(np.log(dts), np.log(errors), 1)[0]
    print(f"  observed temporal order ~ {rate:.2f} (expected {config['time_order']})")

    fig, ax = plt.subplots(figsize=(6, 4.5))
    plot_convergence_line(ax, dts, errors, name, config["time_order"])
    ax.set_xlabel("dt")
    ax.set_title(
        f"Temporal convergence, {name}, collocation (observed order {rate:.2f})"
    )
    fig.tight_layout()
    plt.show()


def check_space_convergence(name, config):
    nt = config["nt"]
    dt = T_FINAL / nt
    n_points_per_dim_list = config["n_points_per_dim"]
    hs = [2.0 / (n - 1) for n in n_points_per_dim_list]

    fig, ax = plt.subplots(figsize=(6, 4.5))
    errors = []
    for n_points_per_dim in n_points_per_dim_list:
        variables, dofsl_final, _ = solve(
            config["tableau"], n_points_per_dim, dt, nt, 3
        )
        err = relative_l2_vs_exact(variables, dofsl_final, T_FINAL)
        errors.append(err)
        print(
            f"  {name} "
            f"  n_points_per_dim={n_points_per_dim:3d}  rel. L2 error={err:.3e}"
        )

    rate = np.polyfit(np.log(hs), np.log(errors), 1)[0]
    print(f"  observed spatial order ~ {rate:.2f}")
    plot_convergence_line(ax, hs, errors, f"{name}", 2)

    ax.set_xlabel("h = 2 / (n_points_per_dim - 1)")
    ax.set_title(f"Spatial convergence, {name}, collocation")
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    config_time_convergence = {
        "explicit_Euler": {
            "time_order": 1,
            "n_points_per_dim": 16,
            "sigma_factor": 3.0,
            "nt": [20, 30, 50, 70],
            "tableau": build_explicit_euler_tableau(),
        },
        "implicit_Euler": {
            "time_order": 1,
            "n_points_per_dim": 16,
            "sigma_factor": 3.0,
            "nt": [2, 4, 8, 16, 32],
            "tableau": build_implicit_euler_tableau(),
        },
        "Pareschi_Russo": {
            "time_order": 2,
            "n_points_per_dim": 16,
            "sigma_factor": 3.0,
            "nt": [2, 3, 4, 6, 8],
            "tableau": build_pareschi_russo_tableau(),
        },
    }

    for key, val in config_time_convergence.items():
        check_time_convergence(key, val)

    config_space_convergence = {
        "explicit_Euler": {
            "n_points_per_dim": [6, 8, 10, 12, 14],
            "nt": 2000,
            "tableau": build_explicit_euler_tableau(),
        },
        "implicit_Euler": {
            "n_points_per_dim": [6, 8, 10, 12, 14],
            "nt": 2000,
            "tableau": build_implicit_euler_tableau(),
        },
        "Pareschi_Russo": {
            "n_points_per_dim": [6, 8, 10, 12, 14],
            "nt": 32,
            "tableau": build_pareschi_russo_tableau(),
        },
    }

    for key, val in config_space_convergence.items():
        check_space_convergence(key, val)
