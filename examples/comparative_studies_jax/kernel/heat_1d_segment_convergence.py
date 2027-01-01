"""1D heat equation with TimeDiscreteCollocationScheme (Gaussian-kernel collocation).

    du/dt - u_xx = 0   on  [0, 1],     u = 0 on the boundary
    u(x, 0) = sin(pi x)

Exact solution: u(x, t) = exp(-pi^2 t) sin(pi x).

Collocation counterpart of the FEM and DG rows of
benchmarks/benchmarks_jax/heat_time_convergence (formerly the FEM and DG
1d_heat_equation.py examples) -- same physics, same three tableaux
(explicit/implicit Euler, Pareschi-Russo), same time/space convergence
checks, but through TimeDiscreteCollocationScheme/
EllipticCollocationScheme (dense Newton, Gaussian-RBF kernel basis) instead of
a mesh + Lagrange/Taylor basis. Two differences follow directly from
collocation having no mesh and no polynomial order:

- "Spatial refinement" here means more kernel centers (``n_points``), with
  the kernel width tied to the point spacing (``sigma = sigma_factor *
  spacing``, following ``1d_reaction_matrix_free.py``); the role FE/DG's
  polynomial order ``p`` plays in the space-convergence sweep is played here
  by ``sigma_factor`` (a wider kernel resolves the same points more
  accurately, at the usual RBF cost of conditioning -- see
  ``1d_reaction_matrix_free.py``'s docstring). Convergence rates are not as
  crisp as FE/DG's polynomial ``p + 1`` (RBF collocation has different error
  theory), so the printed "observed order" is a trend, not a hard target --
  and not every ``n_points`` is equally well conditioned for a fixed
  ``sigma_factor`` (a handful of sizes were found to occasionally blow up;
  the sizes below were checked to be well-behaved).
- Dirichlet is imposed weakly, through the boundary collocation residual,
  like DG (not by lifting DOFs, like FEM) -- collocation has no notion of a
  "boundary DOF" to lift, only boundary collocation points.

All Newton solves use the dense (``matrix_free=False``, the default) path
throughout: as ``1d_reaction_matrix_free.py``'s docstring explains,
collocating a *differential* operator (the Laplacian, here) with a
Gaussian-RBF basis produces a Jacobian whose condition number explodes with
the point count, which erases any speed advantage matrix-free CGLS would
otherwise have -- unlike the reaction case that example is about.
"""

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from scimba_jax.domains.meshless_domains.domains_1d import Segment1D
from scimba_jax.linear_approximation.basis.kernel_basis import KernelBasis
from scimba_jax.linear_approximation.basis.kernel_function import GaussianKernel
from scimba_jax.linear_approximation.collocation.time_discrete_collocation_scheme import (
    TimeDiscreteCollocationScheme,
)
from scimba_jax.linear_approximation.variables.collocation_variables import (
    CollocationVariables,
)
from scimba_jax.physical_models.elliptic_pde.laplacians import LaplacianResidual
from scimba_jax.time_discrete.butcher_tableau import (
    build_explicit_euler_tableau,
    build_implicit_euler_tableau,
    build_pareschi_russo_tableau,
)

T_FINAL = 0.1


def make_variables(n_points, sigma_factor=3.0):
    """Build a Gaussian-kernel collocation space on ``n_points`` centers over [0, 1].

    The kernel width is tied to the point spacing (``sigma = sigma_factor *
    spacing``): too narrow (``sigma_factor`` close to 1, as in
    ``1d_reaction_matrix_free.py``'s well-conditioned *reaction* setup) makes
    the *second*-derivative Jacobian this Laplacian needs badly conditioned,
    per that example's docstring -- ``sigma_factor`` around 2-3 is needed
    here for a well-behaved dense Newton solve.
    """
    spacing = 1.0 / (n_points - 1)
    sigma = sigma_factor * spacing
    x_centers = jnp.linspace(0.0, 1.0, n_points).reshape(-1, 1)
    x_centers_bc = jnp.array([[0.0], [1.0]])
    domain = Segment1D(jnp.array([[0.0, 1.0]]), is_main_domain=True)
    basis = KernelBasis(
        dim=1,
        output_dim=1,
        kernel_function=GaussianKernel(sigma=sigma),
        centers=x_centers,
        basis_type="scalar",
    )
    variables = CollocationVariables(basis=basis, nb_variables=1)
    return variables, domain, x_centers, x_centers_bc


def u0(x, mu=None):
    """Initial condition u(x, 0) = sin(pi x)."""
    return jnp.sin(jnp.pi * x)


def u_exact(t, x):
    """Exact solution u(x, t) = exp(-pi^2 t) sin(pi x)."""
    return jnp.exp(-(jnp.pi**2) * t) * jnp.sin(jnp.pi * x)


def solve(butcher_tableau, n_points, dt, nt, sigma_factor=3.0):
    variables, domain, x_centers, x_centers_bc = make_variables(n_points, sigma_factor)
    # Time-independent data (homogeneous heat equation, zero boundary): a
    # plain LaplacianResidual/Dirichlet datum is enough -- TimeDiscreteCollocationScheme
    # reuses it, unchanged, at every stage and every time step.
    spatial_residual_factory = lambda t: LaplacianResidual(  # noqa: E731
        domain=domain, f_rhs=lambda x, mu: jnp.zeros(())
    )
    scheme = TimeDiscreteCollocationScheme(
        spatial_residual_factory=spatial_residual_factory,
        variables=variables,
        collocation_points=x_centers,
        bc_collocation_points=x_centers_bc,
        main_domain=domain,
        butcher_tableau=butcher_tableau,
        dt=dt,
        dirichlet_factory=lambda t: (lambda x, n, mu: jnp.zeros(1)),
    )
    dofsl_init = scheme.initialize(u0)
    dofsl_final, history = scheme.solve(dofsl_init, t0=0.0, nt=nt)
    return variables, dofsl_final, history


def profile(variables, dofsl, xs):
    """u_h(xs) for a given DOF array, xs shape (n,) -> values shape (n,)."""
    variables.dofsl = dofsl
    return np.asarray(
        jax.vmap(lambda x: variables.evaluate(x[None]))(jnp.asarray(xs))
    ).reshape(-1)


def u_exact_profile(t, xs):
    """u_exact(t, .) sampled at xs, xs shape (n,) -> values shape (n,)."""
    return np.asarray(jax.vmap(lambda x: u_exact(t, x))(jnp.asarray(xs)))


def relative_l2_vs_exact(variables, dofsl_final, t_final, n_eval=400):
    """Relative L2 error against u_exact(., t_final), by trapezoidal quadrature.

    Collocation has no mesh/quadrature machinery (unlike FE/DG's
    ``mesh.evaluate_mesh_weights_points()``), so the error is estimated on a
    plain dense evaluation grid instead.
    """
    xs = jnp.linspace(0.0, 1.0, n_eval)
    u_h = jnp.asarray(profile(variables, dofsl_final, xs))
    u_ex = jnp.asarray(u_exact_profile(t_final, xs))
    err = jnp.sqrt(jnp.trapezoid((u_h - u_ex) ** 2, xs))
    norm = jnp.sqrt(jnp.trapezoid(u_ex**2, xs))
    return float(err / norm)


def plot_convergence_line(ax, xs, errors, label, order):
    """loglog plot of errors vs. xs, with a dashed reference line of given slope."""
    ax.loglog(xs, errors, "o-", label=label)
    ax.set_ylabel("relative L2 error vs. exact")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)


def check_time_convergence(name, config):
    n_points_conv, sigma_factor = config["n_points"], config["sigma_factor"]
    nts = config["nt"]
    dts = [T_FINAL / nt for nt in nts]
    errors = []
    for nt, dt in zip(nts, dts):
        variables, dofsl_final, _ = solve(
            config["tableau"], n_points_conv, dt, nt, sigma_factor
        )
        err = relative_l2_vs_exact(variables, dofsl_final, T_FINAL)
        errors.append(err)
        print(f"  {name}  nt={nt:5d}  dt={dt:.3e}  rel. L2 error={err:.3e}")

    rate = np.polyfit(np.log(dts), np.log(errors), 1)[0]
    print(f"  observed temporal order ~ {rate:.2f} (expected {config['time_order']})")

    fig, ax = plt.subplots(figsize=(6, 4.5))
    plot_convergence_line(ax, dts, errors, name, config["time_order"])
    ax.set_xlabel("dt")
    ax.set_title(f"Temporal convergence, {name} (observed order {rate:.2f})")
    fig.tight_layout()
    plt.show()


def check_space_convergence(name, config):
    nt = config["nt"]
    dt = T_FINAL / nt
    n_points_list = config["n_points"]
    hs = [1.0 / (n_points - 1) for n_points in n_points_list]

    fig, ax = plt.subplots(figsize=(6, 4.5))
    errors = []
    for n_points in n_points_list:
        variables, dofsl_final, _ = solve(config["tableau"], n_points, dt, nt, 3)
        err = relative_l2_vs_exact(variables, dofsl_final, T_FINAL)
        errors.append(err)
        print(f"  {name}   n_points={n_points:3d}  rel. L2 error={err:.3e}")

    plot_convergence_line(ax, hs, errors, f"{name}", 2)

    ax.set_xlabel("h = 1 / (n_points - 1)")
    ax.set_title(f"Spatial convergence, {name}")
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    config_time_convergence = {
        "explicit_Euler": {
            "time_order": 1,
            "n_points": 20,
            "sigma_factor": 3.0,
            "nt": [128, 256, 512, 1024],
            "tableau": build_explicit_euler_tableau(),
        },
        "implicit_Euler": {
            "time_order": 1,
            "n_points": 20,
            "sigma_factor": 3.0,
            "nt": [2, 4, 8, 16],
            "tableau": build_implicit_euler_tableau(),
        },
        "Pareschi_Russo": {
            "time_order": 2,
            "n_points": 20,
            "sigma_factor": 3.0,
            "nt": [2, 4, 8, 16],
            "tableau": build_pareschi_russo_tableau(),
        },
    }

    for key, val in config_time_convergence.items():
        check_time_convergence(key, val)

    config_space_convergence = {
        "explicit_Euler": {
            "n_points": [4, 8, 12, 16],
            "nt": 40000,
            "tableau": build_explicit_euler_tableau(),
        },
        "implicit_Euler": {
            "n_points": [4, 8, 12, 16],
            "nt": 40000,
            "tableau": build_implicit_euler_tableau(),
        },
        "Pareschi_Russo": {
            "n_points": [8, 16, 24, 32],
            "nt": 256,
            "tableau": build_pareschi_russo_tableau(),
        },
    }

    for key, val in config_space_convergence.items():
        check_space_convergence(key, val)
