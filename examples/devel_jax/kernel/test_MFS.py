"""2D Method of Fundamental Solutions on the unit disk.

Problem:
    -Δu = 0 in Ω = {(x, y) : x^2 + y^2 < 1}
    u = g on ∂Ω

We use a more oscillatory harmonic manufactured solution built from
azimuthal modes r^n cos(nθ):

    u(x,y) = 0.35 r^2 cos(2θ) + 0.25 r^3 cos(3θ) + 0.15 r^5 cos(5θ) + 0.10 r^8 cos(8θ),

which satisfies Δu = 0. The MFS approximation uses the 2D Laplace
fundamental solution with source points placed on a circle that strictly
contains the unit disk.
"""

import time

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt

from scimba_jax.domains.meshless_domains.domains_2d import Disk2D
from scimba_jax.linear_approximation.basis.kernel_basis import KernelBasis
from scimba_jax.linear_approximation.basis.kernel_function import (
    FundamentalSolutionKernel,
)
from scimba_jax.linear_approximation.collocation.kernel_mfs import EllipticMFSScheme
from scimba_jax.linear_approximation.variables.collocation_variables import (
    CollocationVariables,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    TensorizedSampler,
)
from scimba_jax.physical_models.elliptic_pde.laplacians import LaplacianDirichletND

jax.config.update("jax_enable_x64", True)


def u_exact(xy: jnp.ndarray, mu=None) -> jnp.ndarray:
    """Harmonic exact solution on the unit disk."""
    x = xy[..., 0]
    y = xy[..., 1]
    r = jnp.sqrt(x**2 + y**2)
    theta = jnp.arctan2(y, x)
    return (
        0.35 * (r**2) * jnp.cos(2.0 * theta)
        + 0.25 * (r**3) * jnp.cos(3.0 * theta)
        + 0.15 * (r**5) * jnp.cos(5.0 * theta)
        + 0.10 * (r**8) * jnp.cos(8.0 * theta)
    )


def f_rhs(xy: jnp.ndarray, mu=None) -> jnp.ndarray:
    """Homogeneous Laplace equation: -Δu = 0."""
    if xy.ndim == 1:
        return jnp.array([0.0])
    return jnp.zeros((xy.shape[0], 1), dtype=xy.dtype)


def dirichlet_bc(xy: jnp.ndarray, n, mu=None) -> jnp.ndarray:
    """Dirichlet boundary data induced by the harmonic exact solution."""
    if xy.ndim == 1:
        xy = xy[None, :]
    return u_exact(xy)[..., None]


def make_circle_sources(
    center: tuple[float, float], radius: float, nsrc: int
) -> jnp.ndarray:
    theta = jnp.linspace(0.0, 2.0 * jnp.pi, nsrc, endpoint=False)
    cx, cy = center
    return jnp.stack(
        [cx + radius * jnp.cos(theta), cy + radius * jnp.sin(theta)],
        axis=1,
    )


def build_scheme(
    source_centers: jnp.ndarray, boundary_points: jnp.ndarray, dx
) -> EllipticMFSScheme:
    basis = KernelBasis(
        dim=2,
        output_dim=1,
        kernel_function=FundamentalSolutionKernel(dim=2),
        centers=source_centers,
        learnable_center_bool=False,
        basis_type="scalar",
    )
    variables = CollocationVariables(basis=basis)
    pde = LaplacianDirichletND(
        dx,
        lambda *args: f_rhs(*args),
        bc="weak",
        f_bc_rhs=lambda *args: dirichlet_bc(*args),
    )
    return EllipticMFSScheme(pde, variables, boundary_points)


def evaluate_l2(scheme: EllipticMFSScheme, x_eval: jnp.ndarray) -> float:
    u_num = jax.vmap(lambda x: scheme.variables.evaluate(x))(x_eval)[:, 0]
    u_ref = u_exact(x_eval)
    return float(jnp.sqrt(jnp.mean((u_num - u_ref) ** 2)))


if __name__ == "__main__":
    print("=" * 60)
    print("2D MFS on the unit disk")
    print("=" * 60)

    dx = Disk2D((0.0, 0.0), 1.0, is_main_domain=True)

    key = jax.random.key(0)
    sampler = TensorizedSampler([DomainSampler(dx)], bc=True)
    key, sample_dict = sampler.sample(key, 1, 256)
    boundary_points = sample_dict["boundary"][0]

    nsrc = 50
    center = (0.0, 0.0)
    radii = [1.15, 1.25, 1.35, 1.5, 1.75, 2.0]

    x_eval_1d = jnp.linspace(-1.0, 1.0, 100)
    xx, yy = jnp.meshgrid(x_eval_1d, x_eval_1d, indexing="xy")
    rr = jnp.sqrt(xx**2 + yy**2)
    mask = rr <= 1.0
    x_eval = jnp.stack([xx[mask], yy[mask]], axis=1)

    best = None
    print("\nScanning source-circle radius...")
    for radius in radii:
        sources = make_circle_sources(center, radius, nsrc)
        scheme = build_scheme(sources, boundary_points, dx)

        t0 = time.perf_counter()
        solved = EllipticMFSScheme.solve_least_squares(scheme, reg=1e-10)
        solved.variables.dofsl.block_until_ready()
        solve_time = time.perf_counter() - t0

        A = jax.vmap(
            lambda x: jax.vmap(lambda i: scheme.variables.basis(i, x))(jnp.arange(nsrc))
        )(boundary_points)
        _, svals, _ = jnp.linalg.svd(A, full_matrices=False)
        cond = float(svals[0] / svals[-1])

        l2 = evaluate_l2(solved, x_eval)
        print(
            f"radius={radius:>4.2f}  cond={cond:8.2e}  L2={l2:.4e}  time={solve_time:.3f}s"
        )

        if best is None or l2 < best[2]:
            best = (radius, cond, l2, solved, sources)

    radius, cond, l2, solved, sources = best
    print("\nBest configuration:")
    print(f"radius={radius:.2f}, cond={cond:8.2e}, L2={l2:.6e}")

    u_num = jax.vmap(lambda x: solved.variables.evaluate(x))(x_eval)[:, 0]
    u_ref = u_exact(x_eval)
    err = jnp.abs(u_num - u_ref)

    u_num_grid = jnp.full(xx.shape, jnp.nan)
    u_ref_grid = jnp.full(xx.shape, jnp.nan)
    err_grid = jnp.full(xx.shape, jnp.nan)
    u_num_grid = u_num_grid.at[mask].set(u_num)
    u_ref_grid = u_ref_grid.at[mask].set(u_ref)
    err_grid = err_grid.at[mask].set(err)

    fig = plt.figure(figsize=(14, 12))

    levels_ref = jnp.linspace(
        float(jnp.nanmin(u_ref_grid)), float(jnp.nanmax(u_ref_grid)), 40
    )
    levels_num = jnp.linspace(
        float(jnp.nanmin(u_num_grid)), float(jnp.nanmax(u_num_grid)), 40
    )
    levels_err = jnp.linspace(0.0, float(jnp.nanmax(err_grid)), 40)

    ax1 = fig.add_subplot(221)
    c1 = ax1.contourf(xx, yy, u_ref_grid, levels=levels_ref, cmap="viridis")
    ax1.set_title("Exact solution")
    ax1.set_xlabel("x")
    ax1.set_ylabel("y")
    fig.colorbar(c1, ax=ax1)

    ax2 = fig.add_subplot(222)
    c2 = ax2.contourf(xx, yy, u_num_grid, levels=levels_num, cmap="viridis")
    ax2.set_title("MFS approximation")
    ax2.set_xlabel("x")
    ax2.set_ylabel("y")
    fig.colorbar(c2, ax=ax2)

    ax3 = fig.add_subplot(223)
    c3 = ax3.contourf(xx, yy, err_grid, levels=levels_err, cmap="magma")
    ax3.set_title(f"Absolute error (L2={l2:.2e})")
    ax3.set_xlabel("x")
    ax3.set_ylabel("y")
    fig.colorbar(c3, ax=ax3)

    ax4 = fig.add_subplot(224)
    theta = jnp.linspace(0.0, 2.0 * jnp.pi, 400)
    ax4.plot(
        jnp.cos(theta),
        jnp.sin(theta),
        color="black",
        linewidth=2.0,
        label="Domain boundary",
    )
    circle = plt.Circle(
        center,
        radius,
        fill=False,
        linestyle="--",
        linewidth=1.8,
        color="tab:orange",
        label="Source circle",
    )
    ax4.add_patch(circle)
    ax4.scatter(
        sources[:, 0],
        sources[:, 1],
        s=28,
        color="tab:red",
        label="Sources",
        zorder=3,
        marker="x",
    )
    ax4.scatter(
        boundary_points[:, 0],
        boundary_points[:, 1],
        s=14,
        color="tab:blue",
        alpha=0.7,
        label="Collocation points",
        zorder=2,
    )
    ax4.set_aspect("equal", adjustable="box")
    pad = 0.08
    min_lim = min(-1.0, center[0] - radius, center[1] - radius) - pad
    max_lim = max(1.0, center[0] + radius, center[1] + radius) + pad
    ax4.set_xlim(min_lim, max_lim)
    ax4.set_ylim(min_lim, max_lim)
    ax4.set_title("Geometry and sampling")
    ax4.set_xlabel("x")
    ax4.set_ylabel("y")
    ax4.legend(loc="upper right", fontsize=9)

    plt.tight_layout()
    plt.show()
