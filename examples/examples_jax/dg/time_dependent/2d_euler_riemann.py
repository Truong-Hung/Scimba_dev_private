"""2D Riemann problem (Lax-Liu configuration 3), DG + HLLC + positivity limiter.

    W_t + div F(W) = 0  on [0, 1]^2,   W = (rho, rho v, E),   gamma = 1.4

Four constant states in the quadrants around (0.5, 0.5), t_final = 0.3:

    quadrant            rho      u      v      p
    1 (x > .5, y > .5)  1.5      0      0      1.5
    2 (x < .5, y > .5)  0.5323   1.206  0      0.3
    3 (x < .5, y < .5)  0.138    1.206  1.206  0.029
    4 (x > .5, y < .5)  0.5323   0      1.206  0.3

Configuration 3 of C. W. Schulz-Rinne, J. P. Collins and H. M. Glaz (SIAM J.
Sci. Comput. 14, 1993), numbered as in P. D. Lax and X.-D. Liu, "Solution of
two-dimensional Riemann problems of gas dynamics by positive schemes" (SIAM
J. Sci. Comput. 19, 1998), and computed at t = 0.3 by A. Kurganov and E.
Tadmor (Numer. Methods Partial Differential Equations 18, 2002). The four
interfaces are shocks; they interact into a mushroom-shaped jet along the
diagonal, with a low density (rho ~ 0.14 then lower) in quadrant 3.

The method is the one of ``2d_euler_cylindrical_explosion.py``:

* volume term :class:`~scimba_jax.physical_models.classical_weakform.
  euler_weak_form.EulerWeakForm`, face term the finite-volume HLLC solver on
  the DG traces (:class:`~scimba_jax.linear_approximation.galerkin.dg.flux.
  HyperbolicFluxDG`);
* boundaries: :class:`~scimba_jax.physical_models.weak_boundary_conditions.
  Transmissive` on the four sides (the ghost state is the interior trace), so
  waves leave the box;
* the Zhang-Shu positivity limiter (:func:`~scimba_jax.physical_models.
  classical_weakform.euler_weak_form.euler_positivity_limiter`), applied to
  the L2 projection of the data and after every SSPRK3 stage: per cell, the
  state is scaled towards its mean until density and pressure are positive
  at the cell and face quadrature points and at the Gauss-Lobatto x Gauss
  points. The time step meets the Zhang-Shu condition
  ``dt (S / h + S / h) <= w_1`` (``w_1 = 1/2`` at Q1, ``1/6`` at Q2) as well as
  the usual DG one ``dt <= CFL h / (dim (2p + 1) S)``;
* at Q1, the modal artificial viscosity of the explosion example
  (:class:`~scimba_jax.linear_approximation.galerkin.dg.artificial_viscosity.
  ArtificialViscosity`, ``nu0 = 0.5``) as well: flagged cells near the shocks
  get ``nu_K grad u . grad v`` with an SIPG face term. Without it
  (``--nu0 0``) the limiter keeps the state admissible but the shocks carry
  the ringing of an unlimited DG scheme, which shows as streaks behind the
  shocks in the upper-right quadrant. The time step then also meets the
  parabolic bound of the added diffusion (1383 steps instead of 864 at
  128^2).

Q1 is the default (128^2 cells: about 110 s for the time loop on a laptop
CPU, 35 s with ``--nu0 0``). ``--orders 1 2`` adds Q2 (no viscosity), which is
not usable yet: the cells where a shock meets a transmissive side (x = 1,
y ~ 0.4 and y = 1, x ~ 0.3, where the normal velocity is about zero) gain mass
step after step from about t = 0.26. At CFL 0.8 (48^2 and 96^2 cells) the run
stops on a non-finite state; at CFL 0.4 it finishes with two spurious blobs of
density ~12 there. With Dirichlet sides set to the initial states it finishes.
The positivity limiter keeps the state admissible but does not damp the
oscillations; the modal artificial viscosity does not help at Q2 (it moves
cell means out of the admissible set, see the dg NOTES). A slope (TVB) limiter
would be the missing piece. Densities are shown as 30 filled levels between
the extreme values, as in the papers. Run ``--quick`` for a coarse mesh.
"""

import argparse
import time

import matplotlib.pyplot as plt
import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import local_taylor_basis
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.finite_volume.hyperbolic import EulerHLLCFlux
from scimba_jax.linear_approximation.galerkin.dg.artificial_viscosity import (
    ArtificialViscosity,
)
from scimba_jax.linear_approximation.galerkin.dg.flux import HyperbolicFluxDG
from scimba_jax.linear_approximation.galerkin.dg.time_discrete_dg_scheme import (
    ExplicitTimeDiscreteDGscheme,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.physical_models.classical_weakform.euler_weak_form import (
    EulerPressure,
    EulerWeakForm,
    euler_conserved,
    euler_positivity_limiter,
    euler_primitives,
    euler_wave_speed_bound,
)
from scimba_jax.physical_models.conservative_pde.euler import EulerPDE
from scimba_jax.physical_models.weak_boundary_conditions import Transmissive
from scimba_jax.time_discrete.butcher_tableau import build_ssprk3_tableau

DIM = 2
OUT_DIM = DIM + 2
GAMMA = 1.4
T_FINAL = 0.3
# (rho, u, v, p) per quadrant, numbered counter-clockwise from x > 0.5, y > 0.5.
QUADRANTS = (
    (1.5, 0.0, 0.0, 1.5),
    (0.5323, 1.206, 0.0, 0.3),
    (0.138, 1.206, 1.206, 0.029),
    (0.5323, 0.0, 1.206, 0.3),
)
# Bound on |v| + c over the run: 2.25 in quadrant 3 initially, measured below
# 2.7 over the run (printed at the end).
SPEED_BOUND = 3.0


def initial_condition(x):
    """The four constant states of configuration 3."""
    east, north = x[0] > 0.5, x[1] > 0.5
    states = [
        euler_conserved(rho, scimba.xp.asarray([u, v]), p, GAMMA)
        for rho, u, v, p in QUADRANTS
    ]
    return scimba.xp.where(
        north,
        scimba.xp.where(east, states[0], states[1]),
        scimba.xp.where(east, states[3], states[2]),
    )


def zhang_shu_dt(h, order):
    """``dt dim S / h <= w_1``, ``w_1 = 1 / (N (N - 1))``, ``N = ceil((p + 3) / 2)``."""
    n_lobatto = int(np.ceil((order + 3) / 2))
    return h / (n_lobatto * (n_lobatto - 1) * DIM * SPEED_BOUND)


def make_scheme(n_cells, order, cfl, nu0):
    """DG Q_order on ``n_cells^2`` cells, HLLC, SSPRK3, positivity limiter."""
    h = 1.0 / n_cells
    mesh = cartesian_mesh([n_cells, n_cells], quad_order=order + 2)

    def local_basis(y, i, mesh):
        return local_taylor_basis(y, i, mesh, order=order, out_dim=OUT_DIM)

    basis = AnalyticBasis(
        nb_basis=(order + 1) ** DIM,
        out_dim=OUT_DIM,
        mesh=mesh,
        local_basis=local_basis,
        basis_type="vec",
    )
    variables = VariablesDG(basis=basis, nb_variables=OUT_DIM)
    viscosity = None
    dt = min(cfl * h / (DIM * (2 * order + 1) * SPEED_BOUND), zhang_shu_dt(h, order))
    if nu0 > 0.0:
        viscosity = ArtificialViscosity(
            wave_speed=euler_wave_speed_bound(GAMMA), nu0=nu0, kappa=0.5
        )
        nu_max = nu0 * h * SPEED_BOUND / order
        dt = min(dt, h * h / (2 * DIM * viscosity.sigma_for(order) * nu_max))
    nt = int(np.ceil(T_FINAL / dt))
    dt = T_FINAL / nt
    print(
        f"DG Q{order}, {n_cells}x{n_cells} cells "
        f"({mesh.n_cells_total * basis.nb_basis * OUT_DIM} DOFs), dt = {dt:.3e} "
        f"(Zhang-Shu {zhang_shu_dt(h, order):.2e}, viscosity nu0 = {nu0}), "
        f"{nt} SSPRK3 steps"
    )
    scheme = ExplicitTimeDiscreteDGscheme(
        spatial_weak_form_factory=EulerWeakForm(dim=DIM, gamma=GAMMA),
        variables=variables,
        flux=HyperbolicFluxDG(EulerHLLCFlux(GAMMA), EulerPDE(dim=DIM, gamma=GAMMA)),
        butcher_tableau=build_ssprk3_tableau(),
        dt=dt,
        boundary_conditions={"boundary": Transmissive()},
        artificial_viscosity=viscosity,
        limiter=euler_positivity_limiter(GAMMA),
    )
    return scheme, nt


def step_diagnostics(record):
    """Min density and pressure at the check points, max ``|v| + c``, cells at the
    positivity bound (scaled by the limiter in the last stage), after each step."""
    values = record.scheme.limiter.point_values(record.dofsl)
    rho = scimba.xp.min(values[..., 0], axis=1)
    pressure = scimba.xp.min(EulerPressure(GAMMA)(values), axis=1)
    means = record.scheme.limiter.cell_means(record.dofsl)
    speed = scimba.xp.max(euler_wave_speed_bound(GAMMA)(means))
    active = scimba.xp.sum(scimba.xp.minimum(rho, pressure) < 1e-10)
    return scimba.xp.min(rho), scimba.xp.min(pressure), speed, active


def run(n_cells, order, cfl, nu0):
    """Solve one order; returns the space, the final DOFs and the run time."""
    scheme, nt = make_scheme(n_cells, order, cfl, nu0)
    dofsl_init = scheme.initialize(initial_condition)
    start = time.perf_counter()
    dofsl, (rho_min, p_min, speed, active) = scheme.solve(
        dofsl_init, t0=0.0, nt=nt, observe=step_diagnostics, no_tqdm=True
    )
    dofsl.block_until_ready()
    elapsed = time.perf_counter() - start
    if not bool(scimba.xp.all(scimba.xp.isfinite(dofsl))):
        raise RuntimeError(f"Q{order}: the solution blew up (non-finite DOFs)")
    active = np.asarray(active)
    print(
        f"  time loop (compile included) {elapsed:.1f} s; min over the run at the "
        f"check points: rho {float(rho_min.min()):.3e}, p {float(p_min.min()):.3e}; "
        f"max |v| + c of the means {float(speed.max()):.3f} (bound {SPEED_BOUND}); "
        f"cells at the bound per step: mean {active.mean():.1f}, max {active.max()}"
    )
    return scheme.variables, dofsl, elapsed


def density_on_grid(variables, dofsl, n_plot):
    axis = (np.arange(n_plot) + 0.5) / n_plot
    xx, yy = np.meshgrid(axis, axis, indexing="xy")
    variables.dofsl = dofsl
    w = variables.evaluate(scimba.xp.asarray(np.stack([xx.ravel(), yy.ravel()], 1)))
    rho = scimba.vmap(lambda s: euler_primitives(s, GAMMA)[0])(w)
    return xx, yy, np.asarray(rho).reshape(n_plot, n_plot)


def plot(results, n_cells, path):
    figure, axes = plt.subplots(
        1, len(results), figsize=(5.6 * len(results), 5.2), constrained_layout=True
    )
    axes = np.atleast_1d(axes)
    for ax, (order, variables, dofsl, nu0) in zip(axes, results):
        xx, yy, rho = density_on_grid(variables, dofsl, 400)
        # 30 filled levels between the extreme densities, as the figures of
        # Lax-Liu and Kurganov-Tadmor: a plateau is one colour, and a
        # variation smaller than a level (DG ringing behind the shocks) does
        # not draw a line.
        levels = np.linspace(rho.min(), rho.max(), 31)
        image = ax.contourf(xx, yy, rho, levels=levels, cmap="viridis")
        figure.colorbar(
            image,
            ax=ax,
            shrink=0.85,
            label="density",
            ticks=np.linspace(levels[0], levels[-1], 7),
            format="%.2f",
        )
        ticks = np.linspace(0.0, 1.0, 6)
        ax.set(
            title=f"DG Q{order}, {n_cells}x{n_cells} cells"
            + (f", viscosity nu0 = {nu0}" if nu0 > 0.0 else ""),
            xlabel="x",
            ylabel="y",
            aspect="equal",
            xlim=(0.0, 1.0),
            ylim=(0.0, 1.0),
            xticks=ticks,
            yticks=ticks,
        )
    figure.suptitle(
        "2D Riemann problem (Lax-Liu configuration 3), t = 0.3\n"
        "HLLC, positivity limiter, transmissive boundaries"
    )
    figure.savefig(path, dpi=180)
    print(f"figure saved to {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-cells", type=int, default=128, help="cells per side")
    parser.add_argument(
        "--orders", type=int, nargs="+", default=[1], help="DG degrees p (Q_p)"
    )
    parser.add_argument("--cfl", type=float, default=0.8)
    parser.add_argument(
        "--nu0",
        type=float,
        default=None,
        help="artificial viscosity, 0 for none (default 0.5 at Q1, 0 at Q2)",
    )
    parser.add_argument("--quick", action="store_true", help="48x48 cells")
    parser.add_argument("--figure", default="2d_euler_riemann.png")
    args = parser.parse_args()
    n_cells = 48 if args.quick else args.n_cells

    results = []
    for order in args.orders:
        nu0 = args.nu0
        if nu0 is None:
            nu0 = 0.5 if order == 1 else 0.0
        variables, dofsl, _ = run(n_cells, order, args.cfl, nu0)
        results.append((order, variables, dofsl, nu0))
    plot(results, n_cells, args.figure)


if __name__ == "__main__":
    main()
