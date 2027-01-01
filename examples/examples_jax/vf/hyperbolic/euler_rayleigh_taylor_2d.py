"""Rayleigh-Taylor instability: second-order MUSCL finite volumes with gravity.

    W_t + div F(W) = S(W),   S(W) = (0, rho g, rho v . g),   g = (0, -0.1)
    on (0, 1/6) x (0, 1),    gamma = 1.4,    t = 8.5

The test of Liska and Wendroff (SIAM J. Sci. Comput. 25, 2003, sec. 4.6),
as run by A. Hakim (https://ammar-hakim.org/sj/je/je22/je22-euler-2d.html):
a heavy fluid (rho = 2) rests on a light one (rho = 1) under a downward
gravity g = 0.1, the interface slightly perturbed,

    y = 1/2 + 0.01 cos(6 pi x),

both fluids at rest, the pressure in hydrostatic equilibrium, reflecting
walls on the four sides, 100 x 400 cells on half of the mushroom. Liska and
Wendroff do not give the reference pressure; the value used is the one of
Ramani and Shkoller's statement of the same test (J. Comput. Phys., 2020,
arXiv:1904.04935, eq. 53): ``p = 2.4`` at the top wall ``y = 1``, so

    p = 2.4 + 2 g (1 - y)                          above the interface,
    p = 2.4 + 2 g (1 - eta(x)) + g (eta(x) - y)    below it,

continuous across it, ``p ~ 2.5`` at the bottom. As in Hakim's run the
interface is not smoothed (Liska and Wendroff smoothed it, without saying
how): the cut cells take the cell average of the sharp data.

The interface is lowest at ``x = 1/6``, where the heavy fluid falls as a
spike that rolls up into a mushroom by Kelvin-Helmholtz instability along
its sides, while the light fluid rises as a bubble at ``x = 0``. The figure
mirrors the solution about ``x = 1/6``, as in the reference, so the mushroom
is centred; next to the density, the ``rho = 1.5`` contour (the interface).

The scheme: ``FiniteVolumeScheme`` with the HLLC flux and a MUSCL
reconstruction (``MUSCLReconstruction``: least-squares gradients, the
monotonized central limiter axis by axis on these Cartesian cells, primitive
variables, first order in a cell whose face states would lose positivity),
the gravity in the reaction slot of ``EulerPDE(gravity=...)`` (state
dependent, no well-balancing), and Heun's method, i.e. SSPRK2. The scheme is
conservative to round-off; with walls all round, mass is conserved exactly
and the energy changes only by the work of gravity.

Measured on a CPU (Apple laptop, JAX, float64) at CFL 0.6: 32 580 SSPRK2
steps in 314 s at 100 x 400, mass conserved to 1e-16; the result is the
same as at CFL 0.4 (48 880 steps, 471 s). ``--quick`` runs 50 x 200 cells
(about 8 times cheaper, about 45 s); ``--first-order`` runs the first-order
scheme (P0 + forward Euler) for comparison: on this mesh its numerical
diffusion keeps the interface from rolling up (a smooth bubble and spike,
no Kelvin-Helmholtz roll-up).
"""

import argparse
import time

import matplotlib.pyplot as plt
import numpy as np

import scimba
from scimba_jax.linear_approximation.finite_volume import (
    FiniteVolumeScheme,
    MCLimiter,
    MUSCLReconstruction,
    TimeDiscreteFVscheme,
)
from scimba_jax.linear_approximation.finite_volume.hyperbolic import EulerHLLCFlux
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.variables.variables_fv import VariablesFV
from scimba_jax.physical_models.abstract_physical_conservative_model import (
    AbstractPhysicalConservativeModel,
)
from scimba_jax.physical_models.classical_weakform.euler_weak_form import (
    euler_conserved,
)
from scimba_jax.physical_models.conservative_pde.euler import EulerPDE
from scimba_jax.physical_models.weak_boundary_conditions import Wall
from scimba_jax.time_discrete.butcher_tableau import (
    build_explicit_euler_tableau,
    build_rk2_tableau,
)

GAMMA = 1.4
GRAVITY = 0.1  # downward
RHO_HEAVY, RHO_LIGHT = 2.0, 1.0
AMPLITUDE, WAVENUMBER = 0.01, 6.0 * np.pi  # y = 1/2 + 0.01 cos(6 pi x)
WIDTH, HEIGHT = 1.0 / 6.0, 1.0
P_TOP = 2.4  # pressure at y = 1 (Ramani and Shkoller's statement of the test)
N_X, N_Y = 100, 400
T_FINAL = 8.5
# Above the 1/2 that keeps the limited MUSCL means in range in general; with
# the speed bound below the effective number is |v| + c <= 2.08 over the run,
# 0.54, and the run is stable (measured, see the docstring).
CFL = 0.6
# Bound on |v| + c over the run: c = 1.87 in the light fluid at the bottom
# (p = 2.5); measured max |v| = 0.20 and max |v| + c = 2.08 at 100 x 400.
SPEED_BOUND = 2.3
N_REPORTS = 10
# One Gauss point per face (the face midpoint): exact enough for second order
# on straight faces, and half the face work of two points.
QUAD_ORDER = 1


def interface(x):
    return 0.5 + AMPLITUDE * scimba.xp.cos(WAVENUMBER * x)


def initial_condition(x):
    """Fluids at rest, hydrostatic pressure continuous across the interface."""
    eta = interface(x[0])
    heavy = x[1] >= eta
    rho = scimba.xp.where(heavy, RHO_HEAVY, RHO_LIGHT)
    pressure = scimba.xp.where(
        heavy,
        P_TOP + RHO_HEAVY * GRAVITY * (HEIGHT - x[1]),
        P_TOP
        + RHO_HEAVY * GRAVITY * (HEIGHT - eta)
        + RHO_LIGHT * GRAVITY * (eta - x[1]),
    )
    return euler_conserved(rho, scimba.xp.zeros(2), pressure, GAMMA)


def time_step(n_x, n_y):
    """``CFL / (S (1/dx + 1/dy))``, the unsplit 2D bound."""
    return CFL / (SPEED_BOUND * (n_x / WIDTH + n_y / HEIGHT))


def make_scheme(n_x, n_y, dt, second_order=True):
    mesh = cartesian_mesh(
        [n_x, n_y], quad_order=QUAD_ORDER, bounds=[(0.0, WIDTH), (0.0, HEIGHT)]
    )
    model = AbstractPhysicalConservativeModel(
        EulerPDE(dim=2, gamma=GAMMA, gravity=(0.0, -GRAVITY))
    )
    for side in ("west", "east", "south", "north"):
        model.add_boundary_condition(side, Wall())
    spatial = FiniteVolumeScheme(
        model,
        VariablesFV(mesh, nb_variables=4),
        EulerHLLCFlux(GAMMA),
        assemble_second_order=False,
        assemble_reaction=True,  # the gravity
        assemble_source=False,
        reconstruction=MUSCLReconstruction(MCLimiter(), variables="primitive")
        if second_order
        else None,
    )
    tableau = build_rk2_tableau() if second_order else build_explicit_euler_tableau()
    return TimeDiscreteFVscheme(spatial, tableau, dt=dt)


def run(n_x, n_y, second_order=True, verbose=True):
    """Advance to ``T_FINAL`` in ``N_REPORTS`` compiled chunks; return the state."""
    nt = N_REPORTS * round(T_FINAL / time_step(n_x, n_y) / N_REPORTS)
    dt = T_FINAL / nt
    scheme = make_scheme(n_x, n_y, dt, second_order)
    # Cell averages of the sharp data by a 2 x 2 Gauss rule on the same cells
    # (the scheme's one-point rule would sample the cut cells at their centre).
    averaging = VariablesFV(
        cartesian_mesh([n_x, n_y], quad_order=2, bounds=[(0.0, WIDTH), (0.0, HEIGHT)]),
        nb_variables=4,
    )
    state = averaging.projector(scimba.vmap(initial_condition))
    mass0 = float(scimba.xp.sum(state[:, 0]))
    if verbose:
        print(
            f"{n_x} x {n_y} cells, {'MUSCL + SSPRK2' if second_order else 'P0 + Euler'}"
            f", {nt} steps of dt = {dt:.3e}"
        )
    start = time.time()
    chunk = nt // N_REPORTS
    for k in range(N_REPORTS):
        state = scheme.solve_final(state, t0=k * chunk * dt, nt=chunk)
        if verbose:
            rho = np.asarray(state[:, 0])
            print(
                f"  t = {(k + 1) * chunk * dt:5.2f}  rho in [{rho.min():.4f}, "
                f"{rho.max():.4f}]  {time.time() - start:6.1f} s"
            )
    elapsed = time.time() - start
    drift = float(scimba.xp.sum(state[:, 0])) / mass0 - 1.0
    if verbose:
        print(f"  {elapsed:.1f} s, relative mass drift {drift:.1e}")
    return scheme, np.asarray(state), elapsed


def density_image(state, n_x, n_y):
    """The density on the mirrored domain (0, 1/3) x (0, 1), mushroom centred."""
    # Cells are numbered `unravel_index(idx, (n_x, n_y))`: x index first.
    rho = state[:, 0].reshape(n_x, n_y).T  # (n_y, n_x), row = y
    return np.concatenate([rho, rho[:, ::-1]], axis=1)


def plot(state, n_x, n_y, title):
    image = density_image(state, n_x, n_y)
    extent = (0.0, 2.0 * WIDTH, 0.0, HEIGHT)
    figure, (ax_rho, ax_front) = plt.subplots(
        1, 2, figsize=(5.4, 7.6), constrained_layout=True
    )
    shown = ax_rho.imshow(
        image, origin="lower", extent=extent, cmap="viridis", vmin=0.9, vmax=2.2
    )
    ax_rho.set(title="density", xlabel="x", ylabel="y")
    figure.colorbar(shown, ax=ax_rho, shrink=0.6)
    xs = (np.arange(2 * n_x) + 0.5) * WIDTH / n_x
    ys = (np.arange(n_y) + 0.5) * HEIGHT / n_y
    ax_front.contour(xs, ys, image, levels=[1.5], colors="k", linewidths=0.8)
    ax_front.set(title="rho = 1.5", xlabel="x", xlim=(0, 2 * WIDTH), ylim=(0, HEIGHT))
    for axis in (ax_rho, ax_front):
        axis.set_aspect("equal")
    figure.suptitle(title)
    return figure


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="50 x 200 cells")
    parser.add_argument(
        "--first-order", action="store_true", help="P0 + forward Euler instead"
    )
    args = parser.parse_args()
    n_x, n_y = (N_X // 2, N_Y // 2) if args.quick else (N_X, N_Y)
    second_order = not args.first_order

    _, final, _ = run(n_x, n_y, second_order)
    label = "MUSCL (MC) + HLLC + SSPRK2" if second_order else "P0 + HLLC + Euler"
    plot(final, n_x, n_y, f"Rayleigh-Taylor, t = {T_FINAL}, {n_x}x{n_y}\n{label}")
    plt.show()
