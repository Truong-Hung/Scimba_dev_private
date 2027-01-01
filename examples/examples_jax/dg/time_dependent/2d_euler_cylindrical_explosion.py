"""Cylindrical explosion (2D Sod problem), DG + HLLC + artificial viscosity.

    W_t + div F(W) = 0  on [-1, 1]^2,   W = (rho, rho v, E),   gamma = 1.4
    F(W) = (rho v, rho v v + p I, v (E + p)),  p = (gamma - 1)(E - 1/2 rho |v|^2)

    (rho, v, p) = (1, 0, 1)        for r < 0.4
    (rho, v, p) = (0.125, 0, 0.1)  for r > 0.4,     t_final = 0.25

Toro, *Riemann Solvers and Numerical Methods for Fluid Dynamics*, 3rd ed.,
sec. 17.1 (there on [0, 2]^2 centred at (1, 1), the same problem shifted):
Sod's data on a disc. A circular shock (r ~ 0.8 at t = 0.25) and a contact
(r ~ 0.6) run outward, a rarefaction runs inward and focuses at the centre.
The waves have not reached the box by t_final, so the ambient state is an
exact ghost state on the four sides, and mass and energy are conserved to
round-off.

The method is the one of ``1d_sod_shock_tube.py`` in two dimensions, with no
2D-specific piece:

* the volume term is :class:`~scimba_jax.physical_models.classical_weakform.
  euler_weak_form.EulerWeakForm` (``-F(u) : grad v`` for any ``dim``);
* the face term is the finite-volume HLLC solver
  (``finite_volume.hyperbolic.EulerHLLCFlux``, the one of
  ``examples_jax/vf/hyperbolic/euler_cylindrical_explosion_2d.py``) applied to
  the DG traces by :class:`~scimba_jax.linear_approximation.galerkin.dg.flux.
  HyperbolicFluxDG`; it is written in the frame of the face normal, so a
  scheme that were not rotationally invariant would show an explosion that
  is not round;
* shocks are captured by :class:`~scimba_jax.linear_approximation.galerkin.
  dg.artificial_viscosity.ArtificialViscosity`: once per step, cells whose
  top Taylor modes (the modes of degree ``p`` in some direction) carry too
  much of the energy are flagged (Persson-Peraire indicator), and
  ``nu_K grad u . grad v`` with an SIPG face term is added there, with
  ``nu_K <= nu0 h_K (|v| + c) / p``;
* with ``--limiter``, the positivity limiter of Zhang and Shu
  (:func:`~scimba_jax.physical_models.classical_weakform.euler_weak_form.
  euler_positivity_limiter`) scales each cell towards its mean after every
  stage until density and pressure are positive at the quadrature points of
  the cell and of its faces and at the Gauss-Lobatto x Gauss points of the
  method. This is what makes Q2 run: without it a negative pressure appears
  at face points after a few steps. The limited L2 projection of the disc is
  then the initial state (without the limiter, the cell averages), and the
  time step also meets the Zhang-Shu condition
  ``dt (S/h + S/h) <= w_1``, ``w_1 = 1/(N(N-1))`` the first Gauss-Lobatto
  weight with ``N = ceil((p+3)/2)`` points (1/2 at Q1, 1/6 at Q2);
* time stepping is explicit SSPRK3 through
  :class:`~scimba_jax.linear_approximation.galerkin.dg.time_discrete_dg_scheme.
  ExplicitTimeDiscreteDGscheme` (stored inverses of the cell masses, one
  residual per stage, no Newton).

Reference: the problem is one-dimensional in ``r``, so a fine 1D finite-volume
solution of the radial Euler system with its geometric source
(``RadialEulerPDE``, HLLC, a reflecting ``Wall`` at r = 0) is computed and the
2D solution is compared to it along the x-axis and along the diagonal. The
two cuts agree only if the scheme is isotropic.

Run ``--quick`` for a coarse mesh (a few seconds once compiled), the default
for the figure of the gallery.
"""

import argparse
import time

import matplotlib.pyplot as plt
import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import local_taylor_basis
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.finite_volume import (
    FiniteVolumeScheme,
    TimeDiscreteFVscheme,
)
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
from scimba_jax.linear_approximation.variables.variables_fv import VariablesFV
from scimba_jax.physical_models.abstract_physical_conservative_model import (
    AbstractPhysicalConservativeModel,
)
from scimba_jax.physical_models.classical_weakform.euler_weak_form import (
    EulerPressure,
    EulerWeakForm,
    euler_conserved,
    euler_positivity_limiter,
    euler_primitives,
    euler_wave_speed_bound,
)
from scimba_jax.physical_models.conservative_pde.euler import (
    EulerPDE,
    RadialEulerPDE,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet, Wall
from scimba_jax.time_discrete.butcher_tableau import (
    build_explicit_euler_tableau,
    build_ssprk3_tableau,
)

DIM = 2
OUT_DIM = DIM + 2  # (rho, rho u, rho v, E)
GAMMA = 1.4
RADIUS = 0.4
INSIDE = (1.0, 1.0)  # (rho, p), at rest
OUTSIDE = (0.125, 0.1)
T_FINAL = 0.25
# Bound on |v| + c over the whole run (the star state of Sod's problem moves
# at u* = 0.93 with c* = 1.0); the initial data alone (c = 1.18) underestimate it.
SPEED_BOUND = 2.0
N_RADIAL = 2000  # cells of the 1D radial reference on r in [0, 1]


def conserved(rho_p, dim):
    rho, p = rho_p
    return euler_conserved(rho, scimba.xp.zeros(dim), p, GAMMA)


def initial_condition(x):
    """Sod's data on a disc (also the ambient ghost state on the box sides)."""
    dim = x.shape[0]
    inside = scimba.xp.dot(x, x) < RADIUS * RADIUS
    return scimba.xp.where(inside, conserved(INSIDE, dim), conserved(OUTSIDE, dim))


def ambient(_x):
    return conserved(OUTSIDE, DIM)


# ── DG space and time scheme ─────────────────────────────────────────────────


def zhang_shu_dt(h, order):
    """The step of Zhang-Shu's positivity condition, ``dt dim S / h <= w_1``.

    ``w_1 = 1 / (N (N - 1))`` is the first weight (normalised to sum 1) of the
    ``N = ceil((p + 3) / 2)``-point Gauss-Lobatto rule: under it the cell means
    of a forward Euler step are admissible (SSPRK3 is a convex combination of
    such steps).
    """
    n_lobatto = int(np.ceil((order + 3) / 2))
    w_1 = 1.0 / (n_lobatto * (n_lobatto - 1))
    return w_1 * h / (DIM * SPEED_BOUND)


def make_scheme(n_cells, order, cfl, nu0, limiter=False):
    """DG Q_order on an ``n_cells^2`` Cartesian mesh, HLLC faces, SSPRK3."""
    h = 2.0 / n_cells
    mesh = cartesian_mesh(
        [n_cells, n_cells], quad_order=order + 2, bounds=[(-1.0, 1.0)] * DIM
    )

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
    viscosity = (
        ArtificialViscosity(
            wave_speed=euler_wave_speed_bound(GAMMA), nu0=nu0, kappa=0.5
        )
        if nu0 > 0.0
        else None
    )

    # Explicit DG step: dt <= CFL h / (dim (2p + 1) S). The added diffusion
    # has its own parabolic bound, dt <~ h^2 / (2 dim sigma nu_max) with the
    # SIPG penalty sigma = (p + 1)(p + 2) and nu_max = nu0 h S / p; both are
    # printed, and the step is the smaller of the two.
    dt_hyperbolic = cfl * h / (DIM * (2 * order + 1) * SPEED_BOUND)
    dt_parabolic = np.inf
    if viscosity is not None:
        nu_max = nu0 * h * SPEED_BOUND / order
        sigma = viscosity.sigma_for(order)
        dt_parabolic = h * h / (2 * DIM * sigma * nu_max)
    dt = min(dt_hyperbolic, dt_parabolic)
    dt_positivity = zhang_shu_dt(h, order)
    if limiter:
        dt = min(dt, dt_positivity)
    nt = int(np.ceil(T_FINAL / dt))
    dt = T_FINAL / nt
    print(
        f"DG Q{order}, {n_cells}x{n_cells} cells ({mesh.n_cells_total} cells, "
        f"{mesh.n_cells_total * basis.nb_basis * OUT_DIM} DOFs), "
        f"dt = {dt:.3e} (hyperbolic {dt_hyperbolic:.2e}, parabolic "
        f"{dt_parabolic:.2e}, Zhang-Shu {dt_positivity:.2e}"
        f"{'' if limiter else ', not imposed'}), {nt} SSPRK3 steps"
    )

    scheme = ExplicitTimeDiscreteDGscheme(
        spatial_weak_form_factory=EulerWeakForm(dim=DIM, gamma=GAMMA),
        variables=variables,
        flux=HyperbolicFluxDG(EulerHLLCFlux(GAMMA), EulerPDE(dim=DIM, gamma=GAMMA)),
        butcher_tableau=build_ssprk3_tableau(),
        dt=dt,
        dirichlet=ambient,
        artificial_viscosity=viscosity,
        limiter=euler_positivity_limiter(GAMMA) if limiter else None,
    )
    return scheme, viscosity, nt


def cell_average_initial_state(variables, u0):
    """DOFs of the cell averages of ``u0``: its L2 projection on Q_0, higher modes 0.

    The L2 projection of the disc on Q_p over- and undershoots in the cells
    the circle cuts (measured at Q_1: density -0.4 at some quadrature points),
    which gives a negative pressure in the first face fluxes. The cell
    averages of a positive state are positive, and the higher modes grow
    from there, under the artificial viscosity.
    """
    basis = AnalyticBasis(
        nb_basis=1,
        out_dim=OUT_DIM,
        mesh=variables.mesh,
        local_basis=lambda y, i, mesh: local_taylor_basis(
            y, i, mesh, order=0, out_dim=OUT_DIM
        ),
        basis_type="vec",
    )
    averages = VariablesDG(basis=basis, nb_variables=OUT_DIM)
    averages.project_jit(scimba.vmap(u0))
    dofsl = scimba.xp.zeros_like(variables.dofsl)
    # Mode 0 of a Taylor basis is the constant function.
    return dofsl.at[:, 0, :].set(averages.dofsl[:, 0, :])


def cell_state_bounds(record):
    """Min density and pressure at the cell centres, after each step.

    A Taylor basis is centred: mode 0 is the value at the cell centre.
    """
    centre = record.dofsl[:, 0, :]
    rho = centre[:, 0]
    momentum = centre[:, 1:-1]
    pressure = (GAMMA - 1.0) * (
        centre[:, -1] - 0.5 * scimba.xp.sum(momentum * momentum, axis=-1) / rho
    )
    return scimba.xp.min(rho), scimba.xp.min(pressure)


def check_point_bounds(record):
    """Min density and pressure at the limiter's check points, after each step.

    Also the number of cells touching the bound (min of the two below 1e-10):
    the cells the limiter scaled in the last stage.
    """
    values = record.scheme.limiter.point_values(record.dofsl)
    rho = scimba.xp.min(values[..., 0], axis=1)
    pressure = scimba.xp.min(EulerPressure(GAMMA)(values), axis=1)
    active = scimba.xp.sum(scimba.xp.minimum(rho, pressure) < 1e-10)
    return scimba.xp.min(rho), scimba.xp.min(pressure), active


def integrals(variables, dofsl):
    """Integrals of the four conserved variables, with the mesh quadrature."""
    weights, points = variables.mesh.evaluate_mesh_weights_points()
    variables.dofsl = dofsl
    values = variables.evaluate(points.reshape(-1, DIM))
    return np.asarray(scimba.xp.sum(weights.reshape(-1, 1) * values, axis=0))


# ── 1D radial reference (finite volumes) ─────────────────────────────────────


def radial_reference():
    """Fine 1D FV solution of the radial system, HLLC, explicit Euler."""
    mesh = cartesian_mesh([N_RADIAL], quad_order=2)  # r in [0, 1]
    model = AbstractPhysicalConservativeModel(RadialEulerPDE(GAMMA))
    model.add_boundary_condition("west", Wall())  # the axis r = 0
    model.add_boundary_condition("east", Dirichlet(lambda _x: conserved(OUTSIDE, 1)))
    spatial = FiniteVolumeScheme(
        model,
        VariablesFV(mesh, nb_variables=3),
        EulerHLLCFlux(GAMMA),
        assemble_second_order=False,
        assemble_reaction=True,
        assemble_source=False,
    )
    nt = int(np.ceil(T_FINAL / (0.8 / N_RADIAL / SPEED_BOUND)))
    scheme = TimeDiscreteFVscheme(
        spatial, build_explicit_euler_tableau(), dt=T_FINAL / nt
    )
    final = scheme.solve_final(scheme.initialize(initial_condition), t0=0.0, nt=nt)
    r = np.asarray(scimba.vmap(mesh.cell_centroid)(scimba.xp.arange(N_RADIAL)))[:, 0]
    rho, velocity, pressure, _ = scimba.vmap(lambda w: euler_primitives(w, GAMMA))(
        final
    )
    return r, np.asarray(rho), np.asarray(velocity[:, 0]), np.asarray(pressure)


def primitives_at(variables, dofsl, points):
    """``(rho, |v|, p)`` of the DG solution at ``points``, ``(n, 2)``."""
    variables.dofsl = dofsl
    w = variables.evaluate(scimba.xp.asarray(points))
    rho, velocity, pressure, _ = scimba.vmap(lambda s: euler_primitives(s, GAMMA))(w)
    return (
        np.asarray(rho),
        np.asarray(scimba.xp.linalg.norm(velocity, axis=-1)),
        np.asarray(pressure),
    )


# ── Plot ─────────────────────────────────────────────────────────────────────


def plot(variables, dofsl, nu_cells, reference, n_cells, order, path, limiter=False):
    n_plot = 400
    axis_1d = (np.arange(n_plot) + 0.5) / n_plot * 2.0 - 1.0
    xx, yy = np.meshgrid(axis_1d, axis_1d, indexing="xy")
    grid = np.stack([xx.ravel(), yy.ravel()], axis=1)
    rho, _, _ = primitives_at(variables, dofsl, grid)

    figure, axes = plt.subplots(
        1, 3, figsize=(17, 5.2), constrained_layout=True, width_ratios=(1, 1, 1.25)
    )
    image = axes[0].imshow(
        rho.reshape(n_plot, n_plot),
        origin="lower",
        extent=(-1, 1, -1, 1),
        cmap="viridis",
    )
    axes[0].contour(
        xx, yy, rho.reshape(n_plot, n_plot), levels=20, colors="k", linewidths=0.4
    )
    figure.colorbar(image, ax=axes[0], shrink=0.85, label="density")
    axes[0].set(title=f"density at t = {T_FINAL}", xlabel="x", ylabel="y")

    # The viscosity of the last step, per cell (cells numbered x index first).
    nu_image = np.asarray(nu_cells).reshape(n_cells, n_cells).T
    image = axes[1].imshow(
        nu_image, origin="lower", extent=(-1, 1, -1, 1), cmap="magma"
    )
    figure.colorbar(image, ax=axes[1], shrink=0.85, label=r"$\nu_K$")
    nu_title = (
        "artificial viscosity (flagged cells)"
        if np.max(nu_image) > 0.0
        else "no artificial viscosity"
    )
    axes[1].set(title=nu_title, xlabel="x", ylabel="y")

    r_ref, rho_ref, _, _ = reference
    radius = np.linspace(0.0, 1.0, 600)
    for angle, label in ((0.0, "x-axis cut"), (np.pi / 4, "diagonal cut")):
        points = radius[:, None] * np.array([np.cos(angle), np.sin(angle)])[None, :]
        points = np.minimum(points, 1.0 - 1e-9)
        rho_cut, _, _ = primitives_at(variables, dofsl, points)
        axes[2].plot(radius, rho_cut, lw=1.6, label=f"DG Q{order}, {label}")
    axes[2].plot(r_ref, rho_ref, "k--", lw=1.1, label="1D radial reference")
    axes[2].set(xlabel="r", ylabel="density", xlim=(0, 1), title="radial cuts")
    axes[2].grid(alpha=0.3)
    axes[2].legend(fontsize=9)
    extra = " + artificial viscosity" if np.max(nu_image) > 0.0 else ""
    extra += " + positivity limiter" if limiter else ""
    figure.suptitle(
        f"Cylindrical explosion, DG Q{order} + HLLC{extra}, "
        f"{n_cells}x{n_cells} cells, SSPRK3"
    )
    figure.savefig(path, dpi=110)
    print(f"figure saved to {path}")


# ── Main ─────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-cells", type=int, default=160, help="cells per side")
    parser.add_argument("--order", type=int, default=1, help="DG degree p (Q_p)")
    parser.add_argument("--cfl", type=float, default=0.8)
    parser.add_argument(
        "--nu0",
        type=float,
        default=None,
        help="viscosity strength, 0 for none (default 0.5, 0 with --limiter at Q2)",
    )
    parser.add_argument(
        "--quick", action="store_true", help="coarse mesh (48x48) for a fast check"
    )
    parser.add_argument(
        "--limiter",
        action="store_true",
        help="Zhang-Shu positivity limiter (needed at Q2), limited L2 projection",
    )
    parser.add_argument("--no-reference", action="store_true")
    parser.add_argument(
        "--figure", default="2d_euler_cylindrical_explosion.png", help="output image"
    )
    args = parser.parse_args()
    n_cells = 48 if args.quick else args.n_cells

    nu0 = args.nu0
    if nu0 is None:
        nu0 = 0.0 if args.limiter and args.order >= 2 else 0.5
    scheme, viscosity, nt = make_scheme(
        n_cells, args.order, args.cfl, nu0, limiter=args.limiter
    )
    variables = scheme.variables
    # The L2 projection (limited by the scheme at t0) with the limiter, else
    # the cell averages.
    dofsl_init = scheme.initialize(initial_condition)
    if not args.limiter:
        dofsl_init = cell_average_initial_state(variables, initial_condition)
    initial_integrals = integrals(variables, dofsl_init)

    start = time.perf_counter()
    observe = check_point_bounds if args.limiter else cell_state_bounds
    dofsl_final, bounds = scheme.solve(
        dofsl_init, t0=0.0, nt=nt, observe=observe, no_tqdm=True
    )
    dofsl_final.block_until_ready()
    elapsed = time.perf_counter() - start
    print(f"time loop (compile included): {elapsed:.1f} s")
    rho_min, p_min = bounds[0], bounds[1]

    final_integrals = integrals(variables, dofsl_final)
    if not np.all(np.isfinite(final_integrals)):
        raise RuntimeError("the solution blew up (non-finite DOFs)")
    # Momentum starts at zero and stays zero by symmetry: its drift is absolute.
    print("conserved quantities, t = 0 -> t_final (drift):")
    for name, a, b in zip(
        ("mass", "x-momentum", "y-momentum", "energy"),
        initial_integrals,
        final_integrals,
    ):
        drift = abs(b - a) / abs(a) if abs(a) > 0.0 else abs(b - a)
        kind = "relative" if abs(a) > 0.0 else "absolute"
        print(f"  {name:11s} {a: .10f} -> {b: .10f}   ({kind} {drift:.1e})")
    where = "check points" if args.limiter else "cell centres"
    print(
        f"min over the run at the {where}: density {float(rho_min.min()):.4e}, "
        f"pressure {float(p_min.min()):.4e}"
    )
    if args.limiter:
        active = np.asarray(bounds[2])
        print(
            f"cells at the positivity bound after a step: max {int(active.max())}, "
            f"mean {active.mean():.1f} of {variables.mesh.n_cells_total}"
        )

    nu_cells = np.zeros(variables.mesh.n_cells_total)
    if viscosity is not None:
        nu_cells = np.asarray(viscosity.cell_viscosities(variables, dofsl_final))
        flagged = int(np.sum(nu_cells > 1e-3 * float(nu_cells.max())))
        print(
            f"flagged cells at t_final: {flagged} of {nu_cells.shape[0]} "
            f"(nu_K max {float(nu_cells.max()):.2e})"
        )

    if args.no_reference:
        reference = (np.array([np.nan]),) * 4
    else:
        start = time.perf_counter()
        reference = radial_reference()
        print(
            f"1D radial reference, {N_RADIAL} cells: "
            f"{time.perf_counter() - start:.1f} s"
        )
        r_ref, rho_ref, _, _ = reference
        for angle, label in ((0.0, "x-axis"), (np.pi / 4, "diagonal")):
            points = r_ref[:, None] * np.array([np.cos(angle), np.sin(angle)])[None, :]
            rho_cut, _, _ = primitives_at(variables, dofsl_final, points)
            l1 = np.mean(np.abs(rho_cut - rho_ref))
            print(f"  L1 gap of the density to the reference, {label:9s}: {l1:.4f}")

    plot(
        variables,
        dofsl_final,
        nu_cells,
        reference,
        n_cells,
        args.order,
        args.figure,
        args.limiter,
    )


if __name__ == "__main__":
    main()
