r"""A pressure pulse on the sphere: the linearized Euler (wave) equation on :math:`S^2`.

.. math::

    \partial_t p + c^2 \nabla_s \cdot \mathbf{u} = 0, \qquad
    \partial_t \mathbf{u} + \nabla_s p = 0,

on the sphere of radius ``a``, with :math:`p(0) = \exp(-(1 - x/a) / \sigma^2)` (a
Gaussian around the point ``(a, 0, 0)``) and :math:`\mathbf{u}(0) = 0`.

**The surface is the mesh.** The unknowns ``(p, u_x, u_y, u_z)`` are four scalar
continuous :math:`\mathbb{Q}_2` fields on the cubed sphere (six mapped squares,
2-D cells with 3-D coordinates). The gradients of the weak form are the
*tangential* gradients: the basis is evaluated through the pseudo-inverse of the
cell Jacobian, so the automatic derivative with respect to the ambient point
``x`` is :math:`J (J^T J)^{-1} \nabla_\xi \phi`. No projector, no chart.

**No projector in the equations either.** The weak form integrates the divergence
by parts (the sphere has no boundary): :math:`\int \partial_t p\, q - c^2 \int
\mathbf{u} \cdot \nabla_s q = 0`. Only the tangential part of :math:`\mathbf{u}`
enters, and the velocity equation is forced by a tangential gradient: the normal
part of :math:`\mathbf{u}` is not driven and stays at its initial value, zero.

**The reference.** A zonal field is a series of Legendre polynomials,
:math:`p(\theta, t) = \sum_l a_l P_l(\cos\theta) \cos(\omega_l t)` with
:math:`\omega_l = (c/a) \sqrt{l (l + 1)}` and :math:`a_l` the Legendre coefficients
of :math:`p(0)`. The pulse leaves the source as a ring of radius :math:`c t / a` followed by a
trailing wave (waves on a sphere, as in any even dimension, have no sharp back).

**The time scheme.** Crank-Nicolson, which keeps the energy of a linear
conservative system.

Run: ``python 2d_wave_sphere.py [--cells 24] [--dt 0.01] [--final 1.2] [--no-show]``.
"""

import argparse
import time
from pathlib import Path

import jax
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm
from matplotlib.colors import TwoSlopeNorm
from numpy.polynomial import legendre

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.basis.dof_map import UnstructuredLagrangeDofMap
from scimba_jax.linear_approximation.galerkin.fem.time_discrete_fe_scheme import (
    TimeDiscreteFEscheme,
)
from scimba_jax.linear_approximation.meshes.manifold_mesh import cubed_sphere
from scimba_jax.linear_approximation.solvers.newton import NewtonKrylov
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamVecFunction,
)
from scimba_jax.physical_models.abstract_weak_form import AbstractWeakForm
from scimba_jax.time_discrete.butcher_tableau import build_crank_nicolson_tableau

jax.config.update("jax_enable_x64", True)

RADIUS = 1.0
SPEED = 1.0
SIGMA = 0.15  # width of the Gaussian, in radians (about)
ORDER = 2
N_LEGENDRE = 220


class LinearizedEulerSurfaceWeakForm(AbstractWeakForm):
    r"""``a(U, V) = -c^2 u . grad_s q + grad_s p . w`` for ``U = (p, u)``, ``V = (q, w)``.

    The weak form of :math:`\partial_t U + a(U, V) = 0` for the linearized Euler
    system on a closed surface, with the velocity as an ambient 3-vector.

    Args:
        dim: Dimension of the points (3 on a surface of ``R^3``).
        speed: The wave speed ``c``.
    """

    def __init__(self, dim: int = 3, speed: float = 1.0):
        super().__init__(dim=dim)
        self.speed = float(speed)

    def bilinear_form(self, u: ParamVecFunction, v: ParamVecFunction):
        """One entry per equation: the pressure's, then the velocity's three.

        Args:
            u: The trial field ``(p, u_x, u_y, u_z)``.
            v: The test field ``(q, w_x, w_y, w_z)``.

        Returns:
            The four terms, as a vector.
        """
        pressure, *velocity = u.components()
        test_pressure, *test_velocity = v.components()
        velocity_field = ParamVecFunction.cat(velocity)
        pressure_term = -(self.speed**2) * test_pressure.gradient("x").dot(
            velocity_field
        )
        gradient = pressure.gradient("x").components()
        velocity_terms = [g * w for g, w in zip(gradient, test_velocity)]
        return ParamVecFunction.cat([pressure_term, *velocity_terms])

    def linear_form(self, v: ParamVecFunction):
        """Zero: a homogeneous system.

        Args:
            v: The test field.

        Returns:
            The zero linear form.
        """
        return ParamVecFunction.cat([v_i * 0.0 for v_i in v.components()])


def initial_state(x):
    """``(p, 0, 0, 0)`` with a Gaussian of the distance to the point ``(a, 0, 0)``."""
    height = x[0] / RADIUS
    pressure = scimba.xp.exp(-(1.0 - height) / SIGMA**2)
    return scimba.xp.concatenate([pressure[None], scimba.xp.zeros(3)])


def make_variables(n_cells: int):
    """Four scalar ``Q_2`` fields on the cubed sphere, one vector space."""
    mesh = cubed_sphere(n=n_cells, order=ORDER, radius=RADIUS)
    return lagrange_space(
        mesh, ORDER, 4, basis_type="vec", dof_map=UnstructuredLagrangeDofMap
    )


# ── The reference: a Legendre series ─────────────────────────────────────────


def legendre_coefficients():
    """Coefficients of ``p(0)`` on ``P_l(mu)``, ``mu = cos(theta)``."""
    nodes, weights = legendre.leggauss(900)
    values = np.exp(-(1.0 - nodes) / SIGMA**2)
    return np.array(
        [
            (2 * ell + 1)
            / 2.0
            * np.sum(weights * values * legendre.legval(nodes, np.eye(ell + 1)[ell]))
            for ell in range(N_LEGENDRE)
        ]
    )


COEFFICIENTS = legendre_coefficients()


def exact_pressure(z, time):
    """``p`` at the heights ``z / a`` at a time, from the series."""
    frequencies = (SPEED / RADIUS) * np.sqrt(
        np.arange(N_LEGENDRE) * (np.arange(N_LEGENDRE) + 1)
    )
    return legendre.legval(z, COEFFICIENTS * np.cos(frequencies * time))


# ── The picture ──────────────────────────────────────────────────────────────


def sphere_grid(n_lon: int = 240, n_lat: int = 120):
    """A longitude-latitude grid of the sphere: points ``(n_lat, n_lon, 3)``."""
    lon = np.linspace(-np.pi, np.pi, n_lon)
    lat = np.linspace(-0.5 * np.pi, 0.5 * np.pi, n_lat)
    lon, lat = np.meshgrid(lon, lat)
    return RADIUS * np.stack(
        [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1
    )


RELIEF = 0.3  # radius = a (1 + RELIEF p): the pressure as a relief, for the eye


def draw_globe(axis, grid, values, norm, cmap, azimuth, title=None):
    """The field painted on the sphere, as a relief, seen from ``azimuth``."""
    shape = 1.0 + RELIEF * values[..., None] / RADIUS
    surface = grid * shape
    axis.plot_surface(
        surface[..., 0], surface[..., 1], surface[..., 2],
        facecolors=cmap(norm(values)), rstride=1, cstride=1, shade=False,
        linewidth=0, antialiased=False,
    )  # fmt: skip
    axis.set_box_aspect((1, 1, 1), zoom=1.55)
    reach = RADIUS * (1.0 + RELIEF)
    axis.set_xlim(-reach, reach)
    axis.set_ylim(-reach, reach)
    axis.set_zlim(-reach, reach)
    axis.set_proj_type("ortho")
    axis.view_init(elev=24, azim=azimuth)
    axis.set_axis_off()
    if title:
        axis.set_title(title, fontsize=12)


def write_animation(
    scheme, variables, final: float, dt: float, path: Path, frames: int = 31
):
    """An interactive 3-D animation (plotly): the sphere as a relief, a time slider."""
    import plotly.graph_objects as go

    grid = sphere_grid(110, 55)
    flat = scimba.xp.asarray(grid.reshape(-1, 3))
    state = scheme.initialize(initial_state)
    now, figures = 0.0, []
    for target in np.linspace(0.0, final, frames):
        steps = int(round((target - now) / dt))
        if steps > 0:
            state, _ = scheme.solve(state, t0=now, nt=steps)
            now += steps * dt
        variables.dofsl = state
        pressure = np.asarray(variables.evaluate(flat)[:, 0]).reshape(grid.shape[:2])
        surface = grid * (1.0 + RELIEF * pressure[..., None] / RADIUS)
        figures.append(
            go.Surface(
                x=surface[..., 0], y=surface[..., 1], z=surface[..., 2],
                surfacecolor=pressure, cmin=-0.4, cmax=0.4, colorscale="RdBu_r",
                reversescale=False, showscale=True,
                colorbar=dict(title="p", len=0.6),
                lighting=dict(ambient=0.8, diffuse=0.6, specular=0.05),
            )
        )  # fmt: skip
    times = np.linspace(0.0, final, frames)
    figure = go.Figure(
        data=[figures[0]],
        frames=[go.Frame(data=[f], name=f"{t:.2f}") for f, t in zip(figures, times)],
    )
    figure.update_layout(
        title="Linearized Euler on the sphere: a pressure pulse (scimba FEM on the cubed sphere)",
        scene=dict(aspectmode="data", xaxis_visible=False, yaxis_visible=False,
                   zaxis_visible=False, camera=dict(eye=dict(x=1.7, y=0.0, z=0.6))),
        updatemenus=[dict(type="buttons", showactive=False, x=0.05, y=0.05, buttons=[
            dict(label="play", method="animate", args=[None, dict(frame=dict(duration=80, redraw=True), fromcurrent=True)]),
            dict(label="pause", method="animate", args=[[None], dict(mode="immediate", frame=dict(duration=0))]),
        ])],
        sliders=[dict(active=0, currentvalue=dict(prefix="t = "), pad=dict(t=40),
                      steps=[dict(method="animate", label=f"{t:.2f}", args=[[f"{t:.2f}"], dict(mode="immediate", frame=dict(duration=0, redraw=True))]) for t in times])],
    )  # fmt: skip
    figure.write_html(path, include_plotlyjs="cdn")
    print(f"animation: {path}")


def main(n_cells: int, dt: float, final: float, show: bool, html: str | None = None):
    variables = make_variables(n_cells)
    print(f"cubed sphere: {6 * n_cells**2} cells, {variables.ndof_linear} dofs")
    scheme = TimeDiscreteFEscheme(
        spatial_weak_form_factory=LinearizedEulerSurfaceWeakForm(3, SPEED),
        variables=variables,
        butcher_tableau=build_crank_nicolson_tableau(),
        dt=dt,
        dirichlet=None,
        solver=NewtonKrylov(cg_solver="bicgstab", max_iter=10, tol=1e-12),
    )
    state = scheme.initialize(initial_state)

    snapshots = [final * k / 5 for k in range(6)]
    grid = sphere_grid()
    flat = scimba.xp.asarray(grid.reshape(-1, 3))
    height = grid[..., 0] / RADIUS  # the pulse is zonal about the x axis

    angle = np.linspace(0.0, np.pi, 361)  # from the source, along the equator
    line = scimba.xp.asarray(
        RADIUS * np.stack([np.cos(angle), np.sin(angle), 0.0 * angle], axis=-1)
    )
    fem, exact, times, errors, profiles = [], [], [], [], []
    now = 0.0
    started = time.time()
    for target in snapshots:
        steps = int(round((target - now) / dt))
        if steps > 0:
            state, _ = scheme.solve(state, t0=now, nt=steps)
            now += steps * dt
        variables.dofsl = state
        pressure = np.asarray(variables.evaluate(flat)[:, 0]).reshape(grid.shape[:2])
        reference = exact_pressure(height, now)
        fem.append(pressure)
        exact.append(reference)
        profiles.append(
            (
                np.asarray(variables.evaluate(line)[:, 0]),
                exact_pressure(np.cos(angle), now),
            )
        )
        times.append(now)
        errors.append(np.linalg.norm(pressure - reference) / np.linalg.norm(reference))
        print(f"t = {now:.3f}: relative L2 error on the grid {errors[-1]:.2e}")
    print(f"solve and evaluation: {time.time() - started:.1f} s")

    figure = plt.figure(figsize=(19, 9.5))
    outer = figure.add_gridspec(3, len(times), hspace=0.16, wspace=0.0,
                                height_ratios=[1, 1, 0.62], left=0.045, right=0.985,
                                top=0.89, bottom=0.04)  # fmt: skip
    for column, (time_now, f, e) in enumerate(zip(times, fem, exact)):
        limit = float(np.abs(e).max())
        norm = TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)
        axis = figure.add_subplot(outer[0, column], projection="3d")
        draw_globe(
            axis, grid, f, norm, cm.RdBu_r, 32.0,
            f"t = {time_now:.2f}\nmax |p| = {limit:.2f}",
        )  # fmt: skip
        axis = figure.add_subplot(outer[1, column])
        profile_fem, profile_exact = profiles[column]
        axis.plot(angle, profile_exact, "k-", lw=1.2, label="Legendre series")
        axis.plot(
            angle[::6], profile_fem[::6], "o", ms=3.2, color="tab:red", label="FEM"
        )
        axis.set_xlim(0.0, np.pi)
        axis.set_ylim(-1.15 * limit, 1.15 * limit)
        axis.axhline(0.0, color="0.75", lw=0.6)
        axis.set_xlabel("angle from the source (rad)", fontsize=9)
        axis.tick_params(labelsize=8)
        axis.grid(alpha=0.25)
        if column == 0:
            axis.legend(fontsize=8, loc="upper right")
        axis = figure.add_subplot(outer[2, column])
        mistake = f - e
        error_limit = float(np.abs(mistake).max())
        axis.imshow(
            mistake, origin="lower", extent=(-180, 180, -90, 90), aspect="auto",
            cmap=cm.PuOr_r, vmin=-error_limit, vmax=error_limit,
        )  # fmt: skip
        axis.set_xticks([])
        axis.set_yticks([])
        axis.set_xlabel(
            f"error  (max {error_limit:.1e}, L2 {errors[column]:.1e})", fontsize=10
        )
    figure.text(
        0.015, 0.73, "pressure on the sphere", rotation=90, va="center", fontsize=13
    )
    figure.text(
        0.015, 0.46, "profile along the equator", rotation=90, va="center", fontsize=13
    )
    figure.text(0.015, 0.17, "error map", rotation=90, va="center", fontsize=13)
    figure.suptitle(
        "Linearized Euler on the sphere: a Gaussian pressure pulse, scimba continuous FEM "
        f"on the cubed sphere ({6 * n_cells**2} cells, Q{ORDER}, Crank-Nicolson dt = {dt})",
        fontsize=14,
    )
    path = Path(__file__).with_suffix(".png")
    figure.savefig(path, dpi=100)
    print(f"figure: {path}")
    if html:
        write_animation(scheme, variables, final, dt, Path(html))
    if show:
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--cells", type=int, default=24, help="cells per cube-face edge"
    )
    parser.add_argument("--dt", type=float, default=0.01, help="time step")
    parser.add_argument("--final", type=float, default=1.2, help="final time")
    parser.add_argument(
        "--html", default=None, help="write an interactive 3-D animation"
    )
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()
    main(args.cells, args.dt, args.final, show=not args.no_show, html=args.html)
