"""Plots for Galerkin (CG-FEM / DG) solutions.

Everything goes through ``scheme.local_variables(cell, dofs)``, so FEM and DG
share the code. Use :func:`sample_solution` for triangulated plots on a
non-convex domain.
"""

from typing import Any, Callable

import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.general_bases import basis_values
from scimba_jax.linear_approximation.meshes.mesh import Mesh


def evaluate_on_points(scheme: Any, points: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """Evaluate a Galerkin solution at arbitrary physical points.

    Args:
        scheme: A Galerkin scheme (CG-FEM or DG) carrying a solution.
        points: Physical points, shape ``(n_points, dim)``.

    Returns:
        Values, shape ``(n_points, out_dim)``.
    """
    dofsl = scheme.variables.dofsl
    _, flat_idx = scheme.variables.mesh.find_cell_index(points)
    flat_idx = scimba.xp.asarray(flat_idx).reshape(-1)

    def at(cell_idx, x):
        return scheme.local_variables(cell_idx, dofsl)(scheme, x)

    return scimba.vmap(at)(flat_idx, points)


def sample_solution(
    scheme: Any, n_side: int = 8
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Points, values and triangles on a reference grid of every cell.

    Triangles stay within a cell, so they never cross the domain boundary.

    Args:
        scheme: A Galerkin scheme (CG-FEM or DG) carrying a solution.
        n_side: Samples per direction of the reference grid, per cell.

    Returns:
        ``(points, triangles, values)``.
    """
    mesh = scheme.variables.mesh
    grid = scimba.xp.stack(
        scimba.xp.meshgrid(
            scimba.xp.linspace(0.0, 1.0, n_side),
            scimba.xp.linspace(0.0, 1.0, n_side),
            indexing="ij",
        ),
        axis=-1,
    ).reshape(-1, 2)
    dofs = scheme.variables.dofsl
    # FEM gathers through a connectivity table, DG stores one block per cell.
    connectivity = getattr(scheme.variables, "connectivity", None)

    def one_cell(cell):
        # Cartesian `Mesh`: logical points, the mapping is still to apply.
        points = mesh._unit_hypercube_to_cell(cell, grid)
        if isinstance(mesh, Mesh) and not mesh.is_identity_mapping:
            points = mesh.mapping.local_mapping(points)
        theta = dofs[cell] if connectivity is None else dofs[connectivity[cell]]

        def at(x_hat, x):
            phi = basis_values(scheme.variables.trial_basis, cell, x, x_hat)[0]
            return scimba.xp.einsum("iv,iv->v", theta, phi)

        values = scimba.vmap(at)(grid, points)
        return points, values[:, 0]

    # Jitted: an eager vmap holds one full-batch buffer per primitive.
    points, values = scimba.jit(scimba.vmap(one_cell))(
        scimba.xp.arange(mesh.n_cells_total)
    )

    # Triangles of one cell's (n_side x n_side) grid, then repeated per cell.
    corner = np.arange(n_side - 1)
    i, j = np.meshgrid(corner, corner, indexing="ij")
    bottom_left = (i * n_side + j).ravel()
    local = np.concatenate(
        [
            np.stack([bottom_left, bottom_left + n_side, bottom_left + 1], axis=1),
            np.stack(
                [bottom_left + n_side, bottom_left + n_side + 1, bottom_left + 1],
                axis=1,
            ),
        ]
    )
    offsets = (np.arange(mesh.n_cells_total) * n_side**2)[:, None, None]
    triangles = (local[None, :, :] + offsets).reshape(-1, 3)

    return (
        np.asarray(points).reshape(-1, 2),
        triangles,
        np.asarray(values).reshape(-1),
    )


def plot_solution_2d(
    scheme: Any,
    u_exact_fn: Callable | None = None,
    n_plot: int = 80,
    title: str | None = None,
    bounds: tuple[float, float, float, float] = (0.0, 1.0, 0.0, 1.0),
    component: int = 0,
    show: bool = True,
):
    """Draw a 2D Galerkin solution, and its error when the exact one is known.

    Args:
        scheme: A Galerkin scheme (CG-FEM or DG) carrying a solution.
        u_exact_fn: Exact solution ``x -> (out_dim,)``. When given, the exact
            field and the pointwise error are drawn alongside.
        n_plot: Samples per direction.
        title: Figure title.
        bounds: ``(xmin, xmax, ymin, ymax)`` of the sampled window.
        component: Which component to draw for a vector-valued solution.
        show: Call ``plt.show()``. Pass False to compose several figures.

    Returns:
        The matplotlib figure.
    """
    import matplotlib.pyplot as plt

    xmin, xmax, ymin, ymax = bounds
    # Strictly inside: on a DG field a face point has two values.
    eps = 1e-6
    xs = np.linspace(xmin + eps, xmax - eps, n_plot)
    ys = np.linspace(ymin + eps, ymax - eps, n_plot)
    XX, YY = np.meshgrid(xs, ys)
    pts = scimba.xp.asarray(np.stack([XX.ravel(), YY.ravel()], axis=-1))

    UH = np.asarray(evaluate_on_points(scheme, pts)[:, component]).reshape(
        n_plot, n_plot
    )

    n_panels = 1 if u_exact_fn is None else 3
    fig, ax = plt.subplots(1, n_panels, figsize=(4.7 * n_panels, 4))
    ax = np.atleast_1d(ax)
    if title:
        fig.suptitle(title)

    if u_exact_fn is None:
        im = ax[0].pcolormesh(XX, YY, UH, shading="auto")
        ax[0].set_title("$u_h$")
        plt.colorbar(im, ax=ax[0])
    else:
        UEX = np.asarray(scimba.vmap(u_exact_fn)(pts)[:, component]).reshape(
            n_plot, n_plot
        )
        vmin, vmax = min(UH.min(), UEX.min()), max(UH.max(), UEX.max())
        im0 = ax[0].pcolormesh(XX, YY, UH, shading="auto", vmin=vmin, vmax=vmax)
        ax[0].set_title("Numerical solution $u_h$")
        plt.colorbar(im0, ax=ax[0])
        im1 = ax[1].pcolormesh(XX, YY, UEX, shading="auto", vmin=vmin, vmax=vmax)
        ax[1].set_title("Exact solution $u$")
        plt.colorbar(im1, ax=ax[1])
        im2 = ax[2].pcolormesh(XX, YY, np.abs(UH - UEX), shading="auto", cmap="hot_r")
        ax[2].set_title("Pointwise error $|u_h - u|$")
        plt.colorbar(im2, ax=ax[2])

    for a in ax:
        a.set_aspect("equal")
        a.set_xlabel("x")
        a.set_ylabel("y")

    plt.tight_layout()
    if show:
        plt.show()
    return fig


def plot_boundary_profiles(
    scheme: Any,
    u_exact_fn: Callable | None = None,
    n_plot: int = 200,
    y_slices: tuple[float, ...] = (0.05, 0.35, 0.65, 0.95),
    title: str | None = None,
    component: int = 0,
    show: bool = True,
):
    """Draw ``u_h`` along horizontal slices, to see the boundary conditions.

    Args:
        scheme: A Galerkin scheme carrying a solution.
        u_exact_fn: Exact solution, drawn dashed for comparison.
        n_plot: Samples along x.
        y_slices: Heights at which to cut.
        title: Axes title.
        component: Which component to draw.
        show: Call ``plt.show()``.

    Returns:
        The matplotlib figure.
    """
    import matplotlib.pyplot as plt

    eps = 1e-6
    xs = np.linspace(eps, 1.0 - eps, n_plot)
    fig, ax = plt.subplots(figsize=(6, 4))

    for y in y_slices:
        pts = scimba.xp.asarray(np.stack([xs, np.full_like(xs, y)], axis=-1))
        vals = np.asarray(evaluate_on_points(scheme, pts)[:, component])
        ax.plot(xs, vals, label=f"$u_h(x,\\ y={y:g})$", lw=1.6)

    if u_exact_fn is not None:
        pts = scimba.xp.asarray(np.stack([xs, np.full_like(xs, y_slices[0])], axis=-1))
        ax.plot(
            xs,
            np.asarray(scimba.vmap(u_exact_fn)(pts)[:, component]),
            "k--",
            lw=1.2,
            label="exact",
        )

    ax.set_xlabel("x")
    ax.set_ylabel("u")
    if title:
        ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    if show:
        plt.show()
    return fig


@scimba.jit
def flow_fields(velocity: Any, pressure: Any, points: scimba.xp.ndarray) -> tuple:
    """Velocity, vorticity (curl of the expansion) and pressure of a Galerkin flow.

    Args:
        velocity: The velocity variables, their ``dofsl`` set.
        pressure: The pressure variables, their ``dofsl`` set.
        points: ``(n, 2)`` evaluation points.

    Returns:
        ``(u, omega, p)`` of shapes ``(n, 2)``, ``(n,)``, ``(n,)``.
    """

    def u_at(x):
        return type(velocity)._classical_evaluate_pure(velocity, x)

    def along(axis):
        tangent = scimba.at(scimba.xp.zeros_like(points))[:, axis].set(1.0)
        return scimba.jvp(u_at, (points,), (tangent,))

    u, du_dx = along(0)
    _, du_dy = along(1)
    p = type(pressure)._classical_evaluate_pure(pressure, points)[:, 0]
    return u, du_dx[:, 1] - du_dy[:, 0], p


def flow_grid_2d(
    velocity: Any,
    pressure: Any,
    bounds: tuple[float, float, float, float] = (0.0, 1.0, 0.0, 1.0),
    n_plot: int = 160,
    inside: Callable | None = None,
) -> dict[str, np.ndarray]:
    """A 2D flow sampled on a Cartesian grid, its vorticity the exact curl.

    Args:
        velocity: The velocity variables, their ``dofsl`` set.
        pressure: The pressure variables, their ``dofsl`` set.
        bounds: ``(xmin, xmax, ymin, ymax)`` of the sampled window.
        n_plot: Samples along the longer side.
        inside: ``(X, Y) -> bool`` array, False where the window leaves the
            domain (an obstacle); those samples are masked.

    Returns:
        ``X``, ``Y`` and the masked arrays ``u``, ``v``, ``speed``,
        ``vorticity``, ``pressure``, all ``(ny, nx)``.
    """
    xmin, xmax, ymin, ymax = bounds
    ratio = (ymax - ymin) / (xmax - xmin)
    nx = n_plot if ratio <= 1.0 else max(int(n_plot / ratio), 2)
    ny = max(int(nx * ratio), 2)
    # Strictly inside: on a DG field a face point has two values.
    eps = 1e-6
    xs = np.linspace(xmin + eps, xmax - eps, nx)
    ys = np.linspace(ymin + eps, ymax - eps, ny)
    X, Y = np.meshgrid(xs, ys)
    points = scimba.xp.asarray(np.stack([X.ravel(), Y.ravel()], axis=-1))
    u, omega, p = (np.asarray(a) for a in flow_fields(velocity, pressure, points))
    mask = np.zeros(X.shape, bool) if inside is None else ~np.asarray(inside(X, Y))

    def grid(values):
        return np.ma.masked_array(values.reshape(ny, nx), mask)

    out = dict(u=grid(u[:, 0]), v=grid(u[:, 1]), vorticity=grid(omega))
    out["speed"] = np.ma.sqrt(out["u"] ** 2 + out["v"] ** 2)
    return dict(X=X, Y=Y, **out, pressure=grid(p))


def plot_flow_snapshots_2d(
    grids: list[dict],
    titles: list[str],
    field: str = "vorticity",
    n_columns: int = 2,
    percentile: float = 95.0,
    show: bool = True,
):
    """One scalar field of a flow at several times, one common colour scale.

    Args:
        grids: One :func:`flow_grid_2d` per time.
        titles: One title per time.
        field: ``"vorticity"``, ``"speed"`` or ``"pressure"``.
        n_columns: Panels per row.
        percentile: Where the symmetric colour scale of the vorticity is cut
            (the shear layer of an obstacle, ten times its wake, saturates);
            99 for the pressure.
        show: Call ``plt.show()``.

    Returns:
        ``(fig, axes)``.
    """
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    values = np.concatenate([g[field].compressed() for g in grids])
    if field == "speed":
        low, high = 0.0, MaxNLocator(8).tick_values(0.0, values.max())[-1]
    else:
        cut = percentile if field == "vorticity" else 99.0
        limit = np.percentile(np.abs(values), cut)
        high = MaxNLocator(4).tick_values(0.0, limit)[-1]  # a round number
        low = -high
    cmap = "viridis" if field == "speed" else "RdBu_r"
    X, Y = grids[0]["X"], grids[0]["Y"]
    ratio = (Y.max() - Y.min()) / (X.max() - X.min())
    n_rows = -(-len(grids) // n_columns)
    width = 6.2
    fig, axes = plt.subplots(
        n_rows,
        n_columns,
        figsize=(n_columns * width + 1.2, n_rows * (width * ratio + 0.45) + 0.3),
        squeeze=False,
        sharex=True,
        sharey=True,
        layout="constrained",
    )
    levels = np.linspace(low, high, 41)
    for ax in axes.ravel()[len(grids) :]:
        ax.set_axis_off()
    for ax, grid, title in zip(axes.ravel(), grids, titles):
        extend = "neither" if field == "speed" else "both"
        filled = ax.contourf(X, Y, grid[field], levels=levels, cmap=cmap, extend=extend)
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=11)
    for ax in axes[-1]:
        ax.set_xlabel("x")
    for ax in axes[:, 0]:
        ax.set_ylabel("y")
    label = {"vorticity": "vorticity  ∂v/∂x − ∂u/∂y", "speed": "|u|", "pressure": "p"}
    fig.colorbar(
        filled,
        ax=axes,
        label=label[field],
        ticks=np.linspace(low, high, 9),
        format="%.3g",
        aspect=35,
        pad=0.01,
    )
    if show:
        plt.show()
    return fig, axes


def plot_flow_2d(
    velocity: Any,
    pressure: Any,
    bounds: tuple[float, float, float, float] = (0.0, 1.0, 0.0, 1.0),
    n_plot: int = 160,
    inside: Callable | None = None,
    title: str | None = None,
    n_extra: int = 0,
    vertical: bool = False,
    show: bool = True,
):
    """Draw a 2D flow the way the PINN examples do: streamlines, vorticity, pressure.

    The Galerkin counterpart of the figure of
    ``pinns/.../navier_stokes_2d_lid_driven.py``, for CG-FEM and DG alike:
    streamlines coloured by the speed, the vorticity ``dv/dx - du/dy`` (the
    exact curl of the discrete field, not a finite difference of samples),
    and the pressure.

    Args:
        velocity: The velocity variables, their ``dofsl`` set.
        pressure: The pressure variables, their ``dofsl`` set.
        bounds: ``(xmin, xmax, ymin, ymax)`` of the sampled window.
        n_plot: Samples along the longer side.
        inside: ``(X, Y) -> bool`` array, False where the window leaves the
            domain (an obstacle); those samples are masked.
        title: Figure title.
        n_extra: Empty axes appended after the three panels, for the caller
            (a comparison to reference data, say).
        vertical: Stack the panels (for an elongated domain, a channel).
        show: Call ``plt.show()``.

    Returns:
        ``(fig, axes)``.
    """
    import matplotlib.pyplot as plt

    xmin, xmax, ymin, ymax = bounds
    ratio = (ymax - ymin) / (xmax - xmin)
    flow = flow_grid_2d(velocity, pressure, bounds, n_plot, inside)
    X, Y, U, V = flow["X"], flow["Y"], flow["u"], flow["v"]
    OMEGA, P, speed = flow["vorticity"], flow["pressure"], flow["speed"]

    n_panels = 3 + n_extra
    if vertical:
        width = 11.0
        fig, axes = plt.subplots(
            n_panels, 1, figsize=(width, n_panels * (width * ratio + 0.9))
        )
    else:
        fig, axes = plt.subplots(1, n_panels, figsize=(5.3 * n_panels, 4.6))
    axes = np.atleast_1d(axes)
    if title:
        fig.suptitle(title, fontsize=13)

    ax = axes[0]
    lines = ax.streamplot(
        X, Y, U.filled(np.nan), V.filled(np.nan), color=speed.filled(np.nan),
        cmap="RdBu_r", density=2, linewidth=0.8,
    )  # fmt: skip
    fig.colorbar(lines.lines, ax=ax, label="|u|")
    ax.set_title("Streamlines")

    # Levels clipped by percentiles (singular corners of a lid-driven cavity).
    ax = axes[1]
    limit = np.percentile(np.abs(OMEGA.compressed()), 95)
    levels = np.linspace(-limit, limit, 40)
    filled = ax.contourf(X, Y, OMEGA, levels=levels, cmap="RdBu_r", extend="both")
    ax.contour(X, Y, OMEGA, levels=levels[::4], colors="k", linewidths=0.4)
    fig.colorbar(filled, ax=ax, label="ω")
    ax.set_title("Vorticity  ω = ∂v/∂x − ∂u/∂y")

    ax = axes[2]
    low, high = np.percentile(P.compressed(), [2, 98])
    levels = np.linspace(low, high, 40)
    filled = ax.contourf(X, Y, P, levels=levels, cmap="RdBu_r", extend="both")
    ax.contour(X, Y, P, levels=levels[::2], colors="k", linewidths=0.4)
    fig.colorbar(filled, ax=ax, label="p")
    ax.set_title("Pressure p")

    for ax in axes[:3]:
        ax.set_aspect("equal")
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
    plt.tight_layout()
    if show:
        plt.show()
    return fig, axes
