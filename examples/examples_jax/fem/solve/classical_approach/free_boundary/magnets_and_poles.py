"""Seven magnets and eight pole pieces in the whole plane, CG-FEM Q2, CG + MG.

A row of permanent magnets alternating with iron pole pieces, in vacuum. The
2D magnetostatic potential solves, on the whole plane,

    -div(nu grad A) = -div(M),      nu = 1 / mu_r,

with ``mu_r = 2000`` in the pole pieces, ``1.01`` in the magnets, ``1`` in the
vacuum, and ``M = s_i Bc_i e_y`` in magnet ``i``, the sign ``s_i`` alternating
from one magnet to the next (the model and the values of
``solve_2d_magneto_static_mMpP.py``, its DG version on a box with ``A = 0``).
Weak form: ``int nu grad A . grad v = int M . grad v``, the jump ``[[M.n]]`` of
the DG flux being part of it.

The vacuum is unbounded. As in the free-boundary Grad-Shafranov examples, it
is not truncated: the domain is a disk around the row, and on its circle the
exterior is replaced by its exact Dirichlet-to-Neumann map
(:class:`LaplaceCircleFarField`, Green kernel ``1 / (pi |x - y|^2)``). That
map ignores constants; the constant is the one of ``A -> 0`` at infinity,
i.e. a zero mean on the circle (:class:`ZeroMeanCircleFarField`). The result
does not depend on the radius of the disk: no truncation (an ellipse with
``A = 0``) whose parameters would have to be tuned.

The problem is linear and symmetric positive definite: it is solved by
``LinearKrylov``, CG preconditioned by one V-cycle of a geometric multigrid, on
a gmsh mesh refined 1-to-4 ``N_LEVELS - 1`` times. The ``mu_r = 2000`` of the poles makes an
unpreconditioned Krylov take thousands of iterations (7 342 measured).

The script:

a) meshes the disk (gmsh: the 15 pieces are named regions, read by
   ``per_region``);
b) solves one problem (``Bc = 1``, ``mu_r = 1.01`` in every magnet) and
   evaluates ``B = curl A`` above the row;
c) solves 100 problems with random ``Bc_i`` and ``mu_r`` per magnet, the ranges
   of ``solve_2d_magneto_static_mMpP.py``, in one ``scimba.vmap``; the multigrid
   of the nominal problem preconditions every member (the operators differ
   only by ``mu_r`` in the magnets, 1.005 to 1.05), the operator is each
   member's own, and each member's final residual is reported.

then plots everything: the finest mesh, ``A``, ``B_x`` and ``B_y``, the 100
profiles of ``B_y`` above the row. Needs the optional ``mesh`` extra (gmsh). Saves
``magnets_and_poles_*.png`` next to this file.
"""

# %%
import copy
import time
from pathlib import Path

import jax
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.patches import Rectangle
from matplotlib.tri import Triangulation

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.basis.dof_map import UnstructuredLagrangeDofMap
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.unstructured_mesh import UnstructuredMesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers import LinearKrylov
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.smoothers import DampedJacobiSmoother
from scimba_jax.linear_approximation.transfer.hierarchy import build_hierarchy_nested
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.mapping.macro_mesh import ExactCircle, macro_mesh_from_regions
from scimba_jax.mapping.mesh_hierarchy import mesh_hierarchy
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.abstract_weak_form import AbstractWeakForm
from scimba_jax.physical_models.weak_boundary_conditions import LaplaceCircleFarField

jax.config.update("jax_enable_x64", True)

_HERE = Path(__file__).resolve().parent
ORDER = 2

# The pieces, left to right: Polar1, Magnet1, Polar2, ..., Magnet7, Polar8.
POLES_X = [(0.4 + 0.3 * k, 0.5 + 0.3 * k) for k in range(8)]
MAGNETS_X = [(0.5 + 0.3 * k, 0.7 + 0.3 * k) for k in range(7)]
POLES_Y, MAGNETS_Y = (0.2, 0.7), (0.3, 0.6)
POLES = [f"Polar{k + 1}" for k in range(8)]
MAGNETS = [f"Magnet{k + 1}" for k in range(7)]
MU_POLE = 2000.0
MU_MAGNET = 1.01
BC = 1.0
SIGNS = [(-1.0) ** k for k in range(7)]  # +, -, +, ... as in the mMpP script

CIRCLE = ExactCircle(1.5, 0.45, 1.6)  # the far-field disk, around the row

# Coarsest mesh: two cells across a pole, quickly coarser away (the far field
# is exact whatever the cells near the circle); refined N_LEVELS - 1 times
# (the finest has eight cells across a pole).
H_PIECES, GROWTH, H_FAR = 0.05, 0.5, 0.5
ROW = (0.4, 2.6, 0.2, 0.7)  # x_min, x_max, y_min, y_max of the pieces
N_LEVELS = 3

TOL, MAX_ITER_LINEAR = 1e-12, 200  # CG tolerance and cap
N_BATCH = 100
PROFILE_Y = 0.8  # a line 0.1 above the pole pieces


def mesh_size(x, y):
    dx = max(ROW[0] - x, 0.0, x - ROW[1])
    dy = max(ROW[2] - y, 0.0, y - ROW[3])
    return min(H_FAR, H_PIECES + GROWTH * float(np.hypot(dx, dy)))


def rectangle(xs, ys):
    return np.array([[xs[0], ys[0]], [xs[1], ys[0]], [xs[1], ys[1]], [xs[0], ys[1]]])


# %% The physics
class MagnetsAndPoles(AbstractWeakForm):
    """``int nu grad A . grad v = int M . grad v``, both read per region.

    Args:
        bc: ``Bc`` of each magnet, ``(7,)``.
        mu_magnet: ``mu_r`` of each magnet, ``(7,)``.
    """

    def __init__(self, bc, mu_magnet):
        super().__init__(dim=2)
        self.nu = {name: 1.0 / MU_POLE for name in POLES}
        self.nu.update({name: 1.0 / mu_magnet[k] for k, name in enumerate(MAGNETS)})
        self.magnetization = {name: SIGNS[k] * bc[k] for k, name in enumerate(MAGNETS)}

    def bilinear_form(self, u, v):
        nu = self.per_region(self.nu, default=1.0)
        return nu * u.gradient("x").dot(v.gradient("x"))

    def linear_form(self, v):
        m_y = self.per_region(self.magnetization, default=0.0)
        return m_y * v.gradient("x").component(1)


class ZeroMeanCircleFarField(LaplaceCircleFarField):
    """The circle's far field, with the constant of ``u -> 0`` at infinity.

    Outside a circle, a harmonic ``u`` with no net source and ``u -> 0`` at
    infinity has zero mean on the circle. The Dirichlet-to-Neumann map leaves
    the mean free; ``kappa (int u)(int v)`` fixes it and vanishes at the
    solution. It is written in the terms of a nonlocal condition: the constant
    kernel ``-kappa`` gives ``kappa (int u)(int v) - kappa L int u v``, the
    local term ``kappa L u v`` removes the second part.

    Args:
        length: Length of the circle (its discrete length).
        radius: Its radius, for the scale of ``kappa``.
    """

    def __init__(self, length: float, radius: float):
        super().__init__()
        self.length = length
        self.kappa = 1.0 / (np.pi * radius**2)

    def bilinear_form(self, u, v):
        return (self.kappa * self.length) * u * v

    def kernel(self, x, y):
        return super().kernel(x, y) - self.kappa


def build_model(condition, bc, mu_magnet):
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form("main", MagnetsAndPoles(bc, mu_magnet))
    model.add_boundary_condition("outer", condition)
    return model


# %% a) The mesh: a gmsh coarsest level, refined 1-to-4
class Domain:
    """The nested meshes of the disk, its FE spaces and schemes per level.

    Args:
        outer: The outer boundary, the far-field circle.
    """

    def __init__(self, outer):
        pieces = [rectangle(xs, POLES_Y) for xs in POLES_X]
        pieces += [rectangle(xs, MAGNETS_Y) for xs in MAGNETS_X]
        macro, region = macro_mesh_from_regions(
            outer, pieces, order=ORDER, mesh_size=mesh_size
        )
        self.hierarchy = mesh_hierarchy(macro, n_levels=N_LEVELS)
        # A fine cell lies in the region of its parent.
        self.regions = [region]
        for parent_of in self.hierarchy.parents:
            self.regions.append(self.regions[-1][parent_of])
        self._schemes = {}

    def scheme(self, level_macro):
        """The nominal problem's scheme on one level (built once)."""
        key = id(level_macro)
        if key not in self._schemes:
            k = next(i for i, m in enumerate(self.hierarchy.levels) if m is level_macro)
            mesh = UnstructuredMesh.from_macro_mesh(
                level_macro, UnitSquareTensorized(dim=2, order=4)
            )
            faces = mesh.label_boundary("outer", lambda x: np.ones(len(x), dtype=bool))
            for j, name in enumerate(POLES + MAGNETS, start=1):
                mesh.label_cells(name, np.flatnonzero(self.regions[k] == j))
            weights = scimba.vmap(mesh._local_weights_points_interface)(
                scimba.xp.asarray(faces)
            )[0]
            condition = ZeroMeanCircleFarField(float(scimba.xp.sum(weights)), CIRCLE.r)
            variables = lagrange_space(mesh, ORDER, dof_map=UnstructuredLagrangeDofMap)
            model = build_model(
                condition, scimba.xp.full(7, BC), scimba.xp.full(7, MU_MAGNET)
            )
            self._schemes[key] = (EllipticFEscheme(model, variables), condition)
        return self._schemes[key][0]

    @property
    def finest(self):
        return self.scheme(self.hierarchy.levels[-1])

    @property
    def condition(self):
        self.finest
        return self._schemes[id(self.hierarchy.levels[-1])][1]

    def multigrid(self):
        """V-cycle on every level, damped Jacobi, Galerkin coarse operators."""
        levels = build_hierarchy_nested(self.scheme, self.hierarchy)
        return MG(levels, DampedJacobiSmoother(2.0 / 3.0), nu_pre=2, nu_post=2)


print(f"meshing (gmsh, then {N_LEVELS - 1} refinements) ...", flush=True)
t0 = time.perf_counter()
domain = Domain(CIRCLE)
cells = [len(r) for r in domain.regions]
print(
    f"mesh: {time.perf_counter() - t0:.1f} s, cells per level (coarse to fine) {cells}"
)


# %% b) One problem, CG + MG
def solver(multigrid):
    """One linear solve: CG preconditioned by one V-cycle."""
    return LinearKrylov(
        tol=TOL,
        cg_solver="lax",
        preconditioner=multigrid,
        max_iter_linear=MAX_ITER_LINEAR,
    )


def induction(variables, dofs, points):
    """``B = curl A = (dA/dy, -dA/dx)`` at the points."""

    def potential(point):
        return VariablesFE._classical_local_evaluate_pure(variables, dofs, point)[0]

    grad = scimba.vmap(scimba.grad(potential))(points)
    return scimba.xp.stack([grad[:, 1], -grad[:, 0]], axis=-1)


print("multigrid setup ...", flush=True)
t0 = time.perf_counter()
multigrid = domain.multigrid()
print(f"multigrid setup: {time.perf_counter() - t0:.1f} s")
print("one problem, CG + MG ...", flush=True)
scheme, condition = domain.finest, domain.condition
variables = scheme.variables
t0 = time.perf_counter()
dofs, report = EllipticFEscheme.solve_pure(scheme, solver=solver(multigrid))
dofs = scimba.block_until_ready(dofs)
print(
    f"one problem: {dofs.shape[0]} DOFs, CG + MG {int(report.n_linear)} "
    f"iterations, ||F|| {float(report.residual):.1e}, "
    f"{time.perf_counter() - t0:.1f} s (compilation included)"
)
line = scimba.xp.stack(
    [scimba.xp.linspace(0.2, 2.8, 261), scimba.xp.full(261, PROFILE_Y)], axis=-1
)
b_line = np.asarray(induction(variables, dofs, line))
# B on a grid of the plotted window, at the points inside the disk, by packets
# (each point is located among all the cells: all at once does not fit).
grid_x, grid_y = np.meshgrid(np.linspace(-0.1, 3.1, 241), np.linspace(-0.6, 1.5, 161))
grid = np.stack([grid_x.ravel(), grid_y.ravel()], axis=-1)
inside = np.hypot(grid[:, 0] - CIRCLE.cx, grid[:, 1] - CIRCLE.cy) < 0.999 * CIRCLE.r
b_grid = np.full((len(grid), 2), np.nan)
b_grid[inside] = np.asarray(
    scimba.lax.map(
        lambda point: induction(variables, dofs, point[None])[0],
        scimba.xp.asarray(grid[inside]),
        batch_size=512,
    )
)
b_grid = b_grid.reshape(*grid_x.shape, 2)


# %% c) 100 problems in one vmap, the nominal multigrid shared
rng = np.random.default_rng(0)
bc_batch = scimba.xp.asarray(rng.uniform(0.4, 1.04, size=(N_BATCH, 7)))
mu_batch = scimba.xp.asarray(rng.uniform(1.005, 1.05, size=(N_BATCH, 7)))


@scimba.jit
def solve_batch(scheme, multigrid, bc_batch, mu_batch):
    """Each member's operator (copy.copy + its model), one shared multigrid."""

    def one(bc, mu_magnet):
        seen = copy.copy(scheme)
        seen.pde = build_model(condition, bc, mu_magnet)
        return EllipticFEscheme.solve_pure(seen, solver=solver(multigrid))

    return scimba.vmap(one)(bc_batch, mu_batch)


print(f"{N_BATCH} problems in one vmap ...", flush=True)
for run in ("first (compilation included)", "second"):
    t0 = time.perf_counter()
    dofs_batch, report = scimba.block_until_ready(
        solve_batch(scheme, multigrid, bc_batch, mu_batch)
    )
    print(
        f"{N_BATCH} problems in one vmap, {run}: {time.perf_counter() - t0:.1f} s, "
        f"CG iterations {int(scimba.xp.min(report.n_linear))}-"
        f"{int(scimba.xp.max(report.n_linear))}, worst ||F|| "
        f"{float(scimba.xp.max(report.residual)):.1e}, all converged "
        f"{bool(scimba.xp.all(report.converged))}"
    )
b_batch = np.asarray(scimba.vmap(lambda d: induction(variables, d, line))(dofs_batch))


# %% The figures, once everything is computed
print("figures ...", flush=True)
corner_ids = [0, ORDER, (ORDER + 1) ** 2 - 1, ORDER * (ORDER + 1)]
colors = np.array(
    [(0.95, 0.95, 0.95, 1.0)]
    + [(0.55, 0.65, 0.8, 1.0)] * len(POLES)
    + [(0.9, 0.6, 0.5, 1.0)] * len(MAGNETS)
)
macro, region = domain.hierarchy.levels[-1], domain.regions[-1]
quads = np.asarray(macro.nodes)[np.asarray(macro.cells)[:, corner_ids]]
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for ax, limits in zip(axes, [(-0.2, 3.2, -1.3, 2.2), (0.3, 1.5, 0.1, 0.8)]):
    ax.add_collection(
        PolyCollection(quads, facecolors=colors[region], edgecolors="k", linewidths=0.1)
    )
    ax.set_xlim(limits[0], limits[1])
    ax.set_ylim(limits[2], limits[3])
    ax.set_aspect("equal")
axes[0].set_title(f"far-field disk: {len(region)} cells (finest level)")
axes[1].set_title("zoom: pole pieces (blue), magnets (red)")
fig.tight_layout()
fig.savefig(_HERE / "magnets_and_poles_mesh.png", dpi=130)


def draw_pieces(ax):
    for xs in POLES_X:
        ax.add_patch(Rectangle((xs[0], POLES_Y[0]), 0.1, 0.5, fill=False, lw=0.8))
    for xs in MAGNETS_X:
        ax.add_patch(Rectangle((xs[0], MAGNETS_Y[0]), 0.2, 0.3, fill=False, lw=0.8))


nodes = np.asarray(variables.boundary_dof_positions(np.arange(dofs.shape[0])))
triangulation = Triangulation(nodes[:, 0], nodes[:, 1])
values = np.asarray(dofs[:, 0])
x = np.asarray(line[:, 0])
fig, axes = plt.subplots(1, 3, figsize=(20, 5))
tc = axes[0].tricontourf(triangulation, values, 40)
axes[0].tricontour(triangulation, values, 40, colors="k", linewidths=0.3)
fig.colorbar(tc, ax=axes[0])
axes[0].set_title("A")
for ax, k, name in ((axes[1], 0, "B_x = dA/dy"), (axes[2], 1, "B_y = -dA/dx")):
    bound = np.nanmax(np.abs(b_grid[..., k]))
    im = ax.pcolormesh(
        grid_x, grid_y, b_grid[..., k], cmap="RdBu_r", vmin=-bound, vmax=bound
    )
    fig.colorbar(im, ax=ax)
    ax.set_title(name)
for ax in axes:
    draw_pieces(ax)
    ax.set_xlim(-0.1, 3.1)
    ax.set_ylim(-0.6, 1.5)
    ax.set_aspect("equal")
fig.tight_layout()
fig.savefig(_HERE / "magnets_and_poles_solution.png", dpi=130)

fig, ax = plt.subplots(figsize=(9, 4))
for profile in b_batch:
    ax.plot(x, profile[:, 1], lw=0.8)
ax.set_title(f"B_y on y = {PROFILE_Y}, {N_BATCH} random (Bc, mu_r) per magnet")
ax.set_xlabel("x")
fig.tight_layout()
fig.savefig(_HERE / "magnets_and_poles_batch.png", dpi=130)
plt.show()
