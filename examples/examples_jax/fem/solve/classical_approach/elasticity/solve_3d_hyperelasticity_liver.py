"""3D hyperelasticity (neo-Hookean) of a liver, CG-FEM on hexahedra.

A liver given as a closed triangulated surface (``liver/liver.obj``, MeshLab
OBJ, millimetres) is filled with tetrahedra by Gmsh and each tetrahedron is
split into four hexahedra (``gmsh_hex_from_surface``). The liver is held
(``u = 0``) on a disc of its lower face, where the large vessels enter, and
pushed by a Gaussian surface force of given resultant. The material is
compressible neo-Hookean (``NeoHookean``, ``HyperelasticWeakForm``):

    W(F) = mu/2 (|F|^2 - 3 - 2 ln J) + lam/2 (ln J)^2,   F = I + grad u,

and the load is dead (per reference area, along a fixed direction):

    t(x) = s F_total d g(x) / int_S g,   g(x) = exp(-|x - x0|^2 / (2 sigma^2)),

``s`` the load factor (0 to 1), ``d`` a unit direction, ``S`` the loaded
faces (within ``4 sigma`` of ``x0``), so the resultant is ``s F_total d``.
``int_S g`` is read off the scheme's own load vector (the residual at rest
summed over the DOFs is minus the resultant); ``--check`` checks the
resultant of the applied traction the same way (one more residual).
Gravity ``rho g`` is an option (off by default).

LOAD AND SUPPORT (placeholders, to be set by the user): the constants of the
block "Inputs" below, or the command-line options. ``x0`` defaults to the
surface point highest along ``--up``, ``d`` to the inward normal there, and
the held disc to the centre of the lower face: the area-weighted centroid of
the input triangles facing down (``n . up < -cos 45 deg``), brought back on
those triangles, radius ``--fix-radius``.

Geometry: ``--geometry 2`` asks Gmsh for quadratic tetrahedra (edge nodes on
the surface, validity kept by its high-order optimisation) and splits them
through their maps, so the hexahedra have curved boundary faces
(``curve_split``); ``--geometry 1`` gives the straight split, whose boundary
is the polyhedron of the tetrahedra (the README has the distances to the
input surface for both).

Solver (user API): load steps by ``natural_continuation`` (the load factor is
a leaf of the model, one compiled solve for all the steps), each a
``NewtonKrylov`` (FGMRES) preconditioned by a multigrid set up on each Newton
Jacobian (``per_solve``): P1 on the tetrahedra the hexahedra come from as the
coarse level, its operator the Galerkin product of the fine element matrices
(``simplex_galerkin_hierarchy``), a dense LU; for Q2 a Q1 level on the same
cells sits between them (``NestedDegreeTransfer``).

Outputs (``--out``, default ``liver_out``): ``liver.vtu`` (hexahedra by their
corners, the displacement, ``|u|`` and the labelled regions at every node; to
rotate in ParaView), ``liver.npz``, ``liver_views.png`` (six views, at rest
with the regions, and deformed with ``|u|`` over the rest shape as a grey
wireframe; ``--overlay`` adds the input surface) and, when plotly is
installed, ``liver.html`` (interactive; default view: the deformed surface
coloured by ``|u|`` over the translucent rest shape; buttons for x2 / x5,
arrows, the rest coloured by ``|u|``, the set-up, and the input surface as an
overlay; ``|u|`` on hover). Units: mm, N, MPa (``N/mm^2``); ``E = 5 kPa`` is ``5e-3``.

Usage: ``python solve_3d_hyperelasticity_liver.py [--mesh-size 20] [--order 2]
[--geometry 2] [--force 0.15] [--sigma 15] [--centre x y z]
[--direction dx dy dz] [--fix-centre x y z] [--fix-radius 30] [--gravity]
[--young 5e-3] [--poisson 0.45] [--up z] [--overlay] [--check] [--no-plotly]
[--out liver_out]``.
"""

# %%
import argparse
import copy
import os
import time
from pathlib import Path

import matplotlib.pyplot as plt
import meshio
import numpy as np
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.basis.dof_map import (
    UnstructuredNodalDofMap,
    mesh_node_dofs,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.cell_maps import cell_quality
from scimba_jax.linear_approximation.meshes.gmsh_io import closest_points_on_surface
from scimba_jax.linear_approximation.meshes.gmsh_shapes import gmsh_hex_from_surface
from scimba_jax.linear_approximation.meshes.moved_mesh import moved_mesh
from scimba_jax.linear_approximation.meshes.unstructured_mesh import (
    boundary_cell_faces,
    cell_corners,
    face_lattice,
)
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers import NewtonKrylov, natural_continuation
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.preconditioners import per_solve
from scimba_jax.linear_approximation.solvers.smoothers import ChebyshevSmoother
from scimba_jax.linear_approximation.transfer.hierarchy import (
    build_hierarchy_nested,
    level_from_scheme,
)
from scimba_jax.linear_approximation.transfer.sparse import simplex_galerkin_hierarchy
from scimba_jax.mapping.mesh_hierarchy import MeshHierarchy, Refinement
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.hyperelasticity_weak_form import (  # noqa: E501
    HyperelasticWeakForm,
    NeoHookean,
)
from scimba_jax.physical_models.classical_weakform.linear_elasticity_weak_form import (  # noqa: E501
    lame_parameters,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet, Neumann
from scimba_jax.utils.functional_fields import ParametricField

xp = scimba.xp
HERE = Path(__file__).resolve().parent

# %% Inputs (placeholders: the load and the support are to be confirmed).
SURFACE = HERE / "liver" / "liver.obj"  # closed surface, millimetres
MESH_SIZE = 20.0  # mm, edge of the tetrahedra (hexahedra: half of it)
ORDER = 2  # Lagrange degree of the displacement (1 locks: see the README)
GEOMETRY = 2  # degree of the hexahedra: 2 curves their faces on the surface
YOUNG = 5.0e-3  # MPa (5 kPa), soft liver tissue
POISSON = 0.45  # near-incompressible: see the README on locking
UP = "z"  # the vertical axis of the OBJ file (sign: "+z" or "-z")
# Gaussian force: resultant F_TOTAL (N) along DIRECTION, centred at
# LOAD_CENTRE (mm) with width SIGMA (mm). None: the highest surface point and
# the inward normal there.
F_TOTAL = 0.15
SIGMA = 15.0
LOAD_CENTRE = None
DIRECTION = None
# Support u = 0 on the surface within FIX_RADIUS (mm) of FIX_CENTRE. None: the
# centre of the lower face (area-weighted centroid of the triangles facing
# down, n . up < -cos(LOWER_ANGLE), brought back on them).
FIX_CENTRE = None
FIX_RADIUS = 30.0
LOWER_ANGLE = 45.0  # degrees
# Gravity (off by default): density (kg/mm^3) and g (mm/s^2) give N/mm^3.
GRAVITY = False
DENSITY, G = 1.06e-6, 9.81e3


def parse():
    """Command-line options; their defaults are the constants above."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--surface", default=str(SURFACE))
    parser.add_argument("--mesh-size", type=float, default=MESH_SIZE)
    parser.add_argument("--order", type=int, default=ORDER, choices=(1, 2))
    parser.add_argument("--geometry", type=int, default=GEOMETRY, choices=(1, 2))
    parser.add_argument("--young", type=float, default=YOUNG)
    parser.add_argument("--poisson", type=float, default=POISSON)
    parser.add_argument("--up", default=UP)
    parser.add_argument("--force", type=float, default=F_TOTAL)
    parser.add_argument("--sigma", type=float, default=SIGMA)
    parser.add_argument("--centre", type=float, nargs=3, default=LOAD_CENTRE)
    parser.add_argument("--direction", type=float, nargs=3, default=DIRECTION)
    parser.add_argument("--fix-centre", type=float, nargs=3, default=FIX_CENTRE)
    parser.add_argument("--fix-radius", type=float, default=FIX_RADIUS)
    parser.add_argument("--gravity", action="store_true", default=GRAVITY)
    parser.add_argument("--overlay", action="store_true", help="input surface")
    parser.add_argument("--check", action="store_true", help="applied resultant")
    parser.add_argument("--no-plotly", action="store_true")
    parser.add_argument("--out", default="liver_out")
    return parser.parse_args()


ARGS = parse()
started_all = time.perf_counter()

# %% The surface, and the points the defaults are read off.
surface = meshio.read(ARGS.surface)
vertices, triangles = surface.points, surface.cells_dict["triangle"]
axis = "xyz".index(ARGS.up[-1])
up = np.eye(3)[axis] * (-1.0 if ARGS.up.startswith("-") else 1.0)
height = vertices @ up
if ARGS.centre is None:
    top = int(np.argmax(height))
    load_centre = vertices[top]
else:
    top, load_centre = None, np.asarray(ARGS.centre, dtype=float)
if ARGS.direction is not None:
    direction = np.asarray(ARGS.direction, dtype=float)
else:
    # inward normal at the load centre: minus the area-weighted normal of the
    # input triangles around the nearest vertex (outward by orientation)
    near = (
        top
        if top is not None
        else int(np.argmin(np.linalg.norm(vertices - load_centre, axis=1)))
    )
    around = triangles[(triangles == near).any(axis=1)]
    a, b, c = (vertices[around[:, k]] for k in range(3))
    direction = -np.cross(b - a, c - a).sum(axis=0)
direction = direction / np.linalg.norm(direction)
if ARGS.fix_centre is None:
    a, b, c = (vertices[triangles[:, k]] for k in range(3))
    normal = np.cross(b - a, c - a)  # outward, twice the area
    area = np.linalg.norm(normal, axis=1)
    lower = normal @ up < -np.cos(np.radians(LOWER_ANGLE)) * area
    weights = area[lower] / area[lower].sum()
    centroid = weights @ ((a + b + c)[lower] / 3.0)
    fix_centre = closest_points_on_surface(
        centroid[None], vertices, triangles[lower], candidates=64
    )[0][0]
else:
    fix_centre = np.asarray(ARGS.fix_centre, dtype=float)

# %% Mesh: tetrahedra in the surface, each split into four hexahedra.
started = time.perf_counter()
split = gmsh_hex_from_surface(
    vertices,
    triangles,
    ARGS.mesh_size,
    order=ARGS.geometry,
)
quadrature = max(ARGS.order, ARGS.geometry) + 1
mesh = split.unstructured_mesh(UnitSquareTensorized(dim=3, order=quadrature))
mesh.label_boundary(
    "fixed", lambda x: np.linalg.norm(x - fix_centre, axis=1) < ARGS.fix_radius
)
mesh.label_boundary(
    "loaded",
    lambda x: (np.linalg.norm(x - load_centre, axis=1) < 4.0 * ARGS.sigma)
    & (np.linalg.norm(x - fix_centre, axis=1) >= ARGS.fix_radius),
)
quality = cell_quality(mesh)
scaled = quality["scaled"].min(axis=1)
volume = float(np.asarray(mesh.evaluate_mesh_weights_points()[0]).sum())
a, b, c = (vertices[triangles[:, k]] for k in range(3))
enclosed = np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0
print(
    f"mesh: {split.simplices.shape[0]} tetrahedra -> {mesh.n_cells_total} "
    f"hexahedra of degree {ARGS.geometry}, {len(mesh.nodes)} nodes, volume "
    f"{volume:.4g} mm^3 ({volume / enclosed - 1:+.2%} of the surface's), "
    f"{time.perf_counter() - started:.1f} s"
)
print(
    f"quality: scaled Jacobian min {scaled.min():.3f} (1st percentile "
    f"{np.percentile(scaled, 1):.3f}, median {np.median(scaled):.3f}), folded "
    f"{len(quality['folded'])}, aspect max {quality['aspect'].max():.1f}"
)
print(
    f"support: {len(mesh.boundary_groups['fixed'])} faces within "
    f"{ARGS.fix_radius:g} mm of {np.round(fix_centre, 1)}; load: "
    f"{len(mesh.boundary_groups['loaded'])} faces around {np.round(load_centre, 1)}, "
    f"direction {np.round(direction, 3)}"
)

# %% The physics: neo-Hooke, the Gaussian traction, gravity; the load factor
# and the load data are leaves of the model (one compiled solve).
MU, LAM = lame_parameters(ARGS.young, ARGS.poisson)


def held(x):
    return xp.zeros(3)


def gaussian_traction(params, x):
    """``s * amplitude * g(x) * d``, dead load per reference area."""
    gauss = xp.exp(-xp.sum((x - params["centre"]) ** 2) / (2.0 * params["sigma"] ** 2))
    return params["s"] * params["amplitude"] * gauss * params["direction"]


def weight(params, x):
    """``s * rho * g``, along minus the vertical."""
    return params["s"] * params["rho_g"]


def liver_model(params):
    """The problem at load factor ``params["s"]``."""
    model = AbstractPhysicalWeakModel(dim=3)
    model.weak_forms = {
        "interior": HyperelasticWeakForm(
            3, NeoHookean(MU, LAM), body_force=ParametricField(weight, params)
        )
    }
    model.boundary_conditions = {
        "fixed": Dirichlet(held),
        "loaded": Neumann(ParametricField(gaussian_traction, params), dim=3),
    }
    return model


LOAD = {
    "s": 1.0,
    "amplitude": 1.0,
    "centre": xp.asarray(load_centre),
    "sigma": float(ARGS.sigma),
    "direction": xp.asarray(direction),
    "rho_g": xp.asarray(-DENSITY * G * up if ARGS.gravity else np.zeros(3)),
}

space = lagrange_space(mesh, ARGS.order, 3, "field", dof_map=UnstructuredNodalDofMap)
started = time.perf_counter()
scheme = EllipticFEscheme(liver_model(LOAD), space, linearization="blocks")


def at_load(params):
    """The scheme with another load (same space, same tables)."""
    member = copy.copy(scheme)
    member.pde = liver_model({**LOAD, **params})
    return member


def resultant(params):
    """The applied force: minus the residual at rest, summed over the DOFs."""
    return -np.asarray(at_load(params).assembly_scheme()).reshape(-1, 3).sum(axis=0)


# int_S g from the load vector of the unit Gaussian, then the amplitude.
no_weight = {"rho_g": xp.zeros(3)}
integral = float(resultant({**no_weight, "amplitude": 1.0}) @ direction)
LOAD["amplitude"] = ARGS.force / integral
print(
    f"Q{ARGS.order}: {int(np.asarray(space.dofsl).size)} DOFs; int_S g = "
    f"{integral:.1f} mm^2 (2 pi sigma^2 = {2 * np.pi * ARGS.sigma**2:.1f})"
)
if ARGS.check:
    applied = resultant(no_weight)
    print(
        f"applied resultant {np.round(applied, 6)} N, |.| = "
        f"{np.linalg.norm(applied):.6f} (target {ARGS.force:g} N, error "
        f"{np.linalg.norm(applied - ARGS.force * direction):.1e})"
    )

# %% The preconditioner: P1 on the tetrahedra under Q1 (under Q2 a Q1 level),
# Galerkin coarse operators, set up on each Newton Jacobian.
if ARGS.order == 1:
    hierarchy = simplex_galerkin_hierarchy(level_from_scheme(scheme), split.simplices)
else:
    # Q1 under Q2 on the same cells (children: the identity), Galerkin
    cell_ids = np.arange(mesh.n_cells_total)
    same_cells = Refinement(mesh.nodes, mesh.cells, cell_ids, cell_ids[:, None], 0.0)
    hierarchy = simplex_galerkin_hierarchy(
        build_hierarchy_nested(
            lambda m: scheme,
            MeshHierarchy([mesh, mesh], [same_cells]),
            coarse_blocks="galerkin",
            coarse_factory=lambda m: EllipticFEscheme(
                liver_model(LOAD),
                lagrange_space(m, 1, 3, "field", dof_map=UnstructuredNodalDofMap),
                linearization="blocks",
            ),
        ),
        split.simplices,
    )
setup = time.perf_counter() - started
print(
    f"multigrid: {hierarchy.n_levels} levels, DOFs "
    f"{[level.n_dofs for level in hierarchy.levels]}; set-up {setup:.1f} s"
)
NEWTON = NewtonKrylov(
    # relative to the residual at the start of each load step (the whole
    # load from rest: the load vector)
    tol=0.0,
    rtol=1e-8,
    cg_solver="fgmres:40",
    preconditioner=per_solve(
        MG(
            hierarchy,
            ChebyshevSmoother(lower_fraction=0.1),
            nu_pre=3,
            nu_post=3,
            setup=False,
        )
    ),
    rebuild_preconditioner=True,
    # inexact Newton: each Krylov solve only as accurate as the Newton step
    # needs (measured: 54 FGMRES in all against 195 solving each to tol)
    forcing="eisenstat_walker",
    max_iter=30,
    max_iter_linear=400,
)


def solve_at(s, dofs=None):
    return EllipticFEscheme.solve_pure(
        at_load({"s": xp.asarray(s)}), dofsl_init=dofs, solver=NEWTON
    )


# %% Load path 0 -> 1 (one step when Newton converges from rest, halved
# otherwise), warm-started, one compiled program.
started = time.perf_counter()
paths = []
compiles = scimba.count_compilations(
    lambda: paths.append(
        scimba.block_until_ready(
            natural_continuation(
                # the whole load at once; a refused step is halved
                solve_at,
                0.0,
                1.0,
                step=1.0,
                max_step=1.0,
                min_step=1e-3,
            )
        )
    ),
    match="run_flat",
)
path = paths[0]
elapsed = time.perf_counter() - started
loads = np.asarray(path.mu)
node_dof = mesh_node_dofs(space, mesh, ARGS.order)
nodes = np.asarray(mesh.nodes)
print(
    f"{len(loads)} load steps ({path.rejected} refused), {elapsed:.1f} s, "
    f"{compiles} solve programs compiled"
)
for s, dofs, report in zip(loads, path.dofsl, path.reports):
    u = np.asarray(dofs).reshape(-1, 3)[node_dof]
    print(
        f"  s = {s:.3f}: Newton {int(report.n_iter)}, FGMRES {int(report.n_linear)}, "
        f"max |u| {np.linalg.norm(u, axis=1).max():.2f} mm"
    )
if loads[-1] < 1.0:
    print(f"the path stops at s = {loads[-1]:.3f}: Newton fails beyond")

# %% Outputs: the displacement at every node (the moved mesh), VTU, npz.
space.dofsl = path.dofsl[-1]
moved = np.asarray(moved_mesh(mesh, space, order=ARGS.geometry).nodes)
displacement = moved - nodes
magnitude = np.linalg.norm(displacement, axis=1)
corner_u = np.asarray(path.dofsl[-1]).reshape(-1, 3)[node_dof]
centre_node = int(np.argmin(np.linalg.norm(nodes - load_centre, axis=1)))
print(
    f"max |u| {magnitude.max():.2f} mm; at the load centre {magnitude[centre_node]:.2f}"
    f" mm (along d: {displacement[centre_node] @ direction:.2f}); moved mesh "
    f"matches the DOFs at the vertices to "
    f"{np.abs(displacement[node_dof >= 0] - corner_u[node_dof >= 0]).max():.1e}"
)
os.makedirs(ARGS.out, exist_ok=True)
cells = np.asarray(mesh.cells)
k = ARGS.geometry
lattice = face_lattice(3, k)
region = np.zeros(len(nodes))
for value, name in ((1.0, "loaded"), (2.0, "fixed")):
    faces = np.asarray(mesh.boundary_groups[name])
    left = np.asarray(mesh.faces_left)[faces]
    region[cells[left[:, None], lattice[np.asarray(mesh.faces_left_edge)[faces]]]] = (
        value
    )
corners = cell_corners(cells, k, 3)
meshio.Mesh(
    nodes,
    [("hexahedron", corners[:, [0, 4, 6, 2, 1, 5, 7, 3]])],
    point_data={"u": displacement, "|u|": magnitude, "region": region},
).write(os.path.join(ARGS.out, "liver.vtu"))
np.savez(
    os.path.join(ARGS.out, "liver.npz"),
    nodes=nodes,
    cells=cells,
    displacement=displacement,
    loads=loads,
    newton=[int(r.n_iter) for r in path.reports],
    krylov=[int(r.n_linear) for r in path.reports],
)

# %% The boundary as small quadrilaterals: each boundary face's lattice cut
# into k x k pieces, so the curved faces are drawn curved.
owner, local_face = boundary_cell_faces(cells, k, 3)
face_nodes = cells[owner[:, None], lattice[local_face]].reshape(-1, k + 1, k + 1)
pieces = np.stack(
    [
        face_nodes[:, :-1, :-1],
        face_nodes[:, 1:, :-1],
        face_nodes[:, 1:, 1:],
        face_nodes[:, :-1, 1:],
    ],
    axis=-1,
).reshape(-1, 4)
on = region[pieces].min(axis=1)
REGION_COLOURS = {0.0: (0.82, 0.82, 0.82), 1.0: (0.2, 0.3, 0.85), 2.0: (0.85, 0.2, 0.2)}
VIEWS = {  # (elevation, azimuth) about the vertical axis --up
    "front": (0, -90),
    "back": (0, 90),
    "left": (0, 180),
    "right": (0, 0),
    "top": (90, -90),
    "bottom": (-90, -90),
}
low, high = nodes.min(axis=0), nodes.max(axis=0)
norm = plt.Normalize(0.0, magnitude.max())
fig = plt.figure(figsize=(4.0 * len(VIEWS), 8.4), constrained_layout=True)
rows = (
    (nodes, np.array([REGION_COLOURS[v] for v in on]), "rest"),
    (moved, plt.cm.viridis(norm(magnitude[pieces].mean(axis=1)))[:, :3], "deformed"),
)
for row, (coords, colours, label) in enumerate(rows):
    for col, (view, (elev, azim)) in enumerate(VIEWS.items()):
        ax = fig.add_subplot(2, len(VIEWS), row * len(VIEWS) + col + 1, projection="3d")
        if row == 1:
            # the rest shape as a light wireframe drawn behind the deformed
            # surface: it shows where the liver was
            ax.computed_zorder = False
            ax.add_collection3d(
                Line3DCollection(
                    nodes[pieces[:, [0, 1, 2, 3, 0]]],
                    colors=(0.55, 0.55, 0.55),
                    linewidths=0.25,
                    zorder=1,
                )
            )
        ax.add_collection3d(
            Poly3DCollection(
                coords[pieces],
                facecolors=colours,
                edgecolors="k",
                linewidths=0.03,
                zorder=2,
            )
        )
        if ARGS.overlay:
            ax.add_collection3d(
                Poly3DCollection(
                    vertices[triangles],
                    facecolors=(0.9, 0.6, 0.2, 0.08),
                    edgecolors="none",
                )
            )
        ax.set_xlim(low[0], high[0])
        ax.set_ylim(low[1], high[1])
        ax.set_zlim(low[2], high[2])
        ax.set_box_aspect(high - low)
        ax.view_init(elev=elev, azim=azim, vertical_axis="xyz"[axis])
        ax.set_axis_off()
        ax.set_title(f"{label}, {view}")
fig.colorbar(
    plt.cm.ScalarMappable(norm, "viridis"),
    ax=fig.axes[len(VIEWS) :],
    shrink=0.5,
    label="|u| (mm)",
)
fig.suptitle(
    f"liver, {ARGS.force:g} N: support red, load blue (rest); deformed coloured "
    "by |u| over the rest shape (grey wireframe)"
)
fig.savefig(os.path.join(ARGS.out, "liver_views.png"), dpi=110)


# %% Interactive view (plotly, optional): the deformed surface at x1, x2, x5
# coloured by |u| over the rest shape (translucent grey, the default view),
# arrows, the rest coloured by |u|, the set-up; the input surface as a toggled
# overlay; |u| on hover.
def plotly_view(path):
    """Write the interactive HTML, or say why not."""
    try:
        import plotly.graph_objects as go
    except ImportError:
        print("plotly is not installed: no liver.html (pip install plotly)")
        return
    triangles_b = np.concatenate([pieces[:, [0, 1, 2]], pieces[:, [0, 2, 3]]])
    # Every triangle wound outward (its normal away from its own cell): the
    # face lattices do not share one orientation, and plotly's vertex normals
    # average the triangles around a node, so a mixed winding draws dark,
    # crumpled shards on a smooth surface.
    piece_owner = np.repeat(owner, k * k)
    centre = nodes[cells[np.concatenate([piece_owner, piece_owner])]].mean(axis=1)
    p, q, r = (nodes[triangles_b[:, m]] for m in range(3))
    inward = np.einsum("ij,ij->i", np.cross(q - p, r - p), (p + q + r) / 3 - centre) < 0
    triangles_b[inward] = triangles_b[inward][:, [0, 2, 1]]
    used = np.unique(triangles_b)
    index = np.full(len(nodes), -1)
    index[used] = np.arange(len(used))
    tri = index[triangles_b]
    hover = (
        "|u| %{customdata[0]:.2f} mm<br>u (%{customdata[1]:.2f}, "
        "%{customdata[2]:.2f}, %{customdata[3]:.2f})<extra></extra>"
    )
    data = np.column_stack([magnitude[used], displacement[used]])

    def surface(points, intensity, name, colours, visible, scale_bar, cmax):
        return go.Mesh3d(
            x=points[:, 0],
            y=points[:, 1],
            z=points[:, 2],
            i=tri[:, 0],
            j=tri[:, 1],
            k=tri[:, 2],
            intensity=intensity,
            colorscale=colours,
            cmin=0.0,
            cmax=cmax,
            showscale=scale_bar,
            colorbar={"title": "|u| (mm)"} if scale_bar else None,
            customdata=data,
            hovertemplate=hover,
            name=name,
            visible=visible,
            lighting={"ambient": 0.45, "diffuse": 0.8, "specular": 0.2},
        )

    regions = [
        [0.0, "#d0d0d0"],
        [0.49, "#d0d0d0"],
        [0.5, "#1f4fd6"],
        [0.74, "#1f4fd6"],
        [0.75, "#d62728"],
        [1.0, "#d62728"],
    ]
    rest = nodes[used]
    peak = float(magnitude.max())
    traces = [
        surface(
            rest + scale * displacement[used],
            magnitude[used],
            f"deformed x{scale}",
            "Viridis",
            scale == 1,
            True,
            peak,
        )
        for scale in (1, 2, 5)
    ]
    pick = np.random.default_rng(0).choice(len(used), min(400, len(used)), False)
    tips = rest[pick] + displacement[used][pick]
    traces.append(
        go.Cone(
            x=tips[:, 0],
            y=tips[:, 1],
            z=tips[:, 2],
            u=displacement[used][pick, 0],
            v=displacement[used][pick, 1],
            w=displacement[used][pick, 2],
            sizemode="absolute",
            sizeref=6,
            anchor="tip",
            colorscale="Greys",
            showscale=False,
            opacity=0.6,
            name="u",
            visible=False,
            hovertemplate="|u| %{norm:.2f} mm<extra></extra>",
        )
    )
    traces.append(
        go.Mesh3d(
            x=rest[:, 0],
            y=rest[:, 1],
            z=rest[:, 2],
            i=tri[:, 0],
            j=tri[:, 1],
            k=tri[:, 2],
            color="lightgrey",
            opacity=0.25,
            name="rest shape",
            hoverinfo="skip",
            visible=True,
        )
    )
    traces.append(
        surface(rest, magnitude[used], "rest, |u|", "Viridis", False, True, peak)
    )
    traces.append(surface(rest, region[used], "set-up", regions, False, False, 2.0))
    # trace order: deformed x1, x2, x5, arrows, rest shape, rest |u|, set-up
    views = {
        "deformed x1 + rest shape": (0, 4),
        "deformed x2 + rest shape": (1, 4),
        "deformed x5 + rest shape": (2, 4),
        "deformed + arrows": (0, 3),
        "rest coloured by |u|": (5,),
        "set-up: fixed red, loaded blue": (6, 4),
    }
    n_views = 7
    shape_buttons = [
        {
            "label": name,
            "method": "restyle",
            "args": [
                {"visible": [m in shown for m in range(n_views)]},
                list(range(n_views)),
            ],
        }
        for name, shown in views.items()
    ]
    traces.append(
        go.Mesh3d(
            x=vertices[:, 0],
            y=vertices[:, 1],
            z=vertices[:, 2],
            i=triangles[:, 0],
            j=triangles[:, 1],
            k=triangles[:, 2],
            color="orange",
            opacity=0.15,
            name="input surface",
            hoverinfo="skip",
            visible=False,
        )
    )
    overlay_buttons = [
        {"label": label, "method": "restyle", "args": [{"visible": on}, [n_views]]}
        for label, on in (("input surface off", False), ("input surface on", True))
    ]
    figure = go.Figure(traces)
    note = (
        f"Red: fixed (u = 0, where the large vessels arrive). Blue: loaded "
        f"(Gaussian force, {ARGS.force:g} N). Neo-Hookean, Q{ARGS.order} on "
        f"degree-{k} hexahedra. Drag to rotate, scroll to zoom."
    )
    figure.update_layout(
        annotations=[
            {
                "text": note,
                "x": 0,
                "y": -0.02,
                "xref": "paper",
                "yref": "paper",
                "showarrow": False,
                "xanchor": "left",
            }
        ],
        title=f"liver, {ARGS.force:g} N, Q{ARGS.order} on degree-{k} hexahedra",
        template="plotly_white",
        margin={"l": 0, "r": 0, "t": 60, "b": 30},
        scene={
            "aspectmode": "data",
            "camera": {"up": dict(zip("xyz", map(float, up)))},
        },
        updatemenus=[
            {
                "type": "buttons",
                "direction": "right",
                "x": 0.0,
                "y": 1.07,
                "xanchor": "left",
                "buttons": shape_buttons,
            },
            {
                "type": "buttons",
                "direction": "right",
                "x": 0.0,
                "y": 1.01,
                "xanchor": "left",
                "buttons": overlay_buttons,
            },
        ],
    )
    figure.write_html(path, include_plotlyjs="cdn")


if not ARGS.no_plotly:
    plotly_view(os.path.join(ARGS.out, "liver.html"))
print(
    f"written {ARGS.out}/: liver.vtu, liver.npz, liver_views.png"
    f"{'' if ARGS.no_plotly else ', liver.html'}; total "
    f"{time.perf_counter() - started_all:.1f} s"
)
