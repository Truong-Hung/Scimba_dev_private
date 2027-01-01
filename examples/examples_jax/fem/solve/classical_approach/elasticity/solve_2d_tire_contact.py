"""Toy tires pressed on a rigid floor: hyperelasticity and contact, Q2 CG-FEM.

The loading case of Nguyen et al., "Geometry-aware framework for deep energy
method" (arXiv 2405.03427, section 5), solved here by finite elements: a 2D
rubber ring with a grooved tread, Saint-Venant Kirchhoff (``E = 21 MPa``,
``nu = 0.3``), its rim moved down by 1 cm, frictionless contact with the floor
``y = 0``, the rest of the tread free. Radii and grooves are chosen here (the
paper does not list them).

Contact is ``Contact``, as a penalty ``sigma / h`` (``NITSCHE = True``: the
consistent method). The exact arcs and the sharp groove corners come from one
spline per piece of the outline (``macro_mesh_from_loops``). The rim is held
and the floor raised, the same problem up to a translation: the start is exact,
and the floor height is a leaf of the model (one compiled solve). Solved with
``NewtonKrylov`` (FGMRES), a geometric multigrid on nested Q2 meshes (set up
once per load step) and ``natural_continuation`` in the floor height.

Two levels only: on the 30-groove tire refined once more, Newton stops at
8.2 mm (neo-Hooke reaches 1 cm). Likely cause: the sharp block corners, where
cells inverted in a larger step, which this material does not resist.

Usage: ``python solve_2d_tire_contact.py [n_levels] [figure.png]`` (2).
"""

# %%
import copy
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.basis.dof_map import UnstructuredNodalDofMap
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.moved_mesh import moved_mesh
from scimba_jax.linear_approximation.meshes.unstructured_mesh import UnstructuredMesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers import NewtonKrylov, natural_continuation
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.preconditioners import per_solve
from scimba_jax.linear_approximation.solvers.smoothers import ChebyshevSmoother
from scimba_jax.linear_approximation.transfer.hierarchy import build_hierarchy_nested
from scimba_jax.mapping.macro_mesh import ExactCircle, macro_mesh_from_loops
from scimba_jax.mapping.mesh_hierarchy import unstructured_mesh_hierarchy
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.contact_weak_form import Contact
from scimba_jax.physical_models.classical_weakform.hyperelasticity_weak_form import (  # noqa: E501
    HyperelasticWeakForm,
    SaintVenantKirchhoff,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet, Neumann
from scimba_jax.utils.functional_fields import ParametricField

xp = scimba.xp
DIM, ORDER = 2, 2
N_LEVELS = int(sys.argv[1]) if len(sys.argv) > 1 else 2
YOUNG, POISSON = 21.0e6, 0.3
RIM_DROP = 0.01
# Stresses in units of E.
MATERIAL = SaintVenantKirchhoff(
    mu=0.5 / (1 + POISSON), lam=POISSON / ((1 + POISSON) * (1 - 2 * POISSON))
)
SIGMA = 100.0  # contact coefficient, in units of E
NITSCHE = False  # True: Nitsche's method
#: name: (inner radius, outer radius, grooves, depth, groove share, coarse size)
TIRES = {
    "smooth": (0.27, 0.40, 0, 0.0, 0.0, 0.04),
    "30 grooves": (0.27, 0.40, 30, 0.012, 0.3, 0.1),
    "48 grooves": (0.25, 0.50, 48, 0.015, 0.25, 0.2),
}


def floor_gap(params, y):
    return y[1] - params["height"]


def free(x):
    return xp.zeros(DIM)


def tire_model(height):
    """The tire, its rim held, on a floor at ``height``; ``None``: no floor."""
    model = AbstractPhysicalWeakModel(dim=DIM)
    model.weak_forms = {"interior": HyperelasticWeakForm(DIM, MATERIAL)}
    model.boundary_conditions = {
        "rim": Dirichlet(free),
        "tread": Neumann(free, dim=DIM)
        if height is None
        else Contact(
            ParametricField(floor_gap, {"height": xp.asarray(height)}),
            SIGMA,
            MATERIAL if NITSCHE else None,
        ),
    }
    return model


# %% Geometry and nested meshes.
def arc(radius, centre, start, stop, n=9):
    """Points of an arc, angles measured from the bottom of the tire."""
    t = np.linspace(start, stop, n)
    return np.stack([radius * np.sin(t), centre - radius * np.cos(t)], 1)


def tread_outline(r_out, n_grooves, depth, share):
    """Arcs (tread blocks, groove bottoms) and straight groove walls."""
    if n_grooves == 0:
        return ExactCircle(0.0, r_out, r_out)
    pitch = 2 * np.pi / n_grooves
    half_block, half_groove = 0.5 * (1 - share) * pitch, 0.5 * share * pitch
    pieces = []
    for k in range(n_grooves):  # a block at the bottom
        block = arc(r_out, r_out, k * pitch - half_block, k * pitch + half_block)
        middle = (k + 0.5) * pitch
        bottom = arc(
            r_out - depth, r_out, middle - half_groove, middle + half_groove, 5
        )
        following = arc(r_out, r_out, (k + 1) * pitch - half_block, (k + 1) * pitch, 2)
        pieces += [
            block,
            np.stack([block[-1], bottom[0]]),
            bottom,
            np.stack([bottom[-1], following[0]]),
        ]
    return pieces


def tire_meshes(r_in, r_out, n_grooves, depth, share, size, n_levels):
    """Nested Q2 meshes (the coarsest is factorised densely: kept small)."""
    macro = macro_mesh_from_loops(
        tread_outline(r_out, n_grooves, depth, share),
        holes=[ExactCircle(0.0, r_out, r_in)],
        order=ORDER,
        mesh_size=size,
    )
    coarse = UnstructuredMesh.from_macro_mesh(
        macro, UnitSquareTensorized(dim=DIM, order=2 * ORDER + 1), storage=None
    )

    def radius(x):
        return np.hypot(x[:, 0], x[:, 1] - r_out)

    middle = 0.5 * (r_in + r_out - depth)
    coarse.label_boundary("rim", lambda x: radius(x) < middle)
    coarse.label_boundary("tread", lambda x: radius(x) > middle)
    return unstructured_mesh_hierarchy(coarse, n_levels)


# %% One tire: multigrid hierarchy, Newton-Krylov from the rim's translation.
def space_on(mesh):
    return lagrange_space(mesh, ORDER, DIM, "field", dof_map=UnstructuredNodalDofMap)


def at_height(scheme, height):
    """The scheme with the floor at another height (same spaces, same tables)."""
    member = copy.copy(scheme)
    member.pde = tire_model(height)
    return member


def solve_tire(geometry, n_levels=N_LEVELS):
    """The scheme at the last floor height, solved, and the path."""
    meshes = tire_meshes(*geometry, n_levels)
    model = tire_model(0.0)
    hierarchy = build_hierarchy_nested(
        lambda mesh: EllipticFEscheme(model, space_on(mesh), linearization="blocks"),
        meshes,
        coarse_blocks="galerkin",
    )
    scheme = hierarchy.finest.scheme
    solver = NewtonKrylov(
        tol=1e-10,
        cg_solver="fgmres:30",
        preconditioner=per_solve(MG(hierarchy, ChebyshevSmoother(), setup=False)),
        max_iter=25,
        max_iter_linear=150,
        line_search="armijo",
        forcing="eisenstat_walker",
        eta_max=1e-2,
    )

    def solve(height, dofs=None):
        return EllipticFEscheme.solve_pure(
            at_height(scheme, height), dofsl_init=dofs, solver=solver
        )

    path = natural_continuation(
        solve,
        0.0,
        RIM_DROP,
        step=RIM_DROP / 10,
        max_step=RIM_DROP / 4,
        min_step=1e-5,
        target_iters=12,
    )
    final = at_height(scheme, float(path.mu[-1]))
    final.variables.dofsl = path.dofsl[-1]
    return final, path


def contact_force(scheme):
    """Vertical force on the floor (N/m): the internal forces on the free nodes."""
    forces = at_height(scheme, None).assembly_scheme()
    return YOUNG * float(np.asarray(forces).reshape(-1, DIM)[:, 1].sum())


if __name__ == "__main__":
    solved = {}
    for name, geometry in TIRES.items():
        started = time.perf_counter()
        scheme, path = solve_tire(geometry)
        newton = [int(r.n_iter) for r in path.reports]
        space, mesh = scheme.variables, scheme.variables.mesh
        nodes = np.asarray(mesh.nodes)
        # Back to the fixed floor: the rim goes down by the floor's rise.
        moved = np.asarray(moved_mesh(mesh, space).nodes) - [0.0, float(path.mu[-1])]
        solved[name] = (mesh, nodes, moved)
        print(
            f"{name}: {mesh.n_cells_total} cells, {np.asarray(space.dofsl).size} DOFs, "
            f"rim drop {float(path.mu[-1]):.4f} m in {len(path.mu)} steps "
            f"({path.rejected} refused), Newton {newton}, FGMRES "
            f"{sum(int(r.n_linear) for r in path.reports)}, "
            f"||F|| {float(path.reports[-1].residual):.1e}, "
            f"force {contact_force(scheme):.4e} N/m, "
            f"lowest node {moved[:, 1].min():.2e} m, "
            f"{time.perf_counter() - started:.1f} s"
        )

    # %% Per tire: the mesh, the deformed tire coloured by |u|, the contact zone.
    fig, axes = plt.subplots(
        3,
        len(solved),
        figsize=(5.5 * len(solved), 13),
        height_ratios=(3, 3, 1.4),
        constrained_layout=True,
    )
    lower = np.array([0, 1, 3, 4])  # Q2 tensor order: 8 triangles per cell
    local = np.concatenate(
        [
            np.stack([lower, lower + 3, lower + 1], 1),
            np.stack([lower + 3, lower + 4, lower + 1], 1),
        ]
    )
    around = [0, 3, 6, 7, 8, 5, 2, 1, 0]  # the outline of a Q2 cell
    for column, (name, (mesh, nodes, moved)) in enumerate(solved.items()):
        cells = np.asarray(mesh.cells)
        triangles = cells[:, local].reshape(-1, 3)
        norm = np.linalg.norm(moved - nodes, axis=1)
        views = (
            (axes[0, column], nodes, False, f"{name}: mesh ({len(cells)} Q2 cells)"),
            (axes[1, column], moved, True, "deformed, |u| (m)"),
            (axes[2, column], moved, True, "contact zone, deformed mesh"),
        )
        for ax, points, coloured, title in views:
            if coloured:
                image = ax.tripcolor(
                    *points.T, triangles, norm, shading="gouraud", cmap="jet"
                )
            if title != "deformed, |u| (m)":
                ax.add_collection(
                    LineCollection(points[cells[:, around]], colors="k", linewidths=0.3)
                )
            ax.autoscale()
            ax.axhline(0.0, color="k")
            ax.set_aspect("equal")
            ax.set_title(title)
        axes[2, column].set_xlim(-0.12, 0.12)
        axes[2, column].set_ylim(-0.01, 0.08)
        fig.colorbar(image, ax=axes[1:, column], shrink=0.6)
    if len(sys.argv) > 2:
        fig.savefig(sys.argv[2], dpi=160)
    plt.show()  # no-op under a non-interactive backend (MPLBACKEND=Agg)
