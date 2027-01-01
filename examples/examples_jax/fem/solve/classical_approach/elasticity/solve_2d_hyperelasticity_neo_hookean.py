"""2D hyperelasticity (neo-Hookean), Q2 CG-FEM, Newton-Krylov with multigrid.

The case of the FEniCS solid tutorial "2D Hyper-elasticity"
(fenics-solid-tutorial.readthedocs.io, 2DNonlinearElasticity): an infinite
cork tunnel, the square ``(0, 5)^2`` with a circular hole (centre
``(2.5, 2.5)``, radius ``1.8``, read off the tutorial's mesh, which is an
external file), clamped at the bottom, loaded on its top edge and by its
weight, with the tutorial's total potential, written here as it is there:

    Pi(u) = int W(F) - rho_0 J b.u dx + int_top |cof(F) N| g.u ds,
    W(F) = mu/2 (|F|^2 - 2 - 2 ln J),   F = I + grad u,   J = det F,

``mu = E/2 = 10 MPa`` (``lambda = nu = 0``), ``rho_0 = 200``, ``b = (0, -10)``,
``g = (0, t)``: the top is pushed down by ``t`` per deformed length. The weak
form is the first variation of ``Pi`` (``EnergyWeakForm``,
``EnergyBoundaryWeakForm``): ``J`` and ``|cof(F) N|`` are differentiated too,
as FEniCS's ``derivative`` does, so the tangent is the Hessian of ``Pi``.

Mesh: curved Q2 quads from GMSH (``macro_mesh_from_loops``, exact circle),
refined 1-to-4 into nested levels (``unstructured_mesh_hierarchy``). Solved
with the user API: ``EllipticFEscheme.solve_pure`` with a ``NewtonKrylov``
(FGMRES) preconditioned by a geometric multigrid set up on each Newton
Jacobian (``per_solve`` + ``rebuild_preconditioner``, Galerkin coarse
levels). The linear model of the tutorial (``sigma = 2 mu eps(u)``, load
``rho_0 b`` and ``-g``) is solved alongside with a ``LinearKrylov`` CG and a
multigrid set up once.

As in the tutorial: one solve at ``t = 1e5`` from rest, then load steps
towards ``t = 3.5e5`` (``natural_continuation``: a first step of
``3.5e5 / 99``, at most ``3.5e5 / 25``, halved when Newton fails, stopped
below 100), the vertical displacement of the top centre
``(2.5, 5)`` in mm against ``t`` for both models. The load is a leaf of the
model (``ParametricField``): one compiled solve for all the steps. The
figures are the tutorial's: the mesh, then the deformed configurations (the
mesh moved by ``u_h``, ``moved_mesh``, true scale) coloured by ``|u|``.

Measured (CPU, Q2, 1568 cells): 29 steps of which 6 refused, 119 s, one
compiled solve; the path ends at ``t = 3.238e5``, top centre -1460 mm
(neo-Hooke), -667 mm (linear). 100 equal steps stopped at ``2.722e5``
(-915 mm, the same value on this path): one too long step there, not the end
of the branch. Whether ``3.238e5`` is a limit load is not established. The
tutorial reaches ``3.5e5`` (about -670 mm linear,
-1250 mm neo-Hooke) because its coarse linear triangles lock in bending and
make the roof too stiff: here Q1 on 392 cells gives -637 and -1041 mm at
``3.5e5`` with no collapse, Q2 on 1568 cells -721 mm linear.

Usage: ``python solve_2d_hyperelasticity_neo_hookean.py [n_levels]`` (3).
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
from scimba_jax.linear_approximation.solvers import (
    LinearKrylov,
    NewtonKrylov,
    natural_continuation,
)
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.preconditioners import per_solve
from scimba_jax.linear_approximation.solvers.smoothers import ChebyshevSmoother
from scimba_jax.linear_approximation.transfer.hierarchy import build_hierarchy_nested
from scimba_jax.mapping.macro_mesh import ExactCircle, macro_mesh_from_loops
from scimba_jax.mapping.mesh_hierarchy import unstructured_mesh_hierarchy
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.energy_weak_form import (
    EnergyBoundaryWeakForm,
    EnergyWeakForm,
)
from scimba_jax.physical_models.classical_weakform.hyperelasticity_weak_form import (  # noqa: E501
    NeoHookean,
)
from scimba_jax.physical_models.classical_weakform.linear_elasticity_weak_form import (  # noqa: E501
    LinearElasticityWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet, Neumann
from scimba_jax.utils.functional_fields import ParametricField

xp = scimba.xp
DIM, ORDER = 2, 2
N_LEVELS = int(sys.argv[1]) if len(sys.argv) > 1 else 3
COARSE_SIZE = 0.6  # GMSH cell size of the coarsest level
LENGTH, CENTRE, RADIUS = 5.0, 2.5, 1.8
YOUNG = 20.0e6
MU, LAM = 0.5 * YOUNG, 0.0  # the tutorial's mu = E/2, lambda = nu = 0
RHO_0, GRAVITY = 200.0, (0.0, -10.0)
T_FIRST, T_MAX = 1.0e5, 3.5e5
# load continuation: first and largest step, and the step below which it stops
LOAD_STEP, MAX_LOAD_STEP, MIN_LOAD_STEP = T_MAX / 99, T_MAX / 25, 100.0
MATERIAL = NeoHookean(MU, LAM)


# %% The tutorial's potential, as densities (the load t a leaf of the model).
def bulk_energy(params, x, u, grad):
    """``W(F) - rho_0 J b.u``."""
    F = xp.eye(DIM) + grad  # noqa: N806
    return MATERIAL(F) - RHO_0 * xp.linalg.det(F) * xp.dot(xp.asarray(GRAVITY), u)


def top_energy(params, x, n, u, grad):
    """``|cof(F) N| g.u`` with ``g = (0, t)``."""
    F = xp.eye(DIM) + grad  # noqa: N806
    cofactor = xp.linalg.det(F) * xp.linalg.inv(F).T
    return xp.linalg.norm(cofactor @ n) * params["t"] * u[1]


def weight(x):
    """The linear model's body force ``rho_0 b``."""
    return RHO_0 * xp.asarray(GRAVITY)


def top_traction(params, x):
    """The linear model's traction ``-g``."""
    return xp.array([0.0, -params["t"]])


def free(x):
    return xp.zeros(DIM)


FREE_SIDES = ("west", "east", "hole")


class HyperelasticTunnel(AbstractPhysicalWeakModel):
    """Neo-Hookean tunnel, the tutorial's potential at load ``t``."""

    def __init__(self, t):
        super().__init__(dim=DIM)
        self.weak_forms = {
            "interior": EnergyWeakForm(DIM, ParametricField(bulk_energy, {}))
        }
        self.boundary_conditions = {
            "south": Dirichlet(free),
            "north": EnergyBoundaryWeakForm(ParametricField(top_energy, {"t": t})),
            **{side: Neumann(free, dim=DIM) for side in FREE_SIDES},
        }


class LinearTunnel(AbstractPhysicalWeakModel):
    """The tutorial's linear model at load ``t``."""

    def __init__(self, t):
        super().__init__(dim=DIM)
        self.weak_forms = {
            "interior": LinearElasticityWeakForm(DIM, f=weight, mu=MU, lam=LAM)
        }
        self.boundary_conditions = {
            "south": Dirichlet(free),
            "north": Neumann(ParametricField(top_traction, {"t": t}), dim=DIM),
            **{side: Neumann(free, dim=DIM) for side in FREE_SIDES},
        }


# %% Mesh: curved Q2 quads of the holed square, nested levels by refinement.
macro = macro_mesh_from_loops(
    np.array([[0.0, 0.0], [LENGTH, 0.0], [LENGTH, LENGTH], [0.0, LENGTH]]),
    holes=[ExactCircle(CENTRE, CENTRE, RADIUS)],
    order=ORDER,
    mesh_size=COARSE_SIZE,
    smooth=False,
)
coarse = UnstructuredMesh.from_macro_mesh(
    macro, UnitSquareTensorized(dim=DIM, order=2 * ORDER + 1), storage=None
)
tol = 1e-9 * LENGTH
coarse.label_boundary("south", lambda x: x[:, 1] < tol)
coarse.label_boundary("north", lambda x: x[:, 1] > LENGTH - tol)
coarse.label_boundary("west", lambda x: x[:, 0] < tol)
coarse.label_boundary("east", lambda x: x[:, 0] > LENGTH - tol)
coarse.label_boundary(
    "hole", lambda x: np.hypot(x[:, 0] - CENTRE, x[:, 1] - CENTRE) < 1.01 * RADIUS
)
meshes = unstructured_mesh_hierarchy(coarse, N_LEVELS)


def at_load(scheme, model):
    """The scheme with the model of another load (same spaces, same tables)."""
    member = copy.copy(scheme)
    member.pde = model
    return member


def hierarchy(model):
    return build_hierarchy_nested(
        lambda mesh: EllipticFEscheme(
            model,
            lagrange_space(mesh, ORDER, DIM, "field", dof_map=UnstructuredNodalDofMap),
            linearization="blocks",
        ),
        meshes,
        coarse_blocks="galerkin",
    )


started = time.perf_counter()
nl_hierarchy = hierarchy(HyperelasticTunnel(0.0))
lin_hierarchy = hierarchy(LinearTunnel(0.0))
nl_scheme = nl_hierarchy.finest.scheme
lin_scheme = lin_hierarchy.finest.scheme
space = nl_scheme.variables
mesh = space.mesh
setup = time.perf_counter() - started
n_dofs = int(np.asarray(space.dofsl).size)
print(
    f"Q{ORDER}, {mesh.n_cells_total} curved cells, {n_dofs} DOFs, "
    f"{nl_hierarchy.n_levels} levels; set-up {setup:.1f} s"
)

# One tolerance for every step (a static field of the solver), relative to the
# first load's residual at rest.
TOL = 1e-9 * float(
    np.linalg.norm(
        np.asarray(at_load(nl_scheme, HyperelasticTunnel(T_FIRST)).assembly_scheme())
    )
)
NEWTON = NewtonKrylov(
    tol=TOL,
    cg_solver="fgmres:30",
    preconditioner=per_solve(MG(nl_hierarchy, ChebyshevSmoother(), setup=False)),
    rebuild_preconditioner=True,
    max_iter=25,
    max_iter_linear=500,
)
LINEAR = LinearKrylov(
    tol=TOL,
    cg_solver="lax",
    preconditioner=MG(lin_hierarchy, ChebyshevSmoother()),
    max_iter_linear=500,
)


def solve_nonlinear(t, dofs=None):
    return EllipticFEscheme.solve_pure(
        at_load(nl_scheme, HyperelasticTunnel(t)), dofsl_init=dofs, solver=NEWTON
    )


def solve_linear(t):
    return EllipticFEscheme.solve_pure(
        at_load(lin_scheme, LinearTunnel(t)), solver=LINEAR
    )


# %% The tutorial's first run: t = 1e5 from rest.
started = time.perf_counter()
first, report = scimba.block_until_ready(solve_nonlinear(T_FIRST))
print(
    f"t = {T_FIRST:.0e}: Newton {int(report.n_iter)}, FGMRES {int(report.n_linear)}, "
    f"||F|| {float(report.residual):.1e}, {time.perf_counter() - started:.1f} s "
    f"(compilation included); largest DOF value {np.asarray(first).max():.4e} "
    "(tutorial, own mesh: 0.0923)"
)

# %% Load steps: natural continuation in t, warm-started Newton, one compiled
# program for all of them.
TOP = xp.array([[CENTRE, LENGTH]])


def top_displacement(dofs):
    space.dofsl = dofs
    return 1000.0 * float(space.evaluate(TOP)[0, 1])


def load_steps():
    """Up to ``T_MAX``, or to the last load Newton converges at (the collapse)."""
    path = natural_continuation(
        solve_nonlinear,
        0.0,
        T_MAX,
        step=LOAD_STEP,
        max_step=MAX_LOAD_STEP,
        min_step=MIN_LOAD_STEP,
        stops=(T_FIRST,),
    )
    lin = [solve_linear(t)[0] for t in path.mu]
    return path, lin


started = time.perf_counter()
finals = []
compiles = scimba.count_compilations(
    lambda: finals.append(scimba.block_until_ready(load_steps())), match="run_flat"
)
path, lin_path = finals[0]
loads = np.asarray(path.mu)
top_nl = [top_displacement(d) for d in path.dofsl]
top_lin = [top_displacement(d) for d in lin_path]
newton_its = [int(r.n_iter) for r in path.reports]
krylov_its = [int(r.n_linear) for r in path.reports]
final, lin_final = path.dofsl[-1], lin_path[-1]
T_LAST = float(loads[-1])
print(
    f"{len(loads)} load steps ({path.rejected} refused): "
    f"{time.perf_counter() - started:.1f} s, {compiles} "
    f"solve programs compiled, Newton {min(newton_its)}-{max(newton_its)} per "
    f"step, FGMRES {sum(krylov_its)} in all"
)
print(
    f"top centre at t = {T_LAST:.3e}: {top_nl[-1]:.0f} mm (neo-Hooke), "
    f"{top_lin[-1]:.0f} mm (linear)"
    + ("" if T_LAST == T_MAX else "; Newton fails beyond: the roof collapses")
)

# %% The tutorial's figures: the mesh, the deformed configurations, the curve.
nodes, cells = np.asarray(mesh.nodes), np.asarray(mesh.cells)
# Q2 cells in tensor order (node (i, j) at 3 i + j): 8 triangles per cell
# for the colouring, the cell outline for the mesh.
lower = np.array([0, 1, 3, 4])
local = np.concatenate(
    [
        np.stack([lower, lower + 3, lower + 1], 1),
        np.stack([lower + 3, lower + 4, lower + 1], 1),
    ]
)
triangles = cells[:, local].reshape(-1, 3)
outline = nodes[cells[:, [0, 3, 6, 7, 8, 5, 2, 1, 0]]]


def draw(ax, dofs, title):
    """The mesh moved by ``u_h`` (true scale), coloured by ``|u|``."""
    space.dofsl = dofs
    moved = np.asarray(moved_mesh(mesh, space).nodes)
    norm = np.linalg.norm(moved - nodes, axis=1)
    ax.tripcolor(moved[:, 0], moved[:, 1], triangles, norm, shading="gouraud")
    ax.set_aspect("equal")
    ax.set_title(title)


fig, axes = plt.subplot_mosaic(
    [["mesh", "first", "curve"], ["linear", "neo", "curve"]],
    figsize=(15, 9),
    constrained_layout=True,
)
axes["mesh"].add_collection(LineCollection(outline, colors="grey", linewidths=0.5))
axes["mesh"].autoscale()
axes["mesh"].set_aspect("equal")
axes["mesh"].set_title(f"mesh ({mesh.n_cells_total} curved Q2 cells)")
draw(axes["first"], first, f"neo-Hooke, t = {T_FIRST:.0e}")
draw(axes["linear"], lin_final, f"linear, t = {T_LAST:.3e}")
draw(axes["neo"], final, f"neo-Hooke, t = {T_LAST:.3e}")
axes["curve"].plot(loads, top_lin, label="linear")
axes["curve"].plot(loads, top_nl, label="non-linear")
axes["curve"].set_xlabel("pseudotime")
axes["curve"].set_ylabel("displacement [mm]")
axes["curve"].legend()
plt.show()  # no-op under a non-interactive backend (MPLBACKEND=Agg)
