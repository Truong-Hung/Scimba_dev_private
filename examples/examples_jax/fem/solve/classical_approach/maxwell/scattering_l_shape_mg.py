"""Scattering by a perfectly conducting L-shaped obstacle at k0 = 10 pi: Nedelec, MG.

The second case of section 4.2.2 of Fure, Pernet, Sirdey and Tordeux (SN PDE
Appl. 2020), with its values: time-harmonic Maxwell in 2D, transverse electric
polarisation, ``exp(-i omega t)``, ``eps_r = mu_r = 1``, ``k0 = 10 pi``,

    curl curl E - k0^2 E = 0                    in [-1, 1]^2 minus the L,
    n x E = 0                                   on the L (perfect conductor),
    i k0 Y n x (E x n) - n x curl E = h         on the square, Y = -1,

a mesh of size 1/20 next to the obstacle and 1/10 next to the square (the
paper's 1/30 and 1/15, 1.5 times larger for Nedelec_2, see
``scattering_pec_disk_mg.py`` for the measured trade-off). The L
has a length and height of 1 and a thickness of 0.2: ``[-0.5, -0.3] x
[-0.5, 0.5]`` and ``[-0.5, 0.5] x [-0.5, -0.3]``, read off the paper's Fig. 12
(the text gives the sizes only). Its re-entrant corner makes the field
singular, and the cavity between its two arms traps the wave.

The incidence is not stated either. The fronts of Fig. 12 are at 45 degrees
(a Fourier transform of the figure gives the wave vector at 45 degrees and a
wavelength of 0.202 = 2 pi / k0), and the pattern is the one of a scattered
field lit from the upper right: straight fronts in the shadow, a checkerboard
in the cavity (the two wall reflections crossing), a beam sent back to the
upper right by the corner. Here ``E_inc = p exp(i k0 d.x)`` with
``d = -(1, 1) / sqrt(2)``; both the scattered and the total field are drawn.

``E = E_re + i E_im`` is one Nedelec_2 space holding two fields, solved by
FGMRES preconditioned by one V-cycle of a geometric multigrid on the shifted
operator ``k0^2 -> k0^2 (1 + 0.5 i)``: Hiptmair smoother, Galerkin coarse
levels, a gmsh mesh refined 1-to-4 (see ``scattering_pec_disk_mg.py``, the
same solver validated against the Mie series). Needs the optional ``mesh``
extra (gmsh). Saves ``scattering_l_shape_mg.png`` next to this file.
"""

# %%
import copy
import time
from pathlib import Path

import jax
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    lagrange_space,
    local_nedelec_basis,
    local_nedelec_basis_by_logical,
    nedelec_dof_layout,
)
from scimba_jax.linear_approximation.basis.dof_map import (
    UnstructuredFaceDofMap,
    UnstructuredNodalDofMap,
)
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.unstructured_mesh import UnstructuredMesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.newton import LinearKrylov
from scimba_jax.linear_approximation.solvers.smoothers import HiptmairSmoother
from scimba_jax.linear_approximation.transfer.hierarchy import build_hierarchy_nested
from scimba_jax.linear_approximation.variables.variables_vector_element import (
    VariablesVectorElement,
)
from scimba_jax.mapping.macro_mesh import macro_mesh_from_loops
from scimba_jax.mapping.mesh_hierarchy import mesh_hierarchy
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.maxwell_weak_form import (
    MaxwellImpedance,
    MaxwellWeakForm,
    PlaneWave,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet

jax.config.update("jax_enable_x64", True)

_HERE = Path(__file__).resolve().parent
K0 = 10 * np.pi
# Finest level, next to the obstacle / the square. The paper meshes at
# 1/30 and 1/15; Nedelec_2 is given cells 1.5 times larger (see the docstring).
H_OBS, H_EXT = 1 / 20, 1 / 10
ORDER = 2  # Nedelec_ORDER, potential Q_{ORDER+1}
N_LEVELS = 3  # with 4, the coarsest mesh is as coarse as gmsh can make it
SHIFT = 0.5  # k0^2 -> k0^2 (1 + i SHIFT) in the preconditioner
N_GRID = 501  # points per direction of the plotting grid
# The fields' colour map: ParaView's "Rainbow Desaturated", the one of the
# paper's figures (read off the colour bar of its Fig. 11).
CMAP = LinearSegmentedColormap.from_list(
    "rainbow_desaturated",
    [
        (0.278, 0.278, 0.858),
        (0.0, 0.0, 0.357),
        (0.0, 1.0, 1.0),
        (0.0, 0.5, 0.0),
        (1.0, 1.0, 0.0),
        (1.0, 0.380, 0.0),
        (0.420, 0.0, 0.0),
        (0.878, 0.301, 0.301),
    ],
)

TIMINGS = {}  # phase -> seconds, printed as they end and summed at the end


def timed(label, start):
    """Record and print the time since ``start``."""
    TIMINGS[label] = time.perf_counter() - start
    print(f"  [{TIMINGS[label]:6.1f} s] {label}", flush=True)
    return time.perf_counter()


T_START = time.perf_counter()
SCHEME_SECONDS = []  # per level: mesh, basis, DOF map, scheme

# The L, counter-clockwise, and its two arms as rectangles.
L_SHAPE = np.array(
    [[-0.5, -0.5], [0.5, -0.5], [0.5, -0.3], [-0.3, -0.3], [-0.3, 0.5], [-0.5, 0.5]]
)
ARMS = [((-0.5, -0.3), (-0.5, 0.5)), ((-0.5, 0.5), (-0.5, -0.3))]  # (x range, y range)
DIRECTION = (-1.0, -1.0)  # from the upper right, read off the paper's Fig. 12


def distance_to_l(x, y):
    """Euclidean distance to the L (0 inside)."""
    gaps = []
    for (x0, x1), (y0, y1) in ARMS:
        gaps.append(np.hypot(max(x0 - x, 0.0, x - x1), max(y0 - y, 0.0, y - y1)))
    return min(gaps)


def inside_l(points):
    """Whether each point lies in the L (closed)."""
    x, y = points[:, 0], points[:, 1]
    return np.any(
        [(x >= x0) & (x <= x1) & (y >= y0) & (y <= y1) for (x0, x1), (y0, y1) in ARMS],
        axis=0,
    )


# %% The nested meshes: the coarsest has the sizes x 2^(N_LEVELS - 1)
def mesh_size(x, y):
    """Graded from the obstacle to the square, on the coarsest level."""
    to_obstacle = distance_to_l(x, y)
    to_square = max(1.0 - max(abs(x), abs(y)), 0.0)
    t = to_obstacle / max(to_obstacle + to_square, 1e-12)
    return 2 ** (N_LEVELS - 1) * (H_OBS + (H_EXT - H_OBS) * t)


print("meshes", flush=True)
t0 = time.perf_counter()
square = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
macro = macro_mesh_from_loops(
    square,
    holes=[L_SHAPE],
    order=2,
    mesh_size=mesh_size,
    smooth=False,  # segments between the corners, not a spline through them
)
t0 = timed(f"gmsh: coarsest mesh (sizes x {2 ** (N_LEVELS - 1)})", t0)
hierarchy_meshes = mesh_hierarchy(macro, n_levels=N_LEVELS)
t0 = timed(f"mesh hierarchy: {N_LEVELS - 1} refinements 1-to-4", t0)


def zero(x):
    return scimba.xp.zeros(4)  # (E_re, E_im)


incident = PlaneWave(K0, DIRECTION)


def model(shift, outer_condition):
    pde = AbstractPhysicalWeakModel(dim=2)
    pde.add_weak_form("main", MaxwellWeakForm(K0, shift=shift))
    pde.add_boundary_condition("obstacle", Dirichlet(zero))
    pde.add_boundary_condition("outer", outer_condition)
    return pde


def shifted_scheme(level_macro):
    """One level of the preconditioner: the shifted operator on that mesh."""
    start = time.perf_counter()
    mesh = UnstructuredMesh.from_macro_mesh(
        level_macro, UnitSquareTensorized(dim=2, order=2 * ORDER + 4)
    )
    mesh.label_boundary("obstacle", lambda p: np.abs(p).max(axis=1) < 0.9)
    mesh.label_boundary("outer", lambda p: np.abs(p).max(axis=1) >= 0.9)
    layout = nedelec_dof_layout(ORDER)
    basis = AnalyticBasis(
        nb_basis=layout.nb_local_dofs(2),
        out_dim=2,
        mesh=mesh,
        basis_type="field",
        local_basis=lambda y, i, m: local_nedelec_basis(
            y, i, m, order=ORDER, out_dim=2
        ),
        local_basis_by_logical=lambda y, i, m: local_nedelec_basis_by_logical(
            y, i, m, order=ORDER, out_dim=2
        ),
        dof_layout=layout,
    )
    variables = VariablesVectorElement(
        basis=basis, nb_variables=2, n_fields=2, dof_map=UnstructuredFaceDofMap
    )
    scheme = EllipticFEscheme(
        model(SHIFT, MaxwellImpedance(K0, incident=incident)), variables
    )
    SCHEME_SECONDS.append(time.perf_counter() - start)
    return scheme


def potential(mesh):
    """Hiptmair's potential space on a level: Q_{ORDER+1}, whose gradients lie in Nedelec_ORDER."""
    return lagrange_space(mesh, ORDER + 1, dof_map=UnstructuredNodalDofMap)


print("preconditioner", flush=True)
t0 = time.perf_counter()
hierarchy = build_hierarchy_nested(shifted_scheme, hierarchy_meshes)
TIMINGS["levels: meshes, bases, DOF maps, schemes"] = sum(SCHEME_SECONDS)
print(
    f"  [{sum(SCHEME_SECONDS):6.1f} s] levels: meshes, bases, DOF maps, schemes "
    f"({', '.join(f'{v:.1f}' for v in SCHEME_SECONDS)} s, coarse first)",
    flush=True,
)
# The rest of the hierarchy build, the schemes' share taken out.
t0 = timed(
    "levels: transfers, fine blocks, Galerkin coarse blocks", t0 + sum(SCHEME_SECONDS)
)
multigrid = MG(
    hierarchy,
    HiptmairSmoother(potential, omega=0.35, omega_aux=1.0),
    nu_pre=2,
    nu_post=2,
    own_operator=True,  # the cycle smooths the shifted operator, not FGMRES's
)
finest = hierarchy.levels[-1].scheme
t0 = timed("multigrid setup: Hiptmair (G, node blocks), coarsest factorisation", t0)
print(f"  DOFs per level: {[level.n_dofs for level in hierarchy.levels]}", flush=True)
solver = LinearKrylov(
    tol=1e-8, cg_solver="fgmres:50", preconditioner=multigrid, max_iter_linear=1500
)


def solve(outer_condition, label):
    """The unshifted problem on the finest mesh, FGMRES + one V-cycle."""
    scheme = copy.copy(finest)
    scheme.pde = model(0.0, outer_condition)
    t = time.perf_counter()
    dofs, report = EllipticFEscheme.solve_pure(scheme, solver=solver)
    dofs = scimba.block_until_ready(dofs)
    timed(f"{label}: assembly + FGMRES (compilation included)", t)
    print(
        f"           FGMRES {int(report.n_linear)} iterations, converged "
        f"{bool(report.converged)}",
        flush=True,
    )
    return scheme, dofs


def resolve(scheme, label):
    """The same solve again, already compiled: what a new right-hand side costs."""
    t = time.perf_counter()
    dofs, _ = EllipticFEscheme.solve_pure(scheme, solver=solver)
    scimba.block_until_ready(dofs)
    timed(f"{label}: assembly + FGMRES again (compiled)", t)


# %% Solve, then evaluate on a grid
label = "paper's condition"
print(label, flush=True)
scheme, dofs = solve(MaxwellImpedance(K0, incident=incident), label)
resolve(scheme, label)
variables = scheme.variables
print("grid", flush=True)
t0 = time.perf_counter()
grid_x, grid_y = np.meshgrid(
    np.linspace(-0.995, 0.995, N_GRID), np.linspace(-0.995, 0.995, N_GRID)
)
grid = np.stack([grid_x.ravel(), grid_y.ravel()], axis=-1)
outside = ~inside_l(grid)
points = scimba.xp.asarray(grid[outside])
cells, preimages, _ = finest.variables.mesh.locate(points)
t0 = timed(f"point location of {len(points)} grid points", t0)
values = np.asarray(
    scimba.vmap(
        lambda c, x, x_hat: VariablesVectorElement.local_expansion_pure(
            variables, dofs, c, x, x_hat
        )
    )(cells, points, preimages)
)
t0 = timed("field on the grid", t0)
total = np.full((len(grid), 2), np.nan + 0j)
total[outside] = values[:, :2] + 1j * values[:, 2:]
e_incident = np.full((len(grid), 2), np.nan + 0j)
e_incident[outside] = np.asarray(scimba.vmap(incident)(points))
scattered = total - e_incident

# %% Figures, once everything is computed
print("figures", flush=True)
t0 = time.perf_counter()
shape = grid_x.shape


def panel(ax, values, title):
    # The 99.5th percentile, not the maximum: the field is singular at the
    # corners of an obstacle, and a few peaks there would flatten the rest of
    # the map into the middle of the colour scale.
    bound = np.nanpercentile(np.abs(values), 99.5)
    image = ax.pcolormesh(
        grid_x, grid_y, values.reshape(shape), cmap=CMAP, vmin=-bound, vmax=bound
    )
    plt.colorbar(image, ax=ax, extend="both")
    ax.add_patch(plt.Polygon(L_SHAPE, color="white"))
    ax.set_aspect("equal")
    ax.set_title(title)


# The paper's Fig. 12 shows the x and y components (scattered, as read above).
fig, axes = plt.subplots(2, 3, figsize=(20, 12))
panel(axes[0, 0], scattered[:, 0].real, "scattered field, Re E_x")
panel(axes[0, 1], scattered[:, 1].real, "scattered field, Re E_y")
panel(axes[1, 0], total[:, 0].real, "total field, Re E_x")
panel(axes[1, 1], total[:, 1].real, "total field, Re E_y")
corner_ids = [0, 2, 8, 6]  # corners of an order-2 cell, in turn
finest_macro = hierarchy_meshes.levels[-1]
quads = np.asarray(finest_macro.nodes)[np.asarray(finest_macro.cells)[:, corner_ids]]
for ax, limits, title in (
    (axes[0, 2], (-1, 1, -1, 1), f"finest mesh: {len(quads)} cells, 1/20 to 1/10"),
    (axes[1, 2], (-0.6, 0.0, -0.6, 0.0), "zoom: the re-entrant corner"),
):
    ax.add_collection(
        PolyCollection(quads, facecolors="none", edgecolors="k", linewidths=0.15)
    )
    ax.add_patch(plt.Polygon(L_SHAPE, color="0.7"))
    ax.set_xlim(limits[0], limits[1])
    ax.set_ylim(limits[2], limits[3])
    ax.set_aspect("equal")
    ax.set_title(title)
fig.suptitle(
    f"PEC L-shaped obstacle, k0 = 10 pi, incidence d = -(1, 1)/sqrt(2), "
    f"Nedelec_{ORDER}, FGMRES + shifted multigrid"
)
fig.tight_layout()
fig.savefig(_HERE / "scattering_l_shape_mg.png", dpi=110)
timed("figures", t0)
print(f"total {time.perf_counter() - T_START:.1f} s, of which:")
for phase, seconds in TIMINGS.items():
    print(f"  {seconds:6.1f} s  {phase}")
plt.show()
