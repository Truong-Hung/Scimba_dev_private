"""Periodic homogenisation of an octet-truss cell, CG-FEM on hexahedra.

Reproduces EasyFEA's ``Homog5`` example (linear elasticity, ``E = 1``,
``nu = 0.3``, periodic fluctuation, six unit Mandel strains) with scimba's
FEM. EasyFEA meshes the cell with 11112 tetrahedra (TETRA4, microgen's
``octet_truss.msh``); scimba has quadrilateral and hexahedral cells only, so
the cell is meshed here with hexahedra (``gmsh_hex_octet_truss``: tetrahedra
split into four hexahedra, opposite faces periodic) and solved with Q1. A few
percent of difference to EasyFEA's matrix is the element and the mesh.

Geometry (microgen's octet-truss example, ``test_octet.dat``): unit cell,
struts of radius 0.1 along the 12 edges of the octahedron of face centres and
of radius 0.05 along the 24 half diagonals from the corners to the face
centres (the face diagonals). The cell volume ``|Y|`` is the bounding
box, 1; the void is not meshed.

``C_hom`` is the 6x6 Mandel matrix (shear entries ``1/sqrt(2)`` strains, so
``C_44`` is twice the engineering shear modulus), read off the scheme's
residual: with ``g_E = R_E(0)`` the load of strain ``E``,
``C_EF = (|Y_s| E:C:F + g_E . u_F) / |Y|`` (the symmetric bilinear form moves
``E`` to the test side; the rigid translations stay in the kernel, orthogonal
to the loads, so CG converges). The refinement study of C11, C12
and C44 is a benchmark: ``benchmarks/benchmarks_jax/homogenisation``.

The six cell problems are written with the user API: one weak form per unit
strain (``LinearElasticityWeakForm(macro_strain=E)``), an ``EllipticFEscheme``
each, solved by ``scheme.solve`` with a ``LinearKrylov`` CG preconditioned by a
two-level multigrid. The hexahedra come from splitting tetrahedra, and P1 on
those tetrahedra (``gmsh_mesh.simplices``) lies inside Q1 on the hexahedra: it
is the coarse level (Galerkin ``P^T A P``, about 1/16 of the DOFs, a dense LU
with the rigid translations lifted). The operator does not depend on the
strain, so one multigrid serves the six solves and the strain is a leaf of the
model: one compilation for the six. About 24 iterations per strain, against
2500-3700 for Jacobi-CG.

Usage: ``python solve_3d_homogenisation_octet_truss.py [mesh_size] [--vtu out_dir]``.
The mesh and deformed cells are drawn with matplotlib and shown at the end. With
``--vtu`` the six fluctuation fields are also written as one ``.vtu`` file
(meshio) and the pictures saved as PNG in ``out_dir``.
"""

# %%
import copy
import os
import sys
import time

import matplotlib.pyplot as plt
import meshio
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.basis.dof_map import (
    mesh_node_dofs,
    periodic_unstructured_nodal_dof_map,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.gmsh_shapes import gmsh_hex_octet_truss
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers import LinearKrylov
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.smoothers import ChebyshevSmoother
from scimba_jax.linear_approximation.transfer.hierarchy import (
    Hierarchy,
    level_from_scheme,
)
from scimba_jax.linear_approximation.transfer.sparse import (
    galerkin_matrix_level,
    simplex_coarse_transfer,
)
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.linear_elasticity_weak_form import (  # noqa: E501
    LinearElasticityWeakForm,
    isotropic_mandel_stiffness,
    lame_parameters,
    mandel_basis,
)

YOUNG, POISSON = 1.0, 0.3
STRUT_RADIUS, FACE_STRUT_RADIUS, CELL = 0.1, 0.05, 1.0
ARGS = list(sys.argv[1:])
OUT_DIR = ARGS.pop(ARGS.index("--vtu") + 1) if "--vtu" in ARGS else None
if "--vtu" in ARGS:
    ARGS.remove("--vtu")
MESH_SIZE = float(ARGS[0]) if ARGS else 0.15

# EasyFEA Homog5 (TETRA4, 11112 elements), Mandel order 11 22 33 12 13 23.
EASYFEA = np.array(
    [
        [0.0798, 0.0339, 0.0339, 0.0, 0.0, 0.0],
        [0.0339, 0.0797, 0.0339, 0.0, 0.0, 0.0],
        [0.0339, 0.0339, 0.0798, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0669, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0670, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0669],
    ]
)

# %% Mesh: all hexahedra, periodic.
gmsh_mesh = gmsh_hex_octet_truss(
    STRUT_RADIUS, CELL, MESH_SIZE, face_strut_radius=FACE_STRUT_RADIUS
)
mesh = gmsh_mesh.unstructured_mesh(UnitSquareTensorized(dim=3, order=2))
print(f"mesh: {gmsh_mesh.n_cells} hexahedra, {len(gmsh_mesh.nodes)} nodes")

# %% The space: Q1 displacement, periodic on the three pairs of faces.
dof_map = periodic_unstructured_nodal_dof_map({a: (0.0, CELL) for a in range(3)})
space = lagrange_space(mesh, 1, 3, basis_type="field", dof_map=dof_map)

# %% The physics: one cell problem per unit Mandel strain E, the periodic
# fluctuation u of -div sigma(E + eps(u)) = 0 (no boundary condition).
mu, lam = lame_parameters(YOUNG, POISSON)
strains = scimba.xp.asarray(mandel_basis(3))  # (6, 3, 3), a leaf of each model


def cell_model(strain):
    """The physics of one cell problem: its weak form carries the strain."""
    form = LinearElasticityWeakForm(dim=3, mu=mu, lam=lam, macro_strain=strain)
    return AbstractPhysicalWeakModel.from_weak_form(form)


def cell_problem(scheme, strain):
    """The scheme of one strain: the shared scheme with that strain's model.

    The scheme (space, DOF tables) is built once outside the batch; only the
    model, whose leaf is the strain, changes from one member to the next.
    """
    member = copy.copy(scheme)
    member.pde = cell_model(strain)
    return member


scheme = EllipticFEscheme(cell_model(strains[0]), space)
# The loads g_E = R_E(0) (the residual at u = 0): the operator is the same for
# the six, the load is the strain's.
loads = np.stack(
    [np.asarray(cell_problem(scheme, s).assembly_scheme()).ravel() for s in strains]
)

# %% The solver: CG preconditioned by a two-level multigrid, P1 on the
# tetrahedra the hexahedra were split from as the coarse level.
level = level_from_scheme(scheme)
transfer = simplex_coarse_transfer(space, gmsh_mesh.simplices)
coarse = galerkin_matrix_level(level, transfer)
multigrid = MG(
    Hierarchy([coarse, level], [transfer]),
    ChebyshevSmoother(lower_fraction=0.1),
    nu_pre=3,
    nu_post=3,
    coarse_kernel="constants",  # the rigid translations of the periodic cell
)
TOL = 1e-8 * float(np.linalg.norm(loads, axis=1).max())


def cg_multigrid(multigrid):
    """The solver: CG to TOL, preconditioned by the multigrid."""
    return LinearKrylov(
        tol=TOL, cg_solver="lax", preconditioner=multigrid, max_iter_linear=1000
    )


# %% Solve the six cell problems in one batch (one vmap, one compilation): the
# strains are the batched leaves, the scheme and the multigrid are shared.
# The multigrid is a pytree (an argument, not a constant of the program); the
# solver around it is built inside.
@scimba.jit
def solve_cells(scheme, multigrid, strains):
    return EllipticFEscheme.solve_pure_batch(
        cell_problem, scheme, strains, solver=cg_multigrid(multigrid)
    )


for call in ("first call (compilation included)", "second call"):
    start = time.perf_counter()
    dofs, report = scimba.block_until_ready(solve_cells(scheme, multigrid, strains))
    print(f"six cell problems, {call}: {time.perf_counter() - start:.2f} s")
solutions = np.asarray(dofs).reshape(len(strains), -1)  # (6, n_dofs)
print(
    f"periodic DOFs {solutions.shape[1]}, coarse DOFs {coarse.n_dofs}; "
    f"multigrid-CG iterations {np.asarray(report.n_linear).tolist()}, "
    f"converged {bool(np.all(np.asarray(report.converged)))}"
)

# %% The Mandel stiffness: C_EF = (|Y_s| C_iso(E, F) + g_E . u_F) / |Y|.
solid = float(np.asarray(mesh.evaluate_mesh_weights_points()[0]).sum())
C = isotropic_mandel_stiffness(3, YOUNG, POISSON) * solid + loads @ solutions.T
C = 0.5 * (C + C.T) / CELL**3
print(f"solid fraction {solid / CELL**3:.4f}")

np.set_printoptions(precision=4, suppress=True, linewidth=120)
print("\nC_hom (scimba, Q1 hexahedra):")
print(C)
print("\nC_hom (EasyFEA Homog5, TETRA4):")
print(EASYFEA)

# %% Comparison on the three independent cubic entries.
c11, c12, c44 = (
    np.mean(np.diag(C)[:3]),
    np.mean(C[[0, 0, 1], [1, 2, 2]]),
    np.mean(np.diag(C)[3:]),
)
ref11, ref12, ref44 = 0.0798, 0.0339, 0.0669
print(f"\n{'':>5}{'scimba':>10}{'EasyFEA':>10}{'rel. diff':>11}")
for name, value, ref in (
    ("C11", c11, ref11),
    ("C12", c12, ref12),
    ("C44", c44, ref44),
):
    print(f"{name:>5}{value:>10.4f}{ref:>10.4f}{(value - ref) / ref:>+11.1%}")
print(f"largest off-pattern coupling {np.abs(C[:3, 3:]).max():.1e}")


# %% Pictures (shown, and saved with ``--vtu out_dir``) and the optional VTU file.
def hex_strain_energy(nodes_cell, total_disp_cell, strain, mu, lam):
    """Strain energy density at the centre of each trilinear hexahedron.

    Args:
        nodes_cell: ``(n_cells, 8, 3)`` node coordinates, tensor order.
        total_disp_cell: ``(n_cells, 8, 3)`` fluctuation nodal values.
        strain: ``(3, 3)`` macroscopic strain.
        mu: Lame shear modulus.
        lam: Lame first parameter.

    Returns:
        ``(n_cells,)`` of ``(mu eps:eps + lam tr(eps)^2 / 2)``.
    """
    sign = np.array([[(a >> (2 - ax)) & 1 for ax in range(3)] for a in range(8)])
    sign = 2.0 * sign - 1.0  # (8, 3) reference corner signs
    dn = 0.125 * sign  # dN_a/dxi at the centre
    jac = np.einsum("cad,ae->cde", nodes_cell, dn)  # dx_d / dxi_e
    grad_n = np.einsum("ced,ae->cad", np.linalg.inv(jac), dn)  # dN_a / dx_d
    grad_u = np.einsum("cai,cad->cid", total_disp_cell, grad_n)
    eps = strain + 0.5 * (grad_u + grad_u.transpose(0, 2, 1))
    tr = np.trace(eps, axis1=1, axis2=2)
    return mu * np.einsum("cij,cij->c", eps, eps) + 0.5 * lam * tr**2


def boundary_quads(cells):
    """Quad faces owned by a single hexahedron, as node ids in a cycle.

    Args:
        cells: ``(n_cells, 8)`` node ids in tensor order (index ``4 i + 2 j + k``).

    Returns:
        ``(n_faces, 4)`` node ids.
    """
    quads = []
    for axis in range(3):
        b, c = [o for o in range(3) if o != axis]
        for side in (0, 1):
            cyc = []
            for ib, ic in ((0, 0), (1, 0), (1, 1), (0, 1)):
                idx = [0, 0, 0]
                idx[axis], idx[b], idx[c] = side, ib, ic
                cyc.append(4 * idx[0] + 2 * idx[1] + idx[2])
            quads.append(cells[:, cyc])
    quads = np.concatenate(quads)
    key = np.sort(quads, axis=1)
    _, inverse, count = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    return quads[count[inverse.ravel()] == 1]


if OUT_DIR is not None:
    os.makedirs(OUT_DIR, exist_ok=True)
nodes = np.asarray(gmsh_mesh.nodes, dtype=float)
cells = np.asarray(mesh.cells)
names = ["11", "22", "33", "12", "13", "23"]
node_dof = mesh_node_dofs(space, mesh)  # periodic twins share one DOF
fluct = solutions.reshape(6, -1, 3)[:, node_dof]  # (6, nodes, 3)
fluct[:, node_dof < 0] = 0.0
total = np.einsum("kij,nj->kni", strains, nodes) + fluct
point_data, cell_data = {}, {}
for k, name in enumerate(names):
    point_data[f"u_{name}"] = fluct[k]
    point_data[f"total_{name}"] = total[k]
    cell_data[f"energy_{name}"] = [
        hex_strain_energy(nodes[cells], fluct[k][cells], strains[k], mu, lam)
    ]
vtk_order = [0, 4, 6, 2, 1, 5, 7, 3]  # tensor order -> VTK hexahedron
if OUT_DIR is not None:
    meshio.Mesh(
        nodes, [("hexahedron", cells[:, vtk_order])], point_data, cell_data
    ).write(os.path.join(OUT_DIR, "octet_truss_homogenisation.vtu"))

quads = boundary_quads(cells)
print(f"{len(quads)} boundary quads")


def draw(path, title, coords, values, label):
    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(projection="3d")
    norm = Normalize(vmin=float(values.min()), vmax=float(values.max()))
    face_val = values[quads].mean(axis=1)
    poly = Poly3DCollection(
        coords[quads],
        facecolors=plt.cm.viridis(norm(face_val)),
        edgecolors="k",
        linewidths=0.05,
    )
    ax.add_collection3d(poly)
    lo, hi = coords.min(axis=0), coords.max(axis=0)
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(hi - lo)
    ax.view_init(elev=22, azim=35)
    ax.set_title(title)
    fig.colorbar(
        ScalarMappable(norm=norm, cmap="viridis"), ax=ax, shrink=0.6, label=label
    )
    if OUT_DIR is not None:
        fig.savefig(os.path.join(OUT_DIR, path), dpi=150, bbox_inches="tight")


draw(
    "mesh.png",
    f"octet truss cell, {gmsh_mesh.n_cells} hexahedra",
    nodes,
    nodes[:, 2],
    "z",
)
for k in (0, 3):
    mag = np.linalg.norm(total[k], axis=1)
    amp = 0.15 / mag.max()
    draw(
        f"deformed_E{names[k]}.png",
        f"E{names[k]} (displacement x{amp:.2f}), colour |E x + u|",
        nodes + amp * total[k],
        mag,
        "|E x + u|",
    )
if OUT_DIR is not None:
    print(f"VTU and PNG written in {OUT_DIR}")
plt.show()  # no-op under a non-interactive backend (MPLBACKEND=Agg)
