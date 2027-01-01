"""Macro-mesh of the **backward-facing step** channel: GMSH-auto vs hand-built.

Left panel: :func:`~scimba_jax.mapping.macro_mesh.macro_mesh_from_points` on the
6 corners of the step channel: a narrow inlet duct (only the upper part of the
full channel height) that suddenly expands at ``x=0`` to the full height, the
standard Navier-Stokes recirculation-behind-a-step benchmark geometry.
``smooth=False`` keeps the corners exact (straight segments); GMSH's automatic
recombination still produces however many quads its heuristic wants.

Right panel: the step channel is **rectilinear** (axis-aligned edges only,
same shape class as the L-shape): same automatic
:func:`~scimba_jax.mapping.macro_mesh.macro_mesh_rectilinear` decomposition,
no manual corner-picking, gives the same natural 3 blocks GMSH won't.

Needs the optional ``mesh`` extra (meshio/gmsh) for the left panel only.
Saves ``macro_mesh_step.png`` next to this file.
"""

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import scimba
from scimba_jax.mapping.macro_mesh import macro_mesh_from_points, macro_mesh_rectilinear

ORDER = 3  # geometry degree for the GMSH panel (all straight edges here anyway)
MESH_SIZE = 0.6

L_IN, L_OUT = 3.0, 8.0  # inlet / outlet duct lengths
H, S = 1.0, 0.5  # full channel height, step height (inlet occupies [S, H])

# Step-channel corners, CCW, step corner at the origin.
_CORNERS = np.array(
    [
        [-L_IN, S],
        [-L_IN, H],
        [L_OUT, H],
        [L_OUT, 0.0],
        [0.0, 0.0],
        [0.0, S],
    ]
)


# %% Reference-space samples reused for drawing.
_REF_GRID = scimba.xp.stack(
    scimba.xp.meshgrid(scimba.xp.linspace(0, 1, 5), scimba.xp.linspace(0, 1, 5)),
    axis=-1,
).reshape(-1, 2)
_S_ = scimba.xp.linspace(0.0, 1.0, 30)
_ZERO, _ONE = scimba.xp.zeros_like(_S_), scimba.xp.ones_like(_S_)
_REF_EDGES = {
    0: scimba.xp.stack([_S_, _ZERO], -1),
    1: scimba.xp.stack([_ONE, _S_], -1),
    2: scimba.xp.stack([_S_, _ONE], -1),
    3: scimba.xp.stack([_ZERO, _S_], -1),
}
STRAIGHT, CURVED = "#4C78A8", "#F58518"


def patch_boundary(mapping):
    """Physical polyline of a patch's boundary loop (exact, via its mapping)."""
    loop = scimba.xp.concatenate(
        [_REF_EDGES[0], _REF_EDGES[1], _REF_EDGES[2][::-1], _REF_EDGES[3][::-1]]
    )
    return np.asarray(scimba.vmap(mapping.forward)(loop))


def draw(ax, mm):
    """Draw a MacroMesh: patches, sub-grids, and physical-boundary faces."""
    for i in range(mm.n_cells):
        m = mm.cell_mapping(i)
        col = STRAIGHT if mm.cell_types[i] == "bilinear" else CURVED
        bnd = patch_boundary(m)
        ax.fill(bnd[:, 0], bnd[:, 1], color=col, alpha=0.18)
        ax.plot(bnd[:, 0], bnd[:, 1], color=col, lw=0.8)
        grid = np.asarray(scimba.vmap(m.forward)(_REF_GRID))
        ax.plot(grid[:, 0], grid[:, 1], ".", color=col, ms=1.2)
    for patch, edge in mm.boundary_faces:
        seg = np.asarray(
            scimba.vmap(mm.cell_mapping(int(patch)).forward)(_REF_EDGES[int(edge)])
        )
        ax.plot(seg[:, 0], seg[:, 1], "r-", lw=2.0)
    ax.set_aspect("equal")


# %% Build + plot both versions, stacked (the channel is wide and short).
mm_gmsh = macro_mesh_from_points(
    _CORNERS, order=ORDER, mesh_size=MESH_SIZE, smooth=False
)
mm_auto = macro_mesh_rectilinear(_CORNERS)
print("GMSH auto:  ", mm_gmsh)
print("Rectilinear:", mm_auto)

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8))
for ax, mm, title in [
    (ax1, mm_gmsh, f"macro_mesh_from_points (GMSH auto): {mm_gmsh.n_cells} cells"),
    (ax2, mm_auto, f"macro_mesh_rectilinear (auto): {mm_auto.n_cells} cells"),
]:
    draw(ax, mm)
    ax.plot(*np.vstack([_CORNERS, _CORNERS[:1]]).T, "kx", ms=6, mew=1.5)
    ax.set_title(title)

fig.suptitle(
    "Backward-facing step: blue=bilinear, orange=curved, red=boundary",
    fontsize=13,
)
out = Path(__file__).with_name("macro_mesh_step.png")
fig.tight_layout()
fig.savefig(out, dpi=140)
print(f"\nSaved figure to {out}")

plt.show()
