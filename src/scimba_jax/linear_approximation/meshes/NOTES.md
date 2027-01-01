# linear_approximation/meshes: design notes

Docstrings say what the code does; this file says why it is written that way.

## Index (split into `notes/`)

This file is the index of the design notes. The full text lives in themed files under `notes/`; sections are verbatim and in chronological order within each file. New decisions go to the themed file that fits (or a new one), then one line below.

Current state: read the latest dated section of the theme you touch. Open items: search `notes/` for "Not done", "Open" or "TODO".

### [Cartesian, rectilinear, product meshes](notes/cartesian_and_product_meshes.md)

- Cartesian mesh (`mesh.py`)
- Product meshes (`tensor_mesh.py`)
- Cartesian constructor (`cartesian_mesh.py`)
- Rectilinear meshes (`cartesian_mesh.rectilinear_mesh`, 2026-10-26)
- Background grid per axis (`background_grid`, 2026-11-12)
- Face index to multi-index, one program per mesh shape (2026-11-17)
- Reasons moved from docstrings (`mesh.py`, `tensor_mesh.py`, 2026-11-18)

### [Unstructured meshes, Gmsh, cell maps, quad fill](notes/unstructured_and_cell_maps.md)

- Unstructured meshes (`unstructured_mesh.py`)
- Gmsh files (`gmsh_io.py`, `gmsh_shapes.py`, 2026-10-12)
- One family of cells (`cell_family.py`, 2026-11-06)
- Unstructured meshes from cell maps (`cell_maps.py`, 2026-11-06)
- Spline cells, poles, any refinement ratio (`cell_maps.py`, 2026-11-08)
- Conforming quadrilateral fill (`quad_fill.py`, 2026-11-06)
- Ratio-2 chains (`cell_maps.refinement_chain`, 2026-11-09)
- Reasons moved from docstrings: unstructured meshes and Gmsh (2026-11-18)
- Reasons moved from docstrings: cell families, cell maps, quad fill (2026-11-18)
- Near-duplicates unified: storage pipeline in `StorageModes`, corners, product map (2026-11-18)
- Coons jets and cell criteria (`cell_maps.py`, 2026-11-26)
- A closed surface filled with hexahedra, affine split (`gmsh_hex_from_surface`, `split_simplices`, 2026-11-27)
- Curved hexahedra through Gmsh's quadratic tetrahedra (`curve_split`, `elevate_order`, 2026-11-27)

### [Block-structured meshes and point location](notes/block_structured_and_point_location.md)

- Block-structured meshes (`block_structured_mesh.py`)
- Point location (`point_location.py`)
- Point location on a surface: four candidates (2026-10-15)
- Point location: repair on a small budget first (2026-10-14)
- Block locator built on first use (2026-11-07, perf pass 5)
- Bucket candidates, the default of unstructured meshes; the old walk was wrong on thin curved / pole cells (2026-11-16)
- `UnstructuredMesh.find_cell_index` through the locator (2026-11-18)
- Reasons moved from docstrings (`block_structured_mesh.py`, `point_location.py`, 2026-11-18)
- Rough preimage from the nearest corner (2026-11-26)

### [Surface meshes and level-set masks](notes/surface_meshes_and_masks.md)

- Surface meshes (`manifold_mesh.py`)
- Fixed-shape level-set masks (`levelset_masks.py`)

### [Moved meshes](notes/moved_meshes.md)

- Meshes moved by a displacement or a velocity field (`moved_mesh.py`, 2026-11-21)

### [Reasons moved from private docstrings](notes/private_docstring_reasons.md)

- One section per function, 2026-11-18
