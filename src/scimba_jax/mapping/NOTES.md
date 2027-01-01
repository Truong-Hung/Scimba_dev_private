# mapping: design notes

Docstrings say what the code does; this file says why.

## Index (split into `notes/`)

This file is the index of the design notes. The full text lives in themed files under `notes/`; sections are verbatim and in chronological order within each file. New decisions go to the themed file that fits (or a new one), then one line below.

Current state: read the latest dated section of the theme you touch. Open items: search `notes/` for "Not done", "Open" or "TODO".

### [Mappings, macro-meshes, hierarchies](notes/macro_meshes_and_mappings.md)

- Mappings (`mapping.py`)
- Quad mappings (`quad_mappings.py`)
- Macro-mesh (`macro_mesh.py`)
- Hexahedral macro-mesh (`hex_macro_mesh.py`, 2026-10-12)
- O-grid tube of variable radius (`macro_mesh_ogrid_tube`, 2026-11-29)
- Mesh hierarchies (`mesh_hierarchy.py`)
- `ReparametrisedMapping` (`reparametrised.py`, 2026-11-13, spline de Rham phase P2)
- Segment macro-meshes (`MacroMesh.from_segments`, 2026-11-13, spline de Rham P3)
- Lagrange functions from `scimba_jax/lagrange.py` (2026-11-18)
- O-grid disk with given rows (`generate_ogrid_disk_rows`, `concentrated_rows`, 2026-11-27): a radial grading

### [B-spline geometry and G^1 gluing](notes/bsplines_and_g1.md)

- B-spline geometry (`bsplines.py`, `bspline_fitting.py`, 2026-10-12)
- G^1 gluing (`bspline_gluing.py`, 2026-10-13)
- Analysis-suitable G^1 (`analysis_suitable.py`, 2026-11-03)

### [Moved meshes](../linear_approximation/meshes/notes/moved_meshes.md)

- `DisplacedMap`, `FlowMap` (`displacement_map.py`, 2026-11-21): a mesh moved by a field

### [Field mappings and fitting](notes/field_mappings.md)

- Field patch mappings (`field_mapping.py`, 2026-10-26, plan step S1)
- Field fitting (`field_fitting.py`, 2026-10-26, plan step S2)
- Inverse of a field mapping: a sampled seed (2026-10-31)
- `mapped_points`: padded field maps, and the inverse (2026-11-06)
