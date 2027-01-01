# Moved meshes (`moved_mesh.py`, `mapping/displacement_map.py`, 2026-11-21)

## What a moved mesh is, per class
- `Mesh` (and every patch of a `BlockStructuredMesh`): the same grid, the
  mapping replaced by `DisplacedMap(mesh, field)`, `y -> F(y) + s u(F(y))`
  with `y` the logical point. `u` is read in the cell `y` falls in
  (`_cells_from_logical`, `evaluate_at_unit_point_pure`): no point location,
  exact for any field the grid's spaces hold (Lagrange, B-splines). The space
  built on the moved grid keeps its DOF numbering, the side names and the
  structured multigrid (`build_hierarchy_structured`) still apply.
- `UnstructuredMesh`: new nodes. Each cell is sampled on the lattice of
  degree `q = max(p, k)` (geometry `p`, field `k`) and numbered with
  `number_lattice_nodes` (the idiom of `mesh_hierarchy.refine_lagrange_cells`).
  The moved cell map is then `x + u(x)` exactly for a Lagrange field. When
  `q = p` the connectivity is kept as it is (face ids, groups and an
  isoparametric space's numbering unchanged); when `q > p` the boundary groups
  are re-labelled by (cell, local face), as `mesh_hierarchy._inherit_groups`.
  A gap on shared nodes larger than `1e-8` of the size raises: the field was
  not continuous.
- `BlockStructuredMesh`: patch by patch, one field per patch (or one callable).
  The container sits in the `aux_data` of a block scheme and is compared by
  `_eq_key`: a moved one carries a `_geometry_key` (digest of the fields'
  arrays), otherwise it would compare equal to the unmoved one.
- DG fields are refused (they would tear the mesh).

## Mapping, not mesh
- "The mesh is not differentiable, its mapping is": `DisplacedMap` and
  `FlowMap` are pytrees whose leaves are the field's DOFs, so a structured
  mesh carrying them is differentiable in the motion. The unstructured nodes
  are computed on the host (not differentiable).
- `DisplacedMap.backward` is Newton from the unmoved preimage
  (`newton_iters`, 8 by default; round-off on the tests).

## Velocity fields
- `flowed_mesh(mesh, v, dt, n_steps, flow=None)`: `FlowMap` runs the existing
  one-step flows (`Rk4Flow` by default, any `_OneStepFlow` given) on physical
  points, the field evaluated with point location
  (`local_evaluate_pure`). Composed after the mapping on structured meshes,
  applied to the nodes of an unstructured mesh. The inverse is the same flow
  with `-dt` (`with_dt`): exact up to the scheme's error.
- A rigid rotation keeps the area to `1e-10` with RK4 (tests).

## Tests
`tests/test_jax/linear_approximation/test_moved_mesh.py`: affine motions
(callable, Lagrange on the three classes, splines) give `det(I + A)` times the
area and the exact map; Q3 on a Q2 mesh raises the order; a moved grid is
solved on (Q1 reproduces a linear harmonic); RK4 flows of a rotation.
