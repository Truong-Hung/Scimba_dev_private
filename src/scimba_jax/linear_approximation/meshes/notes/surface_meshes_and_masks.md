# linear_approximation/meshes: Surface meshes and level-set masks

Themed part of the design notes of this folder (index: `../NOTES.md`). Sections are verbatim, in chronological order.

## Surface meshes (`manifold_mesh.py`)

### Faces of a surface: topology only (2026-10-11)
- A `ManifoldMesh` with 2-D cells builds its faces (the edges): `faces_left/right`,
  local edge, orientation, from the connectivity alone (`_build_faces`). An edge
  element (Nedelec, RT) is glued by them (`UnstructuredFaceDofMap`). Cubed sphere:
  `12 n^2` edges (Euler), none external, the six cube faces consistently oriented
  (outward normal). `storage=False` keeps the face storage off.

### Faces of a surface: geometry (2026-10-11)
- Written for the fully discontinuous shallow water scheme
  (`src/scimba_climate_jax/shallow_water/discontinuous.py` of the scimba-climate-dev repository); a finite-volume scheme on the sphere
  reads the same two methods.
- `_local_weights_points_interface`: the length element of the edge curve is
  `|J t_ref|`, `t_ref` the reference axis along the edge (`1 - |n_ref|`). The volume
  formula (`det J |J^-T n_ref|`, Nanson) needs a square Jacobian; in 2-D it is the
  same number, `|J t_ref|`, written without the inverse.
- `_local_unit_normals_interface`: the co-normal `J (J^T J)^-1 n_ref`, normalised. It
  is orthogonal to the edge (`(J G^-1 n_ref) . (J t_ref) = n_ref . t_ref = 0`), lies
  in the left cell's tangent plane and points out of it (`. J n_ref = |n_ref|^2 > 0`).
  On a square Jacobian it is the volume co-normal `J^-T n_ref` up to normalisation.
- Both sides of an edge parametrise the same curve (the shared nodes fix the Q2 edge),
  so the weights and points agree exactly (measured `|x_L - x_R| = 0`), and a flux
  that writes one vector for both sides conserves the mass to round-off. The tangent
  planes do NOT agree: the Q2 sphere has a kink at every edge, `|m_L + m_R|` 2.5e-2,
  7.1e-3, 1.9e-3 at C6, C12, C24 (O(h^2), the normal's geometric error). A DG scheme
  passes the left co-normal only (the right side receives minus the flux), so what
  to do with the kink is the flux's business: the shallow water flux projects both
  traces and the co-normal onto the sphere's own tangent plane.
- Checked: total edge length against the great-circle arcs (converging), co-normals
  outward and O(h^2)-tangent, and SIPG `-Lap_s u + u = 3 z` at order 3 (1.6e-3, 1.9e-4
  at C2, C4) in `test_manifold_mesh.py`.
- A product of manifolds (cells of dimension > 2) still builds none: the base class
  would give it a volume point locator that does not apply (measured: the product
  test broke).
- A velocity direction on `S^2`, a shell on a sphere, a plate in space: the
  cells are two-dimensional and their nodes are not. Reference cell, shape
  functions, quadrature nodes and cell location already speak the intrinsic
  dimension; only the coordinates speak the ambient one. Hence a subclass of
  `UnstructuredMesh` that overrides exactly the places where the two were
  conflated, instead of a parallel hierarchy.
- `dim` is the intrinsic dimension because that is what the bases, the
  quadrature and the reference cell mean by it; renaming it would change every
  one of them.
- Volume element: a `(ambient, intrinsic)` Jacobian has no determinant; the
  area it stretches a reference cell to is the Gram determinant
  `sqrt(det(J^T J))`. On a square Jacobian it agrees with `|det J|`; the two
  are written apart because the generic one is more expensive and the
  ordinary mesh should not pay for it.
- (Superseded 2026-10-11, see above.) Faces used to be refused: a face of a
  surface is a curve, its normal lies in the tangent plane (a co-normal), and
  Nanson's formula for it differs from the square-Jacobian one. The two face
  methods are now overridden for 2-D cells; cells of higher dimension still
  build no faces.
- `_local_weights_points(ref_rule=...)` short-circuits the volume storage:
  the stored geometry is that of the mesh's quadrature points. Lobatto
  condensation needs it (integrating at the basis nodes makes the mass
  diagonal, and those are not the Gauss points; see `variables/mass.py`).
- `cell_extent` uses column norms: a row of the Jacobian is one ambient
  coordinate's sensitivity, and the bases want one length per reference
  direction.
- `local_inverse_expansion` solves `J dx = y - F(x_hat)` by least squares
  (the system is overdetermined: an ambient point generally has no preimage,
  the nearest one is wanted). This is what makes a basis differentiable on a
  surface, and its derivative is the tangential gradient: a function defined
  only on the surface says nothing about the normal direction, so any weak
  form written here is a surface weak form. `J^T J` is invertible because the
  cell map has full column rank (no degenerate cells), which is why the cubed
  sphere is used instead of a latitude-longitude grid. The `geom` argument
  only matches the signature every basis calls: an ordinary mesh's storage
  has a square `jac` and does not fit, so a manifold stores nothing today.
- `local_inverse_mapping` / `find_cell_index` are refused: the nearest point
  of a cell is a least-squares problem with its own failure modes, which the
  Newton written for a square system does not handle. Evaluation from unit-cell points (the
  fast path anyway) needs none of it.
- `cubed_sphere`: a latitude-longitude mesh has a coordinate singularity at
  each pole where cells degenerate and the Jacobian drops rank. The cube-face
  map is a diffeomorphism with a bounded Jacobian everywhere. Equiangular
  spacing keeps cell sizes within a factor of about two; equispacing on the
  cube face makes the corner cells much smaller than the central ones.
  Degree 1 gives a polyhedron whose area is short of `4 pi r^2`. The patches
  meet exactly along shared edges, so `tol` only separates distinct nodes.

## Fixed-shape level-set masks (`levelset_masks.py`)
- `LevelSetClassifier` answers with lists of indices (`interior_cells`,
  `cut_faces`, ...), whose length depends on the level set. Measured on a
  32x32 mesh: a circle of radius 0.20 leaves 52 active cells, radius 0.35
  leaves 120, so `jit` and `vmap` both refuse
  (`NonConcreteBooleanIndexError: Array boolean indices must be concrete`).
- Rewriting the `numpy` as `jnp` would not help: `where(tags == k)[0]` has a
  data-dependent length whatever the library. The output has to change: one
  value per cell, always.
- The smooth weights matter as much. A hard tag is a step function of the
  level set: its derivative is zero almost everywhere. Measured, the gradient
  of a hard-selected active area with respect to the radius is exactly `0.0`,
  and nothing raises. A smooth weight restores it: 1930.2 against an exact
  `2 pi r N^2 = 1930`.
- The phiFEM formulation itself is unchanged: the boundary precision comes
  from multiplying by `phi`. Only the choice of cells is softened (the half of
  Allaire's fictitious-domain idea worth borrowing; the other half, weakening
  the material, would throw phiFEM's accuracy away).
- `cell_vertices` is pure geometry, computed once and reused for every member
  of a batch; recomputing it per level set would put the mesh inside the
  traced loop for nothing.
- `cell_tags` was checked identical to `LevelSetClassifier` on a circle.
  Since 2026-10-04 the classifier calls `cell_vertices` and `cell_tags`
  itself (the tag constants moved here to avoid a circular import), reads
  face neighbours with `face_neighbors_numpy` and evaluates `phi` at the face
  ends through `_face_endpoints`: identical cell tags, face tags and
  endpoints on three cases (identity circle, stretched circle, five-petal
  flower). Its face tags stay its own: it re-evaluates `phi` on doubly cut
  faces, which `face_tags_from_cells` deliberately does not.
- `smooth_active_weight`: `epsilon` is a modelling choice. Too small and the
  ramp is a step again (the gradient carries information only in a thin
  band); too large and the geometry is blurred at that scale. For a signed
  distance it is a length.
- `face_tags_from_cells` reads the neighbours instead of re-evaluating `phi`
  at the face endpoints (what the classifier does for boundary faces): one
  evaluation of the level set instead of two, and it cannot disagree with the
  cell classification. A boundary face's missing neighbour is clamped to the
  valid side: a `where` on the index would read out of bounds before the
  select.
- `active_dof_mask` is a scatter (`segment_max`); the existing scheme loops
  in Python over the active cells, which is what makes it untraceable.
