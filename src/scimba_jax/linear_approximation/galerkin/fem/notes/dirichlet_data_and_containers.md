# galerkin/fem: Dirichlet data, lifting, boundary forms, geometry

Themed part of the design notes of this folder (index: `../NOTES.md`). Sections are verbatim, in chronological order.

## Nonlocal boundary terms through a weighted extraction (2026-10-30)

- `ConformingBlockStructuredFEscheme._nonlocal_to_global`: a patch's face
  data (live local functions per face, their traces and tangential
  derivatives) spread through its rows of `E`: each local function becomes
  the `k` entries of its row, traces times the weights (`T E_p`), padded to
  one width over the patches. A signed permutation gives the former data (k
  = 1, weight +-1). Measured: the global operator is `E^T A_loc E` to 2e-16
  (`A_loc` the condition over the concatenated local numbering); the far
  field of the Laplacian outside the C^1 annulus (cubic B-splines) gives L2
  errors 3.5e-5 / 3.4e-6 / 7.0e-7 on 4 / 8 / 16 cells per sector side
  against 3.3e-5 / 2.0e-6 / 1.2e-7 for the equivalent local Robin condition
  of the mode (the far field's own quadrature limits the rate, as on the
  permutation container: Q3 2.4e-5 / 1.9e-6). The weights are read at
  construction: a geometry learned through `E` would not move the term.
- B-spline Dirichlet data are not interpolated by the boundary coefficients
  (only the end coefficient is a point value): a non-zero datum on a C^2
  spline side costs O(h^2), whatever `E` (measured 3.0e-2 / 9.0e-3 for `x /
  r^2` on both circles). The tests use zero data on spline sides.

## `with_geometry` with new maps (2026-10-31)

- `ConformingBlockStructuredFEscheme.with_geometry(extraction, mappings)`
  takes per patch either an array of coefficients (field maps, as for the
  vertex frames) or a new map of the macro-mesh map's structure (a
  `FunctionQuadMapping` with other parameters): the leaves of the old map
  are replaced one by one, by identity, wherever the container holds them
  (patch meshes and macro-mesh share them). This is what the generic
  builder's traced weights need (annulus sectors whose angles move, basis
  NOTES "Traced weights of the generic builder").

## Container Dirichlet data: once per residual (2026-10-31)

- The quintic frame solve with Dirichlet data held 216 calls of the datum's
  jets (`_pulled_back_derivatives`): 4 patches x 4 conditions, read four
  times per residual (`_keep` twice, `_lift_sites`, `_impose_sites`), in
  the three traces of the residual the solve holds, plus the patch
  residuals' own lifting. The single trace of the
  module-level jit (entry above, 2026-10-28) does not help XLA: each call
  is inlined into the program.
- Now `_dirichlet_data` computes every site's data once per residual and
  hands them to the lift and the re-imposition (`sites=`), and `_keep`
  reads the sites without their data (`with_values=False`): 216 -> 72
  calls (48 container, 24 in the patch residuals, which lift as if alone).
  The scales are traced (one signature per group), so a site with scale 0
  cannot be skipped at trace time; not done.
- With the Taylor-arithmetic jets (basis NOTES), one container solve (frame
  2 x 2, LinearSolve, JAX, no persistent cache): n = 1 497 363 -> 42 947
  equations, `jit(run)` compile 6.2 -> 1.2 s, peak RSS 1.1 -> 0.63 GB;
  n = 2 (81 DOFs) killed above 7 GB -> 107 142 equations, compile 3.3 s,
  0.85 GB; the same 107 142 equations at 225 and 729 DOFs (2 and 4 cells
  per element side: the program does not grow with the DOFs). Natural
  conditions at n = 2: compile 0.18 s; what remains is the datum's chain
  (36 %) and the map's jets (23 %), per call and per site.

## Container Dirichlet data, batched (2026-10-31)

- Why: after the Taylor jets (basis NOTES), the quintic frame solve (2 x 2
  patches, n = 2, LinearSolve) was still 107 142 jaxpr equations, about
  96 500 of them 72 calls of the datum's jets (1 340 each): 4 patches x 4
  conditions x 3 traces in the container, plus 24 in the patch residuals,
  which lifted and re-imposed again with their own datum (as if alone).
  The count grew with the patches: 191 622 at 3 x 3, 309 894 at 4 x 4. On
  a multi-block MHD mesh (tens of patches) it would explode again.
- Now, with the program independent of patches, conditions and DOFs:
  - `_DirichletPlan` (numpy, built at construction, a
    `_scimba_static_caches` entry): every Dirichlet row (patch, condition,
    DOF, in the sites' order), its global node, its datum's factor (the
    sign, or `1 / w` read from the extraction's weights), where it reads
    its data and its scale. Per patch group the conditions are classed by
    their datum's structure (treedef, leaf shapes), and the rows by
    (condition, point) pairs (`dirichlet_point_keys`: the vertex for HB,
    the node otherwise).
  - `_dirichlet_data`: one `vmap` over the group's stacked patches (the
    maps stacked as pytrees, the residual's own stacks), inside it one
    `vmap` over the class's pairs (the conditions stacked, one selected
    per pair); the jets of a point once (`dirichlet_point_jets`), every
    row reads its slot. Variables without that protocol (vector elements,
    tensor DOF maps) take `dirichlet_values` per condition, still once per
    group.
  - The lift and the re-imposition by their affine parts, one scatter
    each: `keep * x + lift(0)` and `keep * r + (1 - keep) * u - lift(0)`,
    `lift(0) = sum_r w_r d_r` with `w_r = s_r prod (1 - s)` over the later
    rows of its node (a static partner table). That is the site-by-site
    definition, exact for scales 0 / 1 (the last held site wins).
    `_block_apply` and `coo_from_blocks` read `keep` only; before, they
    took jvps of the lift and the imposition, which traced the data into
    every operator product.
  - The patches get their gathered lifted DOFs (`given_dirichlet_dofs`,
    `_lifted_patch`): their own lifting keeps its structure (the slopes
    `1 - s`, so their blocks are unchanged) and reads the data back from
    those DOFs instead of the datum (`_dirichlet_datum`). With scales 0 / 1
    and the redundancy `_check_redundant` enforces, the values are those
    the patch computed itself (same lifted DOFs, rows overwritten by the
    global imposition).
- Measured (frame, quintic n = 2 / cubic n = 1, LinearSolve, JAX, no
  persistent cache; `jit(run)` equations, compile time, peak footprint):

  | case | before | after |
  |---|---|---|
  | n = 2, 2 x 2, 81 DOFs | 107 142 eqs, 2.9 s, 0.90 GB RSS | 8 937, 0.45 s, 0.66 GB |
  | n = 2, 2 x 2, 225 / 729 DOFs | 107 142, 3.1 s | 8 937, 0.5 / 0.56 s |
  | n = 2, 3 x 3 | 191 622, 6.1 s | 8 937, 0.46 s |
  | n = 2, 4 x 4 | 309 894, 11.2 s, 1.70 GB RSS | 8 937, 0.50 s, 0.66 GB |
  | n = 1, 2 x 2 (36 / 100 / 324 DOFs) | 42 947, 1.1 s | 4 169, 0.3 s |
  | n = 1, 3 x 3 / 4 x 4 | 77 267 / 125 315 | 4 169 / 4 169 |

  One residual alone: 35 575 / 63 735 / 103 159 equations at 4 / 9 / 16
  patches before, 2 824 at all three after
  (`test_the_dirichlet_lifting_does_not_grow_with_the_patches`). Natural
  conditions for reference: 1 259 equations, 0.18 s.
- Results: residual, blocks and residual, block product and lifting at
  random DOFs equal to the previous code within 1e-16 relative (2 x 2 and
  3 x 3 at n = 2, 2 x 2 at n = 1 with 2 cells per element). The solved
  DOFs move by 5e-9 relative at n = 2 (7e-14 at n = 1): the dense
  Jacobian has condition number 2.2e14 there (derivative DOFs through the
  frames, unscaled), and both solutions leave a residual of 1e-16.
- What remains: the data are traced once per trace of the solve, three in
  a LinearSolve (residual, blocks, residual): about 4 250 of the 8 937
  equations at n = 2. Taking them once per solve needs the solver to hand
  them over. The count is per group and datum structure, so a mesh with
  many patch groups or many distinct data grows with those. The rows read
  through a frame factor stack the weights of the patches that hold them
  (one equation per such patch).

- Scales only (`_keep`, the slope of the triplets, 2026-11-05): read in
  numpy off concrete patches (`_concrete_scales`), the batched `vmap` kept
  for traced patches and for the values. Eager, that `vmap` compiled one
  program per group and level: 5.7 s of the 4-level multigrid set-up on
  JET's wall mesh (16 groups), for a table that is structure; same scales.

## `galerkin_projector`: Dirichlet blends composed (2026-10-31)
- User decision. The vector-element branch set `scale_of[nodes] = s`
  condition by condition, so a DOF held by two Dirichlet conditions (a 3D
  edge on two faces, a corner, a side inside `"boundary"`) got the last
  key's scale, while the residual blends with `prod (1 - s)`
  (`coo_from_blocks`). `dirichlet_row_scale` composes `1 - prod (1 - s_k)`,
  independent of the order. Test in `test_fem_block_linearization.py`.

## Boundary forms: `h = |K| / |F|`, as DG (2026-10-31)
- User decision. The boundary forms (`_assembly_local_boundary_face_pure`
  and the pointwise engine, `pointwise.py`) handed `local_size` the value
  `|K|^(1/d)`, DG's `_face_length` gives `min |K| / |F|` (`|K| / |F|` on a
  boundary face): the height of the cell across the face. They agree on a
  square or a cube; on a stretched cell `|K|^(1/d)` is the geometric mean of
  the sides and a Nitsche penalty written as a FEM boundary form was too weak
  across thin cells (dg NOTES, `_face_length`). Both FEM paths now use
  `|K| / |F|`. Test: `test_fem_boundary_face_length.py` (4 x 1 mesh, east
  cells 0.25 x 1: 0.25, was 0.5).

## Dirichlet data collocated in the glued space (2026-11-04)

- Found on scimba-plasma-dev's MAST-U flux mesh, g1 mode, 12x128, q3 r2:
  L2 2.34e-2 against 1.0e-2 in c0 mode, a bump of 0.43 of `u` on the wall
  edge of `wall_private_t_17`, cured by making the one interface 640 C^0.
  Diagnosis (lifting of zero compared with every held row's datum): unit
  rows exact, weighted rows (slaves of the C^1 gluing) off by up to 0.975:
  row 14 of patch 337 is `5.364 g_a - 4.364 g_b` (corner and second
  coefficient of the neighbour `wall_private_s_0`), coefficient 0.811 where
  the datum is -0.164. The trace residual at that Greville point, 0.434, is
  the bump. Two defects, the second amplified by the first:
  1. a slave's datum was ignored (`_local_to_global` leaves the row out;
     `_check_redundant` only checks that its reads are held, not that the
     masters' data reproduce it);
  2. a spline coefficient was set to the datum at its Greville abscissa
     (`BSplineDofMap.boundary_dof_positions`): the Schoenberg
     quasi-interpolant, O(h^2) on the trace, its error the second
     parametric derivative of `g o x`, large in that cell (speed along the
     wall collapsing 0.19 -> 0.026 toward the vertex line, 22 cm x 4 mm).
- Fix: `_dirichlet_projection` (built in `__init__`, where scales and
  weights are concrete: the plan itself is rebuilt inside traces in JAX,
  `_scimba_static_caches` only travel under torch). When a held site's DOF
  map answers `dirichlet_collocation` (B-splines: all the patch's functions
  at the Greville abscissae of the given DOFs, scipy `BSpline.design_matrix`
  on `bspline_knots`, logical only), the held global DOFs solve in least
  squares `sum_l N_l(xi_r) (E_p g)_l = d_r` over every held row (unit,
  scaled, weighted; a map without collocation reads `(E_p g)_r = d_r`).
  Blocks = connected components of the columns (one per boundary curve), a
  dense `pinv` each, stored as children (`_dirichlet_projection_matrices`)
  with integer tables in the aux_data (`_dirichlet_projection_index`).
  `_dirichlet_data` overwrites the plan rows of held nodes with `P d`;
  `_keep`, `_lift_offset`, `_impose_global` unchanged. Containers without a
  spline patch: unchanged (no block). Refused: a fractional scale on a
  spline site, a trace reading an unheld global DOF.
- Tried first, as a monkeypatch of `_lift_offset` (scratch script, MAST-U,
  CG + one-level Schwarz): coefficient-level least squares
  (`(E_p g)_r = d_r` for every held row, slaves included) gives g1 9.56e-3,
  c0 9.86e-3: the lock goes, the Schoenberg order stays. The collocation
  gives g1 5.88e-3, c0 4.51e-3. Kept the collocation.
- Measured after, MAST-U 12x128 q3 r2: c0 4.514e-3 (H1 0.223), g1 5.884e-3
  (0.253); g1 with 640 made C^0 4.493e-3; refine 2: g1 2.217e-3, c0
  2.708e-3. The refine-1 gap of g1 is an approximation limit of the C^1
  trace in that single span (largest collocation residual 4.5e-2 C^1,
  1.6e-2 with 640 C^0), not a defect: one refinement reverses it.
- Not done: the gradient of the lifting through traced extraction weights
  (P is read once, like the nonlocal operators); the mono-patch
  `EllipticFEscheme` with B-splines still uses the Schoenberg values
  (`dirichlet_values`); a vertex-frame (Hermite-Bezier) container with
  weighted Dirichlet rows keeps the old rule.
- Test: `test_dirichlet_collocation.py` (two patches of widths 0.2 / 1,
  C^1 interface ending on the boundary): harmonic cubic 1e-15 (5.5e-2
  before), `sin 2x cos 1.5y` 4.7e-5 / 3.0e-6 at 4 / 8 cells, rate 3.98, C^1
  = C^0 (before 1.4e-2 / 3.9e-3, rate 1.8). The C^1-specific lock (C^1
  worse than C^0) did not appear on two patches, also with a quadratic
  map grading the wide patch (speed 0.2 -> 1.8) and widths 0.04: the
  tolerated old ratio was 1.2 at most; the MAST-U ingredient missing there
  is unknown.

## Dirichlet lifting program size and the JAX version (2026-11-05)
- `test_the_dirichlet_lifting_does_not_grow_with_the_patches` failed on a
  colleague's checkout ([3096, 3236] at 4 and 9 patches) and passes here
  ([2932, 2932], JAX 0.11.2, numpy 2.3.2), also before 18d40f50b (2933): that
  commit only adds the spline-patch projection, empty on the HB frame.
  The one per-patch Python loop in the traced lifting was
  `xp.stack([extraction.weights[p] for p in scaled_patches])` (scaled rows);
  on a JAX that does not fold constants it is a few equations per patch. The
  concrete weights are now stacked on the host (`np.stack`, one constant), so
  the loop leaves no equation. If the count still grows on another JAX, a
  second per-patch path exists there; compare `_equations` at 2 and 3 patches.

## Mono-patch Dirichlet data collocated (2026-11-05)

- Same defect as the container's (section above): a mono-patch spline
  `EllipticFEscheme` set boundary coefficients to `g` at the Greville points,
  order 2 on the trace. Quarter annulus, `sin(2x)cos(1.5y)`, 3/6/12 cells,
  rate of the last refinement: p=2 L2 1.91 -> 3.53, H1 1.86 -> 2.22; p=3 L2
  1.79 -> 4.56, H1 1.75 -> 3.50 (errors p=3 at 12 cells: L2 1.85e-2 -> 1.0e-4).
- Fix, once: `BSplineDofMap.dirichlet_trace_solver(indices)` is the inverse of
  `dirichlet_collocation(indices)[:, indices]` (dense, cached, `None` past
  4000 DOFs); `VariablesFE.dirichlet_trace_values` applies it to
  `dirichlet_values`. `_dirichlet_datum` and the time-discrete rows call it.
  `dirichlet_values` itself stays the raw datum: the container's point
  protocol and `pointwise` read it. Maps without the solver: bit-identical.
- Not covered: `pointwise.py` (subsets of rows, not square) and the
  block-structured DG-style FEM scheme keep the point values.
