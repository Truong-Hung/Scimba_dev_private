# linear_approximation/basis: Differentiable geometry through a weighted E

Themed part of the design notes of this folder (index: `../NOTES.md`). Sections are verbatim, in chronological order.

## Differentiable geometry through a weighted E (2026-10-31, plan Q5)

- Split: the topology of `E` (index tables, weighted rows, pattern,
  masters, the left inverse's plan of `with_left_inverse`: each block's
  global DOFs and its determining rows) is decided once on a reference
  geometry, in numpy, in the `aux_data`; the weights and the left
  inverse's values are children. `ExtractionOperator.with_weights(w)`
  rebuilds them for traced `w` (each block of the left inverse inverted
  in the trace, `jnp.linalg.inv`, its small entries kept: the left
  inverse then reads whole blocks, so `E.with_weights(E.weights)` is the
  form two geometries share a treedef with). `entry_positions` /
  `entry_values` read entries of `E` at static positions.
- Vertex frames (S5): `frame_weights(frame, betas, n)` gives the weights as
  products of the factor blocks made from traced betas (repeated products,
  no power), at the positions `frame.entries` / `frame.labels` say, in
  another local order if asked (`extraction`, `local_order`: the
  container's patch numbering). The reference must keep every derivative
  row weighted (no factor equal to 1, else it reads as a plain gather).
- Container: `with_geometry(extraction, mappings)` swaps `E` and the patch
  maps' coefficients (every occurrence of an old coefficient array, by
  identity). Assumptions, written in its docstring: no stored geometry
  (`storage=False`), `assembly="general"` (a sum-factorisation plan keeps
  the reference's geometry tables), Dirichlet data independent of the
  geometry (homogeneous). The Dirichlet blend `_keep` stops the gradient of
  the boundary scales (a scatter-multiply with repeated indices has no
  derivative in its updates; the scales are structure).
- Checked (`test_differentiable_geometry.py`, 2 x 2 warped
  bicubic frame mesh, parameters `t = (move of the geometry DOFs, scaling
  of the betas per vertex and direction, which keeps each edge's ratio)`,
  `J = |g|^2 / 2` of the solve, implicit differentiation): `dJ/dt =
  (5.967265, 8.725348)` against central differences, relative gap 3e-7 /
  3e-9 / 8e-10 / 2e-8 for steps 1e-3 / 1e-4 / 1e-5 / 1e-6; at `t = 0` the
  rebuilt `E`, maps and solution are the reference's; `vmap` over two
  geometries equals the loop to 1e-11 and a new pair compiles nothing.
- The generic builder's weights: done 2026-10-31 (next section). Before
  that: the generic builder's weights (`continuity_extraction`: SVD and
  pivoted QR per cluster, nested dissection) were computed in numpy and did
  not follow a traced geometry. The route with the same split: keep the
  reference's clusters, masters and slaves (topology), and recompute in
  the trace each cluster's slave weights from the constraint rows of the
  traced jets, `W = -C_S^{-1} C_M` (a small dense solve per cluster, the
  rows sampled at the reference's points). Valid while the topology and
  the rank of each cluster do not change across the batch (same gluing
  class, same masters); a geometry that changes a cluster's rank (towards
  a degenerate vertex) needs a new reference. Torch: not run (the test is
  JAX only).

## Traced weights of the generic builder (`traced_continuity.py`, 2026-10-31, Q5)

- Split. Static, decided once on a reference geometry by
  `continuity_extraction` itself (numpy, `aux_data`): the sample points of
  every interface (and the matched points of side `b`), the masters, the
  pattern of `E`, the clusters and, per cluster, its determining rows.
  Traced (children): the map jets `DF`, `D^2 F` at those points (one
  `vmap` per group of patches with the same map function and argument
  structure), the constraint entries by the chain rule
  (`_physical_jets(..., lib=scimba.xp)`, the same code as the numpy
  builder), the per-cluster solves and the weights scattered into the
  reference's ELL blocks (`ExtractionOperator.with_weights`).
- Clusters for the trace are not the reference build's leaves. A leaf of
  the nested dissection reads rows that the parts IMPLY on their separator
  (`N^T A_S`, `N` a left null space, then cleaned group by group, SVD and
  QR): replaying that in the trace needs a null-space basis that follows
  the geometry, and its group-by-group cleaning is a numerical decision.
  Instead each column of `E` is determined by ORIGINAL rows alone: column
  `m` (a master) is supported on `{m} u S_m` (the slaves whose row reads
  `m`), and `C E e_m = 0` reads `C[:, S_m] w = -C[:, m]`, a full column
  rank system (the slaves are determined by the masters). Masters with the
  same `S_m` share one block: a cluster is `(S, M_c)`, its rows `|S|` rows
  among those touching `S`, chosen by column-pivoted QR of the reference's
  scaled block (once, numpy), and `W = -C[R, S]^-1 C[R, M_c]` is one
  batched `solve` (clusters padded to a common size, identity on the
  padding). The rows are scaled by the reference's row norms (a solve on
  square blocks does not depend on the row scaling; it keeps the blocks'
  condition numbers the numpy builder's).
- Pattern: by default the reference `E`'s (`pattern="reference"`); with
  `"structural"` every master the cluster tree lets a slave read (a leaf's
  masters and, through its parameters, theirs). Measured on the two
  annulus sectors (bicubic HB, 1 cell): 32 entries for the reference
  pattern, 88 structural (each slave reads one master numerically, eight
  structurally). The reference's pattern is the default: a geometry that
  needs an entry it lacks fails the guard (residual), loudly.
- Constraint entries exist where a geometry can make them nonzero: a
  physical row of order `j` combines the parametric jets of orders `j`
  (gradient: 1; Hessian: 1 and 2) and those are geometry independent, so
  an entry is kept when one of them is above `1e-13` of the point's
  largest (the 1e-17 of a function vanishing on the side is dropped, as in
  the numpy builder).
- Guard (every call): `residual`, `max |C E g| / max sum |C| |E g|` over
  ALL the sample rows (not only the determining ones) for two fixed random
  probes `g`; `matching`, the gap between the two sides' images of the
  sample points (the matched points are static: both sides must keep the
  reference's parametrisation of the interface); `condition_growth`, the
  largest cluster condition number (1-norm) over the reference's.
  `valid = residual <= 1e-8 & matching <= 1e-10 & growth <= 1e4`, all
  finite; when false the weights are NaN (`xp.where`, so under `vmap` the
  members that pass keep finite weights and gradients). `assert_valid`
  raises on a concrete guard.
- Measured (`test_traced_continuity.py`): traced `E` against the numpy
  builder at the reference and at a moved geometry (same masters, weights
  that moved by 0.4 to 0.6): annulus HB1 3e-15 / 1e-15, annulus cubic C^2
  B-splines with `max_cluster=8` (three leaves, a separator) 7e-15 /
  8e-15, 2 x 2 grid of one warp with moved breaks (a vertex in four
  patches, 20 clusters of at most 3 slaves) 3e-15 / 2e-15; gradient jumps
  at the moved geometry 1e-15; residuals 4e-16 to 7e-16, condition growth
  1.0 to 1.24. The G^1 pair of `glue_g1` with the row next to the
  interface moved by 0.05 on one side: residual 0.18, invalid, NaN
  weights; the right patch shifted by 1e-4: matching 9e-5, invalid.
  Through the solve (two sectors, HB1, Dirichlet, `t` the moves of the two
  cuts, `J = |g|^2 / 2`): `dJ/dt = (18.007183, -4.481049)`, relative gap to
  central differences 7e-7 / 7e-9 / 1e-10 / 7e-10 for steps 1e-3 / 1e-4 /
  1e-5 / 1e-6; `vmap` over two geometries equals the loop, a new pair
  compiles nothing. Torch: the eager tests (E against numpy, jumps, guard)
  pass; the derivative and batch tests are JAX only.
- Covered: scalar `jets` interfaces up to C^2, any `PatchSpace` whose map
  is `map_parts()` (structured `VariablesFE` patches, field patches),
  G^1 curved interfaces whose class does not change across the batch
  (annulus sectors of moving widths, blocks of one warp with moving
  breaks), and singular points since 2026-10-31 (next section). Not
  covered: vector traces (`kind="normal"`, `"tangential"`), C^2 at a
  singular point, interfaces whose parametrisation moves
  relative to each other (the matched points are static; the guard
  refuses them), a change of the gluing class or of a cluster's rank (a
  new reference is needed, the guard says so). Cost: one dense solve per
  cluster of `|S|` slaves, padded to the largest; with the reference
  pattern the clusters stayed at 1 to 3 slaves on the tested meshes, with
  the structural pattern they follow the cluster tree and can be larger.

### Singular points under a traced geometry (2026-10-31, Q5 on top of S9)

- `traced_continuity_extraction(..., points=...)` takes the point
  conditions of `block_continuity`. Extraordinary vertex: `vertex="c0"`
  (the interfaces through it glued C^0, no point rows) and `"c1"` (the
  exact C^1 space of the interfaces alone, no point rows either) need
  nothing new; a `VertexSpec` of order 0 or 1 is traced (each patch's
  physical jets at the vertex minus the first patch's, `DF` traced at the
  corner); order 2 (`vertex="c2"`, C^2 super-smoothness) is refused
  (`NotImplementedError`, out of scope by decision). Pole: the value rows
  are geometry independent (parametric values on the collapsed sides);
  the C^1 rows are `P D` with `D` the parametric radial derivatives at the
  side samples (constant) and `P = I - G (G^T G)^-1 G^T`, `G` the traced
  `d_n F` there. The numpy builder writes `Q^T D` with `Q` from an SVD of
  `G`: the same row space plus two redundant rows (rank `M - 2` out of
  `M`), which the cluster solves never pick (determining rows chosen by
  pivoted QR at the reference) and which the guard's residual reads.
- Guard additions: `matching` also reads the images of the corners at a
  vertex (all equal) and of the samples of the pole's collapsed sides
  (one point): a pole that opens is refused.
- Measured (`test_traced_singular_points.py`, bicubic HB). Pentagon and
  triangle around an off-centre vertex (1 cell per patch, the vertex moved
  by (0.05, 0.03)): C^0 vertex, N = 61, the E a permutation (gaps 4e-16);
  C^1 vertex, N = 38 / 24, 18 / 12 clusters of at most 27 / 13 slaves,
  gaps to the numpy builder 6e-13 / 4e-14 at the reference and 3e-13 /
  1e-13 after the move (relative to the largest weight, 3.0 / 7.3), E
  moved by 0.48 / 2.2, gradient jumps 1e-15, condition growth 4.3. Disk
  in three polar sectors (2 x 2 cells, cut angles moved by (0.15, -0.1)):
  C^0 pole N = 61, C^1 pole N = 51 (27 clusters, at most 15 slaves), gaps
  1e-15 to 4e-14, E moved by 0.2 / 0.4, gradient jumps 2e-15, spread of
  the gradient on the circle `r` 0.81 / 0.14 / 0.015 for `r` = 1e-2 / 1e-3
  / 1e-4 (C^1, linear in `r`). Through a Poisson solve on that disk (C^1
  pole, homogeneous Dirichlet, `t` the moves of the two inner cuts, `J =
  |g|^2 / 2`): `dJ/dt = (0.14966022, -0.02732117)`, relative gap to
  central differences 2e-6 / 2e-8 / 5e-9 / 4e-8 for steps 1e-3 / 1e-4 /
  1e-5 / 1e-6; `vmap` over two geometries equals the loop to 1e-11, a new
  pair compiles nothing. Torch: the eager tests pass, the derivative and
  batch tests are JAX only.
- Two refusals found while writing the tests, both right. (1) A
  symmetric reference (three equal sectors) has two entries of E that
  vanish by symmetry; the moved disk needs them: residual 1.8e-3, NaN
  weights. Either take an asymmetric reference or `pattern="structural"`
  (5 clusters, the largest 57 slaves; residual 2e-15). (2) Blending the
  coefficients of two disks (`C0 + t (C1 - C0)`, `0 < t < 1`) is not a
  disk of the family: the sector interfaces get a constant tangential
  term `mu != 0` (another gluing class, other masters), residual 3e-3,
  refused; `t = 1` is a disk again and passes. A family of geometries for
  a derivative must stay in the reference's gluing class (here: the HB
  interpolant of the polar map with traced cut angles).

### Traced weights on a flux-aligned mesh: conditioning (2026-10-31)

- Tried on scimba-plasma-dev's JET mesh (S8: 70 pieces, cubic C^2
  B-splines, C^0 at the X-point, 953 clusters of at most 16 slaves). Ten
  clusters have `C_S` conditioned about 1e10 (1-norm, columns
  equilibrated), the square subset chosen by pivoted QR and all the
  touching rows alike (least squares would not help), so the
  determination check (`tol`, 1e-10) refuses the reference. Accepting
  them (threshold 1e-13, experiment only): the guard behaves (reference
  residual 9e-12, an affine move of the mesh valid, a nonlinear move of
  the control points refused: matching 7e-5, residual 9e-6, NaN), but the
  derivative of a solve functional disagrees with central differences
  (the weights carry 1e-6 noise). The rank decision of the numpy builder
  (SVD at 1e-10) keeps these near-dependent directions apart; a traced
  route for such meshes needs the reference's null-space basis, or a
  better-conditioned space next to the X-point. The rank test now
  equilibrates the columns (the solve does not depend on their scaling)
  and the error gives the numbers.

### Dirichlet DOFs as masters, also through the dissection (2026-10-31)

- Found on the flux-aligned mesh of scimba-plasma-dev (S8), reproduced on an
  L-shaped domain of three unit squares (`test_dirichlet_priority.py`,
  cubic C^2 B-splines glued C^1, Dirichlet on the whole boundary): next to
  the re-entrant corner a Dirichlet DOF of one patch is tied by the C^1
  rows to interior DOFs of the two others, and with the default priority
  (flat index) it became their slave; the container refused (decision Q6).
  `dirichlet_priority(schemes)` (conforming container's module) gives the
  key of plan 2.8 (0 on the Dirichlet sides, 1 elsewhere).
- With the nested dissection that was not enough: a separator (the DOFs of
  a vertex cluster) is decided before its parts, so it took the master a
  part's Dirichlet DOF should have been. Now a part's preferred DOF (key
  below the largest) that shares a row with the separator joins it
  (`_split`). Measured: 1 leaf (`max_cluster=48`) or 6 leaves (8), L2 error
  1e-15 on a harmonic bilinear solution, jumps 1.5e-14. A full ranking
  (all keys distinct, `periodic_extraction`) has no layout and never
  dissects.
- `interface_jumps(spaces, interfaces, local)`: the value and gradient
  jumps of a glued field at random points of each interface, the measure
  the tests used to copy.

### The rank in a band about the tolerance (2026-10-31, `_numerical_rank`)

- Found on scimba-plasma-dev's JET flux mesh (S8) once refined for a
  multigrid: at 1 x 1 cells per piece cell the builder was fine, at 2 x 2
  `|C E|` was 4e4 and `E` had weights of 1.8e16. Two clusters had
  singular values 1.2e-10 and 9e-11 (relative) under a next value of
  1e-2: rows dependent only to the gluing accuracy (the speed ratio across
  an interface is constant to about 5e-10). The fixed threshold (1e-10)
  kept the first and dropped the second. With 1e-9 instead, all levels
  were clean (kept >= 1e-2, dropped <= 3.4e-10).
- Rule now, at the three rank decisions of the builder (the dense cluster
  solve, the row space of implied rows, the split of those by group):
  above `tol * 100` kept, below `tol / 100` dropped, in between the split
  at the largest gap `sv[k-1] / max(sv[k], tol / 100)`. The floor stops
  rounding-level values (1e-16) from making the smallest band value look
  independent (tried without it: a value of 1.3e-12 kept on the same
  mesh). It leans to dropping: a constraint dropped in the band holds to
  the band's accuracy, which the a posteriori check (`1e3 * tol`) reads.
  Measured on the JET mesh, refinements 1 / 2 / 4: 1503 / 4152 / 13242
  global DOFs, `|C E|` 4.8e-10 / 8.6e-10 / 7.5e-10, largest weight 26 at
  every level (the same dimensions as a fixed 1e-9). The S0 to S9 tests
  unchanged. Test: `test_rank_band.py`.

### Columns equilibrated in the cluster solve: tried, reverted (2026-10-31)

- Tried for the isoparametric HB export of scimba-plasma-dev's JET flux
  mesh (parametric bicubic HB on cells graded by a factor 30): the clusters
  had singular values from 1e-8 to 1e-5 whatever the tolerance, and
  scaling each column of a cluster to a largest entry of 1 before the SVD
  brought `|C E|` from 1.0 to 7.5e-10 there. Reverted: on the same mesh
  closed down to the axis (a polar cap, collapsed sides) it gave `|C E|`
  of 1.9e15 on the cap's interfaces (1.1e-9 without), whether the
  rounding-level columns were zeroed (a singular master block, rank 58 of
  76) or left unscaled; and it moved a rank decision on the open mesh
  (1503 to 1502 DOFs). The HB export no longer needs it: it takes the
  vertex-frame `E` (combinatorial). Kept from that work: the masters are
  read on the null basis as before.

### "SVD did not converge" and the order of the patches (2026-10-31)

- scimba-plasma-dev met it on the flux-aligned meshes with one order of
  the glued patches (`glue_patches` builds its dict from a set) and not
  with another, and sorted its patches to avoid it. Reproduced on the HB
  element mesh of the same JET mesh (1929 one-cell patches): the failing
  call is the row space of the rows a cluster implies on its separator, a
  finite 37 x 32 block (entries 4.6e-6 to 1.1), rank 16, the other 16
  singular values from 1.3e-11 down to 2.9e-16: rows exactly dependent up
  to rounding. `np.linalg.svd` (LAPACK `gesdd`, divide and conquer) fails
  on it, repeatedly; `gesvd` (QR iteration), the singular values alone,
  the transpose and the row-scaled block all succeed. Which blocks carry
  such a cluster depends on the rounding of the implied rows, hence on the
  order of elimination, hence on the order of the patches.
- Fix: `robust_svd` (`gesdd`, then `gesvd` on `LinAlgError`) at the four
  SVDs of the builder (dense solve, row space, group split, singular
  points). Tests `test_builder_robustness.py`: a permuted patch order gives
  the same space (rank of `[E, P E']` = dimension), a `gesdd` failing every
  third call gives the same operator to 1e-9.
- Also: the rows of a flat solve that touch no group were densified over
  every local column (`rows x n_local`, 13 GB at 53 570 x 30 864); now over
  the columns they use.
- Not solved: the HB element mesh itself (one-cell patches) does not go
  through the dissection: every local DOF of a one-cell patch is on two
  interfaces, so the vertex separator is the whole cluster (26 396
  unknowns). A graph bisection (reverse Cuthill-McKee, cut in its middle)
  as a fallback split it, but the separators' implied rows came out with a
  continuum of singular values (1e-12 to 1e-6) and `|C E|` of 1e35:
  reverted. Such meshes take the vertex-frame `E` (`vertex_extraction.py`).

### Vertex frames on many elements: sparse rows (2026-10-31)

- `vertex_frame_extraction` and `hermite_bezier_frame_extraction` built
  each element's rows as a dense `(local, N)` array: on scimba-plasma-dev's
  JET flux mesh as one-cell HB elements on the knot spans (1929 elements,
  8 892 frame DOFs) 2.2 GB, its refinement for a multigrid level (7716
  children, 33 208 DOFs) 35 GB. Now sparse (`_sparse_block`): the frame E
  of the 1929 elements in 3 s and 30 MB, the refined one in 9 s. Same
  operators (the S5 / S6 tests unchanged).
- Measured on that mesh, the element maps being the spline restricted to
  each knot span (exact): frames read off the elements' jets match every
  element to 3.8e-8 (relative), the geometry through `E` to 2.3e-13 m,
  edge ratio variation 4.5e-10. The container of 1929 one-cell patches
  costs 1.5 GB at construction, of which 0.94 GB is the point locator
  (`BlockCellLocator` stacks every patch mesh) and 0.47 GB the grouping
  (a `tree_flatten` per patch): a two-level hierarchy on it (8 859 and
  33 143 DOFs) went past 8.5 GB RSS. Not fixed.

## Dirichlet data of parametric HB through a map: Taylor arithmetic (2026-10-31)

- Found by the quintic frame solve with Dirichlet data (transfer NOTES,
  2026-10-31): more than 7 GB to compile at 81 DOFs, killed. Measured with
  equation counts of the solve's jaxpr per source line: at n = 1 already
  497 363 equations, 442 248 of them (89 %) under
  `_pulled_back_derivatives`, 176 064 in the field map's Horner loop (now
  `lagrange.horner`) alone.
  One call (one side of one patch) was 2 237 equations at n = 1 and 23 929
  at n = 2: every multi-index `q <= (n, n)` was its own chain of nested
  `jacfwd` through `g o F`, and nested forward mode through the map's
  Horner loops grows by about 4.5 per level (depth 4 at n = 2). And the
  solve held 216 such calls (next item), each inlined by XLA.
- Fix, general: `_composed_derivatives` takes `d^a (g o F)` for `a <= n` per
  axis by truncated Taylor arithmetic. The map's jets `D^a F / a!` in
  closed form when the patch map is one `FieldPatchMapping` (its 1D
  factors' derivative tables, `FieldSpace.jets`), else from one nested
  chain; the datum's derivatives up to total order `dim * n` from ONE
  chain of `g` alone (`_derivative_tensors`: each level hands the lower
  orders on as auxiliary outputs); then `g(x + delta) = sum_gamma D^gamma
  g / gamma! delta^gamma` with the static product table of truncated
  polynomials (`_taylor_tables`; truncation per axis is an ideal, so terms
  above `n` never come back). The map is never differentiated by nested
  forward mode. `_derivatives_at` (physical HB, tensor DOF maps) reads all
  its multi-indices from one chain as well.
- Measured: one call 2 237 -> 504 equations (n = 1), 23 929 -> 1 340
  (n = 2), its compile 1.63 -> 0.16 s at n = 2; against nested forward
  mode through the map, relative gaps 6e-17 at the vertices, below 1e-12
  at random points for n = 1, 2 (2e-12 at n = 3, the order-6 entry, both
  routes rounding), and 4e-16 on a polar sector map (the chain fallback).
- Torch: the same code (eager; `jacfwd(..., has_aux=True)`); the tests run
  on both backends.
- Batched (2026-10-31, fem NOTES "Container Dirichlet data, batched"):
  `dirichlet_point_keys` / `dirichlet_point_coordinates` /
  `dirichlet_point_jets` split `dirichlet_values` into its points (the
  vertex), the jets of one point (every slot) and each row's slot, so a
  container takes all its sites in one `vmap`. `dirichlet_values` itself
  now takes the jets once per vertex and gathers the rows (one call:
  503 / 1 339 equations at n = 1 / 2, runtime shared by the slots of a
  vertex). `VariablesFE` answers the protocol for nodal DOFs (one point
  per node) and `None` for a DOF map with its own `dirichlet_values` and
  no protocol.
