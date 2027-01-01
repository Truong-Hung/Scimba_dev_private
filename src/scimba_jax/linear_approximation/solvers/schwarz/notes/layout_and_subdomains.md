# solvers/schwarz: Layout, subdomains, merged blocks, banded solver, width classes, strips

Themed part of the design notes of this folder (index: `../NOTES.md`). Sections are verbatim, in chronological order.

## Layout
- `patches.py`: the rules (`scheme -> tuple of DOF arrays`, the historical
  contract of `face_patches`, `cell_patches`, `vanka_star_patches`, which
  stay in `smoothers.py`), `PatchSet` (padded table, multiplicities,
  partitions of unity, colours) and `Subdomains`.
- `local.py`: the Dirichlet extraction `A_i = R_i A R_i^T` (COO lookup or
  coloured probing, moved unchanged from the old `SchwarzSmoother`) and the
  local solvers `DenseInverse`, `DenseLU`.
- `schwarz.py`: `Schwarz` (the three contracts), `SchwarzOperator` (a
  preconditioner with its transpose), `SchwarzSmoother` (the historical
  signature, a configuration of `Schwarz`). `smoothers.py` re-exports it
  lazily (module `__getattr__`): `schwarz.py` imports `AbstractSmoother`
  from `smoothers.py`, an eager import back would be circular.

## Migration of `SchwarzSmoother`
- Same arithmetic: blocks, padding (identity on the padded slots), damped
  singletons, overlap colours, unrolled sweep up to 8 colours. One change:
  the singleton damping multiplies the local correction instead of being
  folded into the inverse, so the LU solver gets it too (equal to
  rounding). The fused residual of the multiplicative sweep is computed after
  the sweep, the same count of operator applications.
- Every test that used it passes unchanged (119, among them the multigrid
  rates of test_multigrid_dg.py and the Navier-Stokes Vanka). The two tests
  that read the private `_prepare` now read `local_blocks` (the blocks
  before factoring), which compares to the exact submatrix directly.

## Subdomains
- By mesh kind (user, 2026-10-23): a block-structured container's blocks are
  the subdomains; a Cartesian mesh is split in index boxes (`parts` per
  axis); an unstructured one by its named cell groups (`labels`, gmsh
  physical groups) or a recursive coordinate bisection (`parts` groups, the
  largest group split across its widest coordinate at the weighted median;
  80 disk cells into 4 x 20). No METIS yet (optional, later).
- `overlap` layers are face neighbours (the cell graph, across a container's
  traces too): a corner box of 8 x 8 grown by one layer is 80 cells, not 81.
- `"closure"`: every DOF of the cells. `"interior"`: the DOFs whose every
  cell is inside (counted per (cell, DOF) pair: a container's rows are padded
  with repeats), the others being the artificial boundary held at zero.
- Frozen dataclass: equal by value, it sits in the smoother's identity key
  and in the topology cache key.

## Combinations and contracts
- `combine`: `"additive"` (`D_i = 1`), `"restricted"` (`D_i` the owner's 0/1
  partition, the first patch holding the DOF), `"multiplicative"` (a sweep
  over the overlap colours). `PatchSet.partition("multiplicity")` is there
  for a weighted additive variant.
- `build` is the preconditioner contract (`wants_operator`: it takes the
  linearised operator when the Krylov solver hands one, for its COO
  triplets). It returns a `SchwarzOperator` with `transpose`: additive and
  restricted swap the partition side, multiplicative sweeps the colours
  backwards with the transposed local solves (the operator's `transpose`, or
  `linear_transpose` of the matvec). Checked `<M x, y> = <x, M^T y>`.
- `solve(state, b, operator)`: the stationary iteration on a `setup` state.
- Measured (Q1 Poisson 32 x 32, rough source, CG to 1e-8): 60 iterations
  without; AS overlap 1: 17, 22, 25 on 2^2, 4^2, 8^2 subdomains; overlap 2:
  16, 19, 20. BiCGStab: 45 without, RAS 10, 11, 14. One level: the count
  grows with the subdomains, which the coarse space (next step) removes.

## Merged blocks as subdomains (`Subdomains(merge=...)`, 2026-10-31)

- A container's subdomains are its blocks; `merge` (a tuple of tuples of
  block indices) joins groups of blocks into one subdomain each, the
  others alone. Why: on scimba-plasma-dev's flux-aligned mesh of JET (S8,
  70 pieces) the pieces are thin layers stacked across the flux surfaces
  (the X-point layer and three SOL bands, millimetres thick away from the
  X-point), strongly coupled across the stack. As a multigrid smoother
  (Chebyshev over additive Schwarz, overlap 1), one piece per subdomain
  gave MG-CG 17 / 20 / 29 iterations at 2 / 3 / 4 levels (two-grid and
  W-cycle counts equal: the smoother is the limit, the slow mode sits in
  the stacked thin pieces); the stacks across the surfaces as subdomains
  (a few pieces each, chosen in scimba-plasma-dev) 13 / 14 / 15. Test
  `test_solvers_through_extraction.py::test_merged_subdomains_join_blocks`.

## Banded local solver (`BandedLU`, 2026-11-06)
- Why: the stack Schwarz of the plasma wall meshes (25 strips across the flux
  surfaces) padded every block to 3 351 slots at refine 2 on JET g1: 2.25 GB
  of dense inverses, the MG set-up passed 5 GB RSS (the memory rule's limit)
  and refine 3 (x4 DOFs, x16 dense) was out of reach.
- A strip is long and thin: in reverse Cuthill-McKee order its couplings sit
  within m = 151 of the diagonal (mean BFS level 76 slots, 45 levels), so in
  blocks of m it is block-tridiagonal: 3 w m numbers (0.14 of w^2 with the
  padding; BFS levels of their own widths would be 0.075 but unroll one step
  per level, the uniform blocks run as two scans). Measured JET g1 r2: factors
  2.25 -> 0.3 GB, MG set-up peak > 5.3 GB (aborted) -> 4.1 GB, CG run (27
  its, second solve) 2.7 s, results identical to the printed digits.
- `"auto"` tries it on concrete blocks (width >= 512, not the restricted
  layout) and keeps it when it stores at most half of the inverses
  (`Schwarz._banded`; first written chunk by chunk, see below for the
  final form: every patch's order first, one factor call).
- Traced blocks (a relinearisation under jit) keep the dense path: the RCM
  order is computed on the host.
- Set-up transients (same day): the triplets are summed once per operator
  (`summed_entries`, memoised on the values array; every chunk re-summed
  them), the previous chunk is freed before the next one is built, and once
  the banded LU is taken the dense blocks are made one patch at a time
  (its factors are per patch anyway). MAST-U g1 r2 had aborted twice at 5 GB
  RSS inside the finest factors; after: through, peak 4.4 GB RSS.
- Measure memory on macOS by `phys_footprint` (proc_pid_rusage), not RSS:
  under memory pressure the compressor takes pages out of RSS (ITER g1 r2
  read 1.6 GB RSS while another process held 65 GB of footprint), and RSS
  counts shared file pages. JET g1 r2 footprint peak 2.8 GB.
- Sparse blocks (same day): with the operator's triplets the banded LU
  reads each patch's block as a CSR (`sparse_blocks_from_coo`, the summed
  triplets as one CSR with a scratch row, memoised): no dense w x w block
  is made. Every patch's RCM order is found first and the largest
  half-bandwidth is the one block size (patch 0 of JET's stacks, 899 real
  slots, has m = 40: taken first as the least it gave 84 blocks of 151 to
  every patch, 3.7x the storage and a CG run 5.0 s instead of 2.0 s).
  JET g1 r2 warm: Schwarz factors 5.4 -> 2.2 s, footprint peak 2.2 GB,
  total 37 s (pass 1: 63 s), results identical.
- Symmetric blocks (same day): `L_k = C_{k-1}^T S_{k-1}^-1`, so the
  multipliers can be read from the other two factors in the application
  (`L_k y = C_{k-1}^T (S_{k-1}^-1 y)`, `L_{k+1}^T x = S_k^-1 (C_k x)`): a
  third of the storage, the application 1.2 times longer (7.2 against
  5.9 ms, 8 MAST-U stacks). Dropped only beyond `BANDED_KEEP_BYTES`
  (256 MB of multipliers): MAST-U g1 Lagrange q3 r2 (30 stacks of 7 591
  slots, m = 318) 1.7 -> 1.1 GB of factors, footprint peak 4.93 GB cold /
  above 5 GB warm (aborted) -> 4.31 / 4.66 GB, results identical; the
  B-spline r2 stacks (100 MB of multipliers) keep them.
- Factored a few patches at a time into preallocated stacks (2026-11-06):
  the dense blocks of every patch, the recurrence's lists and their
  stacked copies were held together, about three times the factors. The
  JET g1 B-spline refine 4 finest level (25 stacks of 12 327 slots) went
  over 5.6 GB there. A group is at most `BANDED_KEEP_BYTES / 6` of
  transient; each patch's factors are the same numbers (the batched `inv`
  and `matmul` act matrix by matrix).

## Oversized sweep colours split (`_colour_groups`, 2026-11-08)
- The multiplicative layout pads every colour to the largest one: `(n_colours, widest, w, w)`.
  Strips of cells grown by one layer of neighbours (scimba-plasma-dev `cell_list.CellColumns`, JET
  cell list Q2 refine 2): 2 736 blocks of up to 133 DOFs, 80 coupling colours, the largest 317
  blocks for a mean of 34: 3.6 GB padded for 0.4 GB of factors, the run killed at 7 GB.
- A colour above twice the mean size is split into consecutive groups of the mean size; the
  padded data then stay under about twice the factors (1.5 GB peak for the whole JET run). The
  blocks of one colour are uncoupled (that is what the colouring guarantees), so applying them in
  several groups one after the other is the same sweep, to rounding. Balanced colourings (every
  existing test) are left as they were (129 Schwarz / cell-map / transfer tests unchanged).
- Left: the sweep's cost is one scan step per group; with 80+ colours it dominates the solve at
  refine 2-3 (0.5 s per CG iteration at 72 000 DOFs). A colouring with fewer colours for strip
  blocks (by strip parity and position along the strip) is the next lever.

## GDSW subdomains by size (`Subdomains(cells_per_part=...)`, 2026-11-09)
- A Q1 space on the flux cell list at refine 1 has no coarser cells (the cells are knot spans): its
  preconditioner is two-level Schwarz, plasma `CellColumns` strips (multiplicative, the pole's star)
  plus `GDSWCoarse(Subdomains(cells_per_part=25))`. JET g1 r1 (3251 cells): plain CG 1364 its,
  strips alone 47, + Nicolaides 22, RGDSW 20, GDSW (64 parts) 18.
- The size rule: GDSW its by cells per subdomain (JET g1 / ITER g1, Q1 single level, CG 1e-10):
  r1 (3.3k cells): 200 -> 30 / 28, 100 -> 23 / 24, 50 -> 18 / 19, 25 -> 15 / 16, 13 -> 15 / 17;
  r2 (13k cells): 800 -> 53 / 52, 400 -> 44 / 40, 200 -> 32 / 30, 100 -> 26 / 26, 50 -> 21 / 20,
  25 -> 19 (JET), 12.5 -> 15 (JET). 25 cells per part: 1.4 s cold at r1, 2.6 s at r2; the coarse
  dimension is about 3 per subdomain (dense LU), fine at the r1 sizes this is meant for.

## Width classes (`_width_classes`, 2026-11-10)
- A colour of `SweepGroups` is padded to its widest patch. With patches of mixed widths (strips
  lengthened where the cells are thin, `strips.py` below) the extended pieces sit in every colour:
  JET cell list Q2 r4 finest level, 801 MB of dense inverses unpadded, 990 MB with the longer
  pieces, 2 874 MB padded (the run killed at 4.7 GB).
- Each colour is cut at most once, at the width that minimises `n_wide w_wide^2 + n_narrow
  w_narrow^2`, when that stores at most `WIDTH_SPLIT_SHARE = 0.75` of the padded colour: at most
  twice the colours, whatever the size (the compile count does not move). Same JET level: 1 059
  MB (theta 0.05) against 2 874; the optimal 3 or 4 classes would store 1 188 / 1 119 MB at theta
  0.1 against 1 475 for 2, not worth more groups. The old rule's own padding: 900 -> 860 MB.
- The same sweep: the default colours are `"overlap"` colours (two patches of a colour share no
  DOF but may be coupled through `A`: a block Jacobi inside the colour), so the groups of one colour
  all read their residuals from the iterate at the colour's start and add their corrections after
  (`_group_sweep` steps, `SweepGroups.colours`). Applied one after the other they would be a
  different (Gauss-Seidel) sweep: 0.67 of difference on the test. Checked to 1e-12 against the
  unsplit colours (`test_schwarz.py::test_width_classes_split_a_colour_without_changing_the_sweep`).
- Only with local residuals (a split costs nothing there; without them every group applies the
  whole operator). The local-rows cost test counts the split groups' rows against one operator
  application per COLOUR: padded slots read rows too, so the split also lets the local path be
  taken where the padding refused it (the test's mixed runs: refused unsplit, taken split). The
  refresh (`refresh.layout_plan`) rebuilds the same groups from `SweepGroups.colours`.

## Strips of thin cells (`strips.py`, 2026-11-10)
- `CellStrips` (moved here from scimba-plasma-dev `cell_list.CellColumns`, which is now its alias):
  strips of cells through opposite faces along each cell's shorter side, cut in pieces of
  `max_cells`, grown by a halo, the DOFs held by more than `APART_CELLS` cells set apart as stars.
  Geometry only (corner-to-corner sides, `cell_sides`, cached per cell table for traced set-ups).
- Diagnosis (scratchpad smoothband/STATUS.md; flux-aligned c0 meshes without transition rings,
  where a band of cells 30 to 1500 times longer than wide crosses the mesh down to a pole; Q2
  Galerkin chain 1 -> 2 -> 4 under a Q1 level, V(2, 2), multiplicative sweep): V-cycle contraction
  JET r2 / r4 0.216 / 0.457, MAST-U 0.274 / 0.620; after 10 cycles from a random error 95 to 99.8 %
  of the error's energy sits in the band's cells around the pole, just outside the pole's star,
  smooth along the strips over ~25 cells and varying across them.
- Levers measured (JET r2 contraction): pieces of 16 / 32 cells 0.18; a closed strip (a ring)
  wrapped 0.16; cuts at the weakest coupling 0.215; halo 2 on every level 0.026 (on the finest only
  0.044, so the finest smoother); one more layer along the strip only 0.086, across only 0.076;
  pieces going on past their cuts by length (below) 0.065 (theta 0.05) / 0.032 (theta 0.1).
- Why: a block solve pins its correction at the block's ends, and along a strip of cells of aspect
  `a` that pinning reaches about `a / pi` cells; an overlap of one or two cells transmits nothing
  when `a` is 30 to 1500. So the overlap is counted in length: past each cut a piece takes cells
  along the strip until their summed along-length reaches `overlap_length` times their largest
  across length, at most `overlap_cells` (the cell next to the cut, which the halo adds, counts
  but is not taken). Where the cells are not thin (aspect below `1 / overlap_length`) nothing is
  added, and `overlap_length=0` is the old rule bit for bit (checked on every level of JET and
  MAST-U, halo 0 / 1 / 2, blocks and stars). Closed strips are then cut like open ones, the seam
  overlapped the same way.
- Defaults `OVERLAP_LENGTH = 0.05`, `OVERLAP_CELLS = 4` (JET r2 contraction / r4 padded storage):
  0.1, 4: 0.032 / 1 475 MB; 0.1, 3: 0.037 / 1 382; 0.1, 2: 0.078 / 1 226; 0.05, 4: 0.065 / 1 059;
  0.05, 3: 0.063 / 1 019; 0.03, 4: 0.137 / 940; old rule 0.216 / 860. JET r4 contraction 0.457 ->
  0.19 (0.05, 4); what remains is in the pole's wedge cells outside the star (aspect ~1500), which
  4 cells cannot cover. Iterations at r4 (CG 1e-10): JET 11 -> 7, MAST-U 14 -> 8, errors unchanged.
- Set-up cost of the longer pieces, and what paid it back (JET Q2 chain r4, fixed chunk budget
  256 MB, cold = mesh to solution): committed code 16.5 s; overlap in length with 2 width classes
  17.9 s (Schwarz set-up of the 3 levels 4.75 -> 5.64 s, the solve program's compile 2.3 -> 2.8 s,
  more sweep groups). Gains, same numerics: (a) `_factor_groups` extracts and inverts each group
  at its own width (`_extraction(...).take`), not at the level's widest (243 against ~150: `w^3`);
  (b) `local._fill_blocks` reuses one slot table and resets what it wrote (a fresh `(batch,
  n_dofs)` table per batch was quadratic in the size: 1.08 -> 0.86 s at r4); (c) the strip blocks,
  their halo and the apart DOFs in one sort each (6 852 `np.unique` calls before), `apart_dofs`
  with 1-D keys and shared between the blocks and the stars. Set-up 5.64 -> 4.75 s, cold 16.35 s
  (best run; single runs move by +-2 s while other jobs share the machine). Tried, reverted: the
  dense extraction in threads (0.86 -> 1.4 s, the gathers do not scale). Without the width classes
  the r4 run is killed at 5.7 GB.
- (d) `_factor_groups` extracts the next chunk's dense blocks in a thread while the current one is
  inverted (threaded LAPACK), each chunk at half the budget (two alive): finest JET r4 set-up 3.41
  -> 2.89 s, set-up peak 2.3 -> 1.5 GB. Cold JET Q2 r4, best of 3 on a shared machine: 17.13 ->
  15.50 s (after the mesh's cells, 11.8 -> 11.1 s; the cells themselves, the plasma fill, vary
  4.3 to 5.6 s from run to run). Same values. Tried, no gain: one scatter per colour for its two
  width classes (the solve program's compile 2.8 s either way).
- Before / after (2026-11-10; before = the committed rule, after = the defaults; flux-aligned c0
  meshes, gmsh fill, with and without the core's transition rings; chunk budget 256 MB; one run
  each, timings +-1 s on the shared machine; errors equal to rounding, compile counts equal):

  Q2 (Lagrange, Galerkin chain, warm = third solve, cold = mesh to solution)
  | case | rings | r | its | warm solve s | cold s | peak MB | compiles | L2 rel. diff |
  |---|---|---|---|---|---|---|---|---|
  | jet | off | 1 | 6 -> 6 | 0.08 -> 0.07 | 6.8 -> 6.8 | 455 -> 476 | 39 -> 39 | 6e-10 |
  | jet | off | 2 | 7 -> 6 | 0.27 -> 0.24 | 8.9 -> 9.5 | 779 -> 857 | 64 -> 64 | 5e-09 |
  | jet | off | 4 | 11 -> 7 | 1.25 -> 0.89 | 15.3 -> 16.2 | 2241 -> 2433 | 74 -> 74 | 1e-09 |
  | iter | off | 1 | 7 -> 6 | 0.10 -> 0.09 | 3.6 -> 3.7 | 452 -> 546 | 39 -> 39 | 5e-11 |
  | iter | off | 2 | 7 -> 6 | 0.28 -> 0.26 | 6.9 -> 6.7 | 923 -> 934 | 64 -> 64 | 3e-10 |
  | iter | off | 4 | 10 -> 7 | 1.18 -> 0.93 | 11.9 -> 12.8 | 2672 -> 2651 | 74 -> 74 | 6e-10 |
  | mastu | off | 1 | 7 -> 6 | 0.10 -> 0.10 | 8.7 -> 8.9 | 488 -> 489 | 39 -> 39 | 8e-11 |
  | mastu | off | 2 | 9 -> 6 | 0.38 -> 0.29 | 11.4 -> 11.8 | 820 -> 913 | 64 -> 64 | 6e-10 |
  | mastu | off | 4 | 14 -> 8 | 1.79 -> 1.26 | 18.6 -> 19.7 | 2659 -> 3180 | 74 -> 74 | 7e-10 |
  | jet | on | 1 | 6 -> 6 | 0.08 -> 0.08 | 6.9 -> 7.2 | 440 -> 511 | 39 -> 39 | 2e-12 |
  | jet | on | 2 | 6 -> 6 | 0.23 -> 0.23 | 9.0 -> 9.5 | 749 -> 873 | 64 -> 64 | 2e-10 |
  | jet | on | 4 | 8 -> 7 | 0.89 -> 0.85 | 15.0 -> 15.4 | 2322 -> 2307 | 74 -> 74 | 8e-10 |
  | iter | on | 1 | 6 -> 6 | 0.09 -> 0.10 | 3.7 -> 3.7 | 463 -> 486 | 39 -> 39 | 2e-12 |
  | iter | on | 2 | 7 -> 6 | 0.29 -> 0.26 | 5.8 -> 6.1 | 826 -> 870 | 64 -> 64 | 1e-10 |
  | iter | on | 4 | 8 -> 7 | 0.93 -> 0.85 | 11.8 -> 12.2 | 2510 -> 2445 | 74 -> 74 | 9e-11 |
  | mastu | on | 1 | 6 -> 6 | 0.10 -> 0.10 | 9.0 -> 9.1 | 452 -> 414 | 39 -> 39 | 1e-09 |
  | mastu | on | 2 | 7 -> 7 | 0.31 -> 0.36 | 11.1 -> 11.7 | 930 -> 971 | 64 -> 64 | 6e-12 |
  | mastu | on | 4 | 8 -> 7 | 1.05 -> 0.99 | 17.9 -> 18.3 | 2952 -> 2521 | 74 -> 74 | 2e-09 |

  HB (Hermite-Bezier cells, halo 0)
  | case | rings | r | its | solve s | peak MB | L2 rel. diff |
  |---|---|---|---|---|---|---|
  | jet | off | 1 | 10 -> 9 | 1.09 -> 1.19 | 449 -> 503 | 4e-10 |
  | jet | off | 2 | 10 -> 8 | 1.83 -> 2.20 | 1332 -> 902 | 2e-09 |
  | iter | off | 1 | 9 -> 8 | 1.02 -> 1.11 | 437 -> 450 | 3e-11 |
  | iter | off | 2 | 10 -> 8 | 1.89 -> 2.19 | 1426 -> 1432 | 4e-11 |
  | mastu | off | 1 | 9 -> 8 | 1.07 -> 1.24 | 495 -> 495 | 1e-09 |
  | mastu | off | 2 | 10 -> 8 | 1.96 -> 2.44 | 1506 -> 1500 | 1e-08 |
  | jet | on | 1 | 9 -> 9 | 1.02 -> 1.13 | 417 -> 535 | 1e-10 |
  | jet | on | 2 | 8 -> 8 | 1.84 -> 2.27 | 1326 -> 1287 | 4e-10 |
  | iter | on | 1 | 9 -> 8 | 1.05 -> 1.07 | 441 -> 472 | 4e-11 |
  | iter | on | 2 | 9 -> 8 | 1.82 -> 2.18 | 993 -> 1406 | 2e-10 |
  | mastu | on | 1 | 9 -> 8 | 1.05 -> 1.25 | 504 -> 476 | 1e-09 |
  | mastu | on | 2 | 8 -> 8 | 1.88 -> 2.47 | 1042 -> 1498 | 5e-09 |

## Strips of thin cells on a spline container (`container_cells`, 2026-11-15, spline de Rham P5)
- Why: on the flux-aligned JET spline layout (plasma `FluxAlignedMesh.to_derham`, 14 patches,
  segment interfaces) the H1 multigrid with Chebyshev over cell closures took 28 / 46 iterations at
  refine 2 / 4: the SOL and the X-point layer have cells of aspect 30-110, the case `CellStrips`
  solved for the cell list on 2026-11-10. A first per-patch line rule (`PatchLines`, 10 / 12 / 15)
  was a parallel implementation that stopped at the interfaces: removed.
- `strips()` is now the mesh's topology (`across`, `cell_sides`) plus `strips_of_cells(across,
  sides, ...)`, the walk itself (unchanged for an `UnstructuredMesh`: `test_schwarz_strips.py`).
  `container_cells(container)` gives the same arrays for a container on a segment block mesh:
  cells stacked patch after patch (the Schwarz cell-table numbering), grid faces inside a patch,
  segment faces (`macro.segments` x `block_mesh.segment_faces`, self-segments included) between
  patches, side lengths from the patch maps at the cell corners (`mapped_points`, cached per
  structure for traced set-ups). `CellStrips` reads it for a container; no DOF is set apart there
  (a C^{p-1} spline DOF is read by (p + 1)^2 cells, above `APART_CELLS`).
- Measured, thin annulus (4 sectors, radii 1 / 1.03, aspect 53), spline H1 p = 2, V(2, 2),
  2 levels, n = 8 / 16 / 32: multiplicative `CellStrips` 1 / 2 / 2, cell closures 10 / 20 / 35,
  additive strips under Chebyshev 4 / 6 / 10. JET / ITER (2026-11-16): H1 MG p = 2 4 / 5 / 5 and
  4 / 5 / 6 at n = 2 / 4 / 8 against 34 / 50 / 70 with cell closures; variants on JET n = 2 / 4:
  `max_cells = 32` 4 / 4, axis-0 strips 6, no halo 5, per-patch lines both directions 12 / 15
  (they stop at the interfaces). Plasma NOTES "Spline de Rham on the aligned patches", solvers
  notes `spline_auxiliary_space.md`. Tests: `test_strips_container.py` (topology, strips round an annulus through
  the interfaces, the thin-annulus counts).

## Sparse local solves (`local_solver="sparse"`, `SparseLocal`, 2026-11-26)

- Why stacked native factors: every layout takes the factor by patch index (`take`) and the
  colours-stacked one reshapes its leaves to `(n_colours, widest, ...)`. `PatchFactors` keeps per
  patch a handle, its analysis id, its slot id (repeated) and its values padded to the widest
  pattern, so take and reshape apply unchanged, and one FFI call factors (or solves) every patch,
  each on its own pattern (the FFI calls broadcast the analysis ids like the handles). The
  restricted layout has no rows of a sparse factor: the flat layout weighted by the owners.
- The blocks are never dense: `sparse_patch_plan` gathers each entry of `R_i A R_i^T` from the
  operator's summed entries extended by `[0, 1]` (padding to the stride, identity on a padded
  slot), structurally (stored entries, whatever their values), so the set-up and the refresh read
  one pattern. Vectorised over the patches' rows; the first version sorted the entries with a
  `lexsort` (5.4 s of 7.4 s at 128 subdomains of S): the entries come by (patch, row) already,
  a stable sort of two runs (linear), and the analysis now takes the columns of a row in any order
  (unique: a marker array). Set-up 7.4 -> 2.4 s.
- The rule of `"auto"` (patches at least `BANDED_MIN_WIDTH` wide, the threshold where the banded LU
  was already tried): sparse when `12 sum nnz(L_i + U_i) < 8 sum r_i w` (the bytes an application
  reads; `r_i = w`, or the owned rows the restricted dense inverses keep), first with the blocks'
  entries as a lower bound of the fill (no factorisation where dense wins). Checked at three sizes
  of the JET Schur matrix S (45k, k = 1, restricted, FGMRES 1e-8):

  | subdomains (width) | dense: stored, one application, set-up | sparse: stored, application, set-up | its |
  |---|---|---|---|
  | 4 x 48 coarse case, 4 (2360) | 0.13 GB, 1.4 ms, 0.8 s | 0.06 GB, 0.9 ms, 0.6 s | 20 / 20 |
  | 128 (1160) | 0.43 GB, 4.5 ms, 3.3 s | 0.37 GB, 4.0-4.2 ms, 2.4 s | 42 / 42 |
  | 32 (2640) | 0.93 GB, 9.1 ms, 5.3 s | 0.40 GB, 4.3-4.5 ms, 1.9 s | 25 / 25 |
  | 16 (4312) | over 6.3 GB (killed) | 0.47 GB, 5.1 ms, 5.1 s | 24 |

  The order of the bytes was the order of the times in every case, once the solve call spread the
  patches over XLA's thread pool: before that (one thread for every patch) the sparse application
  was 1.5 times slower than the dense one at half its bytes (2.1 against 1.4 ms on 4 x 48).
- Footprint: the sparse state also keeps the blocks' values (8 bytes per entry, padded to the
  stride: a stale handle refactors them) and the refresh plan's gather table; at 128 subdomains
  +0.60 GB against +0.39 GB for the dense inverses, at 32 +0.42 against +0.89 GB.
- Without the native backend on the CPU (callback backend, a GPU), without concrete triplets (a
  traced set-up, Robin problems, multiplicity-scaled blocks): dense inverses, refresh as before.
  Float64 factors whatever `precision`.
- Owners after a jit: `sparse_direct.keep_owners` puts the slot's owners back after the refresh
  jits (`MG.refreshed`, `FrozenSchwarz.refreshed`).
