# Generalised spline blocks for flux-aligned meshes (design note, 2026-11-08)

Status (2026-11-17): superseded in part by the spline de Rham plan
(`spline_derham_aligned_plan.md`, P1-P3): per-patch non-uniform breaks, segment
interfaces (`MacroMesh.from_segments`), T-junctions with C^0 caps and one program
for every patch are in, on the block-structured path rather than the cell list;
P1 here (`bezier_rows`, `knot_insertion_matrix`) is the `splines` core package.
Still open: C^1 across segments, MG by break removal, nested non-equal knots on a
segment (list in the de Rham plan, "General API gaps"). Original status: design
only, nothing implemented. Paths: scimba files relative to
`scimba/src/scimba_jax/`, plasma files relative to
`scimba-plasma-dev/src/scimba_plasma_jax/flux_aligned_mesh/`.

## 0. Summary

- The 869 pieces of JET g1 (1941 on MAST-U) come from three restrictions of the
  block-structured path: uniform cells per block, interfaces from whole edge to
  whole edge, and the need for equal piece shapes (vmap groups, MG halving).
- The proposed design keeps the 14 glued patches (13 ITER, 30-34 MAST-U) as
  blocks, each with its own non-uniform break vectors, and glues them by
  interface SEGMENTS. Assembly goes through the existing cell-list path (one
  `UnstructuredMesh`, one `EllipticFEscheme`, one vmap over all cells), as
  Lagrange and HB already do since 2026-11-08. The irregular parts (C^1
  interfaces, X-point C^0, pole) stay in the extraction `E`, which is built by
  the existing `continuity_extraction` on the 14 blocks.
- No new assembly engine is needed. `Mesh`, `MacroMesh`, `BlockStructuredMesh`
  and the structured B-spline path stay untouched, so the analytic and uniform
  cases keep their results, compile counts and timings bit for bit.
- Main correction to the target design: lifting restrictions (1) and (2) inside
  `Mesh` / `MacroMesh` / `BlockStructuredMesh` is the expensive and risky
  route. A block is a host-side spline-space descriptor feeding the cell list
  and the constraint builder; the cell list makes the generalised `Mesh`
  unnecessary.
- Expected on JET g1 r1: 869 pieces -> 14 blocks, DOFs 18 650 -> about 6 000
  (7 182 before gluing, measured), one scheme per level, MG its back to the
  old 13, set-up dominated by `E` on 18 interfaces. Net code: about -1 700
  lines in plasma, about +600 in scimba (+1 000 written, up to -480 removed),
  about -1 100 overall.

## 1. Current architecture: where the three restrictions live

### (1) Uniform cells per block
- `linear_approximation/meshes/mesh.py:423` `Mesh`: "a uniform mesh of
  [0,1]^d with n_cells per direction"; index tables from `(dim, n_cells)`;
  `_cell_to_unit_hypercube` (`mesh.py:1132`) is `points * n_cells - idx`.
- `linear_approximation/basis/analytic_bases.py:299-333` `bspline_knots`:
  interior knots `np.linspace(0, 1, n + 1)`; `_bezier_extraction`
  (`:378-404`) samples spans of `np.linspace` edges; `bspline_first_index`
  (`:357-373`) assumes a constant window step `p - r`.
- `basis/tensor_factors.py:61-83` `_bspline_factor`: extraction indexed by
  `mesh.n_cells_static[axis]`.
- `meshes/cell_family.py:156-160` `cell_points`: logical point
  `(index + y) / n_cells`.
- `basis/continuity.py:372` `VariablesPatchSpace.breaks = linspace`, `:391-396`
  `_cells_of` by `floor(y * n)`.
- `meshes/block_structured_mesh.py:488-502` `_per_patch_counts` (one integer
  per direction per patch), `:653-654` non-conforming rows by `floor`.
- `transfer/spline.py:29-61` `bspline_prolong_1d(n_coarse, p, r, refine)`:
  uniform refinement only.
- Plasma consequence: `scimba_container.py:440-474` `_knot_chunks` cuts every
  graded knot run into one-cell pieces (99 -> 407 pieces on JET g1).
- Note: the mapping side already has non-uniform B-splines
  (`mapping/bsplines.py:39` `open_knots(breaks, p, r)`, `:88` `greville`,
  `:516` `insert_knot`; `mapping/field_mapping.py:118` `FieldSpace` with
  arbitrary knots, `factor` by Cox-de Boor). Only the analysis side is uniform.

### (2) Interfaces from whole edge to whole edge
- `mapping/macro_mesh.py:64-124` `_build_face_connectivity`: two macro cells
  are neighbours when an edge's two corner NODES are shared; one neighbour per
  edge (`neighbor_patch[p, e]`).
- `meshes/block_structured_mesh.py:564-595` `_build_interface_pairs`: the two
  side grids are aligned as wholes; otherwise `_non_conforming_rows`
  (`:631-675`) which needs one side to refine the other.
- `basis/continuity.py:771-820` `InterfaceSpec` ("a whole side of one patch
  glued to a whole side of another") and `block_interfaces` (from
  `macro.interface_faces`); `_side_points` (`:928-955`) samples every cell of
  side `a`.
- `basis/singular_points.py:415` `block_continuity(vertex="c0")`: an interface
  that reaches the X-point is demoted to C^0 as a whole.
- Plasma consequence: `scimba_container.py:99-188` `singular_cuts` isolates the
  first cell at the X-points and fill corners and carries every cut through
  the interfaces until nothing changes (14 -> 46 -> 89 -> 99 pieces on JET g1);
  `flux_block_mesh` (`:475-584`) restricts the maps to the pieces and rebuilds
  macro nodes (`_corner_nodes`, `:627-683`). The geometry side already knows
  partial interfaces: `mapping/bspline_gluing.py:128` `Interface(a, edge_a, b,
  edge_b, alpha, beta, range_a)` (affine change of parameter on a common part).

### (3) Per-piece chunking for groups and coarsening
- `galerkin/block_structured_scheme.py:44` `GroupedSchemes`, `:404`
  `_build_groups` by `(treedef, leaf shapes)`: one program per piece shape.
- `meshes/cell_family.py:66-125` and `galerkin/fem/fast_assembly.py:404-485`,
  `conforming_block_fe_scheme.py:278-375` (`_joined_cell_products`): the
  "one family of cells" machinery written so that many piece shapes still go
  through one kernel.
- Plasma: `_chunks` (`:408-439`, `per_piece`), `HARMONISED` (`:880-895`),
  `coarsened_count` (`:227-249`), `FluxScimbaSpace.coarsening_depth`,
  `_ratios_to_pieces`, the admitted-levels memo (`:896-949`): coarse levels by
  halving each piece's cells, which stops at one-cell pieces (407 -> 869).
- What depends on it: the container groups, the MG depth (one-cell pieces do
  not coarsen, hence 36 its), the C^1 pole cap kept fine (`keep_around`), the
  per-piece Schwarz stacks (`columns`).

## 2. Target design (refined against the code)

### 2.1 Block = map + break vectors (target point 1)
Right: two arbitrary break vectors per block, open knot vectors with maximal
smoothness inside, optional multiplicities.
Changed: the block is a host descriptor, never a `Mesh`. Cox-de Boor runs on
the host only, to compute per-cell Bezier extraction rows; the kernel keeps
Bernstein times rows (basis NOTES "B-splines (IGA)": a span-branching
evaluation traces differently).

```python
@dataclass(frozen=True)
class SplineBlock:            # scimba linear_approximation/meshes/spline_blocks.py
    surface: Any              # BSplineSurface / FieldPatchMapping (the block map)
    breaks: tuple             # (s_breaks, t_breaks), increasing, 0..1
    multiplicity: tuple = ()  # ((axis, value, m), ...): C^{p-m} lines (X-point, c0 corners)
    flipped: bool = False     # t reversed (det J > 0), as FluxCells.flipped
    name: str = ""
```
New 1D function (`basis/analytic_bases.py`): `bezier_rows(knots, p) ->
(n_spans, p+1, p+1)`, vectorised (one `BSpline.design_matrix` call per knot
vector, no loop per span; rule 1). The structured `_bezier_extraction(n, p, r)`
is NOT rewritten (zero risk to existing results); a test checks the two agree
to 1e-14 on uniform knots.
Compat: additive; the structured path never calls it.

### 2.2 Interfaces by segments (target point 2)
Right: `(block A, edge, interval) <-> (block B, edge, interval, orientation)`,
segment ends are breaks of both sides.
Changed: "parametrised identically, affine per cell" is replaced by affine per
SEGMENT, which is what `bspline_gluing.Interface` already stores (`alpha`,
`beta`, `range_a`); the plasma side hands its interfaces over unchanged.
In scimba `InterfaceSpec` (`continuity.py:771`) gains three optional fields:
```python
@dataclass
class InterfaceSpec:
    patch_a: int; side_a: tuple; patch_b: int; side_b: tuple
    order: int = 0; kind: str = "jets"
    range_a: tuple | None = None   # None: the whole side (today's behaviour)
    alpha: float | None = None     # side b parameter = alpha * w + beta on the segment
    beta: float | None = None
```
- Whole edge = `range_a=None`: same sample points, same rows, same `E`
  (checked with `array_equal` on the existing continuity fixtures).
- With `alpha, beta` given, side-b points come from the affine map (no Newton).
- Sampling: Gauss points per cell of the UNION of both sides' breaks on the
  segment (fixes the open item of basis NOTES "Interfaces sampled on side a's
  cells only"). Then the breaks need not match across an interface, only nest.
- The simple path: when both traces on a segment are full open splines on the
  same affine knots (whole edge with equal knots, or segment ends of
  multiplicity p on both sides), the C^0 part is a coefficient identification
  (a permutation); the builder detects it from the rows (one entry per row),
  so no separate code path is needed.
- Order per segment: the X-point and c0-corner rule becomes "the segment that
  touches a singular vertex is one cell long and C^0", the rest of the
  interface C^1 (or C^0 where `interface_gluing` refuses the data, as
  `flux_continuity` does today, `scimba_container.py:798-879`).

### 2.3 Continuity per segment and pole (target point 3)
Right: C^0 then C^1 (G^1 geometry) per segment, `E` = null space, local.
Changed: no new Bezier-trace formulation is needed. The existing rows are
already per cell and exact: `p + 1` Gauss samples per cell of a trace is a
polynomial identity on that cell. The rows, the cluster dissection
(vertex-then-edge, graph bisection), `robust_svd`, the Dirichlet priority and
the gluing classification are reused as they are. B-spline functions that
straddle a segment end simply receive rows from both segments.
- Pole: the cap is ONE block (no one-cell pieces at the seam), with
  `PoleSpec` rows (`singular_points.py:167`), in their local form of
  2026-11-08 (`D_i - W_i D_R`, at most 21 entries per row on JET). The density
  measured on the piece mesh (281..428 nnz/row) came from the pieces at the
  seam; it does not arise here.
- X-point and c0 corners: `VertexSpec` / C^0 segments as today; JOREK level.
- `E` of the 14 blocks is merged into one patch (`ExtractionOperator.merged()`,
  new, about 30 lines: offsets of the block DOFs in the cell list's vector).

### 2.4 Multigrid by break removal (target point 4)
Right: coarse levels remove breaks, keep segment ends and multiplicities;
transfer = knot insertion (exact, nested).
Added precision:
- Breaks are removed by CHAIN CLASSES: a break line of block A along an
  interface is linked to the matching break of block B; a class is removed as
  a whole, so the traces keep matching on every level. Removing every other
  break of each class halves graded runs too (ratio-8 grading stays graded).
- Protected breaks: segment ends, order switches (C^0/C^1), multiplicity
  knots. Nestedness needs the coarse C^0 set inside the fine one, so the
  X-point C^0 segment end must be kept on all levels.
- Coarse operators: Galerkin `P^T A P` (nested, exact), the existing
  `galerkin_coarse_blocks`; the coarsest level ends at one or two cells per
  block direction (a few hundred DOFs, direct solve).
- Transfer: new `SplineCellTransfer` (per block `kron` of two 1D insertion
  matrices, `prolongation_matrix()` sparse), plugged into the unchanged
  `ConformingPatchTransfer` (`P = R_f P_loc E_c`, `transfer/patch.py:542`).
  `bspline_prolong_1d` gets a knot-vector twin `knot_insertion_matrix(k_c,
  k_f, p)` (same scipy loop, vectorised over functions).
- Smoother: Schwarz on DOF sets of cell strips along each cell's thin side
  (`cell_list.CellColumns`, moved to scimba as a generic brick), under the
  existing Chebyshev; MG its asserted at two refinements (rule 9).

### 2.5 Assembly on the cell list (target point 5)
Right: one vmap over all cells of all blocks, per-cell Bernstein basis times
per-cell extraction (tensor of two 1D rows), connectivity.
How, with existing pieces only:
- `SplineCellMesh(UnstructuredMesh)`: nodal geometry of degree `q = map
  degree` sampled on the cells (exact: cells on the map knots, the map is one
  polynomial per cell); one dynamic leaf `bezier_rows (n_cells, 2, p+1, p+1)`,
  exactly as `HermiteBezierCellMesh.hb_scales` (`hermite_bezier_cells.py:612`).
- Basis: `local_spline_cell_basis_by_logical(y, i, mesh)` =
  `BSplineCells.evaluate_cell(key, mesh.bezier_rows[i], y)` (reused,
  `analytic_bases.py:484-528`).
- `SplineCellDofMap`: connectivity `(n_cells, (p+1)^2)` into the concatenated
  block DOFs (C order per block), boundary DOFs from the blocks' physical
  sides (never from the face table: with non-matching breaks a T-junction face
  would look like a boundary face), `dirichlet_collocation` at the Greville
  points of the non-uniform knots (`mapping/bsplines.py:88`).
- Container: the existing `ConformingBlockStructuredFEscheme` with ONE patch
  (the cell-list scheme) and the merged `E`. It reads from `block_mesh` only
  `locator`/`locate`, `meshes` and `macro` (in `with_geometry`): a small
  `CellListBlockMesh` adapter (about 40 lines) provides them.
- Compile counts independent of the cells: the cell count of each level is
  padded to a bucket (`utils/padded_batch.bucket`), so the levels share their
  programs.
- Sum factorisation on the cell list (per-cell 1D factors) is possible later;
  for 2D cubics the per-cell jet tables of the fast assembly suffice.

### 2.6 How the plasma side calls it
```python
fc = flux_cells(mesh, closed=True)          # surfaces, breaks, flipped, vertex_kind
blocks = [SplineBlock(s, b, flipped=f, name=n)
          for s, b, f, n in zip(fc.surfaces, fc.breaks, fc.flipped, fc.names)]
segments = flux_segments(mesh.glued, fc)    # glued.interfaces split at singular
                                            # vertices; (alpha, beta) flipped with t
space = SplineBlocks(blocks, segments, degree=3, regularity=2,
                     points=[pole_spec, *xpoint_specs])
container = space.container(model)          # ConformingBlockStructuredFEscheme, 1 patch
container, mg = space.multigrid(model)      # break-removal levels, MG(hierarchy)
```
Blocks come straight from `FluxCells` with breaks = map knots
(`multipatch.knot_cells`) plus segment ends; no cut is propagated (a break
line added in block A stops at A's far edge, where the neighbour's trace is
coarser and nested).

### 2.7 Generalise in place or new class?
- Reused unchanged: `UnstructuredMesh`, `EllipticFEscheme`, fast assembly,
  `ConformingBlockStructuredFEscheme` (1 patch), `GroupedSchemes` (1 group),
  `ExtractionOperator` (plus `merged`), `continuity_extraction` and its
  dissection, `PoleSpec`, `VertexSpec`, `interface_gluing(s)`,
  `FieldPatchSpace` (the per-block `PatchSpace`, non-uniform already),
  `BSplineCells.evaluate_cell`, `Hierarchy`, `MG`, `Schwarz`,
  `ConformingPatchTransfer`, `galerkin_coarse_blocks`, `open_knots`,
  `greville`, `insert_knot`.
- Generalised in place (default = today): `InterfaceSpec` + sampling.
- New, small: `spline_blocks.py` (descriptor, cells, connectivity, chains,
  coarsening), `SplineCellMesh`/basis/DofMap (mirror of the HB cell module),
  `SplineCellTransfer`, `CellListBlockMesh`, `bezier_rows`,
  `knot_insertion_matrix`, `ExtractionOperator.merged`.
- Not generalised: `Mesh`, `MacroMesh`, `BlockStructuredMesh`, `BSplineDofMap`,
  `SplineTransfer`. They serve the analytic/uniform block-splines path
  (sum factorisation, fast diagonalisation, Fourier products), which keeps
  its own optimisations. This respects "few paths": flux-aligned B-splines
  become a client of the unstructured path, which is the user rule
  "block-structured + unstructured mesh -> fully unstructured path".

## 3. Expected speed gains

Baseline (oneblock STATUS, JET g1 B3 reg 1 r1, cold): old mesh 344 pieces,
12 908 DOFs, setup 17.4 s, 13 its; cells-on-knots mesh 869 pieces, 18 650
DOFs, setup 42.3 s (E wait 12.3, build_hierarchy 18.8, MG setup 12.9 with
Schwarz 4.1), 36 its, 2.5 GB, r2 killed at 4.9 GB.

Measured today for this note (probe, `FluxCells` of the cached layers):

| case | blocks | cells | block DOFs p3 C^2 (before gluing) | today pieces |
|---|---|---|---|---|
| JET g1 | 14 | 4 485 | 7 182 | 869 |
| JET c0 | 14 | 4 407 | 7 143 | 919 |
| ITER g1 | 13 | 4 720 | 7 621 | 900 |
| MAST-U g1 | 34 | 6 459 | 10 254 | 1 941 |
| MAST-U c0 | 30 | 6 418 | 10 090 | 1 943 |

Expected, with reasons:
- DOFs x0.3-0.4 at the same cells: today every piece cut is a C^1 line
  between C^2 pieces (4.2 DOFs per cell); blocks are C^2 inside (about 1.4
  per cell after gluing). HB on the same cells has 18 584, Lagrange Q3 about
  40 000. Accuracy per cell stays of the same order (same cells, same degree).
- Groups and compiles: one scheme per level, no per-shape programs; with
  bucket padding the program count is fixed across r1-r3 (target <= 56 after
  the mesh, the old figure).
- `E`: rows only on the 18 block interfaces (plus pole and X-point) instead of
  every piece interface, most of which were inside a patch; fewer and smaller
  clusters. Expected E wait 12.3 s -> 1-3 s.
- build_hierarchy 18.8 s and MG setup 12.9 s are per-piece costs (stacking,
  Dirichlet plans, transfers, Schwarz per stack); one patch per level removes
  them. Expected 2-5 s together.
- MG its: uniform break removal coarsens every block (one-cell pieces did not),
  so the old 13 its are expected, flat in h.
- Memory: r2 about 25 000 DOFs (old r2: 51 336 at 1.7 GB), well under 2 GB;
  r3 the test of rule 6.
- Target: JET g1 r2 cold below the old 20 s, aim 12 s; r1 below 10 s.

What could make it slower:
- Long C^1 interfaces (140 cells) give long clusters: if the dissection does
  not keep `E` banded, rows densify along the edge (nnz/row to watch, bound
  about 2(p+1)).
- The cell list loses structured fast paths: patchwise fast diagonalisation
  (already a fallback in `FluxScimbaSpace.smoother`) and sum factorisation.
- Per-level cell counts recompile without bucket padding (rule 1).
- Host set-up written per cell or per span in Python (the old
  `_bezier_extraction` loops over spans and functions): must be vectorised.
- T-junction constraints that lock (see risks) force extra multiplicities.

## 4. What becomes obsolete (lines removed vs added)

One cell-list core then serves the three spaces: Lagrange (nodal basis,
permutation `E`), HB (scaled gather, `E` only for a C^1 pole) and B-splines
(per-cell rows, weighted `E`). Shared: `UnstructuredMesh` geometry from
`FluxCells`, `EllipticFEscheme` assembly, the one-patch conforming container,
`Hierarchy`/`MG`, Schwarz strips, error computation. Per family only the local
evaluator, the DOF map and the cell transfer differ (about 150 lines each).

Plasma (`scimba_container.py`, 2 200 lines today), removed after phase 5:

| code | lines | replaced by |
|---|---|---|
| `singular_cuts`, `_first_breaks`, `_ratio_drift`, `_edge_axis` (`:66-188`) | 123 | segment orders in `flux_segments` (~70) |
| `_equal_knot_counts`, `coarsened_count` (`:199-249`) | 51 | nothing (chains in scimba) |
| `FluxBlockMesh` incl. HB block mesh (`:250-396`), `_hb_corners` | 158 | nothing |
| `_chunks`, `_knot_chunks`, `flux_block_mesh`, `_snapped`, `_interior_points` (`:408-609`) | 202 | `FluxCells` (exists) |
| `_merged`, `_corner_nodes`, `_keyed_nodes` (`:610-683`) | 74 | `FluxCells` vertices (exists) |
| `bspline_spaces`, `lagrange_spaces`, `hermite_bezier_spaces` (`:684-797`) | 114 | scimba cell spaces |
| `flux_continuity` (`:798-879`) | 82 | `flux_segments` (counted above) |
| `HARMONISED`, admitted-levels memo (`:880-949`) | 70 | nothing |
| `FluxScimbaSpace` (`:950-1543`) | 594 | `FluxCellSpace(kind=...)` (~200) |
| HB frame path `_space_order` .. `frame_extraction` (`:1547-1955`) | 409 | HB cells + `E` pole (phase 6b) |

Also plasma: `wall.fill_cell_breaks` (`wall.py:1823-1866`, 44), `api.py`
`harmonised_cells`/`pieces` and the piece options of the space builder (~100,
-> ~40), `quality.py` piece argument, `multipatch.GluedPatches.cuts/on_knots`
documentation of pieces. Candidates to check (not counted): the fill's corner
cuts, `CUT_GAP`, pocket mouth cuts carried through, graded one-cell patch
search (wall.py), which existed to keep pieces conforming.
Plasma balance: about -2 040 removed, +350 added (blocks/segments ~120,
`FluxCellSpace` ~200, glue ~30): about -1 700. Kept: `family_of`, `_flip_t`,
`close_core`, `common_cap_factor`, `pole_ring_in_trace`, `_end_pinned_fit`.

Scimba:
- Added: `bezier_rows` + `knot_insertion_matrix` (~80), `spline_blocks.py`
  (descriptor, cells, connectivity, chains, coarsening ~350),
  `SplineCellMesh`/basis/DofMap (~220), `SplineCellTransfer` (~120),
  `InterfaceSpec` segments + sampling (~60), `ExtractionOperator.merged` (~30),
  `CellListBlockMesh` (~40), `CellColumns` moved from plasma (+150, -150 in
  plasma). About +1 050.
- Removable once the flux meshes have left the piece path, if the guard tests
  of the analytic block cases keep their compile counts (they mostly have one
  shape, where the family path is not taken, `cell_family.py:86-98`):
  `meshes/cell_family.py` (182), fast-assembly family batch
  (`fast_assembly.py:404-485`, `:2317-2330`, ~96), `_joined_cell_products` and
  `_joined_dirichlet_blend` (`conforming_block_fe_scheme.py:278-375`, 98),
  `error_analysis.py` family branch (~60), `continuity._cell_key` /
  `_cell_basis_jets` (`continuity.py:429-466`, 38), `test_cell_family.py`
  (209, tests). About -480 code lines. `BSplineCells` is kept (reused).
- Not removable (tested generic features): `vertex_extraction.py`
  (HB multipatch frames, 6 test files), `GroupedSchemes`, `MacroMesh`,
  `BlockStructuredMesh`, non-conforming rows (DG).
Scimba balance: about +570 net. Overall about -1 100 lines.

Paths that become one: flux-aligned Lagrange, HB and B-splines through one
cell-list container; HB block path (one patch per element, frames built
element by element) and HB cell path become the cell path; the "one family
of cells across patches" machinery and the per-piece grouping become
unnecessary for these meshes.

## 5. Phased plan

Every phase: existing block-structured tests and examples green with the same
results (bit-identical where the code path is unchanged) and the same compile
counts (guard tests); a bilingual EN/FR `doc_math` section for each new piece
of mathematics; the 10 perf rules of scimba CLAUDE.md cited in every brief.

P0, baseline (0.5 day, Sonnet). Record compile counts and cold/warm timings of
the block-structured guard tests and of plasma JET/ITER/MAST-U c0/g1 r1/r2
(old snapshot and cells-on-knots). No code. Lines 0.

P1, non-uniform 1D splines (1 day, Sonnet). `bezier_rows(knots, p)`
(vectorised, multiplicities), `knot_insertion_matrix`. Tests: agreement with
`_bezier_extraction` on uniform knots to 1e-14; 1D Poisson on graded knots
(ratio 8) rates p+1 (L2) / p (H1) for p = 2, 3; multiplicity p spans Q_p;
insertion exact to 1e-13. doc_math: basis page, "Non-uniform knots,
multiplicities, Bezier rows". Lines +80.

P2, spline blocks on a cell list (2.5 days, Opus for the API review, Sonnet to
write). `SplineBlock`, `SplineBlocks.cells()`, `SplineCellMesh`, basis,
`SplineCellDofMap` (Greville collocation), C^0 identification on whole edges.
Tests: one block under an analytic map equals the structured B-spline solve to
1e-12 (same cells, same quadrature); 2D rates p+1 / p on an annulus sector
with graded breaks; two blocks C^0 (permutation `E`); program count equal at
two refinements. doc_math: meshes page "Spline blocks as a cell list". Lines
+450.

P3, segment interfaces and C^1 (3 days, Opus). `InterfaceSpec` segments,
union-of-breaks sampling, affine side b, `merged`, `CellListBlockMesh`, the
one-patch container. Tests: `E` of every existing continuity fixture
`array_equal` to today's; two-block T-junction (A's edge = B + C) at C^0 and
C^1: dimension of the glued space equal to the count formula (no locking),
jumps below 1e-10, rates p+1; max nnz/row of `E` asserted; a slit (self
interface). doc_math: basis page "Interface segments". Lines +250.

P4, multigrid (2.5 days, Opus for chains/protected breaks, Sonnet for the
transfer). Chain classes, break removal, `SplineCellTransfer`, Galerkin coarse
levels, Schwarz strips. Tests: prolongation exact (1e-13); MG its on two
refinements asserted equal within 2 (annulus with graded breaks, two-block
T-junction); program count independent of the number of levels. doc_math:
transfer page "Coarsening by break removal". Lines +300 (plus CellColumns
moved, net 0).

P5, plasma integration (3 days, Sonnet; Opus on pole/X-point issues).
`flux_segments`, `FluxCellSpace(kind="bspline")`, C^0/C^1 pole on the cap
block. Acceptance on JET, ITER, MAST-U, c0 and g1, r1-r3: L2 rate >= 3.7 and
H1 >= 2.7 (cubic), MG its flat (<= 15, change <= 2 from r1 to r3), cold JET g1
r2 below 20 s (aim 12 s), phys_footprint below 4 GB at r3 (MAST-U), compile
count after the mesh <= 56 and equal at r1/r2/r3, `E` max nnz/row reported.
plasma doc_math section (EN/FR). Lines +350 plasma.

P6, deletions (1.5 days, Sonnet). Plasma piece path (section 4), then the scimba
family machinery if the P0 guards hold. 6b (optional, 2 days, Opus): HB C^1
pole through `E` on the HB cell space, then delete the HB frame path. Lines
-2 040 plasma, up to -480 scimba.

P7 (optional, later). Sum factorisation on the cell list, `E.kron(n_modes)`
for the toroidal Fourier products (works with one patch), traced geometry
(`with_geometry` on the cell list's map coefficients).

Effort: about 14 working days (P0-P6), 2.5-3 weeks with reviews.
Net line balance per phase: P1 +80, P2 +450, P3 +250, P4 +300, P5 +350,
P6 -2 520 (worst case -2 040). Cumulative: about -1 100.

## 6. Risks and open questions

1. T-junctions (segment end inside a C^2 edge): the trace of A is C^2 at the
   point, B + C are C^1 there. C^0 matching is fine (nested traces); C^1 may
   lock if the gluing data are not analysis-suitable at the point. Fallback:
   a knot of multiplicity p-1 in A at the T-point (a C^1 line through A, no
   cascade). Default choice to confirm: try without, measure, add if needed.
2. Locality of `E` along long C^1 interfaces with the generic dissection.
   Fallback: an explicit local C^1 basis for analysis-suitable data (Kapl,
   Sangalli, Takacs construction) on the interface strips.
3. Gluing data: how many interface parts are refused C^1 (ratio drift next to
   imposed surfaces); each refusal is one more segment, cheap now.
4. Fill cells holding map knots (20 inexact cells on JET g1) break the IGA
   rule locally; impact on rates to measure in P5.
5. Self interfaces (slits) and the flipped `t` of blocks: the segment's
   `(alpha, beta)` must be transformed with the flip.
6. Keep the piece path as a fallback during P5 (recommended) and delete it in
   P6 after acceptance: user decision.
7. Regularity inside blocks: C^2 (default, fewest DOFs) or C^1 (closer to the
   old pieces)? Both are one parameter.
8. HB C^1 pole on the cell list (P6b) decides whether the plasma HB frame path
   (409 lines) can go.

## Decisions (user, 2026-11-08)

1. Regularity inside blocks: C^2 (maximal smoothness, fewest DOFs).
2. The piece path stays until the plasma phase is accepted, then it is deleted.
3. Segment end inside a C^2 edge: fallback = double knot there (C^1 on that line, still G^1, allowed in g1).
4. HB C^1 pole runs on the cell list before the HB block (frame) path is deleted.

Start: after the Lagrange and HB validation on the cell-list path, on the user's go.
