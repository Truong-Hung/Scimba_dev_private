# Spline segments: nested non-equal knots and C^1 across segments (plan, 2026-11-19)

Status: validated by the user (2026-11-19, proposals of section 6 accepted). S1-S4 done (S4 on the main path). Continues
`notes/spline_derham_aligned_plan.md` ("General API gaps" 6, and its inventory
of 2026-11-19) and `notes/splines_generalized_blocks_plan.md` (sections 2.2-2.3,
P3). Both features change the same layer: what a SEGMENT of a block mesh
allows on its two sides.

## 0. Summary

Today a segment requires the same cells on both sides (decision D5) and glues
C^0 only, by a signed permutation (`spline_derham_extraction`). Two
extensions are asked:

- **N, nested knots.** The two sides of a segment may carry different breaks
  as long as one side's breaks on the segment contain the other's. The fine
  trace is the coarse one by knot insertion: exact, closed form, commuting
  with the derivative. All four de Rham members, the complex stays exact and
  the projections commute.
- **C, C^1 across segments.** For the scalar H1 space only (outside the de
  Rham complex: a smoother H1 space, for fourth-order or Grad-Shafranov type
  problems), with G^1 geometry. scimba-plasma already has C^1 on its older
  "piece" meshes (`flux_continuity`, `scimba_container.py:798`, order 1 rows
  of `continuity.py` with the G^1 gluing data); the segment path has none.

Proposed order: S1 (segment layer of the mesh), S2 (N, extraction and
operators), S3 (N, solvers), then S4 (C), S5 (plasma). S1-S3 about 2.5 days,
S4-S5 about 2.5 days.

## 1. What exists (checked in the code, 2026-11-19)

| piece | where | what it gives |
|---|---|---|
| segment faces and caps | `meshes/block_structured_mesh.py:422` | one-to-one cell pairing along a segment; C^0 lines ("caps") at segment ends propagated by CELL INDEX; refuses unequal cell counts (D5) |
| caps | same | every trace function lives inside one segment: no function straddles a segment end |
| interface face pairs | `block_structured_mesh.py:708` | segment path: face `i0 + k` with `j0 + k`; the older macro-mesh path has non-conforming rows (`_non_conforming_rows`, right side localised) |
| de Rham extraction | `basis/spline_multipatch.py:380` | signed permutation by signed union-find, refuses unequal trace counts |
| weighted extraction | `basis/extraction.py:185` | `ExtractionOperator` with weighted rows (gather sign 0, ELL block), masters, `with_left_inverse` |
| knot insertion | `splines.knot_insertion_matrix` | exact, B- and D-spline; D-spline insertion commutes with the incidence (P1, 2e-16) |
| continuity rows | `basis/continuity.py` | `InterfaceSpec(order, kind="jets"/"normal"/"tangential")` on WHOLE sides, rows at sample points, null space by `robust_svd` and cluster dissection |
| G^1 gluing data | `mapping/bspline_gluing.py` (`glue_g1`, `Interface` with `alpha`, `beta`, `range_a`) | per interface part, affine reparametrisation and the G^1 data; refusals where the data are not G^1 |
| Schwarz strips | `solvers/schwarz/strips.py:604` | strips cross a segment through its one-to-one faces |
| mass inverses, ASP | `solvers/spline_hodge.py`, `spline_auxiliary_space.py` (`_global_tables`) | assume each local DOF maps to ONE global DOF with sign +-1 (`R_avg`) |

## 2. Design

### 2.1 S1, the segment layer (mesh)
- A segment keeps `(pa, sa, a0, a1, pb, sb, b0, b1, rev)`; its two sides may
  have different cell counts if the breaks of one side on the segment, mapped
  by the affine change of parameter, contain the other's (tolerance 1e-10).
  Otherwise the refusal stays (message: "nested breaks are required").
- `segment_faces` becomes, per segment, sub-face pairs: each fine face with
  the coarse face containing it, plus the parameter interval of the fine face
  inside the coarse one. Equal counts: the same one-to-one table as today
  (bit-identical).
- Caps: propagated by PARAMETER (a cap at a break of one side is a cap at the
  same parameter on the other side when that side has a break there; a coarse
  side has no break at the fine side's extra breaks, so nothing to propagate
  there).
- Interface pairs (face terms: H(div) Stokes SIPG, Nitsche): nested sub-faces
  through the non-conforming rows that already exist for the older meshes
  (right side localised by the parameter interval).
- `CellStrips`: a strip crossing a nested segment continues into the coarse
  (or fine) cell that contains the face; to check on the strip construction,
  else stop strips at nested segments (a documented limitation, no wrong
  result: strips are a smoother).

### 2.2 S2, nested extraction and the operators
- Per segment: equal trace counts -> the current signed pairs (bit-identical);
  otherwise the coarse side is master and the fine trace DOFs get the rows
  `sign * T`, `T` the knot insertion of the coarse segment knots into the fine
  ones (B-splines for H1; D-splines times the ratio of the parameter lengths
  of the segment on the two sides for the tangential (H(curl)) and normal
  (H(div)) traces). No sample points, no least squares.
- Vertices: identifications of weight 1 first (union-find as today), then the
  weighted rows written in the masters; a weighted DOF that is itself reached
  by another weighted row (a T-junction, a vertex shared by two nested
  segments) is substituted; a cycle of weighted rows is refused.
- `E_k = E_perm X`, `X` identity on the masters and the insertion rows
  elsewhere; stored as an `ExtractionOperator` with weighted rows (masters
  kept, so `R E = I` by gather).
- `R_avg`: the average over the weight-1 copies only (`R_avg E = I` still).
  `D_k = R_{k+1} D_k^pw E_k`, `P_k = E_k R_avg,k`, `Pi_k = P_k Pi_k^pw`
  unchanged in form. Commuting: because the fine trace is the inserted coarse
  trace for every member and insertion commutes with the incidence, `D_k^pw
  E_k = E_{k+1} D_k`; the commuting diagram is checked numerically (not
  assumed) on the tests of 4.

### 2.3 S3, the solvers on nested segments
- `_global_tables` (the mass inverses `SplineMassInverse`, `PatchMassInverse`,
  hence the pressure block of 2026-11-19) and the ASP's `Pi`: rows of weight 1
  as today; the weighted fine trace DOFs are left out of the patch blocks
  (coefficient 0). Hypothesis: the preconditioners stay spectrally equivalent
  (the left-out DOFs are a fraction `O(1/n)` of a patch's). Measured, not
  assumed: `kappa(B M)`, ASP and MG iteration counts against the matching
  case.
- Multigrid by break removal: `removed_breaks` must keep nesting across the
  segment (remove every other break of each macro piece on BOTH sides: the
  fine side stays nested in the coarse one at every level), checked.

### 2.4 S4, C^1 across segments (scalar H1)
- `InterfaceSpec` gains the segment fields of the generalised-blocks plan
  (`range_a`, `alpha`, `beta`; `None` = the whole side, today's rows
  bit-identical). Sample points: Gauss points of the union of both sides'
  breaks on the segment (nested or equal).
- The C^1 space is `E_c1 = E_c0 N`, `N` the null space of the order-1 jet rows
  (`continuity.py`, G^1 frame, `robust_svd`, cluster dissection) restricted to
  the C^0 global DOFs: the C^0 extraction of S2 first, then the C^1 rows on it.
  Locality: clusters by segment, vertices first (the existing dissection).
- Segments touching a singular vertex (X-point, valence other than 4) stay C^0
  (rule of the plan, "one cell long and C^0"); T-junctions: try without, add
  a double knot on the T-line if the null space locks (decision 3 of
  2026-11-08).
- No de Rham complex for the C^1 space (it is a separate scalar space with its
  own container and multigrid by the same break removal, Galerkin coarse
  operators `P^T A P` with `P = E_c1^+ T E_c1`).

### 2.5 S5, plasma
- `FluxDerham` gains nested segments where the flux mesh gives them (refined
  SOL next to a coarse core); `flux_continuity` on the segment path with
  `order=1`, same G^1 data; the piece path stays until acceptance (decision 2
  of 2026-11-08), then deleted.

## 3. What stays bit-identical
Every mesh with equal cells on every segment: segment faces, caps, interface
pairs, extractions, operators, solvers (`array_equal` on E, D, P, Pi and on the
existing test fixtures; compile counts unchanged).

## 4. Validation
- S1: a two-patch box with 2 / 4 cells on the two sides of the segment, and
  an L-shaped three-patch mesh with a nested T-junction: the mesh builds, sub-
  faces cover each fine face once, caps as expected; equal-count fixtures
  `array_equal`.
- S2: on those meshes, p = 2, 3: `D_{k+1} D_k = 0` exactly, Betti numbers
  (1, 0, 0) and the L-shape's, commuting diagram `D Pi_k f = Pi_{k+1} df` to
  round-off, continuity of the trace measured at points (1e-14), Poisson rate
  p + 1, curl-curl and grad-div rates p; the matching meshes unchanged.
- S3: `kappa(B M)` of the patch mass inverses, ASP H(curl) / H(div) and H1 MG
  PCG counts flat from n to 2n with nested segments, compared with the
  matching case.
- S4: C^1 continuity of the gradient across a curved G^1 segment (1e-12),
  dimension of the C^1 space equal to the count formula (no locking), a
  biharmonic-type problem converging at its rate, the equal-knot whole-edge
  rows of `continuity.py` bit-identical.
- S5: JET flux mesh with a nested SOL refinement: det J certified, Betti
  numbers, Poisson rate, H1 MG and ASP counts as on the matching mesh.

## 5. Phases

| phase | content | days |
|---|---|---|
| S1 | segment layer: nested sub-faces, caps by parameter, interface pairs, strips | 1 |
| S2 | nested extraction (insertion rows), `R_avg`, `D`, `P`, `Pi`; tests of 4 | 1 |
| S3 | mass inverses, ASP `Pi`, MG by break removal on nested segments; measurements | 0.5 |
| S4 | `InterfaceSpec` segments, C^1 on the C^0 extraction, container + MG | 1.5 |
| S5 | plasma: nested flux meshes, `flux_continuity` on segments, then the piece path deleted (user's go) | 1 |

Each phase: local commit, bilingual doc_math section, the 10 performance rules,
a pause for review.

## 6. Decisions for the user (each with a proposal)

1. Nested only, or general non-matching breaks (mortar)? Proposal: nested
   only; general non-matching needs mortar projections and loses exactness.
2. Strips across nested segments: continue them or stop them there?
   Proposal: try to continue, stop (documented) if it costs more than half a
   day.
3. C^1 across segments only for the scalar H1 space (not the de Rham
   members)? Proposal: yes, as in the 2026-11-08 plan.
4. Order: N before C (C uses the segment sampling of S1 and the C^0
   extraction of S2)? Proposal: yes.
5. The piece path of scimba-plasma deleted after S5's acceptance? Proposal:
   yes, on your go then.

## S1 status (2026-11-19): done
- `block_structured_mesh._segment_faces_and_caps`: equal cell counts unchanged; otherwise
  the coarse side's breaks (affine change of parameter, `rev` included) must be among the
  fine side's (`_nested`, 1e-10), else "nested breaks are required"; the segment keeps
  both cell lists (lengths differ). Caps: `_shared_breaks` pairs the interior breaks the
  two sides share; equal sides keep one pattern, a nested pair propagates coarse -> fine
  only (the fine trace must contain the coarse one, not conversely).
- Interface pairs: a nested segment goes through the existing `_non_conforming_rows`
  (each fine face against the coarse cell holding it, located by the maps).
- `CellStrips`: no neighbour across a nested segment (strips stop there; decision 2).
- Tests (`test_spline_derham_multipatch.py`): nested T-junction (B or A refined twice):
  pairs, segment lists, the T-point cap only; non-nested breaks refused. Existing mesh,
  multipatch, H(div) Stokes and strips tests unchanged (78 passed).
- The extraction still refuses nested segments (S2).

## S2 status (2026-11-19): extraction done, commuting projections open
- `spline_derham_extraction`: matching segments unchanged (signed pairs); a nested
  segment gives `T = knot_insertion_matrix` of the trace factor on the segment's
  normalised `[0, 1]` (`side_trace_knots`, `_trace_insertion`; B-splines for H1,
  D-splines through their H1 parents for the tangential / normal traces): unit rows
  of `T` (the segment ends) are ordinary pairs, the others weighted rows of the
  `ExtractionOperator` (`_extraction_from_classes`, the coarse side master; a chain of
  nested traces through one vertex is refused). `extraction_matrix` reads the weighted
  rows, `averaging_matrix` averages the weight-1 copies only (`R_avg E = I`).
- Nested T-junction (B or A refined twice), p = 2, 3: `D D = 0` exactly, Betti (1, 0, 0)
  for H(curl) and H(div), chi = 1. Matching meshes: 77 tests unchanged.
- **Commuting diagram: NOT exact on a nested segment**: `D_k Pi_k f - Pi_{k+1} df`
  2.2e-3 (p = 2), 3.5e-4 (p = 3) on the T-junction (1e-11 on matching meshes). Why:
  `Pi^pw f` is conforming only when both sides project the trace on the same knots;
  on a nested segment the fine side's projection of the trace is not the inserted
  coarse one, `P = E R_avg` replaces the fine trace by the coarse one, and the fine
  patch's next normal layer (histopolation against the true trace) no longer matches:
  the gap is the trace's approximation error, O(h^{p+1}). Options (user decision):
  (a) accept the approximate commutation (exact complex, CONGA derivative, rates);
  (b) exact commuting projections: on the fine patch, project the trace from the
  coarse side first (1D projection on the coarse knots, then insertion) and build the
  normal layers of every member from that trace (a patch projection with prescribed
  trace, consistent across k); (c) refine the coarse side on the segment only (local
  knot insertion on the coarse patch, a matching segment again): exact, but more DOFs.
- **Decision (Franck, 2026-11-19): (a)**, approximate commutation accepted for now.
  Franck asks the IPP colleagues whether an exact commuting projection is needed on
  nested segments; (b) stays the recorded route if they say yes. Still to do under
  (a): check the convergence rates on the nested T-junction (small targeted test,
  not a sweep).
- **Rates under (a), measured 2026-11-19**: the change made by the conforming
  projection to a smooth field's broken projection, `||E R_avg Pi^pw f - Pi^pw f||`
  in the broken L2 mass, nested T-junction (`[(g_n, g_2n), (g_2n, g_2n), (g_n, g_n)]`,
  n = 2, 4, 8): p = 2, rates 3.66/3.68 (H1, projection order 3), 2.54/2.52 (H(curl),
  order 2), 2.71/2.57 (H(div), order 2); p = 3, 3.72/4.46, 3.34/3.50, 3.13/3.53
  (orders 4, 3, 3). The gap decays faster than the projection error (about order +
  1/2, consistent with an error confined to a strip of width h along the segment:
  an interpretation, not a proof), so (a) does not degrade the rates. Test
  `test_the_conforming_projection_on_a_nested_segment_keeps_the_rates` (H(curl),
  p = 2, n = 2, 4). Next: S3.

## S3 status (2026-11-19): done
- `_global_tables` (`solvers/spline_auxiliary_space.py`, hence `SplineMassInverse`,
  `PatchMassInverse` glued, the pressure block, the ASP's `Pi` targets): the multiplicity
  counts the copies of weight +-1 only (before, every weighted row added 1 to global DOF
  0, its placeholder index); a nested segment's weighted fine trace DOF gets index
  `n_global` (padding) and coefficient 0, as planned.
- `Pi` SOURCES (`SplineVectorInterpolation`): not in the plan, measured necessary. Left
  out (`z = 0` on the fine H1 trace), `Pi` is wrong next to the segment: 0.17 to 0.40
  relative error against the commuting projection of a linear field on the affine nested
  T-junction (p = 2, 3, H(curl) and H(div)). Now the fine H1 trace values are read
  through the H1 extraction's weighted rows (a gather and one `segment_sum` per group,
  transpose alike, only when a group has weighted rows): 8e-16 to 1.5e-15, `Pi^T` the
  transpose to 1e-15. ASP counts with the sources left out: 8 / 8 / 8 (H(curl), p = 2),
  7 / 8 / 8 with them: no visible difference at these sizes; kept because `Pi` must be
  the commuting projection on continuous fields (its documented property).
- `kappa(B M)` (dense eigenvalues, glued mass, no boundary), warped T-junction
  `[(g_n, g_2n), (g_2n, g_2n), (g_n, g_n)]` against the matching `[(g_n, g_2n), (g_n,
  g_n), (g_n, g_n)]`, n = 2 / 4 / 8:

  | p | member | matching | nested |
  |---|---|---|---|
  | 2 | H1 (PatchMassInverse) | 1.83 / 1.67 / 1.65 | 4.81 / 4.64 / 4.59 |
  | 2 | H(curl), H(div) (both inverses, equal) | 2.09 / 2.09 / 2.13 | 2.93 / 2.94 / 2.96 |
  | 3 | H1 | 2.44 / 2.06 / 2.01 | 6.49 / 6.13 / 6.01 |
  | 3 | H(curl), H(div) | 2.47 / 2.33 / 2.34 | 3.37 / 3.29 / 3.30 |

  Bounded in h (the hypothesis holds); the constant is worse, about 1.4x (vector) and
  3x (H1): lambda_min unchanged (0.71 / 0.97), lambda_max grows (the coarse master's
  block ignores the fine side's share of its function). Not improved (would need the
  weighted rows in the scatter, an ELL step per block); the iteration counts below do
  not show it.
- PCG counts (1e-8, `HodgeWeakForm` alpha = tau = 1, coarsest 2 cells, n = 4 / 8 / 16 with
  2 / 3 / 4 levels; nested has 1.5-1.7x the DOFs):

  | p | solver | matching | nested |
  |---|---|---|---|
  | 2 | H1 MG (Chebyshev, `build_hierarchy_structured`) | 4 / 4 / 4 | 4 / 4 / 4 |
  | 2 | ASP H(curl) | 7 / 8 / 8 | 7 / 8 / 8 |
  | 2 | ASP H(div) | 7 / 8 / 8 | 7 / 8 / 8 |
  | 3 | H1 MG | 4 / 6 / 6 | 5 / 7 / 7 |
  | 3 | ASP H(curl) | 7 / 8 / 8 | 8 / 8 / 8 |
  | 3 | ASP H(div) | 7 / 8 / 8 | 7 / 8 / 8 |

- Multigrid by break removal: `removed_breaks` unchanged (halves each macro piece on
  each side; on `[(g_n, g_2n), ...]` the coarse level IS the nested layout of n / 2,
  checked `array_equal` twice, 16 -> 8 -> 4, weighted rows at every level); prolongation
  exact on the nested mesh (H1 1.5e-15, H(div) 2.8e-15). H1 PCG by removal, V(2, 2),
  n = 8 / 16 / 32 (2 / 3 / 4 levels): p = 2 4 / 4 / 4 both; p = 3 matching 5 / 6 / 7,
  nested 6 / 7 / 7. When the fine side drops a break the coarse side keeps (a coarse
  break at an odd rank of the fine piece, e.g. 1/2 at rank 5 of 8 cells), the coarse
  mesh is refused by the mesh layer; `SplineDeRham.coarsened` now says it is the break
  removal ("does not keep a nested segment nested"). No repair (re-choosing the kept
  breaks across a segment): not needed by any layout so far.
- Bit-identical on matching meshes: `SplineMassInverse` (apply, `mass_diagonal`),
  `PatchMassInverse` glued (4 members, with and without boundary), `Pi` and `Pi^T`, on
  the graded T-junction, a matching T-junction and the O-grid, p = 2, 3: 96 arrays
  `array_equal` before / after; E, D, P, Pi of the sequence untouched by S3. Compiles of
  an ASP H(curl) + H(div) set-up and solve plus an H1 removal MG solve: 103 before, 103
  after.
- Tests: `test_spline_auxiliary_space.py` (Pi on the nested affine T-junction, kappa
  bounded, ASP counts 7 / 8), `test_spline_derham_multipatch.py`
  (`test_break_removal_keeps_a_nested_segment_nested`); the four spline solver files:
  74 passed.
- Open: `SplineMassInverse.mass_diagonal` (the ASP's smoother scaling) misses the fine
  side's share of a nested master DOF (counts unaffected, as measured); chains of nested
  traces through a vertex stay refused (S2); no doc_math section yet for S1-S3.

## S4 status (2026-11-20): done on the main path
- `InterfaceSpec` (`basis/continuity.py`) gains `range_a`, `alpha`, `beta` (None: the
  whole side, today's rows). With `range_a`: side a sampled at Gauss points of the UNION
  of both sides' breaks on the segment (`_segment_breaks`, `_interface_points`), side b's
  points start from `alpha w + beta` (`_spec_fit`, checked by their images, Newton
  otherwise). `segment_interfaces(block_mesh, order)`: one spec per segment row, in the
  parameters of the MACRO maps (u). The traced extraction refuses segment specs.
- Patches for the rows: `spline_patch_spaces` = `FieldPatchSpace` of the H1 member's
  knots (caps included) under the macro map, on u: the segments' changes of parameter are
  affine there (on the patch mesh's logical Y they are piecewise affine, so
  `VariablesPatchSpace` would not do on nested graded segments).
- `spline_c1_extraction` (`basis/spline_multipatch.py`): `E_c1 = E_c0 N`. The order-1
  jet rows of every C^1 segment times `E_c0`: the value rows must vanish (checked, else a
  bug: they read 0 to round-off), the gradient rows are the normal jump times n_x or n_y,
  so each point keeps ONE row, the gradient row of largest size (a near-zero row
  rescaled to 1 by `extraction_from_constraints` would be noise). `N` by
  `extraction_from_constraints` (cluster dissection, `robust_svd`) with the C^0 boundary
  DOFs preferred as masters (`dirichlet_priority`'s rule); gluing data classified by
  `interface_gluings`, a non-suitable segment refused; a posteriori check `_checked` at
  random points. `SplineDeRham.c1_extraction()` / `c1_report`,
  `container("h1", form, continuity=1)`, `hierarchy(..., continuity=1)` (each level its
  own `N`, Galerkin coarse operators, transfer through the containers as for C^0).
- Rules: segments touching a vertex of interior valence other than 4 (boundary: more than
  2 patch corners) stay C^0 (O-grid, star5: every segment, `E_c1 = E_c0`). Refused:
  T-junctions (partial segments, the cap line inside a patch: C^1 across it is an
  intra-patch condition `InterfaceSpec` cannot state; the double-knot fallback is not
  tried), regularity < 1, 3D.
- Measured (warped unit square cut in 2 or 2 x 2 patches, curved trivially glued
  interfaces; nested = two patches refined twice):
  - dimensions: two patches `n_a + n_b - 2 dim S_f` (equal 60 / 84, nested 76 / 104,
    p = 2 / 3, n = 4), four equal `(2n + 2p - 2)^2` (100 / 144): no locking;
  - gradient jump at random points 1e-16 to 1.3e-14 (box layouts), 3e-15 on the graded
    nested annulus (4 sectors, every segment C^1), a posteriori residual <= 1e-12;
  - Poisson, four patches nested, Dirichlet, n = 2 / 4 / 8: p = 2 L2 rates 3.50 / 3.16, H1
    2.26 / 2.08; p = 3 L2 3.41 / 4.29, H1 2.72 / 3.16;
  - biharmonic `Delta u Delta v` (u = Delta u = 0): C^1 p = 2 L2 2.12 / 2.05, p = 3 L2
    3.97 / 4.31, H1 2.97 / 3.20; C^0 diverges (p = 3 L2 2.6e3, 2.1e4, 2.1e5);
  - H1 PCG by break removal, V(2, 2), Chebyshev / cell closures, n = 8 / 16 / 32 (2 / 3 /
    4 levels): C^1 p = 2 4 / 4 / 4, p = 3 6 / 6 / 6 (C^0 4 / 4 / 4, 6 / 7 / 7);
    prolongation exact (2e-16 to 5e-16);
  - a G^1 segment whose normal scaling varies along it (analysis-suitable, not trivial)
    is refused for C^2 splines (it would lock).
- Bit for bit: the whole-edge rows (`range_a=None`) unchanged, `array_equal` on 5
  extraction matrices before / after (generic C^0 and C^1 of 2 and 4 B-spline patches,
  H1 oracle on the O-grid); the C^0 extractions, operators and solvers are not touched
  (`spline_derham_extraction` and the solvers unchanged; `container` reads
  `continuity=0` by default). Compile-count tests of the file pass unchanged.
- Tests: `test_spline_derham_multipatch.py` (4 tests `c1`: counts and jumps, refusals and
  C^0 segments, Poisson / biharmonic rates at n = 2, 4, MG counts at n = 8, 16);
  continuity, g1, singular points, traced, Dirichlet priority and spline ASP files pass.
- Open: T-junctions (cap line inside a patch: C^1 rows across an interior line of a
  patch, or the double knot of decision 3); analysis-suitable gluing for C^{p-1} splines
  (refused, as `continuity_extraction`); the dissection's locality not measured beyond
  `largest_cluster` (12 to 27 here); no doc_math section yet (S1-S4).
