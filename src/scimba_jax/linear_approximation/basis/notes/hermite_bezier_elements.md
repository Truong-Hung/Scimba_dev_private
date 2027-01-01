# linear_approximation/basis: Hermite-Bezier, extraction, continuity, vertex frames, poles

Themed part of the design notes of this folder (index: `../NOTES.md`). Sections are verbatim, in chronological order.

## Hermite-Bezier C^n elements (`hermite_bezier.py`, 2026-10-26)

From the note "Conversion between Bezier and Hermite representations"
(Guillard, Nkonga). Phase 1: the element on structured and block-structured
meshes of axis-aligned boxes. Isoparametric HB (scaling factors beta, G^nu
continuity), polar singularities and flux-aligned meshes are phase 2.

- The 1D basis is the note's Bernstein combination
  `H^p_0 = (N-p)!/(N! p!) sum_{k=p}^n k!/(k-p)! B_k`,
  `H^p_1(s) = (-1)^p H^p_0(1-s)`, evaluated with Bernstein polynomials by
  repeated multiplication (no `x ** p`) and Python-float coefficients
  (dynamo). The general formula and the delta identities hold for
  n = 1, 2, 3 (sympy, then the tests). Typo in the note: the septic `H^0` is
  `(20 s^3 + 10 s^2 + 4 s + 1)(1 - s)^4`, not `30 s^3` (with 30 the third
  derivative at 0 is 60 instead of 0). The other septic ones are
  `H^1 = s (10 s^2 + 4 s + 1)(1 - s)^4`, `H^2 = s^2 (4 s + 1)(1 - s)^4 / 2`,
  `H^3 = s^3 (1 - s)^4 / 6`.
- Global DOF = the physical derivative `d^q u / dx^q` at a vertex, `q` a
  C-order multi-index along the PHYSICAL axes, `(n+1)^dim` per vertex,
  numbered `v (n+1)^dim + q` (vertex-major: a vertex is a slice, which the
  vertex block rule and the container numbering use). The local function is
  `prod_a h_a^{q_a} H^{q_a}_{k_a}(t_a)` on the cell's physical box: the
  `alpha = h^p` scaling of the note sits in the basis (per cell, so a
  non-uniform mesh is exact), the global DOF is unscaled and every cell
  around a vertex reads the same number. Local index: C order over the axes
  of `j_a = k_a (n+1) + q_a`; `nb_basis = (2n+2)^dim`, the count of Q_N.
- Derivatives along the physical axes, not the patch's parametric ones: two
  patches whose parametric frames differ by a permutation or a flip then
  name the same DOF without signs or swaps (the block-structured requirement
  is met by construction). The price is that every cell must be an
  axis-aligned box: `_CellGeometry` checks it (constant Jacobian at three
  interior points, a signed permutation, 1e-9 relative) and raises with the
  phase-2 message otherwise. A straight but rotated (not axis-aligned) block
  mesh would need a per-vertex frame; curved patches need beta and G^nu. An
  interior extraordinary vertex (valence != 4) cannot occur with
  axis-aligned boxes, so it is refused through the same check (the O-grid
  disk: curved, refused).
- The space is the spline space `S^{N, n}` per direction, so the DOF count
  is `(n_cells + 1)(n + 1)` per direction. `hermite_order` is declared on
  `AnalyticBasis` like the spline fields: `nb_basis` cannot tell HB from
  Q_N, and the transfer dispatcher must not take an HB space for a nodal one.
- Dirichlet: on a side, the vertices of that side and the multi-indices with
  no derivative along the side's normal (value and tangential derivatives,
  which `g` determines); the normal and mixed normal derivatives stay
  unknown. The values `d^q g(x_v)` come from nested `jacfwd`
  (`partial_derivative`) and are imposed by the scheme's usual lifting
  (`VariablesFE.dirichlet_values` delegates to the map, see the variables
  NOTES). Every multi-index `q <= (n, ..., n)` is evaluated at every boundary
  DOF and each row picks its own by a gather (`_derivatives_at`): grouping
  the rows by `q` (numpy at trace time) gave data-dependent shapes under
  torch.compile. Cost: `(n+1)^dim` datum derivatives per boundary DOF,
  all from one nested chain since 2026-10-31 (next section).
- Measured: interpolant exact on degree-N polynomials (1D, 2D, 3D,
  rectilinear); cubic error constant `h^4 f'''' s^2(1-s)^2/24` to 1.3e-2 at
  s = 1/4 (the O(h) term) and 6.5e-5 at the midpoint, 16 cells; interpolation
  rates 3.67 / 3.99 (n = 1) and 5.67 / 6.00 (n = 2) on 2 / 4 / 8 cells;
  bicubic Poisson L2 2.2e-3, 2.0e-4, 1.4e-5 on 2^2 / 4^2 / 8^2 (rates 3.47,
  3.83); the 2-patch rotated container 1.6e-3, 1.4e-4, 1.0e-5 (3.47, 3.83);
  a cubic solution to 1e-14 on rotated patches.
- The HB mass, Jacobi-scaled, has condition ~2e3 on a 2 x 2 rectilinear
  mesh (raw 5e7, the derivative DOFs): the consistent-mass CG needed more
  than `n` iterations (variables NOTES, `solve_consistent`).
- `hermite_bezier_tensor_space(mesh_a, mesh_b, n)`: the same space as a
  `TensorBasis` of HB factors glued by `GluedTensorDofMap`
  (`tensor_dof_map.py`: both factors glued, DOF `g_a N_b + g_b`, a side's
  DOFs the product of the factors' constrained forms, data
  `d^(q_a, q_b) g`). Same discrete solution as the plain 3D space (1e-14),
  and the sum-factorised assembly applies. What it costs and buys: galerkin
  fem NOTES (`tensor_assembly.py`). Since 2026-10-26 the plain 3D space is
  itself sum-factorised over its three axes (`sum_factorisation.py`), which
  is faster than this two-factor route; the route is kept for products with
  a Fourier factor.


### Parametric frame (`frame="parametric"`, 2026-10-26, plan step S1)

- `hermite_bezier_basis(mesh, n, frame="parametric")`: the DOFs are the
  derivatives along the patch's LOGICAL axes `Y` in `[0, 1]^d`, so any
  structured patch is accepted, curved included (the pull-back of
  `S^{N, n}` per logical direction). The logical cells are uniform
  (`1 / n_cells`, the `_cell_to_unit_hypercube` convention), so the local
  function is `prod_a h_a^{q_a} H^{q_a}_{k_a}(y_a)` with `h_a = 1 / n_a` as
  Python floats (dynamo): no per-cell geometry is read, nothing is checked.
- `HermiteBezierDofMap` reads `basis.hermite_frame`: in the parametric frame
  its geometry is `_ParametricGeometry` (the parametric vertex grid, identity
  `perm`, `+1` signs, logical boxes `lo`, `h`), the side DOFs are those with
  no derivative along the side's own logical normal, and a Dirichlet datum
  (and the interpolant) is `d^q (g o F) / dY^q` at the logical vertex,
  through nested `jacfwd` of `g(F(Y))` with `F` the mesh's mapping. The map
  is rebuilt from the variables after a pytree round trip, so under a trace
  `F` is the traced mapping (a learned geometry stays consistent).
- The HB transfer needed no change: it reads `perm`, `sign`, `lo`, `h` of the
  geometry, which in the parametric frame describe the logical embedding
  (exact for nested logical refinement).
- The block container refuses parametric HB patches without an extraction:
  two patches name a vertex derivative along their own logical axes, so the
  vertex table of `BlockStructuredHermiteDofMap` would glue different linear
  forms silently. The glued space comes from `continuity.py` (S3, S4).
- Measured: annulus sector (r in [1, 2], quarter turn) bicubic Poisson L2
  5.0e-2, 3.7e-3, 2.4e-4 on 2^2 / 4^2 / 8^2 (rates 3.75, 3.93); on an
  axis-aligned 2 x 0.5 patch the parametric DOFs are `L^q` times the physical
  ones to 1.5e-11 (7e-12 relative: two direct solves of the ill-conditioned
  HB systems, scaled differently; the plan's 1e-13 is below that rounding).
- Physical-axes numbering kept as the fast path of axis-aligned meshes
  (decision Q9).
- torch.compile (2026-10-27, first met by the sum-factorised tests of the
  parametric frame): `_logical_vertices` called `np.unravel_index` (no
  dynamo rule) and made a numpy array of the cell counts, which dynamo
  traced into a data-dependent guard. Now the cell counts are Python ints
  (`n_cells_static`) and the multi-index is division and remainder.

## Extraction operator (`extraction.py`, 2026-10-26, plan step S0)

- `c_p = E_p g`. Per patch a gather `index (n_p,)` with optional int8 `signs`
  (`+-1`, 0 on a weighted row) and an ELL block of weighted rows (`rows`,
  `cols`, `weights`), padded ONCE at construction to a common `(m, k)` (row 0,
  column 0, weight 0), so that a group stacks its tables without building a
  table inside a trace (torch.compile). Integer tables are `StaticTable`
  (aux_data, value-equal, device view made outside any trace); weights are
  `scimba.xp` floats, hence children (two geometries of one topology share
  an executable; a geometry can be differentiated through `E`, decision Q5
  keeps them numpy-computed for now).
- Concrete weights are padded on the host (2026-11-01): the two eager
  concatenations compiled again for every patch shape, 86 programs and
  0.6 s on the JET flux-aligned space (80 pieces). Traced weights keep the
  concatenations.
- Apply and transpose are gathers and `scimba.at(...).add` only, static
  shapes; the weighted rows are added after the gather, scattered after the
  plain scatter. A pure (signed) permutation has no weighted block and its
  `gather` / `scatter_add` are the exact expressions the container had
  (`lifted[stack(index)] * signs`, `at(res)[index.reshape(-1)].add(...)`).
- `masters`: one local coefficient per global DOF whose row is `+-1` times
  that DOF alone; `left_inverse` is the gather `sign * c[masters]`
  (`R E = I`). `masters=None` is allowed (vertex frames with factors beta:
  every row is weighted) and then has no left inverse (raises).
- `kron(n_b)`: the same tables on a `(section, n_b)` numbering
  (`g_a n_b + g_b`), by reshaping the global vector to `(N, n_b D)` rows:
  no 3D table, E acts on the section axis only (Fourier modes, a 1D factor).
- `from_block_table` (every current container), `from_matrices` (splits
  dense or scipy `E_p` into gather and weighted rows; a master that is not a
  gather is refused), `matrix()` / `patch_matrix()` (scipy CSR, setup and
  tests), `block_table()` (back to a `BlockDofTable`, permutations only).
- Measured (S0 regression, O-grid disk C^0 Q2 8x8 per patch, 1313 DOFs, and
  the HB 4-patch rotated square, 1156 DOFs): matvec and solution bit for
  bit equal to the former tables on JAX and torch; the compiled HLO of one
  operator product is instruction for instruction the same (348 and 1709
  instructions, sorted and renamed, zero difference); container flatten +
  hash + eq unchanged (600 us either way, the extraction is boxed in a
  `StaticRef` when it has no weight, galerkin fem NOTES). Timings under the
  machine's load (another agent running): JAX matvec 0.89 vs 0.91 ms
  (disk), 0.74 vs 0.78 ms (HB) median of 40, within the run-to-run spread
  (+-10 % between rounds); torch 22.1 vs 22.0 ms and 175 vs 177 ms.

### Additions for the solvers (2026-10-28, S6)
- `pattern`: per patch an int8 `(m, k)` table of the real entries of the
  weighted block, read off the concrete weights at construction (aux_data).
  The padding is column 0 with weight 0, so the column table alone does not
  say which entries are real, and a level built inside a solve has traced
  weights (`np.asarray` raised in the Schwarz cell table): `patch_pattern`
  (scipy CSR of ones) and `single_entry_rows` (the rows `w g_j`) read it.
- `row_table(p)`: every row of `E_p` as `k` entries (numpy columns, weights
  with the operator's own, traced when they are), for the COO export.
- `with_left_inverse()`: an operator without masters gets a left inverse by
  small dense solves. Blocks: connected components of `E^T E` (a vertex of a
  frame mesh: `(n + 1)^2` DOFs); in each, `|block|` rows chosen by
  column-pivoted QR of the rows reading it, inverted; stored as an ELL table
  `inverse_cols` (aux_data) / `inverse_weights` (children). Refused above
  512 DOFs per block or without full column rank. `has_left_inverse` says
  whether `left_inverse` applies. Masters are kept when present (the gather
  is cheaper and is the permutation case).

## Continuity constraints and the generic builder (`continuity.py`, 2026-10-26, S3)

- A patch, for the builder, is a `PatchSpace`: `basis_jets(y, k)` (the local
  functions alive at each point and their parametric derivatives, sparse:
  `(cols (m, w), values (m, n_alpha, w))`) and `map_parts()` (the map as a
  static function of a pytree, so that `F, DF, D^2 F` come from ONE compiled
  call per map structure). Given: `VariablesPatchSpace` (a structured
  `VariablesFE`: its global DOFs are the local coefficients, its basis read
  on the logical square), `VectorVariablesPatchSpace` (RT / Nedelec: signed
  Piola-mapped vector functions, traces only), `FieldPatchSpace` (a
  `FieldSpace` with a map, for geometry), `cell_patch_spaces` (the cells of a
  structured space as one-cell patches, the JOREK limit).
- Rows: at sample points of side `a` (Gauss points per side cell, `degree +
  2` per tangential direction), the points of side `b` with the same image
  (Gauss-Newton on the tangential coordinates from the nearest of a few
  seeds; a residual above 1e-10 is refused: the sides are not the same
  curve), then equality of the PHYSICAL jets up to `k` (chain rule:
  `grad_x = J^-T grad_y`, `H_x = J^-T (H_y - sum_c (grad_x)_c H F_c) J^-1`;
  order <= 2), or of the normal / tangential trace (`kind="normal"`,
  `"tangential"`) in side `a`'s frame. Rows of order `j` are scaled by
  `h^j` (`h` the physical cell size at the point), then each row by its
  largest entry.
- Echelon form: clusters = connected components of the local DOFs the rows
  couple (scipy). Per cluster: SVD, rank at 1e-10 relative, null basis `Z`,
  masters chosen greedily in priority order (default: the flat index, which
  is what makes the numbering that of the block tables: patch 0 first, the
  first copy owns), `E_c = Z (Z[M])^-1`, entries within 1e-10 of 0 or +-1
  snapped. Global DOFs numbered by their master's flat index. A posteriori:
  `C E` at fresh random points of every interface (`check="raise"` refuses
  above 1e-7, the sampling then is not exact: non-polynomial gluing data,
  plan 2.5).
- Exactly today's tables (S3 tests): C^0 Q2 on the curved O-grid disk (89
  DOFs, a vertex in three patches) is `from_block_table` of
  `BlockStructuredNodalDofMap` by value; C^1 and C^2 HB (n = 1, 2) on the
  rotated 4-patch square is `BlockStructuredHermiteDofMap`; RT_1 and
  Nedelec_1 on six quarter-turned patches and on the disk are the signed
  `BlockStructuredVectorDofMap` (same masters, same signs); the B-spline
  window of `BSplineDofMap` is the cells glued C^r, the same 0/1 table up to
  the global relabelling (the builder numbers by cell, the window by the C
  order of the functions). Snapping corrections 1e-15 (straight) to 1.6e-12
  (disk, Newton matching); a posteriori residuals 0 to 2e-12.
- Not a permutation: cubic C^2 B-splines cut at x = 1/2 and glued C^2 are the
  single-patch space (rank test, 200 random points), glued C^1 the space with
  a double knot (one more function per row of the cut); four patches glued
  C^2 give the 2 x 2-patch single space (25 DOFs of 64 local).
- Cost (S3): dense SVD per connected component. On a C^1 interface the
  whole strip is one component (the B-spline supports overlap along it), and
  through the vertices strips connect: one component for the whole mesh.

### Vertex-then-edge clusters (2026-10-28, S4)

- A component above `max_cluster` (48) DOFs is cut by nested dissection on
  where its rows were sampled (`continuity_constraints(...,
  return_layout=True)`: interface and tangential position per row). First
  split: the local DOFs touched by rows of two interfaces or more (the vertex
  clusters) are the separator, each interface strip a part. Then a strip is
  bisected along its interface. Each part `D` with its rows `[A_S A_D]`
  (`S` its parameters: separator DOFs above it) is solved densely for
  `c_D = X c_S + Z t`, and passes up the rows it implies on `S`
  (`N^T A_S`, `N` the left null space of `A_D`); the separator is solved with
  its own rows and those. Down pass (reverse order): a separator's masters
  first (greedy in priority order, as before), then each part's, a slave's
  row composed through the separator's expressions. Exact (same space as
  one dense solve), and every dense solve is bounded.
- Two traps, both measured on the warped grid of the timing below. (1) A
  function that vanishes on the side reads 1e-17, not 0 (the third layer of
  a cubic B-spline at an open end): left in, those entries made 508 of 748
  DOFs "touched by two interfaces" and one 2501-DOF separator at 64
  patches. Entries below 1e-14 of a (normalised) row are dropped. (2) The
  rows a strip implies on its two ends act on each end separately in exact
  arithmetic, but any basis of their space mixes the ends at 1e-13: the
  separator system was one 768-DOF block. So the implied row space is
  intersected with each group's coordinates (groups: the separator's DOFs
  coupled by original rows, i.e. one vertex cluster), the pieces replace it
  when their dimensions add up, and each is put in reduced form on
  column-pivoted QR pivots.
- Snapping to 0 / +-1 is done once on the final `E` (snapped values composed
  through later clusters amplified a 1e-10 rounding to 5e-10 on C^2 HB), with
  `snap = 1e-9` and a guard: undone if `|C E|` at the sample points grows
  more than tenfold (a genuine weight near 1). C^2 HB on the rotated
  4-patch square: largest correction 9.7e-11 nested, 2.1e-11 dense, both
  give the table exactly.
- Setup timing (2026-10-28, CPU, warped grid of `k x k` patches of different
  sizes, 4 cells per patch side, C^1; constraints, echelon form):

  | patches | HB1 interface DOFs | nested | one dense solve | B-spline DOFs | nested | dense |
  |---|---|---|---|---|---|---|
  | 4 | 216 | 0.11 s | 0.01 s | 140 | 0.07 s | 0.00 s |
  | 16 | 1 128 | 0.03 s | 0.14 s | 662 | 0.03 s | 0.08 s |
  | 64 | 4 944 | 0.13 s | 16.8 s | 2 795 | 0.13 s | 5.8 s |
  | 256 | 20 524 | 0.61 s | not run | | | |

  Largest dense block 32 (HB) and 20 (B-splines) at every size; the full
  `continuity_extraction` (constraints, gluing check, echelon form, a
  posteriori check) 0.29, 0.10, 0.46, 1.96 s for HB (the first includes
  compilations). Nested and dense operators agree to 2e-12 at 64 patches.

### Gluing data (2026-10-28, S4, plan 2.5 and decision Q2)

- `interface_gluing` classifies a 2D `C^k` interface (`k >= 1`): with
  `t = d_s F` (side a), `n_a`, `n_b` the reference cross derivatives,
  `alpha_a = det[n_a, t]`, `alpha_b = det[n_b, t]`, `beta = det[n_a, n_b]`
  at sample points (6 per cell of side a). `"trivial"`: `alpha_b / alpha_a`
  constant and `beta = 0` (`n_b = rho n_a`, what `glue_g1` gives and what an
  affine change of parameter is). `"analysis_suitable"` (Collin, Sangalli,
  Takacs): linear `l_a`, `l_b`, quadratic `q` with `l_a alpha_b = l_b
  alpha_a`, `l_a beta = q alpha_a` (a 7-unknown null-space test; with a
  constant ratio, `beta / alpha_a` linear). `"general"` otherwise, or when
  the two sides' parameters of the interface are not affinely related.
  Tolerance 1e-8 relative; measured 5e-15 on the glue_g1 pair and the
  annulus sectors, 0.11 (ratio) and 7e-3 (defect) on the kinked pair.
- What the spaces need (plan 2.5): analysis-suitable when both have
  regularity `r <= p - 1 - k` (HB order n: `r = n`, bicubic C^1 and quintic
  C^2 qualify; Lagrange `r = 0`), trivial otherwise (cubic C^2 B-splines).
  `PatchSpace.regularity` carries `r` (`None`: read as `p - 1`, the strict
  case). Until the follow-up below the C^2 rule applied the first-order
  classification only.
- Follow-up (2026-10-28): the data are computed as the change of reference
  coordinates across, `d_n T = J_a^-1 d_{n_b} F_b = (lambda, mu)` (same
  numbers as `alpha_b / alpha_a`, `beta / alpha_a` in 2D), which works for
  3D faces too (`np.linalg.solve` per point; numpy 2 wants the right-hand
  side as `(m, d, 1)`, a `(m, d)` one is read as a matrix). 3D: trivial or
  general only (no analysis-suitable class established for volumes, plan
  2.5), so a 3D face that is not trivial is refused by default. Second
  order for `k >= 2`: `d_n^2 T = (nu, kappa)` from `J_a d_n^2 T = d^2_{n_b}
  F_b - D^2 F_a [d_n T, d_n T]`; trivial if first order trivial, `nu`
  constant, `kappa = 0` (relative to `lambda^2`); analysis-suitable (2D) if
  `T` is affine to second order; general otherwise. `InterfaceGluing`
  carries `second_order` and `curvature`, the refusal message names them.
  The annulus sectors and the S4 tests stay trivial (affine `T`).
- Decision Q2: below what the spaces need, `continuity_extraction` refuses
  (`gluing="refuse"`, the message names `glue_g1`); `gluing="exact"` keeps the
  exact C^k subspace, sampled at `3 (p + 1)` points per cell (its
  constraints are rational of a higher degree), and lists the interface in
  `report.flagged`. Measured on the kinked pair (23 degrees between the
  cross derivatives) with bicubic HB, 3 cells: the exact C^1 subspace locks
  completely (32 interface DOFs, rank 31: the trace is a constant, zero
  gradient on the interface), 97 DOFs against 112 once glued.

### Padded point batches (2026-11-01)
- `PatchSpace.map_jets` and `VariablesPatchSpace.basis_jets` pad their
  points to a power of two (`utils/padded_batch.py`) before the compiled
  `_map_jets` / `_patch_basis_jets`: every interface has its own number of
  sample points, and each new length was a new program (53 compilations,
  10.5 s for `_map_jets` alone on the JET flux-aligned mesh, 80 pieces).
  After: the interface rows, point matching and gluing checks 16.6 -> 8.5 s,
  `E` identical bit for bit.

### Interfaces sampled on side `a`'s cells only: a nested coarse level refused (2026-11-02, open)
- The rows of an interface are sampled at Gauss points of side `a`'s cells
  (`_side_points`). When side `b` has MORE cells along the interface, the
  constraint is piecewise polynomial on `b`'s finer cells and the sampled
  rows miss part of it: `E` satisfies them and fails the a posteriori
  check. Measured on the JET flux-aligned mesh of scimba-plasma-dev, level
  `refine = 1/4` (the C^1 pole's cap keeps its cells, the core pieces are
  coarsened to 1 x 2): the 16 core-cap interfaces fail, `|C E| = 9.4e2`,
  every other interface and the pole conditions pass. That level is then
  refused after a full build: 22 s, of which 16 s is ONE dense SVD (5 833 x
  4 039: at that level the dissection leaves one cluster of nearly every
  DOF; thin and full SVD cost the same).
- Sampling on the union of both sides' breaks (side `b`'s matched onto
  side `a`) makes the level valid (`|C E| = 1.6e-9`), but its `E` then takes
  110 s (the same giant cluster, more rows): not kept, a cold run would pay
  it at every multigrid build (a `_merged_breaks` in `_interface_rows`, 30
  lines, tried and reverted). What would make it right:
  sample the union AND dissect that level (or decline, before any build, a
  nested level whose interfaces are non-matching).

### Gluing data handed over, matching from the affine fit (2026-11-01)
- `interface_gluing` fits side `b`'s tangential parameters as an affine
  function of side `a`'s (`reparametrisation`); `InterfaceGluing.fit` keeps
  that fit when it holds (within the tolerance), whatever the class.
  `continuity_constraints(gluing=...)`, `interface_jumps(gluing=...)` and
  the traced rows start the point matching of side `b` from it: one map
  evaluation accepts the points when their images are within the Newton
  tolerance (`1e-13 * scale`, tighter than the `1e-10` refusal), else
  Gauss-Newton runs from them, and from the nearest seeds if that fails.
  A wrong fit costs iterations only, never a wrong point
  (`test_given_gluing_data_and_their_affine_start_give_the_same_space`).
  The matching also returns the map's jets at the points it found, so the
  rows do not evaluate side `b` again.
- `continuity_extraction(gluing_data=...)`: a caller that classified the
  interfaces already (a level of a hierarchy on the same maps, the
  flux-aligned mesh's `flux_continuity`) hands its records over instead of
  a second classification. A record must have been classified for the
  interface's order (else refused); an interface of order 0 keeps the
  record's fit only.
- Measured on JET (80 pieces, 134 interfaces, 130 with a fit): the
  classification runs once per interface (268 -> 130 calls at refine 1,
  406 -> 130 with the multigrid levels), and the seeds of the matching are
  no longer evaluated. Set-up 30.2 -> 29.5 s (refine 1), 48.5 -> 46.7 s
  (refine 2): the cost there is the compilation of `_map_jets` (one
  program per map structure and padded length), which the reuse does not
  touch. `E` moves by 3e-11 relative, the size of the matching tolerance:
  tightening the old Newton to `1e-15` moves it by 1.2e-11; the a
  posteriori residual `|C E|` goes from 7.9e-10 to 2.7e-10.

### Measurements of S4 (2026-10-28, `test_continuity_g1.py`)

- Gradient jumps of a random glued function, read through the schemes'
  basis evaluation (`at_unit_cell_point`), ~1000 points: glue_g1 pair 1.2e-14
  (HB1), 7e-15 (B-splines); annulus in four sectors of different widths
  3.4e-15, 2.0e-15. Quintic HB glued C^2 on two sectors: Hessian jump 5e-15
  (5e-2 glued C^1 only).
- Poisson on the annulus (Dirichlet on both circles), 4 / 8 cells per sector
  side: HB1 L2 1.2e-3, 9.8e-5 (rate 3.61), H1 rate 2.81; B-splines L2
  3.4e-3, 1.3e-4 (4.68), H1 3.24.
- Simply supported plate (`Delta u Delta v`, cubic B-splines glued C^1):
  L2 9.9e-3, 6.3e-4 (3.98), H1 2.92; glued C^0 the error grows (3.9, 60).
  It needs `inverse_expansion_order=2` on the patches (meshes NOTES): with
  the first-order expansion the Hessians miss the map's curvature and the
  error stalls at 5e-3 for every space.
- Parametric HB patches go through `VariablesPatchSpace` unchanged (their
  degree `2n + 1` and regularity `n` read from `hermite_order`).
- Gluing-data follow-up (2026-10-28, same file): two quintic HB patches
  (2 x 2 cells) cut from one warp, first-order data trivial. Normal
  variable changed quadratically and uniformly (`nu` constant): trivial,
  accepted, Hessian jump 3.2e-15. `nu` varying along the interface, or a
  tangential `kappa`: second order general, refused; with `gluing="exact"`
  133 and 134 DOFs of 135 (the exact C^2 subspace does lose functions),
  residual 1e-13 at most. Two hexahedra (widths 0.4 and 0.6 of one warp, 2
  cells per direction): trivial, gradient jump 5.8e-14 (cubic C^2
  B-splines, 200 DOFs) and 1.3e-13 (HB order 1, 360 DOFs); a ratio varying
  over the face or a constant shear: general, refused for both spaces;
  exact subspace 185 and 195 DOFs (B-splines), 336 and 354 (HB).

## Singular points (`singular_points.py`, 2026-10-28, plan step S9)

- Written as constraint rows, not as a separate local `E`: `VertexSpec` and
  `PoleSpec` have a `rows(spaces, offsets, per_cell, rng, n_random)` method
  and `continuity_constraints` / `continuity_extraction(..., points=...)`
  append their rows after the interfaces' (labels `len(interfaces) + j`,
  position 0, so the dissection treats them as one more "interface": the
  DOFs they share with the edges go to the separator). The echelon form,
  the masters, the a posteriori check (random points on the pole sides),
  the container, the transfers and the smoothers are then unchanged. The
  plan's `vertex_jet_extraction` / `polar_extraction` names (table 3.1) are
  not used: the builder already does what a separate local `E` would.
- `PoleSpec.rows` at order 1 kept its normal-derivative rows sparse until
  the columns they use are known (2026-11-06). They were densified over
  every local DOF of the mesh (points x n_local): the multigrid set-up of
  the JET flux-aligned B-spline space at refine 4 reached 5.3 GB there (its
  finest level's C^1 pole). Same entries, same columns, same rows.
- Local rows of the C^1 pole (2026-11-08, profiled first): the order-1 rows
  were `Q^T D` (`Q` the complement of `span d_n F`), each dense over every
  ring DOF of the pole, all at position 0. On the flux-aligned meshes with
  their cells on the maps' knots (scimba-plasma-dev NOTES, "Cells on the
  knots"), the cap has one-cell pieces at the seam (the X-point's graded
  columns); the pole's component then took every DOF of the mesh (45 388 of
  45 388), `E` had up to 281 entries per row (4 before) and the multigrid's
  a posteriori check `C E` of the coarse level passed 5 GB at refine 1. Now
  `rank` reference samples `R` (independent `d_n F`, pivoted QR) and one row
  per other sample, `D_i - W_i D_R` with `W = g G_R^+`: the same constraint
  space (`D c = g b` for some `b` iff every `D_i c = W_i D_R c`), the same row
  count, each row reading two or three samples, placed at the angle of its
  `d_n F` (the value rows too). JET (cells on knots, closed, B-splines q3):
  `E` nnz 557 022 -> 42 251, at most 21 per row, largest component 759, the
  same `n_global` (14 970). The old flux-aligned meshes keep their dimension.
  A bisection of the placed pole can leave parts that share no DOF: `_reduce`
  marks the separator's groups only when it has some (JET r2 raised there).
- Extraordinary vertex (`VertexSpec(corners, order=2)`): the physical
  2-jets of every patch at the vertex equal to the first patch's (rows
  scaled by the first patch's `h^|alpha|`; a scale per patch made the
  differences wrong and locked the vertex to rank 1). Counting, measured on
  bicubic HB (`r = p - 2`, bilinear patches, analysis-suitable data): the
  exact C^1 space alone has `nu + 3` DOFs at the vertex (the 2-jets of the
  `nu` patches span 6 / 8 / 11 for `nu` = 3 / 5 / 8; across each edge the
  two Hessians differ by `c n n^T`, and the `nu` terms sum to zero, three
  conditions when the edge directions are pairwise independent; 7 for
  the 4-patch polygon with an off-centre vertex, while a tensor-product
  vertex, whose edges are collinear in pairs, should have 8: the one-sided
  `u_xx`, `u_yy`, not measured); with the C^2 rows, 6 for every valence (Kapl, Sangalli and
  Takacs), the whole space losing `nu - 3` DOFs.
- Pole (`PoleSpec(sides, order)`): the collapsed sides (`d_t F = 0` along
  them). Order 0: the value at every sample equal to the first sample's.
  Order 1: in addition the normal (radial) derivative `D c` at the samples
  in the span of the columns of `d_n F` (`Q^T D c = 0`, `Q` the complement
  of that span): `u = u_0 + b . (x - x_0) + O(r^2)`, C^1 with gradient `b`,
  1 + D DOFs at the pole. The construction of Toshniwal, Speleers and
  Hughes for splines and of Bhole et al. for HB (`u_theta = 0`, `u_r = b .
  F_r`, `u_r theta = b . F_r theta` at the ring-0 nodes), obtained here by
  the generic solve. It needs `d_n F` in the trace space (an isoparametric
  polar map); with the analytic polar map `d_r F = (cos t, sin t)` is not a
  cubic in `t`, the rows would force `b = 0`, and the builder refuses
  (least-squares misfit of `d_n F` in the trace, above 1e-9).
- `block_singular_points(block)`: poles are boundary sides whose corners
  and midpoint are one point (grouped by point; a polar macro-mesh keeps one
  node per sector at the centre, else the collapsed edge would be shared by
  every sector); extraordinary vertices are macro nodes on no boundary side
  shared by a number of patches other than `2^d`. `block_continuity(block,
  order, vertex=, pole=)` selects the construction: `vertex="c0"` (default,
  decision Q3: the interfaces through the vertex glued C^0), `"c1"` (the
  exact C^1 space), `"c2"` (C^1 plus the C^2 rows); `pole="c0"` (default)
  or `"c1"`. `order >= 2` with a singular point is not written
  (`NotImplementedError`).
- The container needs nothing new: the collapsed sides are left out of the
  Dirichlet sides (the test's `_container`), their boundary terms have zero
  measure. The error evaluation inverts the patch map at physical points,
  which needed the singular-Jacobian guard of the projected Newton (mapping
  NOTES).
- Measured (`test_singular_points.py`, bicubic HB, 2 x 2 cells per patch
  unless said). Polygon of valence 3 / 5 / 8 (off-centre vertex): space
  dimension C^1 66 / 108 / 171, with C^2 at the vertex 66 / 106 / 166;
  gradient jumps over the interfaces 3e-15 / 2.7e-13 / 9e-14 (`|C E|` at
  random points 3e-12 at most); at the vertex the patches' Hessians agree
  to rounding with C^2, differ by O(1) with C^1 alone. Simply supported
  plate on the pentagon (`L^3 s`, `L` the product of the edge functions),
  2 / 4 / 8 cells: L2 8.2e-4, 2.3e-5, 1.1e-6 with C^2 at the vertex (rates
  5.2, 4.4; H1 4.1, 3.3), the same with exact C^1; C^0 at the vertex 9.7,
  44, 265. Poisson on the pentagon: L2 rates 4.09 / 3.93 (C^2), 3.70 /
  3.92 (C^1), 3.56 / 3.81 (C^0). Disk in three polar sectors (HB geometry
  on 1 x 2 cells): dimension at the pole 1 (values) and 3 (values and
  radial derivatives) with C^1, 1 and 13 with C^0; spread of the gradient
  on the circle of radius `r` 0.42 / 0.042 / 0.0042 for `r` = 1e-2 / 1e-3 /
  1e-4 (C^1), 2.9 (C^0); Poisson, 2 / 4 / 8 cells: L2 1.0e-2, 6.8e-4,
  4.5e-5 (rates 3.87, 3.93), H1 2.78, 2.88, C^0 at the pole the same to 3
  digits; prolongation exact (nested: the polar conditions do not depend
  on the level). MG-CG V(2,2) to 1e-8 on 2 / 3 / 4 levels (coarse 2): C^1
  pole Jacobi 14 / 18 / 27, Chebyshev 12 / 17 / 27, multiplicative cell
  closures 3 / 5 / 12; C^0 pole Jacobi 19 / 36 / 79, Chebyshev 18 / 27 /
  48. The growth that remains with C^1 is the polar grid's (cells of aspect
  ratio about `n` next to the pole); the annulus of S6 stays at 16 / 18.
- Biharmonic on the disk not kept: the HB circle is approximate (3e-3 on
  1 x 2 geometry cells), the simply supported data `u = Delta u = 0` hold
  on the exact circle only, and the error stalls at that level (5e-3 L2
  from 4 cells on, C^1 and C^0 pole alike: the quadrature never sees the
  pole, and the gradient jump at one point costs a large but finite
  energy, which the discrete minimiser removes). A plate on the disk needs
  the boundary term `int Delta u_ex d_n v` (a Dirichlet and a boundary
  weak form on one side), which the models do not offer.
- Cost: the pole rows are dense over the ring-0 DOFs of every sector (one
  cluster, 96 DOFs at 8 cells per side on 3 sectors). Extraction setup on
  the pentagon (2 to 8 cells): 0.6 to 0.9 s with the C^2 rows, 0.06 to 0.1 s
  without; on the disk the first C^1 build 1.8 s (compilations), the C^0
  ones 0.02 s. Hessian spread at the vertex with C^2: 1e-13 (valence 8),
  1.3 to 1.9 relative with C^1 alone.

## Vertex frames (`vertex_extraction.py`, 2026-10-26)

- `vertex_frame_extraction(n_elements, n, betas, coupling)`: the chain of 1D
  HB elements (a curve, one direction of a patch) whose vertices carry a
  point and `n` frame vectors, element `e`'s local coefficient
  `x_e^(p)(v) = beta^{p,p}_{e,v} X^p_v` (`"diagonal"`) or
  `sum_{r<=p} beta^{p,r} X^r_v` (`"triangular"`: the second derivative picks
  up a multiple of the first, as a reparametrisation does). Every derivative
  row carries a factor, so the operator has no masters. `entries` lists the
  factors' positions in `E` for `fit_field`. Polar and extraordinary
  vertices are S9.
- `hermite_bezier_frame_extraction(cells, n, betas, directions)` (S5,
  2026-10-28): quadrilateral elements, each a one-cell HB patch on
  `[0, 1]^2` (`FieldSpace.uniform("hermite_bezier", (n, n), (1, 1))`, its
  local layout), corners in C order `(k_s, k_t)`. Vertex DOFs
  `v (n + 1)^2 + r_u (n + 1) + r_v` (point and frame vectors along the
  vertex directions u, v). Local coefficient at a corner: the tensor product
  `B_s[q_s, r_s] B_t[q_t, r_t]` of one factor block per element axis
  (`B[0, 0] = 1`; betas `(n_e, 4, 2)` read as `B[p, p] = beta^p`, the
  scaling of a reparametrisation, or `(n_e, 4, 2, n, n)` lower triangular),
  `r` read along the vertex direction the axis follows (`directions`, so an
  element with swapped axes is allowed). The twist is a product of the two
  betas: `fit_field` fitting entries independently would lose that
  structure (labels have 6 columns: element, corner, q_s, q_t, r_s, r_t).
- The edge check (`FrameEdges`, plan 2.6), combinatorial on the betas:
  orientation of each element along the edge from the corner order;
  tangential factors equal up to `o^p` (else not C^0); `rho = B^f_n[1, 1] /
  B^e_n[1, 1]` the same at both ends (else C^1 at the vertices only, the
  claim of 2.6, confirmed numerically); for `n >= 2`, `B^f_n[p, r] = rho^p
  B^e_n[p, r]`. Refused by default (the policy of decision Q2),
  `check="report"` keeps the space. `edges.interfaces` are the
  `InterfaceSpec`s of the generic builder, and `isoparametric_patches(frame,
  X)` the elements as `FieldPatchSpace`s whose maps are `E_e X`.
- No masters (every derivative row is weighted), so the block container
  cannot use it yet (its Dirichlet sites read the masters): S6.
- Measured (`test_isoparametric_hb.py`, 3 x 3 elements of a warped
  non-uniform grid, random frame scalings in [0.5, 2], one swapped
  element): same space as the generic builder (`[E_gen, E_beta]` rank 64 /
  144 for n = 1 / 2, next singular value 4e-16 / 7e-16 relative); linear
  functions exact (7e-16 value, 3e-15 gradient); a ratio 1.46 then 2.05 on
  one edge: gradient jump 0 and 2e-16 at its ends, 1.5e-2 to 0.12 inside,
  other edges below 2e-15.

## Boundary DOF positions under a trace (2026-10-28)
- `_entity_midpoints` (face and edge maps) and the B-spline Greville
  positions call the jitted `mapped_points`; inside an outer trace (a scheme
  built in `solve_pure_batch`, a batch of parameters) it returned a tracer
  and `np.asarray` failed, so no vector-element FEM scheme could be batched.
  They run under `scimba.ensure_compile_time_eval()` now, as
  `VariablesFE.boundary_dof_positions` already did (the mesh is constant).
- Unstructured nodal maps (2026-11-11): `UnstructuredLagrangeDofMap` and
  `UnstructuredVertexDofMap` read `np.asarray(mesh.nodes)`, which fails when
  the MESH itself is a jit argument (`ParametricProblem.solve_batch` with the
  space in `shared`: TracerArrayConversionError on the ITER Poisson). The
  compile-time-eval trick does not apply (the nodes are tracers of the outer
  jit, not constants), so `_node_positions` gathers with `scimba.xp` when the
  nodes are traced. Test `tests/test_jax/rom/test_problem_unstructured.py`.
  A nonlocal condition (`LaplaceCircleFarField`) still needs a concrete mesh
  there: `nonlocal_face_data` reads the face list with numpy.

## Refining a vertex-frame mesh (2026-10-30, plan 2.7)

- `refine_frame_mesh(cells, n, betas, directions, levels)` bisects every
  element of a quadrilateral frame mesh `levels` times; the children are a
  frame mesh of the same kind (`RefinedFrame`: cells, full factor blocks,
  directions, parent and position of each child). Rules: a coarse vertex
  keeps its frame, a child there reads it with `(1/2)^p B` (its axis is half
  the parent's); a new vertex (edge point, element point) takes the
  child-scale frame of one element touching it, the first in the edge's
  owner list (identity factors for that element's children); the other
  element's children on that edge read it with `tau^p` along the edge (the
  orientation, +-1) and `rho^p` across it (the edge's constant normal
  ratio), the directions mapped. No geometry is needed: the children's maps
  are the parents' restricted.
- `frame_extraction_on_patches(refined, n, connectivity)` writes the
  children's `E` on the coarse elements as `k x k` parametric HB patches (a
  container keeps one patch per element and its map): a patch DOF is `k^|q|`
  times the child-scale derivative, read through the patch space's
  connectivity (the cell's local functions and the frame's rows share the
  C order of the 1D factors; the patch DOFs are vertex major).
- Checked on the warped 2 x 2 mesh of S5 (random frame scalings): the
  refined frame passes the edge checks of plan 2.6, and `P = R_f P_loc E_c`
  reproduces the coarse field to 6e-16. The n >= 2 rule (`rho^p` on the
  edges) follows the affine normal change that the builder checks; only n =
  1 is tested.

## C^1 pole of the vertex-frame HB elements (`poles=`, 2026-11-03, branch feat/hb-pole)

- Problem: a closed core (disk of polar cells, the magnetic axis a point) had
  no vertex-frame description: the collapsed side has `F_t = 0`, so no frame
  vector along it. The patch-based `PoleSpec` (constraint rows) covers
  parametric HB patches; the vertex-frame `E` of the flux meshes needed its own.
- Construction (Bhole et al., JCP 471, 2022), inside
  `hermite_bezier_frame_extraction(cells, 1, ..., poles=[v], pole_jets=)`: the
  pole is one vertex shared by all the sectors (their collapsed side has both
  corners on it) with three global DOFs, slot 0 the value `u_0`, slots 1 and
  2 the gradient `b = (u_x, u_y)`; slot 3 of the `(n + 1)^2 = 4` is dropped
  (`FrameExtraction.kept`, columns renumbered, `compact_geometry` for the
  geometry DOFs). At a pole corner of an element with radial axis `r` and
  collapsed axis `t`: `u = u_0`, `u_r = b . F_r`, `u_t = 0`, `u_rt = b . F_rt`
  (exact, `F_t = 0` there). `F_r, F_rt` are `pole_jets[e, k]` (`(n_e, 4, 2,
  2)`). The coordinates are fields: their DOFs at the pole are the point and
  `e_x, e_y`, so the same `E` gives the element maps.
- `C^1` across the radial edges follows when the geometry is `G^1` there
  (`F_rt` related by the edge's constant ratio): both sides have the same `u`,
  `u_r = b . F_r` and `u_t = 0` at the pole. The edge check ignores an end on
  a pole (its `rho` is the other end's); sides collapsed on one vertex are no
  edges.
- Refinement: `refine_frame_mesh(..., poles=, pole_jets=)` keeps the pole
  vertex for the points added on a collapsed side and gives each child pole
  corner `F_r(0, t)/k`, `F_rt(0, t)/k^2`, `F_r(0, t)` the cubic Hermite
  interpolant in `t` of the parent's end data (the HB map's own side
  function). `frame_extraction_on_patches` passes them on; the refined space
  contains the coarse one (prolongation exact, 1e-13).
- Bicubic only (`NotImplementedError` otherwise): at `n >= 2` the rows of
  `u_{r^2}`, `u_{rt^2}`... involve the Hessian at the pole (C^2 conditions).
  `pole_jets` are not differentiable in the betas (`frame_weights` skips the
  pole rows).
- Measured (`test_hb_pole.py`): 6 sectors x 2 rings D-shaped shifted core 51
  DOFs (`4 * 12 + 3`); gradient of every sector at `s = 1e-8` equal to the
  pole's gradient DOFs to 1e-6 (2.5e-5 at `s = 1e-6`: linear in `s`); gradient
  jump over the radial interfaces at `s` = 5e-3 .. 0.9 below 1e-12. Poisson, 4
  x 2, 8 x 4, 16 x 8 (sectors x rings): L2 7.5e-2, 6.6e-3, 3.8e-4 (round),
  2.0e-1, 2.1e-2, 1.1e-3 (shaped); rates 3.5 / 4.1 and 3.2 / 4.2, H1 2.5 / 3.3
  and 2.2 / 3.4.
- For the flux-mesh container: the cap's pole corners are one frame vertex;
  the frame cells list it for all cap elements, the macro-mesh keeps one node
  per sector at the axis (the collapsed side stays a boundary side to leave
  out of the Dirichlet sides). Couplings addressed to full-layout columns
  `v * 4 + r` must go through `frame.kept` (inverse map) with a pole present.

### Separators cut by graph bisection (2026-11-05, performance)
- JET's wall mesh (scimba-plasma-dev, g1, refine 2, 4 multigrid levels): the
  coarsest level (a quarter of the pieces' cells, many pieces one cell
  thick) split once by interface, then its separator was 3 280 of the 4 096
  local DOFs, one connected group: one dense SVD of 4 532 x 3 280, 7.6 s of
  the level's 8.1 s (and 10 s of the 19 s of the four extractions).
- A connected group of a separator above `MAX_SEPARATOR` (1 000) is cut
  again on its coupling graph (`_graph_split`: reverse Cuthill-McKee order,
  each row labelled by the half its last DOF falls in, then `_split`'s
  rule), recursively (`_reduce_separator`). That level: 7.6 -> 0.7 s,
  largest dense cluster 858, the same dimension, the range of one `E` in
  the other's to 9e-12, `|C E|` 5.4e-10 against 1.2e-9; the next level
  (a group of 1 240) 0.64 -> 0.42 s; the two finer levels bit-identical
  (no group above the threshold). Masters differ on the cut levels: the
  multigrid solves its coarsest level exactly, so 15 iterations and the
  same errors to the printed digits.
- Only separators: a whole component that the sampling places cannot cut
  still goes to one dense solve (the one-cell HB meshes above, where a
  graph bisection of the component gave `|C E|` of 1e35). The separator's
  implied rows are those of small parts (strips, vertex clusters), well
  conditioned; the a posteriori check guards the rest.

### `ExtractionOperator.apply` on concrete values: one host product (2026-11-05)
- `apply` (every patch's `E_p g`, what a container's `split` and
  `_store_dofs` read) went patch by patch through `patch`, about ten eager
  operations each, compiled once per patch size: 56 programs in the first
  solve of JET's wall mesh (16 sizes), 47 against 2 on the C^1 annulus
  guard (`test_perf_regression.py`, with the assembled transfers). When the
  operator and the values are concrete and the operator is no product
  (`n_b`, a factor), it is one scipy product with `matrix()` (cached on the
  object, keyed by its leaves), split by patch; traced values keep the
  gather. Same values to rounding (a sum of products in another order).

## Constraint rows in few calls (`continuity.py`, 2026-11-07, perf pass 4)
- `continuity_constraints` draws every interface's points first (in the
  interface order, so the random check draws the same points as one at a
  time), then evaluates all maps and local functions together
  (`_batched_jets`): `_many_map_jets` stacks the padded maps of one
  structure (`padded_fields`, one static function) in rows of
  `MAP_ROW = 64` points, `MAP_ROWS = 64` rows per call (`_rows_map_jets`);
  `_many_basis_jets` sends the points of every patch of one cell family
  through `_cell_basis_jets` `JET_CHUNK = 4096` at a time (the cells per
  direction now a per-point input). Side `b` takes the two answers
  `_matched` returns without iterating (identity change of parameter, then
  the gluing's affine one) for all interfaces at once; the rest go through
  `_side_b_points` as before.
- Fixed shapes: these programs do not depend on the level or the
  refinement (the per-call `bucket` of the points did).
- Measured on JET g1 r2 (B-spline q3, 3 levels, 643 interfaces): 9192
  `map_jets` and 7824 `basis_jets` dispatches before; constraints of the
  three levels (sampling and check) 7.1 -> 2.8 s. Rows equal to rounding
  (4e-16 on 4025 of 853240 entries, from the vmapped maps), `E` to 1.7e-12,
  same DOFs, iterations and errors (L2 4.146516e-04, H1 6.657811e-02).
- The map's jets and the basis functions are evaluated under
  `concrete_eval` (utils NOTES): under `ensure_compile_time_eval` outside a
  trace, the constants of the jitted kernels folded op by op (iota, add,
  equal...: a program each).
- The down pass of `extraction_from_constraints` (each leaf's parameters
  read through the expressions decided before, then one expression per
  slave) vectorised: the masters a leaf reads numbered by first appearance
  (`np.unique` + the first index), their weights summed by `np.add.at` in
  reading order (the loop's sums), one `np.nonzero` for all the slaves of a
  leaf. Bitwise the same `E`. JET g1 r2, three levels: 5.9 -> 5.45 s. What
  is left there: the 1936-DOF pole cluster's dense SVD (1.4 s at the finest
  level, `_split` cannot cut it) and scipy slicing in the dissection.
- `interface_gluings`: the classification of many interfaces with the same
  batched jets (side `a` by `_many_map_jets`, side `b` by `_batched_side_b`,
  no affine start: the identity guess, then Gauss-Newton as before);
  `continuity_extraction` without `gluing_data` and scimba-plasma-dev's
  `flux_continuity` use it. JET g1 r2 `to_scimba` 31 -> 27 programs, the
  635 classifications 1.4 s -> a few calls (cProfile).
- `PatchSpace.map_jets` goes through `_many_map_jets` when its map stacks:
  the Gauss-Newton fallbacks and the classification use the batched program
  instead of a second program of the same body (0.38 s of compilation on
  MAST-U). to_scimba JET g1 r2: 32 -> 11 programs with the plasma cap fix.
- Tried and reverted (perf pass 5): the C^1 pole rows in a local basis
  (chains of `D + 1` samples, or a star on `D` anchors) so the dissection
  can cut the 1936-DOF pole cluster (1.4 s of SVD at JET r2). Same row space
  in exact arithmetic, but the star made the parts imply duplicated rows on
  the anchors (spurious rank, 4 DOFs lost, MG-CG diverged) and the chain's
  second differences, renormalised, amplify E's residual (|C E| 4.8e-7 at
  the random check). The orthonormal `Q^T D` stays.
- `PoleSpec._samples`: the sides' basis and map jets through
  `_many_basis_jets` / `_many_map_jets` (18-20 sides, six calls per run: 0.8 s
  of 1.2 s of the pole rows under cProfile). The random draws keep their order.

- Tried (perf pass 5): the pole's value rows at place 0 and derivative rows
  at place 1, so `_split` cuts the 1936-DOF cluster into ring 0 and the
  rest (two SVDs of 968). Same DOFs and singular values, but the composed E
  was much denser on the cap patches: the finest `coo_from_blocks` went
  over 5 GB (chunks of 9.4M triplets for 4 patches). Reverted.
- `_batched_side_b`: the interfaces whose side-`b` points need Gauss-Newton
  (from the gluing's affine start, else from the nearest seeds, as
  `_matched`) iterate together (`_batched_newton`): one batched map-jets call
  per iteration for all of them (MAST-U: 50 interfaces matched one by one,
  1.3 s under cProfile). Any that does not converge takes the full path.
- `_greedy_rows` fills a preallocated basis (no `vstack` per chosen row).
  `_dense` keeps its two column slicings: one dense block sliced after gave
  other array alignments, LAPACK (Accelerate) other roundings, and 31
  masters swapped in E (same space, different basis). E is bitwise that of
  617e0348d again (checked on the JET r1 constraints).
- The dissection's sparse bookkeeping without scipy's slicing: the dense
  blocks of a cluster (`_dense_columns`: the entries added into zeros in
  storage order, as `toarray`, each block its own C-ordered array), the
  connected components (`_components`: the row -> unknown graph built from
  the rows' own CSR order, no sort), the separator labels
  (`_split_by_labels`) and `_as_rows` (CSR from `np.nonzero` directly). E,
  the masters and the report are bitwise those before on seven captured
  levels (JET r1 and r2, MAST-U r2). MAST-U r2, the three levels, min of 3
  interleaved: 1.43 + 1.82 + 4.32 -> 1.35 + 1.73 + 3.66 s. What is left is
  mostly LAPACK: about half of a level is SVDs (the separators up to
  `MAX_SEPARATOR` and the pole cluster), the rest is spread over thousands
  of small clusters (scipy row indexing and `vstack`, the down pass).

## "Same curve" tolerance of the interface matching (`SAME_CURVE_TOL`, 2026-11-08)
- MAST-U g1 refine 3 failed in `flux_continuity` ("a point of one side of the
  interface has no preimage ... distance 2.29e-10"). Interface core_2 / xpoint_2
  (aligned patches): the two sides are two splines fitted on their own to one
  flux curve, and they are 4e-13 to 2.8e-10 apart along it (exact point-to-curve
  distances, 18 points). Refine 3 samples other points than refine 1 and 2, which
  happened to fall under the acceptance. The acceptance was a fixed `1e-10` of the
  images' size (`max(1, |x|)`, 1.17e-10 here).
- A genuine match at the fit's noise (1e-10 to 1e-9 of the domain, a millionth
  of a 3 mm cell), not a geometry error: the acceptance is now the tolerance the
  gluing's own fits use (`SAME_CURVE_TOL = interface_gluing`'s `tol = 1e-8`,
  still relative to the images' size). A real mismatch is still refused
  (1e-6 in `test_a_hair_of_mismatch_between_two_fits_is_the_same_curve`).
- Measured, old (1e-10) against new (1e-8), hashes of `E` and of the gluing fits:
  identical for JET g1 r1-r3, ITER g1 r1-r3, MAST-U g1 r1-r2, JET c0 r2. MAST-U
  g1 and c0 refine 3 now build (126 313 and 129 523 DOFs); with the stars,
  MG-CG on MAST-U g1 r3: 21 -> 14 iterations, rho 0.79 -> 0.47. (A point whose
  Newton from the affine start ended between 1e-10 and 1e-8 used to fall back on
  the nearest-seed start; none did on these meshes, the hashes say.)

## HB on a cell list (`hermite_bezier_cells.py`, 2026-11-08)
- Why: the flux-aligned HB space went through the block-structured container with one PATCH per
  knot-span element (thousands of 1 x 1 patches grouped by structure, `GroupedSchemes`), a
  vertex-frame `E` built element by element in Python (`hermite_bezier_frame_extraction`) times the
  C^0 couplings (`extraction_from_constraints`), MG only from refine 2 up. JOREK's grid is a list of
  Bezier quadrilaterals with shared nodes; here the same: cells and vertices, no patch.
- The space is a SCALED GATHER: `theta_c[l] = scale[c, l] U[connectivity[c, l]]`. For bicubic HB a
  scaled gather is enough at regular vertices (one frame), at singular vertices (C^0: one value, one
  tangent derivative per edge, one twist per corner) and at a C^0 pole. So no extraction matrix and
  no change of `EllipticFEscheme`: the scales sit in the basis (`hb_scales`, a dynamic leaf of the
  mesh subclass `HermiteBezierCellMesh`, read by `local_hermite_cell_basis_by_logical(y, i, mesh)`),
  the connectivity in the DOF table; the fast assembly computes the jet tables per cell (they depend
  on the cell through the scales, which its per-cell tables already allow).
- Classes = connected components of the 16 n slots (`scipy.sparse.csgraph`, vectorised, no loop per
  cell): value per vertex; tangent derivative across every interior edge at both ends; cross
  derivative and twist across C^1 edges. C^1 edge test (both ends, tol 1e-6): cross jets parallel,
  one ratio rho along the edge, twists `o rho` consistent, no singular end. A tangent ratio `o` that
  differs at the two ends (two edge curves) is refused. Frames = the representative's jet, scales =
  projections (checked), twist scale = product of the corner's two derivative scales (a Cartesian
  grid has zero twists: the product keeps it defined).
- Pole: a side whose corners are one vertex. The vertex is singular and the derivative along the side
  is the zero function (scale 0, it reads the value DOF). C^1 pole (value + gradient) is NOT a scaled
  gather (`u_r = b . F_r` reads two DOFs): left to the block path (`hermite_bezier_frame_extraction
  (poles=)`); the cell list is C^0 at the axis, the JOREK level.
- Trap: a NamedTuple in a `_scimba_static_caches` entry came back as a plain tuple after a pytree
  round trip (`'tuple' object has no attribute 'kind'` in the Dirichlet values): the frames are kept
  in an opaque holder (`_Opaque`).
- Levels: any integer refinement; the C^1 sides are decided on the coarsest level and inherited
  (child side on a parent side: its class; interior: C^1), so the levels are nested and the cellwise
  subdivision (`subdivision_matrices`, `transfer/hermite_bezier_cells.py`) is the exact prolongation
  (Galerkin coarse blocks from its cellwise rows). Knot-span cells cannot coarsen: the cycle's
  coarsest level is Q1 on the same cells (`coarse_order=1`, `LagrangeToHermiteCellTransfer`,
  averaged interpolant, not nested, rediscretised).
- Measured (analytic, `test_hermite_bezier_cells.py`, Q 6x6 Gauss): warped annulus sector L2 / H1
  rates 4.19 / 3.32 (2 -> 4 cells per side), 3.94 / 2.94 (4 -> 8), interpolant 4.11 / 3.94; disk with
  a pole 3.98 / 3.09 then 3.90 / 3.02; refine path (4 x 4 base, r 1, 2, 4) 3.94 / 2.94, 3.92 / 2.90;
  prolongation exact to 3e-14 (annulus) / 7e-15 (disk); MG (default smoother) 13-14 its annulus
  (1, 2), (1, 2, 4), (1, 3), 14-25 disk.
- Flux-aligned meshes to the wall (scimba-plasma-dev `hb_cells.py`, JET / ITER / MAST-U, c0 and g1,
  r1 -> r2 -> r3): Galerkin L2 rates 3.4-4.9, H1 2.7-3.3, interpolant 3.5-4.2 / 2.9-3.5; frames 0.2-0.3 s
  at r1; 44-52 compiled programs at every size; numbers in doc_math page 8 and the plasma NOTES.
- Open: a Galerkin HB level over the Q1 level broke CG (NaN) at r2 on the flux meshes although P is
  exact (coefficients 5e-11) and the Galerkin operator is `P^T A P` (1e-12); not reproduced on the
  analytic annulus / disk / singular vertex (2-27 its either way). Rediscretised levels converge.
  Tried and dropped: a Q1 coarsest level `P^T A P` by columns (same breakdown).
