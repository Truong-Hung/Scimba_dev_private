# linear_approximation/basis: Spline de Rham (1D, patch, multipatch, rationalisation)

Themed part of the design notes of this folder (index: `../NOTES.md`). Sections are verbatim, in chronological order.

## Spline de Rham, 1D layer and single-patch gaps (`spline_1d.py`, 2026-11-13, phase P1)

(2026-11-13, later: the 1D layer itself moved to `scimba_jax/splines`, see the
"Spline rationalisation" section at the end; `spline_1d.py` is now a
re-export module.)

Plan: `notes/spline_derham_aligned_plan.md`. Doc: doc_math page 3, section 3b.

- `spline_1d.py` is host numpy on one knot vector, no span loop. `bezier_rows` is one scipy design
  matrix for all spans; on a `bspline_knots` vector it returns the cached `_bezier_extraction`
  array itself (bit-identical), `uniform_shortcut=False` forces the general path (equal to 1e-13).
  `first_index` reads the window start from the knot rows, so multiplicities are free.
- D-splines `D_j = p / (t_{j+p+1} - t_{j+1}) B_j^{p-1}` on `t[1:-1]`: the derivative of an H1
  spline is the +-1 incidence. In the basis they are opt-in (`normalisation="d"`), default
  `"b"` unchanged. The L2 member is D-normalised in every direction.
- `PiecewiseAffine` (phi) is only the 1D forward/inverse/derivative. Per-span rows are the same
  in `y` and `u` (affine cells); a D row is a density, `density_in_y` multiplies by `n h_k`.
  Composing phi into a patch map (`ReparametrisedMapping`) stays phase P2.
- `knot_insertion_matrix`: Oslo recurrence on sparse COO triplets (banded, no dense matrix).
  D family: `P_D = S_f^-1 P_B S_c`, exact commutation with the incidence (2e-16).
- `SplineProjections1D`: Greville interpolation and histopolation on the Greville intervals,
  Gauss `p + 2` points per piece between breaks, sparse LU. Commuting to 1e-15; condition
  numbers 2-14 up to p = 5 on grading 8. Rates p + 1 and p (p = 5 graded: 4.6 / 4.1 at 12 cells).
- Trap found: the DQ "L2 Piola" (`local_l2_piola_basis_by_logical`) divides by the UNIT-CELL
  Jacobian, which carries the cell size 1/n; a spline factor is a density in the LOGICAL
  coordinate, so the spline L2 member uses the Jacobian of the logical map (as the H(div) member).
  With the unit-cell one the matrix to the L2 member was 1/(n_x n_y) times the incidence.
- `discrete_derivative` recognises spline vector spaces by `spline_kind in {hcurl, hdiv}`, not by
  `dof_layout`; the spline L2 member declares `spline_kind="l2"` and is a scalar space.
  `BSplineDofMap` accepts `r = -1` (L2 member at p = 2 with r = 0). `spline_derham_incidence`
  is the analytic D (D-spline bases only).
- `transfer_between_spaces` raises `NotImplementedError` for spline hcurl/hdiv/l2 members instead
  of crashing in `SplineTransfer`; the per-component transfer is phase P2/P4.

## One non-uniform patch (`spline_patch.py`, `mapping/reparametrised.py`, 2026-11-13, phase P2)

Plan: `notes/spline_derham_aligned_plan.md`. Doc: doc_math page 3, section 3c.

- `ReparametrisedMapping(F, breaks)` composes phi in front of the patch map; `Mesh` stays uniform
  in `y`. The breaks are host numpy in `aux_data` (hashed by value): the rows of a cell are computed
  on the host from them. They are compile constants; a decision to confirm (the plan wanted the
  rows as dynamic leaves, which is the multipatch cell family of P3). `reparametrise` returns the
  mapping itself when every break vector is exactly `linspace`: that is the bit-identity of the
  uniform case, no flag. A mesh built through `spline_patch_mesh` sets `is_identity_mapping=False`
  (the default True would skip the Nanson factor in face integrals).
- Reduced factors always carry `phi'` (`n h_k` per cell), in B and in D normalisation. The Piola map
  of `F o phi` has the Jacobian `J_F diag(phi')`; the two `phi'` cancel and the physical field is
  the spline field in `u` mapped by `F` alone. Without it the field is piecewise rescaled and not
  conforming at the breaks.
- Silent-wrong traps closed: `BSplineCells.parameters` (cell family) and `tensor_factors._bspline_factor`
  (sum factorisation, global fast diagonalisation) used the uniform cached rows whatever the
  breaks; both read `axis_breaks(mesh, axis)` now. The Greville points of `BSplineDofMap` and
  `BSplineDerhamDofMap` (boundary positions, Dirichlet collocation) use the knots in `u`, sent back
  by `phi^-1` (`greville_logical`). Any other reader of `bspline_knots(n_cells, ...)` on a mesh with
  breaks is wrong: `patch_fast_diagonalisation`, `ConformingBlockStructuredFEscheme` were not
  checked (P3).
- Measured: fast diagonalisation on a graded BOX is the exact inverse (2 CG iterations at 8-32 cells,
  p = 3) which proves the factorised tables read the graded rows; with the sheared map the
  Kronecker model degrades (15 / 21 / 26 iterations for 8-16-32 cells, grading 8) and Chebyshev over
  cell-closure Schwarz is flat (5 / 5 / 5). The H1 table smoother is the Schwarz one.
- `SplineDerhamProjections` is the 2D/3D Kronecker product of `SplineProjections1D` (patch level
  `Pi_k`); commuting 2e-14. `spline_member`, `member_components` (transfer/spline_derham.py) give
  the (kind, p, r, d_norm) of a space; the basis declares `spline_normalisation` for the transfer.
- Hiptmair on splines works with `local_discrete_gradient` as it is (the cell-local fit is exact
  on spline spaces, 1e-14), so the P1 deferral of the local sparse derivative is moot. Measured and
  dropped: additive cell-Schwarz on both halves of Hiptmair (diverges at 3 levels), omega and
  sweep scans. At p = 5 the point Hiptmair gives 100 to 140 PCG iterations on the vector spaces
  (growing from 2 to 3 levels): needs the V0 smoother in the potential correction (P4).
- The dense oracle `discrete_derivative` samples 3 points per direction: below the unknown count
  for p = 5 on a few cells (garbage, no error). The tests use `local_discrete_derivative`
  (twice overdetermined per cell) for p = 5.

## Multipatch spline de Rham (`spline_multipatch.py`, 2026-11-13, phase P3)

Plan: `notes/spline_derham_aligned_plan.md` (P3 status). Doc: doc_math page 9.

- Segments: `MacroMesh.from_segments(maps, segments, macro_breaks)`; ranges count macro units (the
  macro breaks of a side: where a segment may end), so the topology does not change with the
  refinement (the cell range of a level is the index of the macro break in its breaks). Decision to
  confirm: the plan said "integer cell ranges"; cells change per MG level, macro units do not.
- T-junction: a trace of regularity `p - 1` through the T point cannot be a signed permutation of
  the two neighbours' traces (`n + p` against `n + 2p - 1` functions), so the end of a segment inside
  a side is a C^0 line of the patch (a cap, carried by `ReparametrisedMapping(caps=...)` and
  propagated across segments until stable). Every knot reader goes through `axis_knots` /
  `effective_regularity` / `axis_count_first` / `mesh_axis_rows` (rows, DOF maps, Greville,
  collocation, transfers, tensor factors). A reduced factor's cap is one lower.
- `E_k` is built from integers (signed union-find over the trace pairs of every segment). Signs:
  H1 +1, H(curl) `(-1)^reversed`, H(div) `sigma_a sigma_b s_a s_b (-1)^reversed` (`sigma = (+1, -1)`
  for normal axis 0 / 1, `s = sign det J_F` at the patch centre). Checked equal to
  `continuity_extraction` (as signed classes, numbering-free) on the O-grid, annulus and star.
- `VariablesPatchSpace(variables, degree=...)` raised `UnboundLocalError` (`hermite` defined only
  when `degree is None`): fixed. `VectorVariablesPatchSpace` reads `spline_order` when declared.
- `error_analysis._local_field_at_preimages` assumed `(nb, out)` local DOFs: a vector element has
  `(nb,)` signed scalars, so the L2 error of a vector container raised; fixed.
- Commuting diagram: exact up to the quadrature of the data integrals (`n_gauss`, default `p + 2`:
  1e-9 at p = 2 grading 8; 12 points: 2e-14). `P D^pw != D^pw P` at valence > 2 (measured 1.8):
  nothing in `SplineDeRham` uses that order.
- Compile counts (annulus, H(curl) p = 2, build + solve): a solve compiles 14 programs at 4 and 8
  cells, 0 when rebuilt. Patches with different breaks are different treedefs (breaks in aux_data):
  about 5 set-up programs per distinct patch (`_volume_geometry_batched`,
  `_stored_volume_weights_and_centroids`, `_space_tables`, `_mapped_points` x2). Patches with equal
  breaks group. The dynamic-break cell family (rows computed in the trace by Cox-de Boor from traced
  knots, prototype matches the host rows to 3e-14 with caps) is not wired: P4.

## Spline rationalisation (2026-11-13): the 1D pieces live in `scimba_jax.splines`

- Moved out of this folder, same bits: `bspline_knots` / `bspline_n_functions` /
  `bspline_first_index` (now `splines.uniform_*`, re-exported here under the old
  names), `_bezier_extraction` / `_bezier_extraction_d` (`uniform_bezier_rows` /
  `uniform_dspline_rows`), `_bernstein_1d` / `_bernstein_1d_numpy` (`bernstein`
  / `bernstein_rows`), the whole of `spline_1d.py` (kept as re-exports), the
  Bernstein terms of `hermite_bezier_1d` and its monomial table
  (`bernstein_terms`, `bernstein_to_monomial`), the Greville loop and scipy rows
  of `dof_map.dirichlet_collocation` (`greville`, `design_rows`),
  `tensor_factors._extraction` (a second cache of the same rows, removed).
- Kept here: `spline_patch.py` (per-axis knots, rows and projections of a mesh
  axis: it reads the mesh), the cell families, the DOF maps.
- Why and the measurements: `splines/NOTES.md` and `splines/doc_math`.

## One program for every patch: dynamic breaks and the cell family (2026-11-14, P3 item 6)

- Problem: the breaks were host numpy in the `aux_data` of `ReparametrisedMapping`,
  so each patch of distinct breaks compiled its own `mapped_points` (x2), stored
  volume geometry (x2) and `_space_tables`: about 5 set-up programs per patch
  (annulus, 4 sectors of 4 gradings, H(curl): 16 programs, 21 on a rebuild with
  new breaks).
- Structure vs values. The knot PATTERN (cells per axis, degree, regularity, caps)
  changes the graph, the break VALUES do not. So `breaks` are leaves (`scimba.xp`),
  `caps` stay static. Host readers take numpy copies (`mesh_breaks`); traced code
  reads `mesh_break_leaves` and evaluates Cox-de Boor on the traced knots
  (`splines.cell_rows`) in the bases and in the tensor factors. Patches that
  differ by their break values only now form one group (one treedef): one
  program per kernel for all of them.
- Host readers that run inside a trace. The DOF map is rebuilt from the traced
  basis after a pytree round trip, so what it computes from the break VALUES
  must be traced too (a numpy result would be a constant shared, wrongly, by
  every patch of the group): the Dirichlet trace solver of a spline patch
  (`dirichlet_trace_solver`) takes `spline_patch.traced_collocation` (Greville
  means, `searchsorted` spans and Cox-de Boor on the traced knots, `xp.linalg.inv`,
  2.7e-15 from the host inverse) and is not cached; `axis_count_first` reads the
  integer pattern only (counts and first indices need no break value).
- Patches of different shapes: the cell family. `BSplineDerhamCells` (H(curl),
  H(div), L2; `BSplineL2Cells` for the L2 basis signature) extends the protocol of
  `BSplineCells`: per cell `(n_comp, dim, P, P)` rows, zero-padded to the H1 size,
  key = member + per component and axis (degree, reduced, D-normalised). Rows are
  the UNIT cell's (a density factor carries `h`, not `n h`) and the Piola map
  uses the unit-cell Jacobian: the `n` of `J_logical = J diag(n)` cancel.
- Why the Hessian: the fast-assembly table carries the full gradient of each
  component, and the gradient of `phi J^-1` needs `dJ`. `cell_points(order=2)`
  reads the second derivatives off `jets(y, 2)` (`ReparametrisedMapping.jets`:
  nested forward derivatives of `F o phi`, padded batches), and `_family_tables`
  differentiates `phi(z) P(J + H (z - y))` at `y`. The error path
  (`error_analysis`) takes the family for the L2 norm of a Piola family (signs
  applied), the per-patch path for its H1 seminorm.
- `cell_family` still refuses one patch shape (the group path is one program
  then) and maps without `jets` (a plain quad mapping: an uncapped uniform
  patch of a segment layout), so the old scalar block paths do not move.
- Not changed, on purpose: `BlockStructuredMesh._identity` keeps the break bytes.
  The block mesh is static structure of the container and its point locator is
  built from the breaks; with a pattern-only identity a cached evaluation program
  would locate points with the old breaks, silently. Cost: the container's own
  `run_flat` recompiles for new break values (1 program, independent of the
  number of patches).
- Measured (JAX, p = 2): dense operators of L1-L5 (mass, Laplacian,
  curl-curl + mass, grad-div + mass, L2 mass, p = 2, 3) equal the previous path
  to 1.3e-15 (relative), uniform layouts bit-identical; family functions equal
  the patch basis to 6e-16; on the graded T-junction (n = 4, two shapes, family
  engaged) the family operators equal the per-shape path (`CELL_BATCHING="group"`)
  to 3.6e-15 for every member and form, p = 2, 3. Annulus distinct breaks, build + solve: H(curl)
  16 -> 1, rebuild 21 -> 1 (h1, hdiv, l2: 1 and 1); T-junction (two shapes): one
  `_family_tables` per member, no `_space_tables`.
- Bucketing vs padding: the family pads the per-cell rows to the H1 size of the
  member (one array shape per member), and the program count stays one per
  member whatever the number of patches; cell counts are not bucketed (a new
  total cell count recompiles the family program, as the scalar family does).

## Vector H1 member and the spline Stokes pair (2026-11-18)

- `SplineDeRham.spaces(kind, out_dim)` and `container(..., out_dim=)`: a
  vector H1 member (the velocity block of Stokes, its multigrid hierarchy)
  uses the scalar `extraction["h1"]` on nodes of `out_dim` components; the
  zero datum has `out_dim` components.
- `saddle_container(velocity, pressure, weak_form, dirichlet)`: one
  `EllipticSaddleScheme` per patch, velocity held on `"0/<side>"` of the
  physical sides (per-patch `boundary_scale`), glued by the two sequences'
  `extraction["h1"]` (multi-space container, galerkin/fem NOTES). Built from
  a concrete stand-in inside a trace (`solve_pure_batch`), as `container`.
  Inf-sup on two patches 0.471 / 0.469 (2 / 4 cells per patch).
- `kinds=("hdiv", "l2")` (2026-11-18): the de Rham pair of ONE sequence,
  `saddle_container(seq, seq, StokesWeakForm(vector_element=True), g,
  kinds=("hdiv", "l2"), sigma=None)`, Evans-Hughes. The same factory: the
  members, the space widths and the extractions are read from `kinds`; an
  H(div) velocity adds `TangentialNitsche` on `"0/boundary <side>"` and the
  container flux `PerSpaceFlux([TangentialSIPGFlux, None])`, both built from
  `weak_form.viscosity` (again on the traced path, where the flux is
  replaced with the model). The normal trace is held at zero (the vector
  element's strong constraint is homogeneous), only the tangential part of
  `g` is read. `sigma = 10 (p + 1)^2` by default. Needs `r >= 1` (the field
  is `C^0` inside a patch: no face term there). `div u_h = D c = 0` exactly;
  inf-sup 0.308 / 0.325 on the O-grid (2 / 4 cells per patch).

## Valence-5 inf-sup, the velocity container, levels by break removal (2026-11-18)

- H(div) x L2 at an interior valence-5 vertex (star5, five patches): dense
  `beta` 0.192 / 0.184 / 0.175 / 0.171 at 2 / 4 / 8 / 16 cells per patch
  (decrements 4.4 / 4.7 / 2.6 %, levelling off; the lowest mode is double,
  the five-fold symmetry). Lower than the O-grid's (valence 3: 0.31 / 0.33),
  bounded. Test `test_the_star5_pair_is_inf_sup_stable` (2 and 4).
- `SplineDeRham.container(kind, form, sigma=)`: on the H(div) member with a
  viscous vector-element form (`VectorLaplacianWeakForm(vector_element=True)`)
  the tangential terms of `saddle_container(kinds=("hdiv", "l2"))`, the
  `TangentialSIPGFlux` across the interfaces and `TangentialNitsche` of zero
  on the boundary: the velocity block alone, the level of a velocity
  multigrid. `vector_element` on `VectorLaplacianWeakForm` (stokes_weak_form.py,
  outside this folder) sums the component rows, as `StokesWeakForm` does.
- `SplineDeRham.coarsened()` / `removed_breaks`: a coarse level by break
  removal. Inside each piece between two macro breaks (segment ends,
  T-points), the breaks of even rank from the piece's start are kept. The
  two sides of a segment carry the same breaks (required), so they keep the
  same ones as long as each piece has an even number of cells (read from
  either end the same breaks are kept); an odd piece is refused, since no rule
  on one side alone keeps the segment matched. The macro breaks stay, so the
  T-point stays a C^0 line. `SplineDeRham.hierarchy(kind, form, n_levels)`
  builds the containers on the sequences and hands them to
  `transfer.hierarchy.build_hierarchy_levels` (transfer NOTES).

## 3D toroidal product (`ToroidalSplineDeRham`, 2026-11-18, phase P7)

- `V^k = sum_{i+j=k} V^i_pol x V^j_tor`, the toroidal complex
  `splines.PeriodicSplineComplex1D` (periodic `C^{p-1}` B-splines `S` and
  D-splines `D`, `n` functions each, uniform cells: the frequency transform
  needs circulant 1D matrices). Fourier is not a parameter of this code: a
  Fourier factor has no 1D complex with exact `G Pi_0 = Pi_1 d` in the same
  form, so it was left out (the frequency preconditioner already treats each
  Fourier mode as one frequency).
- Why the 3D incidence per patch and not a sum of 2D x 1D Kronecker blocks:
  in logical `(s, t, phi)` a patch IS a 3D tensor patch with a periodic third
  axis, and the 3D components are the 2D members end to end (`(E_s, E_t)` =
  H(curl) x S, `E_phi` = H1 x D, `(B_s, B_t)` = H(div) x D, `B_phi` = L2 x S),
  so the tested 3D incidence (`spline_derham_incidence(..., periodic=)`) and
  the tensor projections (`SplineDerhamProjections` with a periodic axis
  object) are reused unchanged, with the same `sign det J` rule. The
  Kronecker form `-T^T x G` of the poloidal-from-toroidal curl block (turn
  matrix of `spline_hodge`) was derived and checked equivalent, but needs
  more code.
- Numbering: local patch by patch (each patch's 3D C order), global block by
  block, `g_pol * n + j` (the frequency transform's `g_a N_b + g_b`). `E`, `R`,
  `R_avg` are the block-diagonal `kron(E_pol, I)` with rows permuted to the
  local order (`_patch_major`).
- Metric: the torus Jacobian is `diag(J_pol, R)` on `(e_R, e_Z, e_phi)`, so
  the masses are Kronecker products (`R` on an S block, `1/R` on a D block),
  assembled by `spline_mass` per member; `hodge_laplacian = D^T M D`. The
  orientation of `(R, Z, phi)` is the logical one (a vector curl in a test is
  the curl with scale factors `(1, 1, R)` in that order).
- Measured (test file docstrings): Betti (1, 2, 1, 0) and (1, 1, 0, 0), dd = 0
  exactly, commuting 1.7e-15, Poisson rate 4.5 / 4.1 and PCG 5 / 5 / 5, curl-curl
  rate 4.4 and PCG 9 / 10, 7 programs at 11 and 13 toroidal cells. Set-up
  times (annulus, n = 8): H1 about 4 s, H(curl) about 9 s (four poloidal
  hierarchies and nine poloidal containers, all independent of `n_tor`).
- H(div) / grad-div (2026-11-19): `ToroidalHodgePreconditioner(seq3, "hdiv")`,
  the block diagonal of `B_pol` (poloidal H(div) cycles, `d(l) (alpha K_div[1/R] +
  tau M_div[1/R])`) and of `B_phi` (L2 masses `alpha k(l) M[1/R] + tau m(l) M[R]`,
  Chebyshev over cell closures: the AFW stars need a spline order the L2 basis has
  not) plus the curls `D_1 B_1 D_1^T` (`B_1` the H(curl) blocks on `tau (C + M)`;
  no gradient correction inside, `D_1 D_0 = 0`). PCG 13 / 15 / 16 at `tau` = 0.01 /
  1 / 100, the same +-1 from n = 4 to 8 (unpreconditioned 216-2631); set-up 9-11 s.
- Open: a toroidal multigrid level (none: the frequency split
  is exact), non-uniform toroidal cells, the per-patch Python loop of the
  projections (host, as in 2D).
