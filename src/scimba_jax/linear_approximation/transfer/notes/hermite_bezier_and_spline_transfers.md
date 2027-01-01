# linear_approximation/transfer: Hermite-Bezier, weighted extraction, spline de Rham transfers

Themed part of the design notes of this folder (index: `../NOTES.md`). Sections are verbatim, in chronological order.

## Hermite-Bezier (`hermite_bezier.py`, 2026-10-26)

- Nested spaces (uniform refinement of a C^n piecewise degree-N space), so
  the prolongation is the embedding: a fine vertex DOF is the coarse
  function's physical derivative there. Local by cell: a fine cell's matrix
  is a Kronecker product over the physical axes of the 1D matrices
  `h_parent^(q_c - q_f) d^(q_f) H_(j_c)((b + k_f) / r)`, `b` the child's
  position along that physical axis in its parent (the parametric child
  offset mapped through the parent's orientation: flipped and rotated
  patches are handled). Shared fine DOFs are averaged (the same value from
  every cell; a plain linear scatter whose transpose is `P^T`),
  `restrict_primal` is the injection (a coarse vertex is a fine vertex, with
  the same derivatives) and `local_prolongation` gives Galerkin coarse
  levels.
- Built from the COARSE geometry and integer tables only: a two-level
  Schwarz builds its transfer inside the solve, where the fine space is
  traced and a block patch's mapping has no concrete value
  (`TracerArrayConversionError` when the fine geometry was read there). The
  nesting is checked when the fine mapping is concrete.
- Measured: a random coarse function reproduced to 1e-15 (1D, 2D
  rectilinear, 3D; n = 1, 2).
- `KroneckerTransfer` (`factor.py`): `P_a (x) P_b` for a `GluedTensorDofMap`
  space (both factors refined), `local_prolongation` the Kronecker product of
  the factors' cell matrices. `_shared_factor` used to return a
  `FactorTransfer` whenever the second factors had the same `nb_basis`,
  which a glued factor refined with the section also has: it now asks the
  map for `_factor_variables` first.

## `ConformingPatchTransfer` through a weighted extraction (2026-10-28, plan S6)

- Two signed permutations: the averaged scatter of before, unchanged (bit
  for bit: MG and Schwarz solutions and COO values of the HB 4-patch square
  compared before and after the change). Otherwise `P = R_f P_loc E_c`
  (plan 2.7): the coarse global vector extracted per patch
  (`extraction.patch`), the patch transfer, the fine level's left inverse
  (masters, or the solved table of a frame) on the concatenation;
  `restrict_primal = R_c R_loc E_f`, `restrict_dual` the vjp of `prolong`.
  Exact when the spaces are nested (`E_f P = P_loc E_c`), so the Galerkin
  operator `E_c^T (sum_p P_loc^T A_p P_loc) E_c` of the existing per-patch
  projectors is `P^T A_f P` on the free rows.
- The extractions are held as pytree fields (their weights children): a
  geometric Schwarz coarse level builds its transfer inside a solve, where
  the fine container is traced; nothing reads the fine weights in numpy.
- `transfer_between` picks it for any container with an `extraction` (it
  tested `patch_to_global`, which raises on a weighted `E`).
- Measured (annulus in four sectors glued C^1, 2 to 4 cells per sector
  side): a random coarse field reproduced to 6e-16 (parametric bicubic HB)
  and 9e-16 (cubic B-splines) at random points, `R P = I` to 7e-15. The
  per-patch transfers of parametric HB and B-splines were used as they are.
  Galerkin against rediscretised coarse operator (HB): 4.5e-6 with 4 Gauss
  points, 3.8e-14 with 8, 6.6e-16 with 12 (the `1 / r` of the polar
  Laplacian is integrated, not exact).

- Assembled (2026-11-05, performance): when the tables are concrete, no
  operator is a product (`n_b`, a factor) and every patch transfer has a
  `prolongation_matrix` (B-splines: the Kronecker product of the axes'
  matrices), `P = R_f diag(P_p) E_c` is built once in scipy and `prolong` is
  one gather and one scatter (`global_rows` / `global_cols` in the aux_data,
  `global_values` children); `restrict_dual` stays its transpose. Before,
  the traced V-cycle held 227 gathers and 227 patch prolongations per
  transfer on JET's wall mesh: the first solve's trace 16.3 -> 7.6 s, solve
  20.5 -> 12.3 s (warm cache, 4 levels), 15 iterations either way, the
  operator equal to 2e-15. Traced tables (a geometric Schwarz coarse level
  built inside a solve) and transfers without a matrix (HB, frames) keep
  the patch-by-patch path.

## HB cell lists (`hermite_bezier_cells.py`, 2026-11-08)
- `HermiteCellTransfer`: the cellwise subdivision `R_m theta_c` of the bicubic HB cells
  (`basis.hermite_bezier_cells.subdivision_matrices`, any ratio k), divided by the fine scales and
  averaged over the occurrences of each fine DOF (zero weight on the zero functions of a collapsed
  side). The levels of `hermite_cells_hierarchy` are nested (edge classes inherited), so every
  occurrence agrees and P is exact: 3e-14 pointwise (annulus), 5e-11 on the coefficients (JET
  4 x 48 r1 -> r2). `local_prolongation` gives the Galerkin coarse blocks; `restrict_primal` injects
  at the representative corner.
- `LagrangeToHermiteCellTransfer`: a nodal Q_p level on the same cells under the HB cells (which
  cannot coarsen: knot spans), the averaged HB interpolant of the Q_p field (corner jets of the
  Lagrange functions, `lagrange_corner_jets`). Not nested, no cellwise rows: rediscretised.
- Dispatch (`transfer_between_spaces`): a fine basis with `hermite_frame == "cells"` over a coarse
  one without is the Lagrange step; two "cells" bases the subdivision. Before the structured HB
  branch (`hermite_order` alone would take the structured `HermiteBezierTransfer`).

## Lagrange to HB: Galerkin coarse level (2026-11-09)
- `LagrangeToHermiteCellTransfer.local_prolongation`: each cell's own HB interpolant of the
  Lagrange field (corner jets divided by the slot scales, before the average). The averaged `P` has
  no cell-local form (a transverse derivative DOF reads two cells), so the Galerkin product is the
  Lagrange field's energy on the HB cells' bicubic geometry, a rediscretised-like coarse operator,
  but on cells that do not fold (the corner-bilinear Q1 cells of the flux meshes fold in 5 cells).
- Measured (JET g1, Q1 + HB r1 + HB r, CellColumns halo 0): 36 / 53 its at r1 / r2 Galerkin, 36 /
  53 rediscretised; jet 4x48: 36 / 46 vs 35 / 46. With it `coarse_blocks="auto"` is Galerkin on
  every level of an HB cell hierarchy.

## Spline de Rham transfer (`spline_derham.py`, 2026-11-13, phase P2)

- `transfer_between_spaces` sends the spline H(curl), H(div), L2 members, and any H1 spline on a mesh
  with non-uniform breaks, to `SplineDerhamTransfer` (the scalar `SplineTransfer` reads the degree
  off `nb_basis ** (1/dim)` and uses uniform knots). Uniform scalar splines keep `SplineTransfer`.
- Per component, the Kronecker product of 1D `knot_insertion_matrix` (dense 1D matrices, children):
  B family on a full axis, D family on a reduced axis when the basis declares
  `spline_normalisation="d"`, else the B family of the reduced knots. Exact; `P_{k+1} D = D P_k` 4e-16.
- `local_prolongation` is the per-component Kronecker weights at the (fine cell, parent) index pairs,
  block diagonal in the cell's local slots (the components end to end, as `BSplineDerhamDofMap`).
- The refinement is by integer ratio per axis; fine breaks must contain the coarse ones (ValueError
  from `knot_insertion_matrix`). Graded hierarchies are nested if the breaks are `g(k / n)` for one
  function `g` (`graded_breaks`).

## `SplineTransfer` is `SplineDerhamTransfer` on the H1 member (2026-11-18)

- Factorisation audit batch F: `SplineTransfer` is now a subclass of
  `SplineDerhamTransfer` that only keeps the scalar refusals (same degree AND
  regularity, a nodal space sent to `StructuredTransfer`). The name and
  `transfer.spline.bspline_prolong_1d` stay: tests and the dispatcher read
  them (`transfer_between` keeps returning a `SplineTransfer` on uniform H1).
- The 1D factors come from `splines.knot_insertion_matrix` instead of
  `bspline_prolong_1d`. Measured on (p, r) = (1,0), (2,1), (3,2), (2,0),
  (3,1): bit-identical at ratio 2 (prolong, restrict_primal,
  local_prolongation, prolongation_matrix); at ratio 3 (2 -> 6 cells) the
  matrices differ by 8.9e-13, prolongations by up to 2.9e-12 and
  restrictions up to 1.4e-11 (non-dyadic breaks enter the knots).
  `aux_data` changes (`coarse_shape` -> `coarse_shapes`, plus `kind`,
  `orders`, `regularities`); nothing outside the class read them.
- `tensor.apply_axes` (the axis-by-axis Kronecker product) and
  `tensor.refinement_ratios` (integer ratio per axis, `refine`) are shared by
  `StructuredTransfer` and `SplineDerhamTransfer`; the spline refusal message
  is now the tensor one. `MultiSpaceTransfer` and `PatchTransfer` share
  `patch._check_blocks` and the base `BlockDiagonalTransfer.local_prolongation`.
- Not done: `build_hierarchy_nested` on the tail of
  `build_hierarchy_structured` (it would give the nested path
  `deferred_preparation`, a behaviour change of the set-up), and the local
  prolongations of `StructuredTransfer` / `SplineDerhamTransfer` (one
  component against several, the shared part is two lines).

## Toroidal frequency cycles (`spline_toroidal.py`, 2026-11-18, P7)

- Why here and not in `solvers/schwarz/frequencies.py`: that folder was under
  another agent's refactor. `ToroidalModeMG` is `FrequencyMG` for a
  one-component poloidal cycle on an operator given as a sum of Kronecker
  terms (`sum_t A_t x F_t`, the blocks of `A_t` from containers), not as a
  section x factor `TensorBasis` scheme. It reuses `_dft_groups`,
  `_shared_structure`, `_with_values` and `MG`'s `_refresh_body` (private
  names: move the class next to `FrequencyMG` once the refactor lands).
- The refresh is linear in the fine blocks, so a frequency's cycle is the
  refresh of `sum_t f_t(l) w_t B_t`: `with_weights(w)` with traced `w` is the
  per-member preconditioner of a batch (rule "tout se batche"); measured
  batch = loop to 1e-8 (CG tolerance).
- The cos and sin slots of a frequency share the cycle (equal symbols of a
  symmetric circulant); the frequencies' integer tables are kept once.
