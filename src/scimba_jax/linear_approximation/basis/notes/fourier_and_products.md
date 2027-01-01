# linear_approximation/basis: Fourier modes, products with the toroidal direction, tensor factors

Themed part of the design notes of this folder (index: `../NOTES.md`). Sections are verbatim, in chronological order.

## Section x Fourier modes (`fourier_basis.py`, `tensor_dof_map.py`, 2026-10-23)
- The toroidal alternative to a 3D mesh (notes/fourier_toroidal_plan.md): a
  2D section mesh, one cell over the period in phi, real modes
  `1, cos(n phi), sin(n phi)` there, `TensorBasis(section, fourier)` on
  `tensor_mesh(section, angle)`. Nothing in the schemes knows about modes:
  they see a 3D product mesh and a basis with `nb_a * nb_b` functions per
  cell, so FEM, DG, projection and evaluation work unchanged.
- Real modes, in the user's list order (any subset, e.g. `(0, 2, 5)`), so
  the unknowns stay real and the weak forms need no complex arithmetic.
- Computational coordinates `(R, Z, phi)`: the torus metric goes in the weak
  form (`A = diag(R, R, 1/R)`, measure `R` folded into `f`), so the mesh
  stays a product and the uniform rule integrates the phi direction exactly.
- `TensorDofMap`: DOF `(k, c_b, j)` is section DOF `k`, angle cell `c_b`,
  mode `j`. The modes are global to their cell, so they are not glued;
  only the section is (`section_map`, `LagrangeDofMap` by default,
  `tensor_dof_map(map)` for another). Boundaries are the section's, with
  every mode. Positions are the section nodes at phi = 0, which is right for
  a homogeneous Dirichlet datum only: a modal DOF has no point value, so a
  non-homogeneous datum needs its projection on the modes (not done).
- DG needs no DOF map. The phi end faces (`bottom` / `top` of the product)
  get no condition: the modes are periodic, the traces at 0 and 2 pi agree,
  so a natural face is the periodic coupling.
- An unstructured section (no closed-form inverse) assembles through
  `TensorBasis.at_unit_cell_point`, so each factor is evaluated from its
  preimage when it has a logical evaluator (`local_fourier_basis_by_logical`
  for the modes: the angle map is explicit) and at the physical point
  otherwise (Taylor reads `x` and the cell centre, no inverse). Before, a
  Taylor section raised for want of `local_basis_by_logical`.
- `TensorBasis.local_basis_by_logical` returned `at_unit_cell_point`, whose
  signature `(i, x_hat, geom) -> function` is not the `(y, i, mesh) ->
  values` that `local_expansion_by_logical_pure` calls: wrong as soon as
  `critical_points` met a product. It is now the product of the factors'
  logical evaluators.
- Measured on the O-grid disk of radius 1/2 at `R0 = 1.5` (5, 20, 80 curved
  cells), `u = (1/4 - rho^2) cos 2 phi`, Q2 x modes (0, 1, 2): FEM 2.0e-3,
  1.4e-4, 8.1e-6; SIPG 2.0e-3, 1.3e-4, 8.3e-6 (rate 4 at random points).
  The phi = 0, 2 pi lids are boundary faces of the product: the wall is
  labelled (`label_boundary("wall", 0 < phi < 2 pi)`) and the lids stay
  natural.
- Measured on the manufactured torus Poisson (`u = sin pi(R-1) sin pi Z
  cos 2 phi`, Q2 x modes (0, 1, 2), 7 angle points): FEM 9.7e-3, 1.5e-3,
  1.7e-4 on n = 2, 4, 8 (rates 2.7, 3.2); SIPG with `sigma = 10 k (k+1)`
  8.9e-3, 1.4e-3, 1.6e-4 (rates 2.7, 3.1). `sigma = 16` was too small for
  Q2 Taylor on this metric.


## Products: a C^1 section x the toroidal direction (2026-10-29, plan step S7)

- `ExtractionOperator.kron(F)`, `F` a one-patch operator with masters:
  `E_p x F` on the product numbering (global `g_a N_F + g_b`, local `l_a
  n_F + l_b`), applied as the section's tables on rows of `F`'s
  coefficients (`_factor_apply` / `_factor_transpose` / `left_inverse`:
  `R_a x R_F`). `kron(n_b)` stays the identity factor (Fourier modes).
  `expanded()` builds the explicit rows (scipy kron per patch, masters
  `m_a n_F + m_b`) for the setup paths that read rows: Dirichlet sites,
  COO export, cell tables of the smoothers and Schwarz, the transfers'
  `R_f`. The container keeps both: `extraction` (expanded) and
  `apply_extraction` (the product, used by the residual, the jvp, the
  stored-block matvec, `split` and `gather_global`).
- `periodic_extraction(space, order)`: a 1D patch closed on itself,
  parametric jets `d^j u`, `j <= order`, equal at both ends (affine map
  checked). Masters chosen by column-pivoted QR of the seam's null space
  (`priority` of `extraction_from_constraints`), which gives weights of
  size at most 1. The flat order (the default priority) kept the first
  local DOFs as masters and expressed the last three of a cubic C^2 spline
  with weights up to 6: on the 3D product the condition number was 1.4e5
  (6.0e3 now; Fourier 570) and a damped Jacobi multigrid did not converge
  (600 iterations, residual 1e-2). The true periodic B-splines (weights
  1/6, 2/3, 1/6) are better still (1D: condition 228 against 446) but have
  no master for the middle seam function; they would need the left
  inverse by small solves on a product with no masters, not written.
- `tensor_mesh(block_mesh, factor_mesh)` returns a `ProductBlockMesh`: one
  `tensor_mesh(patch, factor)` per patch, the section's macro-mesh,
  strong gluing only (no interface traces), value equality on (section,
  factor cells, rule, factor corners, storage).
- XLA, jax 0.11.2, CPU (x64 or not): a traced index into a length-one axis
  under `vmap` is miscompiled when a sum reduces the result. Reproduced
  without scimba:

      a = rng.standard_normal((64, 16, 16)); t = rng.standard_normal((64, 16, 2))
      def f(a, t, split):
          b = jnp.linspace(0.0, 1.0, 14).reshape(1, 7, 2)  # built in the trace
          def cell(c):
              i, j = split(c)
              return a[i] @ t[c] @ b[j].T
          return jnp.sum(jax.vmap(cell)(jnp.arange(64)))

  `split = (c // 1, c % 1)`: 741.2 eagerly, 63.4 under `jit`; `(c, c - c)`
  the same; `(c, 0)` correct. Without the sum, or with `b` passed in as an
  argument, or with 32 cells or fewer, the results agree. In scimba it hit
  `_tensor_evaluate_quad` of a section x Fourier space (one factor cell) at
  8 cells per sector side: `l2_error` 7.99 jitted against 1.4e-4 eagerly,
  the solve itself correct. `TensorBasis._split_cell` returns a Python 0
  for a one-cell factor. Any other `table[traced_zero]` over a length-one
  axis is exposed the same way.
- Measurements (`test_gk_products.py`, annulus in 4 sectors, cubic C^2
  B-splines glued C^1, `R = 4 + x`, torus Poisson in computational
  coordinates). L2 rates 4 to 8 cells per side: 4.69 x Fourier modes (0, 1,
  2), 4.82 x a periodic cubic phi spline (2n cells in phi). Factorised
  against cell-by-cell residual 1.8e-16 / 5.8e-16, stored-block operator
  the same order. Gradient jumps across the interfaces at random 3D points
  2.7e-15 / 1.0e-15. Prolongation 5.9e-16 / 1.1e-15. MG-CG V(2,2) to 1e-8
  on 2 / 3 levels: x Fourier, Jacobi 23 / 24 (Chebyshev 25 / 26); x spline,
  Chebyshev over the cell closures 13 / 14, multiplicative closures 2 / 1,
  point smoothers 96 to 109 (Jacobi 2/3 diverges: the Jacobi-scaled
  spectrum of the 3D cubic spline reaches 5.7, Fourier 2.9; keeping phi
  unrefined in the hierarchy changes nothing, the anisotropy of the torus
  metric is not the cause). Schwarz on the 4 product patches (overlap 1),
  one level / geometric / GDSW: 12 / 14 / 13 (Fourier), 12 / 17 / 13
  (spline). `E^T E` against the stored-block matvec: 1.5 % (spline, 6336
  DOFs, 2.9 % through the expanded rows), 3.0 % (Fourier, 6460 DOFs), 13 %
  on the 1980-DOF Fourier case whose matvec is 0.23 ms.
- Not done: the polar disk (C^1 pole) section x Fourier; torch runs of the
  MG/Schwarz tests through a product beyond the suite below; the product
  with a section `E` without masters (HB frames: `expanded` then needs a
  left inverse of the product blocks).

## 1D factors of the tensor bases (`tensor_factors.py`, 2026-10-26)

- The Lagrange, B-spline and Hermite-Bezier local bases are C-order outer
  products of one 1D vector per axis, a function of the unit-cell coordinate
  along that axis and of the cell's index along it (the span's extraction row
  for a spline, the cell's extent `h_a` for HB). `tensor_factor_of(basis)`
  gives that 1D evaluator for a basis whose `local_basis` is a `LocalBasis`
  of a known family (the physical-point and the unit-cell functions of a
  family map to the same factor). A lambda local basis or a Taylor-expanded
  reference element gets `None`, and the sum-factorised assembly
  (galerkin/fem NOTES) keeps the existing path.
- 2026-10-27: the parametric-frame HB basis (`frame="parametric"`, the
  pull-back of the HB space on a curved patch) maps to its own factor,
  `h_a = 1 / n_cells_a` the logical cell size (Python floats). A basis with
  `out_dim > 1` (a vector `VariablesFE`, every component the same scalar
  basis) maps to the scalar factor: `out_dim` is dropped from the factor's
  parameters, and the assembly checks every component against it.
- A registry keyed by the function rather than a field on `AnalyticBasis`:
  bases are built by user code (`AnalyticBasis(local_basis=LocalBasis(...))`),
  which a new field would have had to change everywhere. The claim "a tensor
  product of these factors" is not trusted: the assembly checks it against
  the full local basis (values and physical gradients at the Gauss points of
  every cell of the axis lines, the corner cells and a few others) and the
  mesh (every cell an axis-aligned box, positively oriented, extents and
  corners separable per axis) before using the factors.
- `TensorFactor` is equal by value (function and parameters): it sits in the
  aux_data of the plan, and two schemes built alike must share their
  compiled programs.

## S7 options: polar disk x Fourier, frame E x Fourier (2026-10-30)

- Tests `test_gk_products_options.py`. (a) The disk in three isoparametric
  HB polar sectors (C^1 pole, S9) times the modes (0, 1, 2),
  `E_disk.kron(5)`: torus Poisson (R = 4 + x, the exact solution as datum),
  L2 3.2e-2 then 2.2e-3 on 2 / 4 cells per sector side (rate 3.87, the
  disk's own); gradient jumps across the sectors at random 3D points
  2.1e-15; prolongation 5.8e-16; MG-CG V(2,2) damped Jacobi 15 / 18 on 2 / 3
  levels; Schwarz one level / GDSW 22 / 25. Factorised and cell-by-cell
  patch residuals agree to 5e-16.
- (b) The masterless frame E of S5 (warped 2 x 2 mesh, random scalings)
  times the modes: the container builds the left inverse of the product;
  the solution equals the generic builder's E on the same space to 1.3e-13
  and the gradient jump is 3.9e-15; Schwarz-CG 14 (one level) and 16
  (GDSW) iterations, the direct solution to 1e-8.
- `TensorDofMap.dirichlet_values`: a modal DOF has no point value, so a
  non-zero datum was taken at the section node with phi = 0 (right for
  homogeneous data only: the disk torus stalled at 3e-2, mode 0 correct,
  the others wrong). It now writes the datum's L2 projection on the factor
  functions per cell, read by the section's own linear forms
  (`_ProjectedDatum`, a pytree with a stable method so the section's cached
  datum trace serves every mode). The HB vertex positions may be traced
  (`_CellGeometry` section space inside a solve).
- GDSW through a masterless E: `constant_mode` read the frame's left inverse,
  whose weights are traced inside a solve; the constant is read off the
  gather rows (point rows of weight 1, frame vectors zero).
- Torch: gradient jump and prolongation pass; the solves, MG and Schwarz
  tests are skipped on torch: functorch cannot vmap the element matrices
  over patch field maps with batched knots (`searchsorted` with batched
  boundaries, replaced by a count of the interior knots in
  `FieldPatchMapping`, then "wrapper == nullptr" in the nested transforms).
  The annulus products of S7 (B-spline sections) are unaffected.

## FE product sequence: section x periodic factor (`derham_sequence.py`, `moment_projection.py`, `periodic_factor.py`, `mode_operator.py`, `product_derham.py`, 2026-11-24)

For the linear MHD (plasma `docs/linear_mhd_derham_plan.md`, G1, G3 to G6). What exists was read
first; why each piece is new:

- `derham_space`: the test files each rebuilt the four members by hand (`AnalyticBasis` +
  `LocalBasis` + layout). One factory; the basis declares `derham_kind` / `derham_order`
  (static), which the moments read. The last member is the density-mapped `DQ_k`
  (`local_l2_piola_basis`): the composed one is refused by `local_discrete_derivative` on
  curved cells.
- `moment_projection.interpolate`: `VariablesVectorElement.project` is the L2 projection, which
  does not commute. The DOFs are the element's own moments (`rt_moments`, `nedelec_moments`: the
  former `_rt_dof_rows` / `_nedelec_dof_rows` without the monomials, which
  `_vector_coefficients` still applies to its span). The H1 member uses end values and
  moments of degree below `k` on each axis (nodal interpolation does not commute for
  `k >= 1`). All functionals are tensor products of 1D rows on the points `(0, 1, Gauss)`.
- `product_projection`: `u_h x B0` has no unique trace on an interior face (only `u . n` is
  continuous in H(div)), so the functionals of the cells around a shared entity disagree; they are
  averaged (`rule="average"`: sparse, exact transpose). `rule="l2"` is the consistent projection,
  dense: the oracle of small cases.
- The evaluation of a weight happens in its cell (`CellContext`): an FE flux is read one-sided on
  the cell, with no point location.
- `PeriodicFactor`: `FactorFrequencies` (schwarz/frequencies.py) reads a `TensorBasis` with one
  scalar nodal factor and symmetric 1D matrices (`circulant_symbols` too); here two members
  (`S -d-> D`), a derivative and a mixed mass. The symbols are complex `m x m` blocks, stored as
  real `2m x 2m` ones on `(Re, Im)` pairs (cos / sin couple through `d`). `FourierFactor` (`m = 1`)
  and `LagrangeDGFactor` (`m = k + 1`, one block per Bloch phase).
- `ModeOperator`: `sum_t A_t x B_t(mode)`, 2D matrices once and a small block per mode, the flat
  numbering of a multi-space scheme whose spaces hold `2m` fields, so `carrier(kind)` hands that
  scheme to the Schwarz rules, the smoothers and the transfers: they read its structure, the
  operator comes apart as a matrix.
- Orientation: `(x, y, phi)` right-handed, `e_phi = e_x x e_y`. A torus is `(R, Z, phi)` in that
  orientation (the usual `(R, phi, Z)` mirrored). The 2D member `Turn N_k` is exactly in `RT_k`
  (minus the identity on the DOFs), found by a product projection and pruned.

Two small fixes on the way: `transfer_between` did `children_of or ...` on an array for a
multi-space scheme; `NestedVectorElementTransfer` also serves the density-mapped DQ (a nodal
interpolation of it is wrong: the map multiplies the nodal value by `1 / |det J|`).

### The named derivative (2026-11-24)

`local_discrete_derivative` tries every candidate and keeps the smallest residual. In 2D a vector
source and a scalar target have two, div and curl, and on rectangles at `k = 0` both fit: the curl of
`RT_0` is exactly zero, so the zero matrix won and was returned as the divergence, silently (found by
a wave test: no fast wave). `operator=` names the one wanted; the product sequence always does.
Also: `schwarz/patches._cell_graph` read `scheme.variables` before testing for several spaces, so
`Subdomains` refused a multi-space scheme.
