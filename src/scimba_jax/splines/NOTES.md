# splines: design notes

Docstrings say what the code does; this file says why. The mathematics is in
`doc_math/01_splines_core.html`.

## Why one package, and why at the top level (2026-11-13)

- Before: knot vectors in four places (`mapping/bsplines.py`,
  `basis/analytic_bases.py`, `basis/spline_1d.py`, `basis/spline_patch.py`),
  Greville in four (`bsplines`, `bspline_gluing._greville`, `spline_1d`,
  `interpolation_approximation_spaces`, plus `dof_map`), Bernstein in six
  (`analytic_bases` x2, `hermite_bezier` x2, `cell_maps` x2, `field_mapping`),
  knot insertion in three (Boehm, Oslo, scipy). A newcomer could not tell which one to call.
- The users sit in `mapping`, `linear_approximation` (basis, meshes,
  transfer) and `nonlinear_approximation`. `mapping` must not
  import `linear_approximation` and the reverse is already true, so the shared
  layer goes below both: `scimba_jax/splines`, importing only `scimba`,
  `numpy`, `scipy` and `utils.padded_batch`. `utils/` was the other candidate;
  it holds generic helpers, and a numerical topic with its own doc_math
  reads better as its own package.
- One file per concept (`knots`, `bernstein`, `evaluation`, `extraction`,
  `insertion`, `projections`, `cardinal`), the package `__init__` re-exports
  the public API. Object-specific code stayed where it was: curves and
  surfaces (`mapping/bsplines.py`), surface gluing, per-axis patch glue
  (`basis/spline_patch.py`), Hermite-Bezier coefficients and the cubic
  Bezier-net-to-jets map, the `det J` positivity certificate (`cell_maps.py`).
- Old public names are re-exports (`mapping.bsplines.open_knots` & co,
  `analytic_bases.bspline_knots/n_functions/first_index`, the whole
  `basis/spline_1d.py`, `transfer.spline.bspline_prolong_1d`,
  `bspline_interpolation_1d`). Private copies were removed and their callers
  (tensor factors, field mappings, tests, plasma `fill_cells`/`fill_gmsh`)
  import the core names.
- `scipy.interpolate` and `scipy.sparse.linalg` are imported inside the
  functions: `analytic_bases` imports the package at load time and those two
  modules were not loaded by `import scimba_jax...analytic_bases` before.

## Bit-identity of the move

- Rule: every existing path gives the same bits. Checked by dumping 3283
  arrays (knots, rows, matrices, local bases on uniform and graded meshes,
  tensor factors, HB tables, shapes) before and after, on JAX and on torch:
  0 differ (scratchpad `rat/dump.py`, `rat/compare.py`).
- `bernstein_rows` keeps two arithmetics. A scalar `t` is evaluated with numpy
  scalars (`t ** k` is the C `pow`), an array with numpy's array power. They
  differ in the last bit for degrees 2, 3, 5-10, 12-14 (measured on 600
  points). The cached extraction rows (`uniform_bezier_rows`,
  `bernstein_inverse`) were built from the scalar form and the cell maps from
  the array form, so both are kept and the dispatch is on `np.ndim(t)`.
- The traced `bernstein` (repeated products, no `x ** k` under `vmap`) and the
  Hermite-Bezier Bernstein were the same operations: HB now calls
  `bernstein_terms`, same graph, same bits.
- Greville: the sliding-window mean and the three loop copies agree bit for
  bit (random knots, p = 1..12, 2400 vectors): one implementation.
- `0.5 * (1 - cos)` (cell maps) and `(1 - cos) / 2` (extraction) are the same
  bits (exact scaling by a power of two): one `chebyshev_points`.

## Kept although redundant: `bspline_prolong_1d`

- The uniform `SplineTransfer` prolongation inserts the fine knots rounded to
  12 digits with `scipy.interpolate.insert`, one column at a time. Compared
  with the Oslo matrix (`knot_insertion_matrix`) on the same refinement
  (coarse knots snapped to the fine ones): equal to 1e-12, not bit-equal (368
  of 441 cases, p <= 6, refine 2-4). The rounding is the error. Kept in
  `insertion.py` so the transfers do not move; switching to Oslo is one line
  (exact, sparse) and waits for the user's go.

## Traced knots (`cox_de_boor_rows`, `cell_rows`, `knot_pattern`)

- The P3 prototype (scratchpad `p3/coxdeboor.py`), now in `evaluation.py`.
  The integers of a knot vector (break index of each knot, span of each cell)
  depend only on `(n_cells, p, r)` and are host constants; the break values
  can be traced. Equal to the host rows `axis_rows(...)[cell] @ bernstein(s)`
  to 1e-13 (p = 1, 2, 3, 5; B, D and B-density; with caps), and one compiled
  program serves two patches of different breaks (`test_splines_core.py`).
- Wired 2026-11-14 (P3 item 6): `ReparametrisedMapping.breaks` are dynamic
  leaves, and the spline bases (`analytic_bases._bspline_scalar_from_reference`)
  and the tensor factors of the sum factorisation (`tensor_factors._bspline_factor`)
  evaluate a reparametrised patch by `cell_rows` on the leaves, every axis
  (a uniform axis of a reparametrised patch included: 1e-15 off the cached
  uniform rows, a patch without breaks is untouched). The host rows
  (`axis_rows`) stay for the host readers and for the cell family's
  per-cell data (`BSplineDerhamCells`, `basis/notes/splines_de_rham.md`).

## The Lagrange core next door (`scimba_jax/lagrange.py`, 2026-11-18, audit batch G)

- Same reason as this package: the equispaced Lagrange functions were written
  eleven times (basis tables, quad mapping product, Q2 hand expansion, mesh
  refinement matrix, nested and tensor transfers, `polyfit` corner jets,
  inverse Vandermonde in the field mappings, hand Q1/trilinear weights, node
  grids). One module, a sibling of `splines/` (same layer: imports only
  `scimba` and numpy), so that `mapping` can use it without importing
  `linear_approximation`.
- One node family. No Gauss-Lobatto or Chebyshev Lagrange family exists in
  the code (Gauss-Lobatto is a quadrature, `quad/gauss_quad.py`), so no
  `family=` argument was added.
- Two value formulas are kept on purpose: the three traced forms (moved
  unchanged, `analytic_bases` re-exports `LAGRANGE_1D_FORMS`,
  `_lagrange_table`, `default_lagrange_form`) and the masked quotient
  `node_values` / host `rows`, which was the formula of the quad mapping and
  of the mesh refinement: both stay bit-identical. The nested and tensor
  transfers used a product of ratios and moved onto `rows` (<= 2.7e-15).
- `rows` is exact at the nodes (0 and 1 bit for bit), which `polyfit` was
  not (1.3e-9 off at p = 6 in `lagrange_corner_jets`). Derivatives use Horner
  on the differentiated monomials (`horner`, also used by `field_mapping`).
- Integer node grids that divide by the order (`range(p+1)/p`) were NOT
  replaced by `lattice` (= `linspace` points): `j/p` and `j*(1/p)` differ in
  the last bit for p = 5, 6, 7, 9..12; `nested.child_interpolation_matrices`
  keeps `multi_indices(p, d) / p`.
- Cached tables (`nodes`, `lattice`, `multi_indices`) are read-only arrays:
  an lru-cached numpy array edited in place by one caller would corrupt all
  others silently.

## Gauss points on breaks (`gauss_on_breaks`, 2026-11-28)

- One rule for "n Gauss-Legendre points per span": `projections.gauss_on_breaks`.
  It replaced `analysis_suitable._gauss`, `spline_auxiliary_space._gauss_on_breaks`
  (also read by `spline_hodge`) and the inline copy of `gram_matrix`. The three
  wrote `0.5 (b - a) g + 0.5 (a + b)` with the two terms in either order: the
  same bits (checked on 2000 random break vectors, n = 1..11).
- Not moved: `continuity._gauss_on_cells` (points only, written
  `a + (b - a) (g + 1) / 2`, which rounds differently) and the unit-interval
  rules `0.5 (x + 1), 0.5 w` of the quadrature, cell-map, ROM and moment code.
