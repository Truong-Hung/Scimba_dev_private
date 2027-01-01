# Factorisation audit of `linear_approximation` (2026-11-18)

Read-only audit. No source file was modified. Goal: fewer lines of code in
the approximation spaces and solvers of `src/scimba_jax/linear_approximation`,
under the rules of the root CLAUDE.md (performance rules 1-10, "interfaces le
plus proches possible", "écrire avec scimba", "tout se batche").

Method: `wc -l` per file and folder; an AST scan of every `def`/`class` with a
word-boundary count of its name over `src/`, `tests/`, `examples/`,
`benchmarks/` (string literals included, so `getattr` uses are caught); then a
second grep of every removal candidate over the sibling repositories
(`scimba-plasma-dev`, `scimba-climate-dev`, `scimba-waves-dev`,
`scimba-waves-fwi`), which import scimba and changed several verdicts (see
"Corrections" below). Duplicates were compared by reading the line ranges
cited.

## 0. Current size

| folder | lines |
|---|---|
| `linear_approximation/` (all `.py`) | **95 327** |
| basis/ | 18 398 |
| galerkin/ (fem 14 700, dg 5 602, top 5 716 + enriched 440) | 26 458 |
| solvers/ (top 14 271, schwarz/ 10 310) | 24 581 |
| transfer/ | 5 197 |
| variables/ | 4 353 |
| in-scope subtotal (basis, galerkin, solvers, transfer, variables) | **78 987** |
| meshes/ (out of scope, cited) | 10 520 |

Largest files: `fem/sum_factorisation.py` 3 325, `basis/continuity.py` 2 820,
`basis/dof_map.py` 2 807, `dg/elliptic_dg_scheme.py` 2 589,
`fem/conforming_block_fe_scheme.py` 2 569, `schwarz/schwarz.py` 2 500,
`fem/fast_assembly.py` 2 452, `fem/elliptic_fe_scheme.py` 2 360,
`solvers/preconditioners.py` 2 273, `solvers/smoothers.py` 2 271.

About one third of the large modules is docstrings (`dof_map` 915/2 807,
`continuity` 829/2 820, `sum_factorisation` 846 docstring + 507 blank /3 325,
`analytic_bases` 681/1 816). **Splitting any of them saves zero lines** (it
adds imports); only the merges and deletions below remove code.

### In-flight files (other agents editing now; audited, not to be touched first)

`basis/spline_multipatch.py`, `galerkin/block_structured_scheme.py`,
`galerkin/fem/conforming_block_fe_scheme.py`,
`galerkin/fem/elliptic_fe_scheme_mono_space.py`,
`galerkin/fem/conforming_multi_space_scheme.py` (new, uncommitted),
`solvers/schur.py`, plus tests.

### Corrections found by grepping the sibling repositories

These looked dead from scimba alone and are **not**:

| name | used by |
|---|---|
| `TimeDiscreteFEschemeMultiSpace` (`fem/time_discrete_fe_scheme.py:1008-1084`) | `scimba-climate-dev/.../discretisations/continuous.py:42,411` |
| `RelinearisedShiftedLaplacian` (`solvers/helmholtz.py:215-249`) | `scimba-waves-fwi/src/scimba_waves_jax/inverse/acoustic.py`, its test |
| `smoothers.line_patches` (1581-1598) | `scimba-waves-fwi` (fwi_camembert, fwi_layers, test_fwi) |
| `SchwarzSmoother` alias (`schwarz/schwarz.py:2454-2500`) | plasma `flux_aligned_mesh/unstructured.py`, plasma tests/examples, waves-fwi |
| `schwarz/modes.py` + `schwarz/frequencies.py` (`FrequencyMG`, `mode_jacobi`) | plasma `examples/anisotropic_diffusion/3d_anisotropic_diffusion_tokamak_jet_aligned.py` |
| `HermiteCells.from_bezier` (`basis/hermite_bezier_cells.py:163-187`) | plasma `hb_cells.py:46` |
| `vertex_extraction.py` (HB frame path) | plasma `scimba_container.py`, `flux_aligned_fem.py` |
| cell-family machinery (`meshes/cell_family.py`, `continuity._cell_key/_cell_basis_jets` 429-463, `fast_assembly` family batch) | live: spline de Rham multipatch `BSplineDerhamCells`/`BSplineL2Cells` (`analytic_bases.py:821-978`), `_register_family` (`fast_assembly.py:2371`), `sum_factorisation.py:1093-1107`, `error_analysis.py:142` |

`notes/splines_generalized_blocks_plan.md` section 4 ("What becomes obsolete")
is stale: its own status line (2026-11-17) says it is superseded in part by
the spline de Rham plan, and the cell-list path (`spline_blocks.py`,
`SplineCellMesh`, `FluxCellSpace`) was never written. Nothing in its scimba
list can be deleted today; the plasma piece path (about -2 040 plasma lines)
is outside this repository.

---

## 1. PRIORITY: one Lagrange core, as `scimba_jax.splines` is for B-splines

### 1.1 Every implementation found in `src/` (whole tree)

| # | where | what | lines | form |
|---|---|---|---|---|
| L0 | `basis/analytic_bases.py:206-336` | `_lagrange_monomial_coeffs`, `_lagrange_nodes_weights` (+ `_tuple` twins), `_lagrange_1d_axpy/_dot/_product`, `LAGRANGE_1D_FORMS`, `_lagrange_table` (tensor, jit), `default_lagrange_form` | ~130 | the reference: equispaced nodes on [0,1], three evaluation forms, no powers |
| L1 | `mapping/quad_mappings.py:189-195` | `_equispaced_nodes(order)` (jnp, cached) | 7 | nodes |
| L2 | `mapping/quad_mappings.py:487-495` | `LagrangeQuadMapping._lagrange_1d` | 9 | product with `where(eye)` masks |
| L3 | `mapping/quad_mappings.py:420-425` | `QuadMapping9._lagrange3` | 6 | hand-expanded quadratic, GMSH 9-node order |
| L4 | `mapping/mesh_hierarchy.py:38-46` | `_lagrange_matrix(t, order)` | 9 | numpy, same `where(eye)` product as L2 |
| L5 | `transfer/nested.py:22-30` | `_lagrange_1d(order, x)` | 9 | numpy double loop |
| L6 | `transfer/tensor.py:47-60` (inside `lagrange_prolong_1d`) | inline double loop | 11 | numpy, "repeated products, not powers" |
| L7 | `transfer/hermite_bezier_cells.py:148-177` | `lagrange_corner_jets`: values and slopes at 0,1 by `polyfit` | ~12 of 30 | numpy polyfit (least squares, conditioning grows with order) |
| L8 | `mapping/field_mapping.py:73-77` | `"lagrange"` branch of `_local_polynomials`: `inv(vander)` | 5 | numpy, inverse Vandermonde |
| L9 | `mapping/macro_mesh.py:150-156`, `mapping/hex_macro_mesh.py:167-173` | `_bilinear_weights`, `_trilinear_weights`: Q1 at the Q_p nodes | 7 + 7 | Q1 Lagrange written by hand |
| L10 | tensor node lattices: `hex_macro_mesh.py:170-171, 391-392`, `analysis_suitable.py:1117-1118`, `transfer/nested.py:52, 273`, `basis/dof_map.py:175, 231, 520`, `hermite_bezier.py:483, 513, 990, 1130`, `meshes/tensor_mesh.py:169` | `itertools.product(linspace(0,1,p+1), ...)` or of `range(p+1)` | 1-3 each | node grids, tensor order first axis slowest |
| L11 | `galerkin/fem/conforming_multi_space_scheme.py:689-723` (IN FLIGHT), `galerkin/fem/periodic_homogenisation.py:104-116` | hand-built `AnalyticBasis(local_basis=lambda: local_lagrange_basis(...), local_basis_by_logical=lambda: ...)` | 35 + 13 | space factory, with a closure cache in the first one only |

Not duplicates (they already call L0): `unstructured_mesh._reference_lagrange`
(1189-1195), `tensor_factors._lagrange_factor` (46-58, sum factorisation),
DG (`local_lagrange_basis` through `enriched_basis.py:42`), the interpolation
spaces (`interpolation_approximation_spaces.py:755`, reads FE spaces), gmsh high-order input (`gmsh_io.py:242-246` only
reorders nodes into `MacroMesh.from_lagrange`). Gauss-Lobatto lives once
(`quad/gauss_quad.py:17-45`), Legendre once (`analytic_bases._shifted_legendre`
1187, RT bubbles). `transfer/sparse._barycentric` (466) is simplex P1
barycentric coordinates, a different object. No `scimba_torch` copy.

Bernstein / Bezier: already centralised in `scimba_jax/splines/bernstein.py`
(`bernstein_terms`, `bernstein_rows`, `bernstein_to_monomial`,
`degree_elevation_matrix`, `de_casteljau_halves`); `hermite_bezier.py:47`,
`cell_maps.py:33`, `field_mapping.py:36`, `tensor_factors.py` all import it.
One small duplicate: `hermite_bezier_cells._child_rows` (265-272) is the
`n = 1` case of `transfer/hermite_bezier.hermite_bezier_child_values` (26-47),
about -10.

Generic "monomial table + derivative of order q + Horner" exists twice:
`field_mapping._local_polynomials` + `_horner` (60-99) for HB, Lagrange and
Bernstein, and `analytic_bases._lagrange_monomial_coeffs` + `_lagrange_1d_axpy`
for Lagrange values only. There is no shared "derivative of order k" function
for Lagrange; scheme code gets derivatives by autodiff of L0, transfers by
`polyfit` (L7).

### 1.2 Proposed core: `scimba_jax/lagrange.py` (one module, next to `splines/`)

Moved from L0 (net 0): `nodes(order)` (equispaced; one `family=` argument
only if a Lobatto family is ever needed, none exists today),
`barycentric_weights(order)`, `monomial_coefficients(order)` (and the cached
Python-float tuples, torch.compile constants), the three forms `values(t,
order, form)`, `tensor_table(y, order, dim, out_dim, form)` (`_lagrange_table`,
jit at module level, rule 2).
New (about +25): `derivatives(t, order, k)` (polyder of the monomial table,
Horner, products only), `rows(order, t, k=0)` numpy twin for host-side
set-up (like `splines.bernstein_rows`), `lattice(order, dim)` (tensor node
grid, first axis slowest).
`analytic_bases.py` keeps `local_lagrange_basis(_by_logical)` and re-imports
the private names it exports today (tests import `_lagrange_table`,
`LAGRANGE_1D_FORMS`).

Redirect, with saving per site:

| site | replace by | net |
|---|---|---|
| L1 + L2 (quad_mappings) | `lagrange.nodes` + `lagrange.values(t, p, "product")` | -12 |
| L3 `QuadMapping9._lagrange3` | `lagrange.values(t, 2, "axpy")` (keep the GMSH permutation) | -4 |
| L4 `mesh_hierarchy._lagrange_matrix` | `lagrange.rows(order, t)` | -8 |
| L5 `nested._lagrange_1d` | `lagrange.rows` | -8 |
| L6 `tensor.lagrange_prolong_1d` inner loop | one `lagrange.rows` call per fine node batch | -9 |
| L7 `lagrange_corner_jets` | `lagrange.rows(order, [0,1], k)` for k = 0, 1 | -8 (and removes `polyfit`) |
| L8 field_mapping branch | `lagrange.monomial_coefficients` | -3 |
| L9 bilinear/trilinear weights | `lagrange.rows(1, lattice(order, d))` tensor | -8 |
| L10 lattices (8 sites) | `lagrange.lattice` | -8 |
| L11 two src space factories | `lagrange_space(mesh, order, out_dim, dof_map=LagrangeDofMap)` with the closure cache of `conforming_multi_space_scheme._LAGRANGE` (closures in the treedef must be shared so patches group) | -25 in src |
| core additions | | +25 |
| **net in src** | | **about -70** |

The larger lever is outside `src/`: the same hand-built
`AnalyticBasis(local_basis=lambda y, i, m: local_lagrange_basis(...),
local_basis_by_logical=lambda ...)` block appears at **229 sites in 157
files** (tests 127 sites / 85 files, examples 88 / 64, benchmarks 10 / 8),
8-12 lines each. A public `lagrange_space` (or `lagrange_basis`) factory saves
about **-900 lines in tests/examples/benchmarks**, and gives every caller the
shared closures (fewer treedefs, fewer compilations when several spaces of the
same order coexist). This is also rule 1 ("écrire avec scimba").

Numerical-equivalence risks:
- Node family and ordering are identical everywhere (equispaced on [0,1],
  tensor order first axis slowest, `itertools.product`): no reordering, except
  L3 (GMSH 9-node order) and L9 (corner order), which keep their own
  permutation.
- Bit-identity: L2/L4 use `prod(where(eye, 1, t - x_m)) / prod(...)` and L5/L6
  `prod((t - x_m)/(x_j - x_m))`; the core "product" form multiplies by the
  barycentric weight. Same polynomial, different rounding (1e-16 level). The
  mapping node coordinates change in the last bit, so mesh tests compare
  `allclose`, not `array_equal`. `quad_mappings.py` comments that 2D keeps "the
  very jaxpr" of the former code: the jaxpr changes, compile count should not
  (one program per order, measure with the guard tests).
- `LagrangeQuadMapping._nodes1d` is a pytree child on purpose (mapping
  NOTES): keep the attribute and pass it to the core, or the treedef changes.
- L7: replacing `polyfit` changes values at 1e-14 for p >= 4 (polyfit is a
  least-squares solve); this is an accuracy gain, still not bit-identical for
  the HB-from-Lagrange coarse level (`LagrangeToHermiteCellTransfer`).
- No exponent under `vmap` (CLAUDE.md "Jamais d'exposant sous vmap"): the core
  must keep the repeated-product forms; `derivatives` must use Horner as
  `field_mapping._horner` does, never `t ** p`. `bernstein.py:84` uses `t**k`
  in its numpy host version only, fine.
- Torch backend: `default_lagrange_form` is per device and per backend
  (BACKEND DIFFERENCE comment, `analytic_bases.py:340`); move it unchanged.

Tests: `test_lagrange_basis.py`, `test_periodic_lagrange_factor.py`,
`test_transfer_nested.py`, `test_transfer_tensor.py`,
`test_hermite_bezier_cells.py` (Lagrange-to-HB level), `test_cell_maps.py`,
`tests/test_jax/mapping/test_quad_mappings.py`, `test_mesh_hierarchy.py`,
`test_macro_mesh.py`, `test_curved_hex_macro_mesh.py`, `test_field_mapping.py`,
`test_sum_factorisation*.py` (tensor factor), `test_perf_regression.py`
(compile counts).

---

## 2. Ranked proposals

Net lines are conservative. "Flight" = touches an in-flight file.
Risk keys: **B** behaviour, **P** perf, **C** compile count, **I** bit-identity.

| # | proposal | files : lines | net | risk | flight | covering tests |
|---|---|---|---|---|---|---|
| 1 | Delete `RandomizedNystromPreconditioner`, `ChebyshevPreconditioner`, `MultiSpaceBlockJacobiPreconditioner` (no caller in 5 repos; only re-exported by the compat shim) and their shim lines | `solvers/preconditioners.py:712-1137`, `galerkin/dg/preconditioner.py:10-12,19-21` | **-432** | none; update krylov notes "Randomized Nystrom and Chebyshev" | no | `test_block_jacobi_container`, `test_block_gauss_seidel_preconditioner`, `test_krylov_solvers` |
| 2 | Shared base for `VariablesFE` / `VariablesDG`: identical methods `critical_points` (FE 370-412 = DG 392-434), `local_expansion_by_logical_pure`, `local_evaluate(_pure)`, `evaluate(_quad)`, `projector`, `test_basis`, `basis`, `mesh`, `variable_type`, `_classical_*`, `_local_postprocessing_*`; near-identical `_apply_op`, `cell_coefficients`, `project(_jit)`, `n_iter` | `variables/variables_fe.py`, `variables/variables_dg.py` | **-250** | low: no new leaves, same treedef and `concrete_jit` keys; re-run variables compile guards. 38 sibling files use `VariablesFE`, keep the public API | no | `test_variables_fe(_projection)`, `test_variables_dg_projection`, `test_critical_points`, `test_projection_from_table` |
| 3 | Dead basis code: `plane_wave_basis` + `_plane_wave_directions`, `_rt_span`, `_rt_coefficients`, `spline_patch.greville_axis` (superseded by `greville_logical` 262-296), `PatchSpace.point_map`; `basis/spline_1d.py` (42-line re-export of `scimba_jax.splines`, repoint `test_spline_1d.py:15`) | `analytic_bases.py:1658-1688, 1771-1816, 1218-1220, 1342-1344`; `spline_patch.py:236-259`; `continuity.py:132-142`; `spline_1d.py` | **-164** | none | no | `test_rt_basis`, `test_rt_reference_element`, `test_spline_derham_patch`, `tests/test_jax/splines/*` |
| 4 | `SplineTransfer` is `SplineDerhamTransfer(kind="h1")` on uniform knots: delete `transfer/spline.py`, drop the branch `hierarchy.py:951-953`, shrink 895-907, repoint `bspline_prolong_1d` export to `splines/insertion.py:206` | `transfer/spline.py` (166), `transfer/hierarchy.py:891-953`, `transfer/__init__.py:36` | **-150** | I: 1D matrices from `knot_insertion_matrix` instead of `bspline_prolong_1d`, check 1e-15; aux_data `coarse_shape` -> `coarse_shapes`; C unchanged expected | no | `test_transfer_spline` (asserts the class at 139, 233), `test_spline_derham_complex:163-167`, `test_spline_derham_patch` |
| 5 | Dead Galerkin code, six `galerkin_blocks` (token appears nowhere else, strings included, in 5 repos) | `fem/elliptic_fe_scheme.py:1712-1733`, `dg/elliptic_dg_scheme.py:2399-2420`, `dg/elliptic_dg_scheme_mono_space.py:398-418` (now); `block_structured_scheme.py:594-615`, `fe_mono:735-756`, `conforming_block_fe_scheme.py:2300-2321` (later) | **-131** (-62 now) | none; update `fem/doc_math/02_element_matrices.html:223`, `galerkin/notes/schemes_and_modules.md:170` | 3 of 6 | `test_multigrid*`, `test_multigrid_block_linearization`, `test_block_structured_block_linearization` |
| 6 | Other dead Galerkin/variables code: `local_fields` (FE 760-766, DG 1015-1021), `assembly_local_volume_terms` (dg_mono 209-219; fe_mono 279-291 flight), `_interior_face_geometry`/`_volume_rows` (dg_mono 309-325), `_equation_of_space` (FE 570-572), `LaxFriedrichsFlux` (`dg/flux.py:984-1001`), `group_tensor_layout` (`sum_factorisation.py:579-596`), `VariablesDG.forget_mass` (730-737), three `_local_evaluate_quad` (FE 846-851, DG 1139-1145, VE 550-555), `mass="dense"` shim (`variables_fe.py:214-219`, one test); in flight: `_face_group_blocks` (`block_structured_scheme.py:868-882`), `_bnd_names` (fe_mono 157-160) | as listed | **-134** (-100 now) | none (`assembly_local_interior_flux_term` is NOT dead: `test_dg_local_terms.py:78`) | partly | `test_dg_local_terms`, `test_scheme_subclass_hooks`, `test_variables_*`, `test_fe_consistent_mass` |
| 7 | Unused Schwarz block rules: `interface_patches` (1408-1444), `vanka_patches` (1445-1486; reword the `vanka_star_patches` error text), `vertex_patches` (1623-1650). **Keep** `line_patches` (waves-fwi). | `solvers/smoothers.py` | **-107** | none | no | `test_smoothers`, `test_multigrid_precision` |
| 8 | `BlockGaussSeidelSmoother` as a ~30-line `PreconditionerSmoother` around `BlockGaussSeidelPreconditioner`, as `BlockJacobiSmoother` (1340-1374) does; its `_sweeps` (1302-1313) equals `block_gauss_seidel_sweeps` (`preconditioners.py:1169-1181`) line for line | `solvers/smoothers.py:1176-1313` | **-105** | B low: identical iterates expected; cache keys by hash/identity change | no | `test_block_gauss_seidel_preconditioner`, `test_multigrid_dg`, `test_multigrid_refresh`, `test_symmetric_vcycle`, `test_block_jacobi_container` |
| 9 | `BSplineDofMap` as the one-component `BSplineDerhamDofMap`: `build` 504-532 vs 781-830, `boundary_dofs` 546-574 vs 832-877, `boundary_dof_positions` 576-602 vs 879-926; keep the Dirichlet trace solver 604-708 | `basis/dof_map.py` | **-80** | low: host numpy, same tables expected (assert `array_equal`) | no | `test_bspline_basis`, `test_bspline_derham`, `test_dirichlet_trace_mono_patch`, `test_spline_derham_patch`, `test_sum_factorisation*` |
| 10 | Lagrange core module (section 1) | see 1.2 | **-70 src**, about **-900 tests/examples** | I (1e-16), C to measure | one site (L11) | see 1.2 |
| 11 | Mono-space property re-declarations that duplicate `OneSpaceAccess` (`scheme_api.py:27-91`): dg_mono 86-145 now, fe_mono 106-155 later; four identical guarded fast-diagonalisation wrappers fe_mono 519-617 as one factory (keep the `type(...).coo_from_blocks is own` guard) | `dg/elliptic_dg_scheme_mono_space.py`, `fem/elliptic_fe_scheme_mono_space.py` | **-145** (-50 now) | low; trace-time only | fe part | `test_scheme_subclass_hooks`, `test_fast_assembly*`, `test_multigrid_vector_element`, `test_dg_local_terms` |
| 12 | Containers: `solve_linear` copied three times (`block_structured_scheme.py:1402-1422`, `conforming_block_fe_scheme.py:2548-2569`, `conforming_multi_space_scheme.py:620-646` + `solve` 596-618) as a base `gather_global()` + class attribute for the default Krylov method; shared set-up of `_face_group_rows` (760-848) / `_face_group_blocks_and_rows` (885-1000); residual skeleton `_assembly_scheme_pure` (708-757) vs `element_matrices_and_residual` (1023-1086); conforming `_assembly_scheme_pure` (2025-2062) vs `_group_blocks_and_residual` (2122-2160) through a `patch_fn` | in-flight containers | **-145** | P: share set-up only, do not compute the residual through the vjp blocks path (slower); C: residual path has `chunk=None` today | all | `test_block_structured_scheme`, `test_conforming_block_fe_scheme`, `test_conforming_multi_space_scheme`, `test_sum_factorisation_containers`, `test_pre_computation_containers`, `test_nonlocal_boundary_containers`, `test_perf_regression` |
| 13 | One de Rham kind table (`h1/hcurl/hdiv/l2` -> reduced axes) replacing `derham._spline_flags` (246-257), `analytic_bases._reduced_axes` (589-592) + parts of `bspline_derham_spaces` (595-639) and `bspline_l2_degrees` (793-818), `transfer/spline_derham.member_components` (85-98) and branches of `spline_member` (55-80), `BSplineDerhamDofMap._axis` (753-766); `spline_multipatch._local_basis` (154-174); identical `spline_derham._axis_breaks` (101-106) and `spline_multipatch._patch_breaks` (218-223) | basis, transfer | **-60** (-40 now) | low: host numpy | `spline_multipatch` part | `test_bspline_derham`, `test_spline_derham_complex/_patch/_multipatch`, `test_derham_3d` |
| 14 | Structured vs unstructured face/edge DOF maps: shared validation and interior block of `FaceDofMap.build` (1909-1975) / `UnstructuredFaceDofMap.build` (1382-1438), `EdgeDofMap` (2057-2140) / `UnstructuredEdgeDofMap` (1559-1660) `layout`. A full merge (-150) would give the structured edge map a signs array: P/C risk, not recommended | `basis/dof_map.py` | **-60** | low for the helper | no | `test_dof_map`, `test_rt_basis`, `test_nedelec_basis`, `test_vector_elements_3d(_unstructured)`, `test_multigrid_maxwell` |
| 15 | RT/Nedelec physical-point wrappers: `local_rt_basis`, `local_nedelec_basis` (1479-1532), `_vector_element_at_physical_point` (1446-1477) and the "inverse map then `_by_logical`" line repeated at `analytic_bases.py:400, 745, 1060, 1176, 1474, 1583`, `hermite_bezier.py:308`, `hermite_bezier_cells.py:867` as one module-level wrapper factory (functions are static keys and carry `.cell_family`, so wrappers must be module-level objects) | `basis/analytic_bases.py` and two HB files | **-60** | C if the wrapper objects are not stable | no | `test_rt_basis`, `test_nedelec_basis`, `test_vector_elements_3d*`, `test_bspline_basis` |
| 16 | Chebyshev recursion (3 copies: `smoothers.ChebyshevSmoother._recursion` 1133-1175, `schur.ChebyshevInverse.apply` 1072-1113, `spline_auxiliary_space.chebyshev_smoother_apply` 1022-1065) and power iteration (4: `smoothers._power_norm` 871-891, `spline_auxiliary_space._power_bound*` 993-1020 and `_slip_bounds` 939-958, `patch_fast_diagonalisation._damping` 745-773) as `chebyshev(...)` and `power_norm(...)` | solvers | **-60** | I: variants differ (scan vs Python loop, incremental vs recomputed residual, seeds, 20/30 iterations, `norm>0` guard), so keep per-caller options; C: jit wrappers | `schur.py` | `test_smoothers`, `test_spline_auxiliary_space`, `test_block_schur_spaces`, `test_navier_stokes_preconditioners`, `test_patch_fast_diagonalisation` |
| 17 | Transfers: `MultiSpaceTransfer.__init__` (137-171) / `PatchTransfer.__init__` (195-227) validation loop and identical `local_prolongation` (173-179, 229-235) into `BlockDiagonalTransfer` (-35); shared tensor-transfer core (per-axis `tensordot` `tensor.py:174-181` = `spline_derham.py:186-199`, ratio check 145-153 = 141-147, `_parent_and_slot` local prolongation 183-206 vs 241-287) (-30); `build_hierarchy_nested` (1212-1257) on the tail of `build_hierarchy_structured` (1108-1183) (-20, and the nested path gains `deferred_preparation`) | `transfer/patch.py`, `tensor.py`, `spline_derham.py`, `hierarchy.py` | **-85** | low; P change (gain) for nested | no | `test_transfer_patch`, `test_transfer_tensor`, `test_transfer_spline`, `test_multigrid_maxwell`, `test_unstructured_3d`, `test_schwarz_strips` |
| 18 | Patch rules `face_patches` (1375-1407) and `cell_patches` (1542-1580) on `schwarz/patches._cell_table/_cell_graph` (offsets block copied at `smoothers.py:1387, 1430, 1552`, `patches.py:234`) | `solvers/smoothers.py` | **-50** | B: block order changes multiplicative sweeps; `_cell_graph` adds interface faces on conforming containers | no | `test_multigrid_dg`, `test_multigrid_refresh`, `test_multigrid_precision`, `test_spline_derham_patch` |
| 19 | `schwarz/neumann.py`: `_cut_masses` (543-589) as the one-patch case of `_container_cut_masses` (162-245) | solvers/schwarz | **-40** | I: face-code order | no | `test_schwarz*`, `test_weighted_extraction_paths` |
| 20 | Small solver items: `krylov.linear_solve` (519-608) as a `{name: (fn, option, default)}` table (-25); `shifted._krylov` 470-479 = `_krylov_closure` 527-532 (-8); `modes.mode_jacobi`/`ModeJacobi` scatter (662-666 vs 776-781) (-5); in `schur.py`: `CellBlockJacobiInverse.apply` (940-951) = `CellBlockInverse.apply` (874-886), `_container_diagonal` (958-971) = `patch_fast_diagonalisation._diagonal` (614-622) (-25) | solvers | **-63** (-38 now) | low | schur part | `test_krylov_solvers`, `test_shifted*`, `test_schwarz_modes`, `test_composed_inverse` |
| 21 | `spline_multipatch.extraction_matrix` (491-514) duplicates `ExtractionOperator.matrix()` (`extraction.py:1345-1386`) for signed permutations | `basis/spline_multipatch.py` | **-22** | low | yes | `test_spline_derham_multipatch:37, 274` |
| 22 | HB child rows: `hermite_bezier_cells._child_rows` (265-272) = `n=1` case of `transfer/hermite_bezier.hermite_bezier_child_values` (26-47) | basis | **-10** | none | no | `test_hermite_bezier_cells`, `test_transfer_hermite_bezier*` |

### User decisions (feature removal or cross-repo API change)

| # | proposal | net | note |
|---|---|---|---|
| D1 | `ColouredGaussSeidel` + `coloured_gauss_seidel` (`preconditioners.py:2044-2187`) | -144 | only the "gs" row of `benchmarks/.../geometries_2d/benchmark_utils/geometries.py:184,1288`; notes (`krylov_and_preconditioners.md:876-903`) say sweeping pays in an MG smoother and not as a Krylov preconditioner |
| D2 | `anderson.py` (114) + `regularized.py` (120) | -234 | only `test_nonfinite_residual.py:12-13,36-37` |
| D3 | `HGenEOCoarse` (`schwarz/coarse.py:465-529`) | -65 | only `test_schwarz.py:759-764` |
| D4 | `UnstructuredVertexDofMap` (`dof_map.py:391-465`), k=1 case of `UnstructuredNodalDofMap` with another numbering | -75 | only `test_unstructured_3d.py` |
| D5 | test-only small APIs: `hermite_bezier_tensor_space` (39), `SplineDerhamProjections.from_breaks` (18), `continuity._match_points` (10), `bspline_l2_nb_basis` (3), `smoothers.cell_lines` (27), `DiagonalSmoother` (`smoothers.py:1314-1339`, use `DampedJacobiSmoother(diagonal=)`) (20), `schur.DiagonalInverse` (563-589, flight) (27) | -144 | tests rewritten |
| D6 | `SchwarzSmoother` alias (`schwarz.py:2454-2500`) + `smoothers.__getattr__` shim (2194-2217) | -71 | needs migrating 8 scimba tests, ~12 examples/benchmarks, plasma `unstructured.py` and waves-fwi |
| D7 | `jax.linear_transpose` for the spline interpolation transpose (`spline_auxiliary_space.py:700-733, 773-797`) | -50 | I, C and memory risk; profile first (rule 10) |
| D8 | Time-discrete stage unification (phase 2 of `notes/time_discrete_unification_plan.md`: FE `_RKStageWeakForm` 130-228, DG `GalerkinStage`, collocation `_RKStageResidual`) | -800 to -1 000 | high risk (bit-identity, Newton counts), multi-day; the plan's own estimate |

### Not to cut (checked)

- `schwarz/modes.py` + `frequencies.py` (1 866): plasma 3D tokamak example.
- `TimeDiscreteFEschemeMultiSpace` and helpers (`time_discrete_fe_scheme.py:230-330, 1008-1084`): climate.
- `TimeDiscreteFEschemeContainer` (1120-1309): 3 test files and the multi-space plan.
- `RelinearisedShiftedLaplacian`, `line_patches`: waves-fwi.
- Cell-family machinery and `vertex_extraction.py`: live (see corrections).
- `traced_continuity._ConstraintRows` (126-434) vs `continuity._interface_rows`
  (1159-1224): traced values vs host structure by design (rule 2); routing
  the concrete builder through it changes the SVD row choice (I).
- Single vs batched helpers in `continuity` (`_newton_on_side` 963-980 /
  `_batched_newton` 1303-1346, `_side_b_points` / `_batched_side_b`): rules 1
  and 10, compile counts.
- `ExtractionOperator.gather/gather_groups`, `scatter_add/_groups` (928-1110):
  hot path, ~30 lines of duplicated core kept on purpose.
- Mono-space schemes as such: already thin subclasses forwarding to the
  multi-space ones; the single-array API has callers in 15 src files, 6 test
  files and one example.
- `spline_auxiliary_space.py` H1/Hcurl/Hdiv: already parametric
  (`pullback_weights` 160, `_reduced_axes` 198); `smoother="jacobi"/"mass"`
  and `slip=False` "kept for comparison" are used by a benchmark.
- `tensor_assembly.py` (TensorBasis, section x Fourier) vs
  `sum_factorisation.py` (TensorLayout): two engines, merging is a rewrite.
- No per-kind H1/Hcurl/Hdiv/L2 branches exist in `fast_assembly`,
  `sum_factorisation`, `tensor_assembly` (grep: 0 hits).
- `schwarz/schwarz.py`: 1 552 of 2 500 lines are one class with 40 distinct
  methods; no internal copy-paste found.

---

## 3. Totals

| group | net lines |
|---|---|
| Ranked 1-22, startable now (no in-flight file) | about **-1 850** |
| Ranked 1-22, in-flight parts (after the other agents land) | about **-420** |
| **Ranked total, conservative** | **about -2 270** (2.4 % of 95 327; 2.9 % of the 78 987 in scope) |
| User decisions D1-D7 | up to -780 more |
| D8 time-discrete unification | -800 to -1 000 more, high risk |
| Outside `linear_approximation`: `lagrange_space` factory in tests/examples/benchmarks | about -900 |

The code base has little copy-paste left; most size is docstrings and
distinct features. The large wins are dead classes (items 1, 3, 5-7), the
FE/DG variables base (2), and space-specific transfers and DOF maps that are
special cases of the de Rham ones (4, 9, 13).

## 4. Execution order, in independent batches (one agent each)

Every batch: run its covering tests plus `tests/test_jax/test_perf_regression.py`;
compile counts equal before/after (rule 10); NOTES/doc_math updated in the same
batch; grep the sibling repos before deleting any public name.

Startable now (no in-flight file, pairwise disjoint files):

- **Batch A, solvers dead code** (items 1, 7; 20 without schur part): `preconditioners.py`, `galerkin/dg/preconditioner.py`, `smoothers.py` (patch rules only), `krylov.py`, `shifted.py`, `schwarz/modes.py`. About -570.
- **Batch B, smoother merges** (items 8, 18, after A in the same agent or sequentially, both in `smoothers.py`) + item 19 (`schwarz/neumann.py`). About -195.
- **Batch C, variables** (items 2, and the variables part of 6). `variables_fe.py`, `variables_dg.py`, `variables_vector_element.py`. About -280.
- **Batch D, galerkin dead code not in flight** (items 5 and 6 on `elliptic_fe_scheme.py`, `elliptic_dg_scheme.py`, `dg/elliptic_dg_scheme_mono_space.py`, `dg/flux.py`, `sum_factorisation.py`) + item 11 DG part. About -210.
- **Batch E, basis dead code and DOF maps** (items 3, 9, 14, 22): `analytic_bases.py` (dead parts), `spline_patch.py`, `continuity.py` (`point_map` only), `spline_1d.py`, `dof_map.py`, `hermite_bezier_cells.py`. About -315.
- **Batch F, transfers** (items 4, 17): `transfer/spline.py`, `spline_derham.py`, `tensor.py`, `patch.py`, `hierarchy.py`, `__init__.py`. About -235.
- **Batch G, Lagrange core** (item 10 minus L11 in `conforming_multi_space_scheme.py`): new `scimba_jax/lagrange.py`, `analytic_bases.py:206-336` (coordinate with E: E touches other ranges of the same file; run E first or give both to one agent), `mapping/*`, `transfer/nested.py`, `transfer/tensor.py` (coordinate with F), `transfer/hermite_bezier_cells.py`, `periodic_homogenisation.py`. Then a second pass on tests/examples with the `lagrange_space` factory (-900, test files may be in flight: check `git status` first).
- **Batch H, RT/Nedelec wrappers and de Rham table, non-flight part** (items 15, 13 without `spline_multipatch`): `analytic_bases.py` (vector-element ranges), `derham.py`, `hermite_bezier.py:308`. Run after E and G (same file).

After the in-flight work lands:

- **Batch I, containers and FE mono** (items 5, 6, 11, 12 flight parts): `block_structured_scheme.py`, `conforming_block_fe_scheme.py`, `conforming_multi_space_scheme.py` (+ L11), `elliptic_fe_scheme_mono_space.py`. About -290.
- **Batch J, schur** (items 16, 20 schur part, D5 `DiagonalInverse` if accepted): `schur.py`, `smoothers.py` (`_recursion`, `_power_norm`), `spline_auxiliary_space.py`, `patch_fast_diagonalisation.py`. About -85.
- **Batch K, spline multipatch** (items 13 rest, 21): `spline_multipatch.py`. About -42.

Then, on the user's decision: D1-D7 (one agent, solvers + basis), D8 (its own plan).

---

## 5. Done (2026-11-18, batches A-F applied one at a time)

Net lines are `git diff --numstat` of the source files (docs and notes not
counted). Sibling repositories re-grepped before every deletion.

### Batch A (solvers dead code), net -562
- Done item 1: `RandomizedNystromPreconditioner`, `ChebyshevPreconditioner`, `MultiSpaceBlockJacobiPreconditioner` deleted (`preconditioners.py` -426), shim lines in `galerkin/dg/preconditioner.py` (-6). doc_math 03 (section 5 reduced to a removal note) and 06 rows fixed, refs refreshed.
- Done item 7: `interface_patches`, `vanka_patches`, `vertex_patches` deleted, `vanka_star_patches` error text reworded (`smoothers.py` -108 incl. the unused `is_multi_space` import). `line_patches` kept (waves-fwi).
- Done item 20 (non-schur part): `linear_solve` table (`krylov.py` -14), `shifted._krylov = jit(_krylov_closure)` (-7), `modes._inverse_diagonal` shared by `mode_jacobi` / `ModeJacobi` (-1).
- Tests: test_block_jacobi_container, test_block_gauss_seidel_preconditioner, test_krylov_solvers, test_smoothers, test_multigrid_precision, test_shifted_operators, test_schwarz_modes, test_schwarz, test_multigrid_maxwell, test_perf_regression: 134 passed, 3 skipped.

### Batch B (smoother merges), net -116
- Done item 8: `BlockGaussSeidelSmoother` = `PreconditionerSmoother` over `BlockGaussSeidelPreconditioner(uniform_mesh=False)`, the preconditioner a property (an object field would key the treedef by identity; treedef checked unchanged).
- Done item 18, reduced: `face_patches` / `cell_patches` share `_patch_faces` (same offsets, same face order, identical blocks). Not moved onto `schwarz/patches._cell_table/_cell_graph`: on a conforming container those use `patch_to_global`/`E` and add interface faces, which changes the default `Schwarz` blocks (behaviour change).
- Skipped item 19 (`neumann._cut_masses`): different contract (`(face, side)` codes of cut faces only, with `trace`) from `_container_cut_masses` (every interior face, spread through `E`); folding computes every face on a mono mesh.
- Tests: test_block_gauss_seidel_preconditioner, test_multigrid_dg, test_multigrid_refresh, test_symmetric_vcycle, test_block_jacobi_container, test_multigrid_precision, test_spline_derham_patch, test_smoothers, test_perf_regression: 99 passed.

### Batch C (variables), net -337
- Done item 2: new mixin `variables/cell_expansion.py` (`CellExpansionVariables`, +376, no field: treedefs unchanged) carrying the 18 identical methods and the near-identical ones (`local_dofs`, `n_iter` via `_postprocessing_iterations` 20/50, `_apply_op`, the three post-processed evaluations, `_classical_local_evaluate_pure`, all reading `cell_coefficients`); `variables_fe.py` -354, `variables_dg.py` -352. `_apply_op` adopts the DG `ambient_dim` spelling: FE differs only on a surface `UnstructuredMesh` with a post-processing (the point dimension instead of the intrinsic one).
- Done item 6 (variables part): `VariablesDG.forget_mass`, the three `_local_evaluate_quad` (vector element -7), the `mass="dense"` shim; its only test `test_mass_dense_is_deprecated_and_means_cg` deleted (`test_fe_consistent_mass.py` -10, it tested the shim alone).
- doc_math variables 01/02 rows repointed to `cell_expansion.py`. NOT fixed: `nonlinear_approximation/approximation_spaces/doc_math` cites `VariablesDG.projector` (now in `cell_expansion.py`), that folder is in flight.
- Tests: test_critical_points, test_dg_local_terms, test_fe_consistent_mass, test_field_weighted_mass, test_mass_rules, test_post_processing_solve, test_projection_from_table, test_variables_dg_projection, test_variables_fe, test_variables_fe_projection, test_variables_vector_element, test_vector_element_mass, test_fast_assembly, test_time_discrete_inverse, test_perf_regression: 124 passed, 1 skipped.

### Batch D (galerkin dead code, not in flight), net -182
- Done item 5 (non-flight part): `galerkin_blocks` deleted in `elliptic_fe_scheme.py`, `elliptic_dg_scheme.py`, `dg/elliptic_dg_scheme_mono_space.py`.
- Done item 6 (non-flight galerkin part): `local_fields` (FE, DG), `_equation_of_space`, dg mono `assembly_local_volume_terms`, `_interior_face_geometry`, `_volume_rows`, `group_tensor_layout` (`sum_factorisation.py` -20). Skipped `LaxFriedrichsFlux`: `dg/flux.py` carries another agent's uncommitted edits (modified minutes before this pass).
- Done item 11 (DG part): mono-space `variables` (+setter), `n_cells`, `order`, `out_dim`, `w` removed in favour of `OneSpaceAccess` (`n_quad` kept, not in the mixin). Per file: FE -37, DG -31, DG mono -94, sum_factorisation -20.
- doc_math refs refreshed (no galerkin row pointed at deleted code; `fem/doc_math/02` cites the in-flight mono `galerkin_blocks`, which still exists).
- Tests: test_block_structured_block_linearization, test_dg_local_terms, test_fast_assembly(_dg, _dg_multi_space, _multi_space), test_multigrid_block_linearization, test_multigrid_dg, test_multigrid_vector_element, test_scheme_subclass_hooks, test_sum_factorisation(_containers, _mapped), test_perf_regression: 101 passed, 1 skipped.

### Batch E (basis dead code, DOF maps), net -194
- Done item 3, partly: `plane_wave_basis`, `_plane_wave_directions`, `_rt_span`, `_rt_coefficients` (`analytic_bases.py` -89), `spline_patch.greville_axis` (-26), `PatchSpace.point_map` (`continuity.py` -12). Skipped `basis/spline_1d.py`: imported by `test_spline_1d.py` and `test_spline_derham_patch.py`, which this pass may not edit.
- Done item 9, reduced: `_window_connectivity`, `_side_dofs`, `_greville_points` shared by `BSplineDofMap` and `BSplineDerhamDofMap` (same tables, tests unchanged). The full "one-component de Rham map" merge was not done (scalar `out_dim` coefficients and the every-side boundary rule would enter the de Rham map).
- Done item 14, reduced: `_checked_layout` shared by the four face/edge maps (messages now name the map by class; no test matches them). With item 9: `dof_map.py` -63.
- Done item 22: `subdivision_matrices` from `hermite_bezier_child_values(1, r)` (`hermite_bezier_cells.py` -4), bit-identical (`array_equal`, r = 2..5).
- doc_math basis 01: plane-wave paragraph and row replaced by a removal note. The basis refs could NOT be refreshed: `update_doc_math_refs.py` stops on a row citing `analytic_bases._bezier_extraction`, already missing before this pass.
- Tests: test_bspline_basis, test_bspline_derham, test_dirichlet_trace_mono_patch, test_spline_derham_patch, test_dof_map, test_rt_basis, test_nedelec_basis, test_vector_elements_3d(_unstructured), test_multigrid_maxwell, test_rt_reference_element, test_hermite_bezier_cells, test_spline_derham_complex, test_spline_1d, test_continuity, test_sum_factorisation, test_block_structured_vector_elements, test_unstructured_3d, test_multigrid_hermite_bezier, tests/test_jax/splines, test_perf_regression: 257 passed, 2 skipped.

### Batch F (transfers), net -112
- Done item 4, reduced: `SplineTransfer` is a ~20-line subclass of `SplineDerhamTransfer` keeping its refusals; `transfer/spline.py` 166 -> 54 (-112). The file, the class name and the `bspline_prolong_1d` re-export stay (tests assert `isinstance(..., SplineTransfer)`, the type name, and import `transfer.spline.bspline_prolong_1d`); the `hierarchy.py` branch stays for the same reason. Not bit-identical only off ratio 2: measured bit-identical at ratio 2 on (p, r) = (1,0), (2,1), (3,2), (2,0), (3,1); at ratio 3 the 1D matrices differ by 8.9e-13, prolong by <= 2.9e-12, restrict_primal by <= 1.4e-11. No tolerance changed.
- Done item 17, partly: `patch._check_blocks` + `BlockDiagonalTransfer.local_prolongation` (`patch.py` -18), `tensor.apply_axes` / `tensor.refinement_ratios` shared with `spline_derham.py` (tensor +21, spline_derham -3). Skipped `build_hierarchy_nested` on the structured tail (it adds `deferred_preparation` to the nested path: a set-up behaviour change) and the local-prolongation core (one component vs several).
- doc_math transfer 02: rows repointed to `splines/insertion.py` and `SplineDerhamTransfer` (also clears a stale `bspline_prolong_1d` row that made the refs script fail).
- Tests: test_transfer_patch, test_transfer_tensor, test_transfer_spline, test_transfer_nested, test_transfer_oracle, test_transfer_conforming_patch, test_multigrid_maxwell, test_unstructured_3d, test_schwarz_strips, test_spline_derham_complex/_patch/_multipatch, test_bspline_derham, test_multigrid, test_multi_space_fem, test_multi_space_block_linearization, test_spline_1d, test_perf_regression: 223 passed.

Total A-F: about -1 503 source lines (A -562, B -116, C -337, D -182, E -194, F -112), one test (shim-only) deleted. Compile-count guards (`test_perf_regression`) passed after every batch.

### Batch G (Lagrange core), src net +224, tests/examples/benchmarks net -3 004
- New `src/scimba_jax/lagrange.py` (359 lines, sibling of `splines/`): `nodes`, `lattice`, `multi_indices` (cached, read-only), `barycentric_weights`, `monomial_coefficients`, traced `values` in the three `FORMS` (moved unchanged) + `default_form` / `checked_form`, `tensor_table` (the former `_lagrange_table`, jit), `node_values` (masked quotient on given, possibly traced, nodes), `derivatives` (Horner, any order), host `rows(order, t, k)` / `tensor_rows` (interpolation matrices and derivatives). One node family (equispaced): no Lobatto or Chebyshev Lagrange family exists in the code. `analytic_bases` keeps `LAGRANGE_1D_FORMS`, `_lagrange_table`, `default_lagrange_form` as aliases.
- Redirected and deleted: L0 (`analytic_bases` -47 net after adding the factories), L1/L2/L3 (`quad_mappings` -16: `_lagrange_1d`, `_lagrange3`; `_nodes1d` kept as a pytree child, `_equispaced_nodes` kept, a test imports it), L4 (`mesh_hierarchy._lagrange_matrix` -10), L5 (`nested._lagrange_1d` -16), L6 (`tensor.lagrange_prolong_1d` loop -12), L7 (`lagrange_corner_jets` polyfit -9), L8 (`field_mapping` inv(vander) -2), L9 (`_bilinear_weights`, `_trilinear_weights` on `tensor_rows`), L10 (lattices in `hex_macro_mesh`, `analysis_suitable`, `dof_map` x2, `tensor_mesh`, `unstructured_mesh`, `nested`; the Hermite-Bezier index products are Bernstein keys, left), `tensor_factors._lagrange_factor`, L11 non-flight (`periodic_homogenisation` -17). Src lines removed from existing files: -135; the core and the factories cost more than they remove (src net +224).
- Bit-identity (199 arrays dumped before/after, p = 1..6, d = 1..3): identical for the basis tables (3 forms), `LagrangeQuadMapping` 2D/3D (eager and jit), the refinement matrix, Q1/trilinear weights. Differ: nested child matrices / degree interpolation <= 2.7e-15, `lagrange_prolong_1d` <= 6.7e-16, `Q2QuadMapping` 1.1e-16, `lagrange_corner_jets` <= 1.3e-9 (polyfit error, p = 6), field-mapping Lagrange tables <= 4.1e-8 (derivative table, p = 6; inverse Vandermonde 1.4e-12 relative off exact rationals at p = 7, the core 5e-16). No tolerance changed.
- `lagrange_basis` / `lagrange_space` in `analytic_bases.py` (`spline_multipatch.py` in flight). `value_equal=False` (default) gives one cached plain function per (order, out_dim, eval_form), equivalent to a hand-written `lambda` for the fast paths; `value_equal=True` gives `LocalBasis` (cell family, sum factorisation, Kronecker coarsening). Always-`LocalBasis` broke `test_navier_stokes_preconditioners` (pcd, lsc: Kronecker coarsening on dense blocks) and `test_fast_assembly` (SumFactorisedOperator): see `basis/notes/interface_and_analytic_bases.md`.
- Migrated: tests 120 files (-1 735 lines incl. closure caches), examples 86 files (-1 086), benchmarks 13 files (-207); about 250 sites. Sites that wrote `LocalBasis` pass `value_equal=True` (57 calls in 37 files).
- Tests merged (user request): new `tests/test_jax/test_lagrange.py` (+107: forms vs rows vs masked quotient vs monomials, exact Kronecker delta, derivatives vs `jacfwd`, finite gradient at 0 under vmap, tensor order, read-only caches) replaces the 1D-only checks of the removed copies: `test_lagrange_basis` 4 centre-value tests and 2 derivative tests merged into 2 parametrised ones, the partition-of-unity tests of the nested child matrices and of the tensor kernel deleted (-83). Net of the merge +24.
- Skipped: in flight `conforming_multi_space_scheme._lagrange_space` (L11, can become `lagrange_space(...)` with the default), `test_conforming_multi_space_scheme.py`, `test_divergence_conforming_stokes.py`, untracked new tests. Customised or intentional sites (about 25): Lagrange/Taylor switches (test_boundary_conditions, test_dg_block_linearization, test_explicit_stage_times, test_fast_assembly_dg, test_post_processing_solve, test_projection_from_table, test_time_discrete_inverse, monge_ampere_picard, 6 benchmark utils), `test_block_structured_scheme._patch` (grouping by closure identity), `test_sum_factorisation.py:327` (lambda has no plan, on purpose), `test_time_discrete_fe_container` (lambda vs LocalBasis on purpose), `test_reference_taylor_basis`, `test_parametric_basis`, torch-only `test_time_discrete_compiled_loop`. Sibling repos: no removed name imported; plasma `flux_aligned_mesh._lagrange_1d` is its own copy (values + derivative), a candidate for `lagrange.rows(p, t, k)` there.
- Tests: 130 touched test files + test_perf_regression: 1069 passed, 7 skipped; then the merged / new tests and 5 edited slow tests: 73 passed. Compile-count guards (`test_perf_regression` and the migrated guard tests) pass with unchanged asserted counts. Examples and benchmark scripts were not run (py_compile, ruff only).
- doc_math: `splines/doc_math/01_splines_core.html` section 9 (bilingual), refs refreshed, global index rebuilt. NOTES: `splines/NOTES.md`, basis, mapping and transfer notes.
