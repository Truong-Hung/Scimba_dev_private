# Test redundancy audit, tests/test_jax (2026-11-18)

Goal (user): halve tests/test_jax (about 56 000 lines instead of 110 000, about
half the tests) with the src coverage kept; more unit tests, few chain tests.
Read-only audit: no test was edited. Raw data and scripts are in
`/private/tmp/claude-502/-Users-franck/776625d7-37c2-4bcd-b211-a2a4eb5c6ee5/scratchpad/test_audit/`
(`per_test_plan.tsv` = one line per test with its class, function count,
time, status and reason; `check_batch.py` = the batch coverage check).

## Method

- Per-test coverage: 23 chunks (one per directory, nonlinear_approximation in
  3, linear_approximation in 10), fresh process each, `-n 2`,
  `--cov=src/scimba_jax --cov-context=test`. 4 657 tests ran (16 skipped), 1 300 s
  wall with coverage. Only lines inside function bodies count (module-level
  lines run at import time are noise): **55 397 src lines covered**.
- Caveats. (1) Another agent was editing linear_approximation src during the
  run: 7 tests failed (6 in `test_fast_assembly.py`, 1 in
  `test_schwarz_stars.py`), their coverage is partial. (2) JAX traces a function
  once per process: a test that runs after another one with the same program
  shows fewer lines. The minimal covers below are still valid (a kept test
  only covers more when run alone), but redo the coverage check after each
  batch (see Batches). (3) Times are per-test durations under coverage on a
  loaded machine; read them as ratios.
- Strict unit definition (user): one function (or very few), one call, small
  input, exact or dense reference, no mesh -> space -> scheme -> solver chain.
  Measured: number of distinct src functions with covered lines per test.
  Classes: **unit** = at most 10 src functions; **chain** = the test builds and
  solves a chain (static: calls a solve / train / Newton / Krylov / multigrid on
  a scheme, or coverage: touches mesh/domain, basis/space, scheme/model and
  solver/transfer layers with more than 40 functions); **component** = the rest
  (several bricks, no solve). The function count includes the ParamFunction and
  pytree machinery a single call goes through, so "<= 10" is strict.
- Redundancy: for each test, the test of which its covered lines are a >= 98 %
  subset; a minimal cover of all 55 397 lines chosen greedily, unit tests
  first, then by growing function count (<= 20, <= 40, <= 80, more), chain
  tests last, cheapest first in each stage, then a reverse pass that drops kept
  tests whose lines all other kept tests cover (chain and big tests first).
  Compile-count guards and documented regression tests (name or docstring) are
  forced in, one parametrisation each.
- Lines: a reachability count per kept file (kept tests + the helpers, classes
  and constants they reach + imports), deleted files count zero.

## Headline numbers

| | tests | lines | time (sum, s) |
|---|---|---|---|
| now | 4 657 | 110 285 | 2 121 |
| coverage floor (all src lines kept, no property review) | 1 244 (-73 %) | 59 835 (-46 %) | 883 (-58 %) |
| target (floor + property review as merged asserts + chain -> unit + shared helpers + file merges) | about 1 300 (-72 %) | about 56 000 to 59 000 (-47 to -49 %) | about 450 (-79 %) |
| upper bound if every distinct test function keeps one case | 2 547 | 89 103 (-19 %) | 1 115 |

- 2 853 tests (61 %) are a >= 98 % subset of another test, 2 600 of them exact
  subsets. Only 820 tests (18 %) own a src line that no other test reaches
  (7 033 lines in total).
- Of the deletions: 702 are other parametrisations of a kept test
  (safe), 1 197 test functions are subsets of another test (867 of them in the
  same file), 450 functions are covered only by the union of others and 32 hit
  no src function (e.g. `utils/test_typing_protocols.py`, 18 tests on typing
  aliases).
- **Is -50 % lines reachable without losing coverage?** Close to it, not
  certainly. The floor alone gives -46 %. The 1 303 tests flagged
  "property-review" (distinct test names whose lines are covered elsewhere) cost
  about +6 500 lines if each property survives as 3 to 5 asserts merged into a
  kept test; shared helpers and file merges give back about -7 000; rewriting the
  337 coverage-needed chain tests as unit tests of their bricks gives a further
  -2 000 to -3 000 (their builders are the long part). Net about 56 000 to
  59 000. If those 1 303 properties were kept as separate tests, lines stay near
  89 000: the -50 % depends on merging asserts, not on deleting more.
- **Beyond the floor, coverage is lost.** Dropping kept tests with at most k
  lines of their own: k = 1, 195 tests, 195 src lines (0.4 %); k = 2, 362 tests,
  529 lines (1.0 %); k = 3, 490 tests, 913 lines (1.6 %); k = 5, 624 tests, 1 513
  lines (2.7 %); k = 10, 783 tests, 2 716 lines (4.9 %).

## Unit vs chain, per directory

"funcs" = src functions executed per test (median, share above 20).

| dir | tests | lines | time s | unit / comp / chain | chain % | funcs median | > 20 funcs | own unique lines |
|---|---|---|---|---|---|---|---|---|
| linear_approximation | 1 490 | 47 840 | 1 150 | 186 / 607 / 697 | 47 % | 89 | 80 % | 320 |
| nonlinear_approximation | 1 449 | 24 784 | 266 | 357 / 938 / 154 | 11 % | 21 | 50 % | 133 |
| physical_models | 244 | 6 339 | 26 | 17 / 223 / 4 | 2 % | 36 | 82 % | 50 |
| neural_operator | 307 | 5 205 | 172 | 63 / 228 / 16 | 5 % | 31 | 64 % | 61 |
| domains | 295 | 4 635 | 52 | 101 / 194 / 0 | 0 % | 13 | 20 % | 50 |
| mapping | 213 | 3 380 | 89 | 72 / 139 / 2 | 1 % | 16 | 34 % | 38 |
| utils | 209 | 2 794 | 12 | 94 / 103 / 12 | 6 % | 13 | 30 % | 17 |
| dev_guides | 60 | 2 679 | 84 | 6 / 17 / 37 | 62 % | 92 | 80 % | 9 |
| rom | 52 | 2 550 | 63 | 2 / 20 / 30 | 58 % | 145 | 92 % | 29 |
| ode_approx | 76 | 1 555 | 20 | 11 / 53 / 12 | 16 % | 35 | 71 % | 13 |
| top-level files | 40 | 655 | 23 | 35 / 0 / 5 | 12 % | 0 | 12 % | 5 |
| splines | 21 | 157 | 2 | 12 / 9 / 0 | 0 % | 5 | 0 % | 0 |
| plots | 3 | 41 | 0 | 3 / 0 / 0 | 0 % | 1 | 0 % | 1 |
| **total** | **4 657** | **110 285** | **2 121** | **979 / 2 630 / 1 048** | **23 %** | **32** | **61 %** | **820** |

Only 21 % of the tests are unit tests in the strict sense. linear_approximation
is the problem: half its tests are chains and the median test runs 89 src
functions. In time, chain tests are 47 % of the tests but most of the seconds.

## Per directory: now, floor, target

"review" = deleted by coverage but with a distinct name: merge its assert into
the kept test it is a subset of (or keep one case if the property is not
checked anywhere). "chain->unit" = chain tests that are the only coverage of
some lines: replace each by unit tests of those bricks (the bricks are listed
per test in the TSV). Target lines = floor + 5 lines per review item - share of
the 7 000 lines of helpers/merges.

| dir | tests now | lines now | floor tests | floor lines | review | chain->unit | target lines | time now -> target (s) |
|---|---|---|---|---|---|---|---|---|
| linear_approximation | 1 490 | 47 840 | 484 | 28 937 | 286 | 218 | 26 982 | 1 150 -> 207 |
| nonlinear_approximation | 1 449 | 24 784 | 224 | 9 372 | 462 | 48 | 10 586 | 266 -> 49 |
| physical_models | 244 | 6 339 | 67 | 2 622 | 146 | 2 | 3 045 | 26 -> 10 |
| neural_operator | 307 | 5 205 | 102 | 3 134 | 100 | 6 | 3 267 | 172 -> 45 |
| domains | 295 | 4 635 | 70 | 2 541 | 95 | 0 | 2 719 | 52 -> 11 |
| mapping | 213 | 3 380 | 57 | 1 908 | 60 | 0 | 1 985 | 89 -> 20 |
| utils | 209 | 2 794 | 33 | 1 027 | 75 | 2 | 1 282 | 12 -> 4 |
| dev_guides | 60 | 2 679 | 12 | 1 059 | 13 | 3 | 1 000 | 84 -> 4 |
| rom | 52 | 2 550 | 36 | 1 942 | 3 | 18 | 1 730 | 63 -> 11 |
| ode_approx | 76 | 1 555 | 32 | 860 | 19 | 1 | 854 | 20 -> 11 |
| top-level | 40 | 655 | 8 | 535 | 0 | 0 | 472 | 23 -> 21 |
| splines | 21 | 157 | 4 | 102 | 3 | 0 | 105 | 2 -> 0 |
| plots | 3 | 41 | 2 | 33 | 0 | 0 | 29 | 0 -> 0 |
| **total** | **4 657** | **110 285** | **1 244** | **59 835** | **1 303** | **337** | **59 350** | **2 121 -> 449** |

The target column does not yet count the shrinking of the 337 rewritten chain
tests (-2 000 to -3 000 lines), which brings the total to about 56 000 to 57 500.
67 files (10 475 lines) have no kept test at all.

## Ranked actions

Savings are floor numbers (lines now -> kept, tests now -> kept). Every item
keeps the src coverage by construction; the per-test reasons are in the TSV.

1. **nonlinear_approximation/model_class, funcparam family** (7 files): 5 670 ->
   about 900 lines, 311 -> 21 tests. `test_funcparam_vectorial.py` (35 tests)
   and `test_funcparam_matrix.py` (28) are entirely exact subsets of
   `test_funcparam_field.py` / `test_funcparam.py` (e.g. every
   `test_parammatrixfunction_d_t[*]` is a subset of
   `test_paramfieldfunction_d_t[v]`); `test_funcparam_scalar.py` 33 -> 3,
   `test_paramfunc_promotion.py` 33 -> 1, `test_compose.py` 27 -> 2. Same
   operator checked once per value kind (scalar / vector / matrix / field):
   keep one parametrised test per operator.
2. **networks trio** `test_mlp.py`, `test_resnet_mlp.py`, `test_pirate_net.py`:
   the same 8 property tests (initialisation, activation, output, jit, grad,
   vmap, jit+vmap, embeddings) copied per network over size grids (45 cases of
   `test_embeddings` per file). 724 lines / 258 tests -> one file parametrised
   over the network class, one size: about 180 lines / 24 tests (coverage
   floor: 4 tests).
3. **linear_approximation, chain tests that are the only coverage of a few
   lines**: replace by unit tests of the brick (time, not only lines):
   - `test_divergence_conforming_stokes.py::test_the_block_preconditioner_is_flat_in_h`
     (49 s) and `::test_the_o_grid_converges_at_rate_two_with_a_pointwise_zero_divergence`
     (30 s): together their own lines are 12 (`spline_auxiliary_space.vector_frames`,
     `ConformingMultiSpaceFEscheme.store`, `BlockStructuredVariables.evaluate`).
     Unit: `vector_frames` on one curved cell equals the mapping Jacobian
     columns (dense); `store` round-trip. -79 s.
   - `test_block_structured_nitsche_vector_elements.py::test_without_the_penalty_the_trace_is_not_glued`
     (7.8 s): `HcurlSIPGFlux._trace/_derivative`. Unit: the flux term on one
     interior face equals `jacfwd` of the two-cell residual (dense column).
   - `test_block_schur_dg_components.py::test_block_sweep_through_the_dg_time_scheme_keeps_the_solution`
     (5.4 s, 57 own lines): `TimeDiscreteDGscheme._stage_blocks`,
     `DGComponentLayout.row_apply`, `GalerkinStage.jvp`. Unit: stage blocks
     equal the dense Jacobian of the stage residual on two cells; `row_apply`
     equals the dense row-block product.
   - `test_coloured_jacobi_container.py::test_on_scheme_returns_the_true_diagonal_under_trace`
     (5.2 s): `solved_inverse_diagonal`, `coupling_edges`. Unit: on a 6 x 6
     dense SPD operator wrapped as `BlockMatvec`, the result is `1/diag(A)`.
   - `test_gk_products.py::test_the_mg_count_is_bounded_on_two_levels[spline-*]`
     (3.2 s): `GluedTensorDofMap._slots_and_orders`,
     `KroneckerTransfer.local_prolongation`. Unit: prolongation equals the
     Kronecker product of the 1D knot-insertion matrices.
   - `test_periodic_homogenisation.py::test_two_level_multigrid_is_flat_and_exact`
     (3.2 s): `galerkin_matrix_level`. Unit: equals `P.T @ A @ P` dense.
   - `test_multigrid_maxwell.py::test_the_shifted_maxwell_cycle_contracts`
     (3.4 s): `MaxwellImpedance`, `PlaneWave`. Unit: impedance term on one face
     against the hand formula.
   In total 337 such tests (505 s); the brick list per test is in the TSV
   column `bricks_only_this_chain_test_reaches`. Two of them carry a lot of
   private logic and need several unit tests, not one:
   `test_patch_fast_diagonalisation.py::test_the_patchwise_smoother_is_set_up_and_symmetric_on_a_container`
   (363 own lines: `_build_plan`, `_strip_blocks`, `_masked_fit`) and
   `rom/test_reduced_models.py::test_vmap_equals_loop_and_timings` (254:
   `OperatorEIM.fit`, `build_interpolation`).
4. **Chain tests that only re-check what another test checks**: chain
   tests that are coverage-redundant. Biggest groups: block_structured (37 -> 7 tests,
   2 137 -> 945 lines), vector elements RT / Nedelec (102 -> 16, 3 265 -> 1 446;
   all 16 tests of `test_rt_basis.py` are covered by
   `test_block_structured_vector_elements` and `test_schwarz_vector_elements`,
   but keep unisolvence and normal continuity as two unit tests, see review),
   multigrid (71 -> 31), Schwarz (97 -> 43), spline (207 -> 59), Hermite-Bezier
   (58 -> 15), time discrete (30 -> 16; `test_imex_tableau_rejected` is
   identical in the FE, DG and collocation files, and
   `test_initialize_projects_initial_condition` in FE and DG).
5. **nonlinear_approximation/optimizers** (4 files): 3 098 -> 971 lines, 155 ->
   25 tests (`test_native_optimizers.py` 62 -> 12, `test_dsgnar.py` 40 -> 6,
   `test_losses.py` 39 -> 4).
6. **physical_models residual contract tests**: `test_boundary_residuals.py`
   repeats init / tree_map / flatten-unflatten / ravel / batch / construct for
   Dirichlet, Neumann and Robin (18 tests, each a subset of its sibling);
   `test_abstract_residuals.py` 45 -> 5. 2 450 -> 471 lines over 4 files. One
   parametrised pytree contract test over the residual classes already exists
   (`utils/test_pytree_contracts.py`): extend it, delete the per-class copies.
7. **domains** (5 files): 258 -> 50 tests, 3 077 -> 1 175 lines
   (`test_meshless_domains.py` 82 -> 14, `test_domains_nd.py` 69 -> 18 at 422
   lines saved, `test_sdf.py` 41 -> 6).
8. **sampling** `integration/test_monte_carlo.py`, `test_monte_carlo_box.py`,
   `test_data_sampler.py`: 2 452 -> 1 103 lines, 75 -> 18 tests.
9. **physic NO pair** `test_physic_no_projectors.py` (12 tests, all covered by
   `test_physic_no_projectors_with_data.py`) and five helpers copied verbatim
   between `test_physic_no_approximation_spaces.py` and
   `test_physic_no_projectors.py` (`solve_reaction_diffusion_fd`,
   `construct_residual`, `encoder`, `_construct_d_a`, `get_model_space`):
   1 995 -> 680 lines.
10. **structure-preserving nets** (9 files): 2 216 -> 587 lines, 125 -> 14 tests
    (`test_coupling_layers.py` entirely covered by `test_invertible_nn.py`,
    `test_split_layer.py` by `test_coupling_symplectic_layers.py`).
11. **utils**: delete `test_typing_protocols.py` (327 lines, 18 tests, no src
    function executed); `test_scimba_pytree.py` 37 -> 12.
12. **dev_guides**: 60 -> 12 tests, 2 679 -> 1 059 lines. The guides' code is
    the documentation; keep the code blocks the guide quotes and one check per
    guide, delete the rate tests that repeat a kept chain test
    (`test_guide_weak_form::test_fem_converges_at_the_optimal_rate` is kept as
    the Lagrange rate test below, the other guide rates go).
13. **Collapse parametrisations** everywhere: 702 test ids are other
    parameters of a kept test with no extra line (e.g. `test_rt_basis`
    `[True]/[False]` pairs, `test_cloud_grid_kernel::...at_several_radii[*]`).
    Saves tests, few lines.

## Chain tests kept in tests/ (short list)

One per method or solver family, coarsest size that shows the property. Every
other chain test is deleted (coverage-redundant) or replaced by unit tests
(coverage-needed). Times are under coverage.

| family | property | test id | time |
|---|---|---|---|
| Lagrange FE | optimal rate | `dev_guides/test_guide_weak_form.py::test_fem_converges_at_the_optimal_rate[lagrange-1-2.0]` | 1.4 s |
| DG SIPG | rate p+1 | `dev_guides/test_guide_galerkin_method.py::test_rate_sipg_p2` | 3.8 s |
| RK in time (PDE) | order | `linear_approximation/test_time_discrete_fe.py::test_rk4_keeps_its_order_on_the_heat_equation` | 3.2 s |
| geometric MG | CG count flat in h | `linear_approximation/test_multigrid.py::test_the_preconditioned_iteration_count_is_flat_in_h[3]` | 0.4 s |
| MG, unstructured 3D | V-cycle count flat | `linear_approximation/test_unstructured_3d.py::test_the_v_cycle_count_does_not_grow_with_the_levels[fe-1]` | 1.1 s |
| MG, block-structured containers | count flat | `linear_approximation/test_block_structured_3d.py::test_c0_multigrid_iterations_do_not_grow` | 1.3 s |
| MG, spline de Rham | count bounded | `linear_approximation/test_spline_derham_patch.py::test_multigrid_counts_on_the_uniform_patch` | 1.1 s |
| MG, Hermite-Bezier C1 | CG count bounded in h | `linear_approximation/test_multigrid_hermite_bezier.py::test_the_cg_count_is_bounded_in_h[2]` | 1.5 s |
| Hiptmair H(curl) | cycle contracts | `linear_approximation/test_multigrid_3d.py::test_the_order_one_hiptmair_cycle_contracts[nedelec]` | 1.1 s |
| fast-diagonalisation smoother | count bounded in h and p | `linear_approximation/test_fast_diagonalisation_smoother.py::test_default_counts_on_boxes_are_bounded_in_h_and_p` | 2.1 s |
| Fourier-mode MG | contraction per frequency | `linear_approximation/test_frequency_mg.py::test_the_contraction_is_reported_per_frequency` | 2.8 s |
| two-level Schwarz | count independent of subdomains | `linear_approximation/test_schwarz.py::test_a_coarse_space_makes_the_count_independent_of_the_subdomains[hybrid]` | 0.8 s |
| Stokes block Schur | count flat in h | `linear_approximation/test_block_schur_spaces.py::test_preconditioned_stokes_iterations_are_flat_in_h` | 3.0 s |
| Navier-Stokes | Newton + LSC converges | `linear_approximation/test_navier_stokes_preconditioners.py::test_a_small_cavity_converges_by_newton[lsc]` | 2.1 s |
| Helmholtz CSL | solves the heterogeneous case | `linear_approximation/test_helmholtz_csl.py::test_heterogeneous_coefficients_and_complex_robin_data` | 1.7 s |
| Krylov | iteration count of the ideal preconditioner | `linear_approximation/test_krylov_solvers.py::test_minres_with_the_ideal_block_diagonal_takes_three_iterations` | 0.1 s |
| Newton family | converges | `linear_approximation/test_nonfinite_residual.py::test_a_finite_residual_converges[NewtonSolver]` | 0.0 s |
| kernel collocation | solve on centers | `linear_approximation/test_matern_kernels.py::test_collocation_solve_with_points_on_centers[Matern52Kernel-0.02]` | 0.3 s |
| neural SL | Strang 2 / Lie 1 | `nonlinear_approximation/numerical_solvers/neural_semi_lagrangian/test_neural_semi_lagrangian.py::test_advection_reaction_1d_strang_is_second_order_lie_is_first_order` | 1.4 s |
| physics-informed NO | training lowers the loss, one compile | `nonlinear_approximation/numerical_solvers/test_physic_no_eng.py::test_training_lowers_the_loss_and_compiles_once[ANaGRAM]` | 1.0 s |
| discrete PINN | IMEX step runs all stages | `nonlinear_approximation/numerical_solvers/discrete_pinns/test_discrete_pinns.py::test_solve_runs_every_stage_of_an_imex_step` | 1.5 s |
| ROM (EIM) | vmap equals loop | `rom/test_reduced_models.py::test_vmap_equals_loop_and_timings` | 4.5 s |
| compile counts, cross-family | programs do not grow | `test_perf_regression.py` (5 tests) | 21 s |

About 30 tests, about 60 s. Compile-count guards: 99 guard functions exist (46
ids in linear_approximation, 110 s); keep `test_perf_regression.py` plus one
guard per family (about 15), the rest are listed in the TSV with
`protected:guard` and are deletion candidates once the family guard is chosen.
The 65 documented regression tests stay (one case each).

Chain tests deleted because their chain is also run by an example or a
benchmark (name-level match of the scheme / solver classes the test builds
against the names each family imports; column
`example_or_benchmark_family` of the TSV): coverage-redundant chain tests,
most of which match a family (`bench:fem` 332, `bench:geometries_3d` 48,
`bench:kernel_learned_basis` 33, `bench:nonlinear_solvers` 25,
`bench:neural_operator` 23, `bench:dg_convergence` 21, `ex:neural_operators` 12, `bench:heat_time_convergence` 9, others
below 8) and 59 match none. `bench:fem` imports many names, so its matches
are weak; the deletions are justified by coverage, the family is only the
pointer for the later CI job.

## Shared helpers

Measured duplication (2 811 helper definitions, 22 900 lines):

- 181 groups of helpers with identical bodies across files (558 definitions,
  -1 330 lines if shared): `_count_compiles` (4 ROM files), `_compilations` (3 +
  2 copies), `_jitted` (3), the physic NO pair (5 helpers), `_lagrange_basis` (3
  files), `_family` / `_space` (block-structured
  vector and Nitsche files), `_every_cell_size`, `_diffusion` (sum
  factorisation), `relative_l2_vs_exact` (time
  discrete FE/DG), zero / one / source lambdas (`_zero` 36 defs, `_source` 39,
  `_one` 12).
- Same-name builders with small variations: `_space` (44 defs, 739 lines),
  `_scheme` (27, 450), `_container` (20, 399), `_mesh` (36, 345), `_model` (30,
  255), `bilinear_form` (45, 249), `_basis` (19, 203), `_lagrange` (21, 165),
  `_solve` (16, 157), `_compilations`/`_compiles`/`_count_compiles` (17, 300).
- Hand-built pieces that src factories already provide: `Mesh(...)` with an
  identity mapping (160 sites in 127 files; `cartesian_mesh` exists and is used
  97 times), `InvertibleFunction(identity, identity)` (105 sites, 93 files),
  `AnalyticBasis(...)` for Lagrange (213 sites, 146 files; `lagrange_space`
  exists, 27 uses). notes/factorisation_audit.md item 10 counts about -900 lines
  for the `lagrange_space` switch alone.

Proposal: `tests/test_jax/helpers/` (the name notes/architecture_rationalisation_audit.md
already uses for `helpers/compiles.py`) with `compiles.py` (one
`count_compiles(fn, *args)` context, replaces 17 definitions), `meshes.py`
(`unit_box(n, quad, mapping=None)`, `sector`, `annulus`, `curved(dim)` on top of
`cartesian_mesh`), `spaces.py` (`lagrange`, `rt`, `nedelec`, `bspline`, `hb`
over the src factories), `forms.py` (Poisson / mass / zero data weak forms),
`errors.py` (`relative_l2`, `rate`). Expected -3 000 to -4 000 lines after
the deletions (the duplication shrinks with them). Merging the 220 kept files
that end with at most 3 tests into thematic files removes about 140 import
blocks and module docstrings (imports are 10 200 lines over 429 files today):
about -4 000.

## Batches

Each batch = one directory (or one family inside linear_approximation),
deletions + merges, then the coverage check:

    S=/private/tmp/claude-502/-Users-franck/776625d7-37c2-4bcd-b211-a2a4eb5c6ee5/scratchpad/test_audit
    COVERAGE_FILE=$S/before.cov .venv/bin/python -m pytest tests/test_jax/<dir> -n 2 -p no:cacheprovider --cov=src/scimba_jax --cov-report=
    # apply the batch
    COVERAGE_FILE=$S/after.cov .venv/bin/python -m pytest tests/test_jax/<dir> -n 2 -p no:cacheprovider --cov=src/scimba_jax --cov-report=
    .venv/bin/python $S/check_batch.py $S/before.cov $S/after.cov [coverage files of other dirs]

`check_batch.py` keys lines by (file, function, source text), so src edits
between runs do not matter if both runs see the same src; it lists every lost
line and exits 1. A line lost here may be covered by another directory (the
cover is global): pass that directory's coverage file as an extra argument.

| batch | scope | tests | lines | notes |
|---|---|---|---|---|
| B1 | utils, splines, plots, top-level | 273 -> 47 | 3 647 -> 1 700 | start here: small, no other agent |
| B2 | domains, mapping | 508 -> 127 | 8 015 -> 4 450 | |
| B3 | physical_models | 244 -> 67 | 6 339 -> 2 600 | extend `test_pytree_contracts` first |
| B4a | nonlinear_approximation model_class + networks | 569 -> 25 | 6 394 -> 1 100 | actions 1, 2 |
| B4b | rest of nonlinear_approximation | 880 -> 199 | 18 390 -> 8 300 | actions 5, 8, 9, 10 |
| B5 | neural_operator, ode_approx | 383 -> 134 | 6 760 -> 4 000 | |
| B6 | rom, dev_guides | | | chain -> unit for rom (18) |
| B7 | linear_approximation by family: vector elements, block-structured, spline, Hermite-Bezier, multigrid, Schwarz, sum factorisation, time discrete, fast assembly, rest | 1 490 -> 484 | 47 840 -> 28 900 | after the Lagrange / linear_approximation agents are done; one sub-batch per family |
| B8 | chain -> unit rewrites (337 tests, 218 in linear_approximation) | same count | -2 000 to -3 000 | each rewrite proves its bricks' lines with `check_batch.py` |
| B9 | shared helpers + file merges | | -7 000 | last, on the reduced suite |

- Done B4a (model_class + all of networks, including structure_preserving_nets):
  757 -> 83 tests, 8 882 -> 1 400 lines, 16.1 -> 8.0 s (wall, `-n 2`, with
  coverage). The 7 funcparam files are now `test_funcparam.py` (one analytic
  function per class, every operator against its closed form),
  `test_compose.py` and `test_paramfunc_promotion.py` (table-driven); MLP,
  ResNet and PirateNet share `networks/test_mlp_networks.py`; coupling layers
  merged into `test_invertible_nn.py`. `check_batch.py`: 1 663 -> 1 668 src
  lines, lost 0.

Order matters only for B7 to B9 (files in flight). The property review (the
1 303 "property-review" rows) is done inside each batch: for each row, either
move its assert into the test named in the `reason` column or keep one case.

## Later

A scheduled CI job for the chains (`make -C benchmarks/nonregression bench-test`
and the examples' quick mode) would let the remaining chain tests go to the
benchmark families listed in the TSV.
