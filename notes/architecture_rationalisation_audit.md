# Architecture rationalisation audit of `linear_approximation` (2026-11-18)

Read-only audit. No source file was modified; this note is the only file
written. It follows `notes/factorisation_audit.md` (the first, conservative
audit: dead code and small merges, about -2 270 lines, batches A and B
applied, C-F in progress by another agent) and does not repeat its items.
It goes one level up: can whole families of classes share one parent, one
algorithm, one plan?

Rules applied: root `CLAUDE.md` (performance rules 1-10, "interfaces le plus
proches possible", pytree rules, "tout se batche"), the folder `NOTES.md`
files, and the user's instructions of 2026-11-18: unify everything that can
be unified without a performance loss; a slow path nobody uses any more
goes; keep an alternative only when it is a real trade-off (memory vs time,
accuracy, another method); every code merge has its test-side merge.

Line numbers move: other agents are editing `galerkin/fem` (multi-space
container, H(div) Stokes), `solvers/schur.py`, `basis/spline_multipatch.py`,
`meshes/mesh.py`, `basis/continuity.py`, and the first audit's batches.

## 0. Method and current size

Counts are AST-based: a docstring line is a line of the first-statement
string of a module, class or def; "code" is everything that is not a
docstring, a blank line or a full-line comment. Script:
`/private/tmp/.../scratchpad/count.py` (not kept in the repository).
Similarity of two methods was measured with `difflib` on their stripped,
comment-free bodies (`cmp.py`, `fcmp.py`). Every public name proposed for
removal or rename was grepped in `src`, `tests`, `examples`, `benchmarks`
and the four sibling repositories (`scimba-plasma-dev`, `scimba-climate-dev`,
`scimba-waves-dev`, `scimba-waves-fwi`).

| folder | total | code | docstrings | blank | comments |
|---|---|---|---|---|---|
| **linear_approximation** | **94 276** | **55 401** | **22 767** | 8 921 | 2 378 |
| galerkin (fem 9 360, dg 3 855 code) | 26 354 | 16 663 | 5 340 | 2 526 | 719 |
| solvers (schwarz 5 883 code) | 23 909 | 13 286 | 6 464 | 2 231 | 614 |
| basis | 18 460 | 10 389 | 5 006 | 1 661 | 368 |
| meshes | 10 520 | 6 437 | 2 331 | 955 | 279 |
| transfer | 5 197 | 2 884 | 1 366 | 476 | 127 |
| variables | 4 016 | 2 124 | 1 078 | 425 | 148 |
| finite_volume | 1 942 | 1 216 | 421 | 190 | 21 |
| phi_fem | 1 473 | 961 | 228 | 173 | 56 |
| collocation | 1 393 | 883 | 281 | 152 | 29 |
| quad, top level | 1 012 | 558 | | | |

Target given by the user: about **45 000 code lines** (-10 400). Section 10
says honestly how close the realistic moves get.

Main finding, stated up front: **the code base already has most of the
parent classes the user asks for.** `Galerkin` (`galerkin/galerkin.py:603`,
solve, factorise, compiled blocks) is the base of the FE, DG and FV
schemes and of every container; `BlockStructuredScheme` is the base of the
three containers (DG/Nitsche, conforming FE, multi-space) with hooks
(`_glues_weakly`, `_as_patch`, `_patch_dofs_shape`); `TimeDiscreteGalerkinScheme`
and `GalerkinStage` exist; `schwarz/` already is "PatchSet + LOCAL_SOLVERS +
COMBINES"; `StorageModes` is shared by the meshes; `scimba_jax/lagrange.py`
now exists and sites L0-L10 of the first audit call it. What is left is (a)
the duplication around those parents, (b) a few families that bypass them
(time-discrete FE and collocation stages, block Jacobi on a container,
`BlockDofTable`), (c) generic host algorithms written many times
(colouring, padding, face pairing, keys), (d) slow paths kept next to fast
ones, and (e) features. (a)-(d) give about -5 000 code lines; reaching
45 000 needs feature decisions (section 10).

---

## Axis 9 (first, as asked). Generic algorithms re-implemented, whole `src/`

Scope: all of `src/scimba_jax` and `src/scimba`. Verdicts from reading the
code; each batch must still assert `array_equal` on its outputs and keep
compile counts (`test_perf_regression.py`).

| algorithm | implementations | equivalence | single home | net | tag |
|---|---|---|---|---|---|
| greedy colouring | `preconditioners.greedy_colours` 1245-1263 + `_greedy_from_csr` 1266-1282 (the kernel, 12 callers); FV hand copy `finite_volume/preconditioner.py:15-31`; empty-graph guards `preconditioners.py:939-943, 959-962` | same first-fit order, same colours (FV int32 vs int64, harmless) | `utils/host_graph.py: greedy_colours(n, left, right)` (re-exported from `preconditioners`) | -19 | DO NOW |
| colouring of a pattern / distance-2 | `local.probe_colours` 582-617, `smoothers._sandwich_colours` 640-660, `coarse.py:729-731`, `modes.py:266-268`, `patches.overlap_colours` 82-101 (Python loops, O(n_dofs m^2) slot pairs; 5 s of a 7 s set-up on quintic closures) | same graph (`P^T C P` symmetrised), same colours | `host_graph.pattern_colours(incidence, coupling=None)` | -27, and a set-up speed-up | DO NOW |
| colour classes / probes | `np.unique(return_inverse)` / `searchsorted` at `_cell_colour_masks` 946-949, 966-969, `node_colours` 557-558, `local.probe_dense_blocks`, FV 74-84, `preconditioners` 1744-1751 and 1834-1846, `schwarz._colour_groups` 302, `refresh` 236 | identical | `host_graph.colour_classes(c) -> (rank, n)`, `colour_probes(c)` | -15 | DO NOW |
| vectorised colouring | `_greedy_from_csr` loops over every DOF in Python (rule 1) | Jones-Plassmann gives other colours: Schwarz multiplicative sweeps change | same home | 0 (perf) | LATER |
| face pairing (sorted corner key, unique, stable argsort) | `macro_mesh._build_face_connectivity` 83-115, `hex_macro_mesh` 128-160, `UnstructuredMesh._build_faces` (~601), `point_location.surface_neighbours:77` (Python loop over cells, rule 1) | same core; key vs first-appearance order differs in the last two | `host_graph.pair_sides(keys, n_sides)` | -18 now, -35 with the rest | DO NOW (2 sites) / LATER |
| merge coincident points | `cell_maps.merge_points` 686-714, `interpolation_approximation_spaces._merge_points` 118-133, `hex_macro_mesh._merge_coincident` 338-355 | identical ids | `host_graph.merge_points` | -30 | DO NOW |
| interior face neighbours, per-cell neighbour tables | `preconditioners._face_neighbours` 993-998 and 632-638, `pointwise._dg_neighbours` 1020-1023, `elliptic_dg_scheme:591-594`; `point_location.cell_neighbours` 167-197, `strips.face_neighbours` 263-279; `_corner_columns` = `unstructured_mesh` 1248-1255 byte for byte | identical | `StorageModes.interior_neighbours_numpy()`, one `cell_neighbours(boundary=...)` | -33 | DO NOW |
| ragged groups to padded tables | `local._padded_rows` 1383-1394, `local:62-75`, `coarse:949-953`, `patches.blocks_of_dof` 61-78 (Python loop), `PatchSet.__init__` 129-135, `schwarz._colour_groups` 306-309, `modes:289-293`, `spline_auxiliary_space._pad` 204-208, `point_location` 361-374, 818-825 | identical (fill value per caller) | `host_graph.padded_groups`, `ragged_table` | -37 | DO NOW |
| cell-clique pairs, inverse tables (stars) | `repeat/tile` at `preconditioners` 1004-1010, 1225-1232, `smoothers` 553-554, `modes` 261-262, `coarse` 972-973, `frequencies` 353-354, `derham` 636-639; `VertexStars.cells` 759-765, `SplineSupportStars.cells` 516-521, `vanka_star_patches` 1346-1355 | identical | `host_graph.clique_pairs`, `members_of` | -28 | DO NOW |
| CSR to ELLPACK | `interpolation_approximation_spaces._ell` 62-74, `transfer/sparse._ell` 110-124 | identical | `host_graph.csr_to_ell` | -8 | DO NOW |
| per-axis tensor contraction (mode products) | `patch_fast_diagonalisation:684-692`, `schwarz/local.KroneckerInverse.solve` 1101-1121, `transfer/hermite_bezier:76-96`, `sum_factorisation.global_fd_apply` 2640-2647 (in flight), `transfer/tensor.apply_axes` | same contraction, einsum names differ (jaxpr changes, values to rounding) | `utils/tensor_product.py: mode_products(mats, t, batched)` | -22 now, -15 later | DO NOW / LATER |
| row-wise Kronecker, chained `sparse.kron` | `lagrange:365-368`, `field_mapping:426`, `dof_map` 645-651, 709-714, `continuity` 321-331, `bspline_fitting` 324-325; `spline_derham` 232-234, `derham` 326-328, interpolation spaces 919-921 | identical | `tensor_product.row_kron`, `kron_all` | -17 | DO NOW |
| Gauss points on breaks, tensor Gauss | `analysis_suitable` 80-84, `spline_auxiliary_space` 124-128, `splines/projections` 277-280; `macro_patch_data` 19-33 = `gauss_quad._tensorized_quad_arrays` | identical | `splines.projections.gauss_on_breaks`, `gauss_quad` | -15 | DO NOW |
| B-spline helpers outside `splines/` | `spline_patch.greville_logical` 255-262 repeats `axis_knots`; `spline_patch:417` own span search; `spline_derham` breaks 105-110 | identical | `scimba_jax.splines` | -10 | DO NOW |
| monomial table + Horner | `field_mapping` 80-96, `hermite_bezier` 126-144 | identical | public `lagrange.horner`, `derivative_table` | -12 | DO NOW |
| Lagrange | L0-L10 done (`scimba_jax/lagrange.py`); L11 `conforming_multi_space_scheme._lagrange_space` 699-725 (in flight) | | `analytic_bases.lagrange_space` (exists, line 1088) | -25 | after in-flight |
| hierarchy data mixin | `hierarchic_point_cloud_data` 180-262 vs `hierarchic_mesh_data` 441-540: nine methods differing by nouns | identical | field-less mixin (treedef unchanged) | -70 | DO NOW |
| value keys and digests | `patches.value_key` 33-58, `coarse._digest` 647-654, schwarz fingerprints, `patches:376-378`, `strips` 248/289/566 (`hash(bytes)`); 22+ hand-written `__eq__`/`__hash__` around a key (smoothers, strips, frequencies, coarse, modes, meshes, `gauss_quad`, `butcher_tableau`, `BlockStructuredMesh._identity`, `ProductBlockMesh`, `macro_mesh:343`) | same keys; comparison styles mixed (`type(self) is` vs `isinstance`): keep per class by a flag | `bounded_cache.array_digest`, `scimba_pytree.KeyEquality` mixin | -116 | DO NOW |
| `_HashableArray` hash contract | `__eq__` uses `array_equal`, `__hash__` hashes bytes: `-0.0 == 0.0` but different hashes, a NaN array never shares a program | bug | fix in place | 0 | LATER (fix) |
| Chebyshev, power iteration | first audit item 16, plus `smoothers._estimate_lambda_max` 1063-1089 | variants | `solvers/spectral.py` | -60 (counted in audit 1) | LATER |

**Axis 9 totals: DO NOW about -420 net lines (after +60 of new helpers),
about -300 code; LATER about -260.** No public name changes (moved
functions are re-exported). Batches with disjoint files (batch 0 first,
additions only: `utils/host_graph.py`, `utils/tensor_product.py`,
`bounded_cache.py`, `scimba_pytree.py`, `lagrange.py`, `splines/projections.py`,
`meshes/mesh.py`): A solvers + `finite_volume/preconditioner.py`; B mapping
and meshes + `pointwise.py` + `elliptic_dg_scheme.py` (neighbour line only);
C basis and transfer + `field_mapping.py`; D interpolation spaces,
neural-operator data, `abstract_weak_form`, `butcher_tableau`, `gauss_quad`.

Tests: `test_smoothers`, `test_schwarz*`, `test_multigrid_*`,
`test_macro_mesh`, `test_curved_hex_macro_mesh`, `test_cell_maps`,
`test_point_location*`, `test_transfer_*`, `test_dof_map`,
`test_spline_derham_patch`, FV and neural-operator data tests,
`test_perf_regression`. Test side: a new `tests/test_jax/helpers/compiles.py`
is the natural place for a check "the host helpers compile nothing".

---

## Axis 1. FE vs DG vs FV vs collocation schemes

### Evidence
- The parent exists: `Galerkin` (`galerkin.py:603-1138`) owns `solve`,
  `solve_pure`, `solve_pure_batch`, `factorise`, the compiled block programs
  and `field`. `FiniteVolumeScheme` (`finite_volume_scheme.py:28`) is also a
  `Galerkin`. `OneSpaceAccess` (`scheme_api.py`) shares the one-space access.
  `FastAssembly` is a mixin of both FE and DG.
- `EllipticFEscheme` (`elliptic_fe_scheme.py:291-2323`, 2 033 lines) and
  `EllipticDGscheme` (`elliptic_dg_scheme.py:628-2558`, 1 931 lines) share 31
  method names. Measured common lines in those methods: **241 code lines**
  in total. Identical: `_resolve_key` (16), `_fast_spaces` (6),
  `_split_dofs`, `_concat_dofs`, `_store_dofs`, `_initial_dofs`,
  `n_spaces`, `n_equations`, `_fast_test_spaces`. Near-identical:
  `__init__` (47 of 100/79 common: space and equation validation, storage
  request, fast-plan init), `_assembly_local_volume_terms_pure` (41 of 43/68,
  ratio 0.74), `_space_functions` (24 of 50/30), `galerkin_projector` (17
  of 39/22), `parameter_jacobian` (12 of 60/69), `element_matrices` (5 of
  6). Different on purpose (ratio <= 0.3): `_local_jacobian`,
  `element_matrices_and_residual` (DG reads faces, FE does not),
  `coo_from_blocks` (0.04), `_block_apply`, `block_row_apply`,
  `local_test_*` (DG tests are the trial basis, FE tests carry Dirichlet).
  DG-only: fluxes, side values, ghost state (18 methods). FE-only:
  Dirichlet lifting and blends, fast diagonalisation, COO pattern, sparse
  Jacobian (34 methods).
- Dirichlet: asymmetry justified and documented (root CLAUDE.md
  "Dirichlet : asymétrie DG / FEM": strong on DOFs vs weak by flux). Not a
  merge candidate.
- Newton / linearisation / storage / solve API: already in `Galerkin`
  (solve) and `StorageModes` (meshes). `linearize`, `_jacobian_scheme`,
  `_jacobian_vector_product` differ by 2-5 lines (ratio 0.3-0.6) because DG
  has faces.
- FV: `finite_volume/NOTES.md` justifies a separate family by measured
  overhead of the DG path at `nb_basis == 1`, and its container mirrors
  `BlockStructuredScheme` on purpose. Keep.
- Collocation: strong-form least squares (`collocation_elliptic.py`), a
  different method. Keep, except its time stage (below).
- Time-discrete: five classes, 1 739 code lines (`time_discrete_fe_scheme`
  885, `time_discrete_dg_scheme` 316, `time_discrete_galerkin_scheme` 209,
  collocation 200, FV 129). Three stage compositions write the same
  equation `M U_i + a_ii dt A(U_i) = M u_n - dt sum w_j A(U_j)`: FE at the
  form level (`_RKStageWeakForm` 130-227 + `_RKStageWeakFormMultiSpace`
  253-291 + one `EllipticFEscheme` per stage), collocation at the residual
  level (`_RKStageResidual` 80-174), DG at the operator level
  (`GalerkinStage`, `time_discrete_galerkin_scheme.py:111-299`). Plan
  already written: `notes/time_discrete_unification_plan.md`.

### Abstraction
```python
class GalerkinScheme(OneSpaceAccess, FastAssembly, Galerkin):   # new, galerkin/scheme_base.py
    # moved verbatim from FE and DG: _resolve_key, _fast_spaces, _fast_test_spaces,
    # _split_dofs, _concat_dofs, _store_dofs, _initial_dofs, n_spaces, n_equations,
    # as_mono_space core, element_matrices, block_operator
    def _init_spaces(self, pde, variables, test_variables, storage_needs): ...   # common __init__ part
    def _volume_terms(self, cell, ...): ...         # common core of _assembly_local_volume_terms_pure
    def _projector_core(self, ...): ...             # common part of galerkin_projector
    # hooks: _face_terms (DG fluxes / FE boundary forms), _finish_residual (FE lifting / DG none)
class EllipticFEscheme(GalerkinScheme): Dirichlet lifting, COO, fast diagonalisation
class EllipticDGscheme(GalerkinScheme): fluxes, sides, ghosts

class TimeDiscreteScheme(AbstractTimeDiscreteLinearSolver):      # = generalised TimeDiscreteGalerkinScheme
    def __init__(self, spatial, tableau, dt, solver=None, mass=None, frozen_jacobian=None): ...
    # stage = GalerkinStage(spatial) for FE, DG, collocation; FV keeps its explicit _step
```
FE-only stage optimisations (frozen Jacobian `jacobian_steps/tol/newton`,
pinned affine operators `_pin_affine_stage`, lumped mass, `mass_weights`)
become options of the operator-level stage, available to every method.
`TimeDiscreteFEschemeMultiSpace` and `TimeDiscreteFEschemeContainer` become
"a different spatial scheme" (the operator level does not care); keep the
two class names as 5-line aliases (climate imports
`TimeDiscreteFEschemeMultiSpace`).

### Savings (code / docstrings)
| move | code | doc |
|---|---|---|
| `GalerkinScheme` base for FE and DG (241 common lines, minus the hooks) | -200 | -60 |
| one assembly dispatch table for `_volume_rows_eq` / `_volume_blocks_and_rows_eq` (`elliptic_fe_scheme.py:1180-1230, 1546-1630`, same if-chain twice: tensor, sum factorisation, fast, general) | -30 | -10 |
| time-discrete unification (plan phase 2; the plan's own estimate -800 to -1 000 lines) | -600 | -250 |
| **axis 1** | **-830** | **-320** |

### Risks
- `GalerkinScheme`: the class is part of the treedef; moving methods to a
  parent does not change the treedef (methods are not fields). Subclass
  hook dispatch must stay on `type(scheme_pytree)` (galerkin NOTES
  2026-11-13, `test_scheme_subclass_hooks.py`). No perf or compile change
  expected. Sibling repos subclass nothing of these (grep: plasma 22 files
  and waves-fwi 3 import `EllipticFEscheme`, none overrides private methods).
- Time-discrete: high risk, multi-day. Newton counts and bit-identity of
  the FE stage change (form-level stage folds mass and operator in one
  quadrature; the operator level sums two assemblies: rounding). FE frozen
  Jacobian and lumped mass must be ported before the switch. Measure step
  time and compile counts per method at two sizes (rule 10). Plasma uses
  `TimeDiscreteFEscheme` in 8 files, climate 1, climate also uses the DG
  and FV time schemes: keep the constructors' signatures.

### Steps (each keeps the suite green)
1. Create `GalerkinScheme` with the identical methods only (moved, no
   change). Tests: `test_scheme_subclass_hooks`, `test_solve_laplacian_fem`,
   `test_dg_local_terms`, `test_multi_space_fem`, `test_perf_regression`.
2. Move the common `__init__` part and volume-term core behind hooks.
   Same tests + `test_fast_assembly*`, `test_block_linearization*`.
3. Assembly dispatch table. Tests: `test_sum_factorisation*`,
   `test_tensor_assembly*`, `test_fast_assembly*`.
4. Time stage, per the plan: collocation onto `GalerkinStage` first (smallest),
   then FE with frozen Jacobian ported, then delete `_RKStageWeakForm*`.
   Tests: `test_time_discrete_{fe,dg,collocation,fv}`, the plasma
   time-dependent tests, `test_perf_regression`.

### Tests side
`test_time_discrete_{fe,dg,collocation}` repeat `imex_tableau_rejected` (x3),
`dirichlet_exclusive` (x2), `initialize` (x3): one parametrised file over the
unified `TimeDiscreteScheme`, about -30 lines now, about -150 once the stage
is shared (the stage tests become one contract test per method). FE vs DG
scheme tests share "blocks match the dense Jacobian" (x4 in the block
linearisation files, 954 lines): one parametrised contract test, about -60.
The reference oracles `tests/test_jax/linear_approximation/reference_schemes/`
(DG 255, FE 127, FE multi-space 156) see axis 8.

---

## Axis 2. Single scheme vs containers

### Evidence
- Already one base: `BlockStructuredScheme(Galerkin)`
  (`block_structured_scheme.py:275-1430`) holds grouping (`GroupedSchemes`,
  one `vmap` per structure group), the shared model, the residual skeleton,
  face groups, linearisation, `element_matrices(_and_residual)`, `_block_apply`,
  `coo_from_blocks`, `solve`. Subclasses: `BlockStructuredFEscheme`
  (Nitsche, 120 code lines), `ConformingBlockStructuredFEscheme` (1 623 code),
  `ConformingMultiSpaceFEscheme` (473 code, in flight). DG containers use the
  base directly; FV has its own mirror (justified above).
- Re-implementations against the single scheme:
  - `solve_linear` three times (`block_structured_scheme.py:1402-1422`,
    `conforming_block_fe_scheme.py:2548-2569`,
    `conforming_multi_space_scheme.py:670-688` + `solve` 646-668): first
    audit item 12.
  - Dirichlet: the single scheme lifts per cell (`_lift_dirichlet`
    `elliptic_fe_scheme.py:156`, `_dirichlet_blend` 1699, `_held_dofs`
    1836); the conforming container re-plans it on the glued space
    (`_GroupDirichlet` 608-706, `_DirichletPlan` 765-883,
    `_dirichlet_projection` 886-1017, `_member_dirichlet_values`,
    `_dirichlet_data` 1795-1889, `_keep`, `_lift_*`, `_impose_global`:
    about 600 lines). Not the same maths: the container imposes data
    collocated in the glued space through E (fem NOTES "Dirichlet data
    collocated in the glued space", 2026-11-04), with priority between
    patches (`dirichlet_priority`). Justified.
  - `coo_from_blocks`: container 130 lines (2338-2468) with three switches
    (grouped vs per-patch fallback `group is None`; permutation E vs
    weighted E; host vs traced). The per-patch fallback is taken when a
    group is not a one-space, one-equation host block (`_group_coo`
    387-437): a multi-space or nonlocal patch. Rule 1 says per-patch loops
    are perf bugs; the fallback is the only path for those cases today.
  - `galerkin_projector`: 63 (FE) / 65 (container base) / 73 (conforming)
    lines, ratio about 0.5 between them.
- The multi-space container composes one conforming container per space
  (`_space_templates`, `as_space_view`): the reverse of the single scheme,
  where the multi-space class is the parent and the one-space class a thin
  subclass (`EllipticFEschemeMonoSpace`).
- "A single scheme as a one-patch container": deletes nothing. The
  container groups and glues single schemes; the per-cell code stays in
  the single scheme. A one-patch container would add a gather by an
  identity E to every single-patch solve (perf loss, rule 3), and the
  first audit measured the single-array API's callers (15 src files).
- "A container as a single scheme over a block mesh" (every cell of every
  patch in one `vmap` with per-cell patch parameters): it is the end state
  rule 1 points to, and `GroupedSchemes` already approximates it per
  structure group. It would replace the group/patch bookkeeping (the
  `for slot, patch in enumerate(members)` loops at
  `block_structured_scheme.py:755, 1083`, `conforming_block_fe_scheme.py:2382`)
  but not the gluing. A rewrite of 2 500+ lines; not proposed now.
- Mono-space subclasses: `EllipticFEschemeMonoSpace` (494 code) and
  `EllipticDGschemeMonoSpace` (229 code) re-declare the single-array view
  (5D blocks `(n_cells, k, o, k, o)`, `(n_nodes, width)` DOFs) over the
  multi-space parent. Their assembly runs eagerly (`_JIT_ASSEMBLY = False`,
  `fem/elliptic_fe_scheme_mono_space.py:87`, `dg/...:58`): measured 1 844
  programs and 28 s of the suite's compile time (assembly notes 1136-1147).
  Users: src 9 + 6 files (solvers read the 5D layout, `PhiFEMscheme`
  subclasses it), plasma 1, waves-fwi 1, climate 2 files.

### Abstraction
```python
class BlockStructuredScheme(Galerkin):            # unchanged role
    _default_krylov: ClassVar[str] = "cg"         # "minres" for saddle/multi-space
    def gather_global(self, flat) -> flat         # one solve/solve_linear on top
class ConformingBlockStructuredFEscheme(BlockStructuredScheme):
    # multi-space native: n_spaces >= 1, one extraction and one Dirichlet plan per space
    # (as EllipticFEscheme is multi-space native with one space as a special case)
ConformingMultiSpaceFEscheme = ConformingBlockStructuredFEscheme      # alias, or a 10-line factory

# single-array API as a view, not a subclass hierarchy
def one_array_blocks(scheme, blocks) -> (n_cells, k, o, k, o)    # reshape only
def one_array_dofs(scheme, flat) -> (n_nodes, width)
```

### Savings (code / docstrings)
| move | code | doc | when |
|---|---|---|---|
| first audit item 12 (solve_linear x3, face-group set-up, residual skeleton) | -110 | -35 | after in-flight |
| conforming container multi-space native; `ConformingMultiSpaceFEscheme` as alias (its `_spaces`, `_stacks`, `_gathered`, `_scattered`, `_apply_rows`, `solve`, `solve_linear`, templates) | -300 | -120 | after in-flight, user decision |
| mono-space classes as views (`EllipticFEschemeMonoSpace`, `EllipticDGschemeMonoSpace` reduced to reshape views; overrides of `local_variables`, `local_test_*`, fast-diagonalisation wrappers, `galerkin_projector` 83 lines, `galerkin_level_scheme`) | -500 | -250 | user decision (API) |
| **axis 2** | **-910** | **-405** | |

### Risks
- Multi-space-native conforming container: the treedef of a one-space
  container must stay equal (a tuple of one template is a different
  treedef than a bare template: put the per-space tuple only when
  `n_spaces > 1`, or accept one more compilation once). Dirichlet priority
  per space. Bit-identity expected (same plans). Plasma: 5 files import
  `ConformingBlockStructuredFEscheme` (constructor unchanged).
- Mono-space as views: the eager route goes away, which is a perf gain
  (1 844 programs), but the single-array API is public: keep
  `EllipticFEschemeMonoSpace` as a name (subclass with no body, or alias)
  for plasma, waves-fwi and climate; `PhiFEMscheme` must move to the
  multi-space hooks. `JetOrderError` fallback must be kept when jitting.
- Per-patch fallback in `coo_from_blocks`: keep until a grouped path covers
  multi-space and nonlocal patches; then delete it (about -40, counted in
  axis 8 as LATER).

### Steps
1. Item 12 of the first audit (base `gather_global`, class attribute for the
   Krylov default). Tests: `test_block_structured_scheme`,
   `test_conforming_block_fe_scheme`, `test_conforming_multi_space_scheme`,
   `test_sum_factorisation_containers`, `test_pre_computation_containers`,
   `test_nonlocal_boundary_containers`, `test_perf_regression`.
2. When the multi-space agent has landed: make the conforming container
   accept per-space orders/extractions; the multi-space class becomes an
   alias. Same tests + `test_divergence_conforming_stokes`,
   `test_block_schur_spaces`.
3. Mono views: jit the mono assembly first (perf pass, measured), then
   reduce the subclasses to views. Tests: `test_scheme_subclass_hooks`,
   `test_fast_assembly*`, `test_multigrid_vector_element`,
   `test_dg_local_terms`, `test_phifem*`, the plasma and waves-fwi suites.

### Tests side
Per-patch container builders (`physical_boundary_sides`, `boundary_scale=[...]`)
appear in 28 functions / 25 files, 771 lines: `helpers/containers.py`
(`fe_container`, `dg_container`, `nitsche_container`) plus a src helper
`patch_boundary_scales(block)` (also 3 copies in src), about -250. "Single
vs container" contract tests (residual, blocks vs dense Jacobian, solve)
become one parametrisation over `[single, nitsche, conforming, multi-space]`,
about -100. `test_pre_computation` vs `_containers` (copied
`_MeanSourceForm`, `_Frozen`, two tests in both): about -60.

---

## Axis 3. Assembly paths

### Evidence
- Four engines: the general per-cell path (autodiff element matrices,
  in the schemes), `fem/fast_assembly.py` (linearised pointwise flux, pair
  plans, families), `fem/sum_factorisation.py` (tensor layouts, factorised
  operators, fast diagonalisation, Kronecker coarsening),
  `fem/tensor_assembly.py` (TensorBasis section x Fourier).
- Measured similarity of the helpers that look alike, `difflib` ratio on
  stripped bodies: `_over_points` 0.05, `_point_flux_body` vs
  `_flux_and_tangents` 0.03, `_known_field_points` vs `_known_point_jets`
  0.00, `_probes_for` vs `_probe_form` 0.04. **No copy-paste**: the engines
  compute different things (pointwise flux contraction vs sum factorisation).
- Dispatch already central: `FastAssembly._prepare` (`fast_assembly.py:1683-1690`)
  and two if-chains in `elliptic_fe_scheme.py` (1185-1189, 1556-1584); DG
  calls `FastAssembly._fast_blocks_and_rows` (`elliptic_dg_scheme.py:2250`).
- Each engine covers cases the others do not (slow-path audit, axis 8):
  the general path is the only one for post-processed spaces, elements
  without the nodal/vector contract, a vector element in a multi-space
  scheme, order-2 forms, lambda bases, trainable mappings, DG boundary
  faces; measured auto 1.5-1.7x per solve, 3-40x on volume assembly.

### Verdict
One plan/dispatch layer: only the dispatch table (counted in axis 1, -30).
Merging engines is a rewrite with perf risk; the first audit reached the
same conclusion for `tensor_assembly` vs `sum_factorisation`. Real savings
here are the slow options of the general path (`use_scan_cells`,
`use_scan_quad`, axis 8) and the generic contractions (axis 9 `mode_products`).

### Tests side
`test_sum_factorisation` vs `_mapped` (39 identical lines, -35);
`assembly="general"` is the oracle in 28 tests (12 files): keep it as the
oracle (it is a real path), but share one fixture `helpers/assembly.py:
both_paths(scheme)` (about -60).

---

## Axis 4. Solvers and preconditioners

### Evidence (details from a sub-audit, re-checked on the main claims)
The requested abstraction exists in `solvers/schwarz/`: `PatchSet`
(`patches.py:104-221`: `idx`, `mask`, `colours`, `partition`, `restrict`,
`prolong`), `LOCAL_SOLVERS` (`local.py:1701`: `DenseInverse`, `DenseLU`,
`DenseComplexInverse`, `KroneckerInverse`, `BandedLU`, `BorderedBandedLU`,
protocol `factor`/`solve`/`take`/`take_rows`), `COMBINES =
additive|restricted|multiplicative` and `SWEEP_COLOURS` (`schwarz.py:133-135`).

| family | decomposition | local inverse | combination | verdict |
|---|---|---|---|---|
| `BlockJacobiPreconditioner`, single DG mesh (prec 394-710) | reshape of 5D cells | `inv` per cell or one replicated block | additive by reshape | justified: 6.1 ms vs 1.6-1.8 s (krylov notes 436-500) |
| `BlockJacobi._build_container` (503-566) + `_cell_table_factory` (122-138) + `_container_cell_table` (1102-1135) | cell table | dense from COO / probing + `inv` | gather/scatter | **duplicate of Schwarz on disjoint cells** |
| block Gauss-Seidel (prec 712-924), `ColouredGaussSeidel` (1618-1760), `Schwarz._sweep.relax` (1859-1866) | colour masks / rank | block or diagonal | colour scan | **written three times** |
| diagonal probing by colours | `coloured_jacobi` 1824-1832 = `coloured_gauss_seidel` 1745-1751; `solved_inverse_diagonal` 1600-1615; `probed_node_blocks` 601-638 (n_fields case of `probe_dense_blocks`) | | | **four copies** |
| cell-block-diagonal apply `einsum("eij,ej")` | prec 38-49, schur 874-886, 939-951, smoothers 519-525 | | | **four copies** |
| tensor fast-diagonalisation contraction | `sum_factorisation` 2640-2647, patch_fd 684-694, `KroneckerInverse.solve` 1101-1121 | | | **three copies** (axis 9 `mode_products`) |
| `ModeBlocks.apply` LU path (modes 525-562) | mode patches | LU | additive | repeats `_apply_patches` |
| `patch_fast_diagonalisation` | interior + closure plans | inexact FD on `W A_p W` (Montardini-Sangalli-Tani) | additive / symmetric product | different maths, already reuses `_apply_patches` |
| spline / Hodge mass inverses | weighted extraction | Kronecker of 1D inverses | `segment_sum` | different |
| `ModeBlocks`, `FrequencyMG` | modes, frequencies | LU / block-tridiagonal / MG | additive | plasma 3D tokamak example |
| three dense global LUs (MG coarse `_equilibrated_lu` + blocked substitution 16.6 -> 2.5 ms; `CoarseState` buffer donation; schur `DenseInverse`) | | | | justified (measured, memory) |

### Abstraction (completes the existing one; no new layer)
```python
# schwarz/patches.py
def cells(scheme) -> PatchSet                     # disjoint cells (DG check kept)
# schwarz/local.py
def block_diagonal_apply(inverses, r)             # reshape path, no gather
LOCAL_SOLVERS["block_tridiagonal"] = BlockTridiagonal   # adapter for ModeBlocks
# solvers/colouring.py (or host_graph for the host part)
def probe_diagonal(colours, matvec, traced: bool)
def colour_sweeps(block_apply, rank, n_colours, u, b, nu, residual, omega, reverse, from_zero)
# BlockJacobiPreconditioner(container) = Schwarz(cells(scheme), local_solver="inv", combine="additive")
# BlockGaussSeidel = Schwarz(cells, combine="multiplicative", sweep_colours="coupling")
```
A full generic `PatchSolver` absorbing the single-mesh block Jacobi,
`ModeBlocks` and patch FD is **not** recommended: it gives up the reshape
path (measured 300x), the memory layouts (rule 6: Schwarz 2.25 -> 0.3 GB)
and treedef identities.

### Savings (code / docstrings)
| move | code | doc |
|---|---|---|
| container block Jacobi through `PatchSet` + `_apply_patches` | -28 | -12 |
| `colour_sweeps` (block GS, coloured GS) | -18 | -7 |
| `probe_diagonal` | -8 | -2 |
| `block_diagonal_apply` (non-schur sites) | -7 | -3 |
| `ModeBlocks.apply` through `_apply_patches` | -8 | 0 |
| (`mode_products` counted in axis 9; Chebyshev/power iteration = audit 1 item 16; schur item 20) | | |
| **axis 4 new** | **-69** | **-24** |
| user decisions of audit 1 still open: D1 `ColouredGaussSeidel` (-144), D2 anderson + regularized (-234), D3 `HGenEOCoarse` (-65), D5 test-only APIs (-144), D6 `SchwarzSmoother` alias + shim (-71) | about -470 | about -190 |

### Risks
Bit-identity: `DenseInverse.factor` equilibrates, the container block
Jacobi uses `inv(local + eye)`: keep `inv` (a `local_solver="inv"` entry) or
accept 1e-16 in `test_block_jacobi_container`. Colour sweeps: keep the
first-colour closed form. vmap: `probe_diagonal` keeps the traced scan
variant. Sibling repos: no public name removed; `ColouredJacobi`
(plasma), `CellBlockJacobiInverse`/`BlockJacobiSmoother` (climate),
`DenseInverse` (climate, plasma test), `DampedJacobiSmoother` (6 plasma
files), `Schwarz` (22 files across siblings), `Subdomains` (11 plasma),
`CellStrips` (4 plasma), `line_patches` (waves-fwi) stay.

### Steps
1. `block_diagonal_apply`, `mode_products` helpers. Tests: `test_smoothers`,
   `test_fast_diagonalisation_smoother`, `test_patch_fast_diagonalisation`,
   `test_schwarz`, `test_sum_factorisation*`, `test_block_jacobi_container`.
2. `probe_diagonal`. Tests: `test_krylov_solvers`,
   `test_coloured_jacobi_container`, `test_per_solve_preconditioners`,
   `test_parametric_preconditioners`, `test_shifted_operators`,
   `test_schwarz_modes`.
3. `colour_sweeps` (after D1). Tests: `test_block_gauss_seidel_preconditioner`,
   `test_multigrid_dg`, `test_multigrid_refresh`, `test_perf_regression`.
4. Container block Jacobi on `PatchSet`. Tests: `test_block_jacobi_container`,
   `test_block_structured_block_linearization`, `test_schwarz_dg`.
5. Schur parts after the schur agent lands. Tests: `test_block_schur_*`,
   `test_composed_inverse`, `test_navier_stokes_preconditioners`.

### Tests side
Ten Schwarz test files (2 535 lines, 75 tests) each build their scheme and
an `_iterations` helper (7 copies); Krylov iteration counters 18 copies / 14
files (291 lines); dense-from-matvec helpers 17 / 14 files (207 lines):
`helpers/solvers.py: krylov_iterations, mg_rate`, `helpers/linalg.py:
dense_from_matvec, dense_jacobian`; the "converges in < N iterations"
checks become one parametrised test over FE / DG / HB / vector / strips /
stars. About -150 (Schwarz) -150 (counters) -120 (dense) = **-420**.
`per_solve_compliance` vs `per_solve_preconditioners` (57 identical
lines): -50.

---

## Axis 5. Gluing (DOF maps, continuity, extraction)

### Evidence (sizes code/doc: `dof_map` 1 574/915, `continuity` 1 675/829,
`extraction` 902/409, `vertex_extraction` 638/377, `traced_continuity`
605/218, `spline_multipatch` 669/368, `tensor_dof_map` 239/166)
- **Cell-level `DofMap` -> `ExtractionOperator`: no.** `E` stores one
  entry per patch (`StaticTable`s in `aux_data`, per-group stacking);
  with cells as patches its leaves and treedef grow with the mesh (rules
  1 and 4); a uniform stacked E would be `DofTable` again. Measured the
  other way: HB moved from a per-element E built in a Python loop to a
  cell-level scaled gather, 44-52 programs at every size
  (`basis/notes/hermite_bezier_elements.md`, "HB on a cell list").
  `DofMap` also carries boundary DOFs, positions and Dirichlet trace
  solvers that E has no equivalent for. `.connectivity` is read in 38 src
  files.
- **Patch level: yes, converge on E.** `BlockDofTable` is a second
  representation of a signed-permutation E: every producer's table
  (`BlockStructuredNodalDofMap.build` 2500-2585, `BlockStructuredVectorDofMap.build`
  2680-2807, `BlockStructuredHermiteDofMap` `hermite_bezier.py:1226-1268`,
  `concatenated_dof_table` 2321) is converted by
  `ExtractionOperator.from_block_table` (`conforming_block_fe_scheme.py:1160`,
  plasma `scimba_container.py:1223`) and `E.block_table()` converts back.
  `spline_hodge.broken_extraction` (`solvers/spline_hodge.py:84`) and
  `concatenated_dof_table` build the same identity.
- "Equivalence classes, then renumber" exists four times: `_first_of_class`
  (csgraph), `spline_multipatch._signed_classes` 338-377 (pure Python loop
  over every local DOF: rule 1), and the `np.unique` tails of the nodal and
  vector block maps.
- Justified differences: SVD continuity of arbitrary bases
  (`continuity_extraction`, echelon E) vs integer conforming numbering
  (exact masters); traced continuity (traced weights, structure from the
  host builder, rule 2; the first audit's "not to cut"); vertex-frame
  extraction (explicit frames, plasma C1 pole); `GluedTensorDofMap.build`
  (materialised product table for the hot gather).

### Abstraction
```python
# basis/extraction.py
def permutation_extraction(sizes, a, b, sign=None) -> ExtractionOperator
    # pairs x_a = sign x_b -> classes (csgraph, vectorised sign propagation),
    # master = first in flat order, globals by first appearance
ExtractionOperator.identity(sizes)                      # replaces concatenated_dof_table, broken_extraction
BlockStructuredNodalDofMap(...).extraction() -> E       # build() kept as a shim one cycle
BlockStructuredVectorDofMap(...).extraction()
BlockStructuredHermiteDofMap -> vertices_E.kron(per_vertex).expanded()
```
Parent class for the cell-level maps: they already share `DofMap.build ->
DofTable`; structured/unstructured face and edge maps are item 14 of audit 1.

### Savings: **-120 code, -55 doc** (renumber step -55/-20; `BlockDofTable`,
`concatenated_dof_table`, `broken_extraction`, HB block map -65/-35; keep
`from_block_table`/`block_table()` as about 15 lines of shims for plasma).

### Risks
Gather hot path untouched. Treedef: the container already boxes E in
`aux_data` (`conforming_block_fe_scheme.py:1217`); removing `dof_table` must
leave it unchanged (`test_perf_regression`). Bit-identity: masters and
numbering "first in flat order / first appearance": assert `array_equal`
on `index`, `masters`, `signs` for nodal, pole, vector 2D/3D, HB, spline
h1/hcurl/hdiv. Plasma: `from_block_table` + `BlockStructuredNodalDofMap.build()`
and `block_table().patch_to_global` (`test_lagrange.py:63,71`): shims one cycle.

### Steps
1. `permutation_extraction`, `ExtractionOperator.identity` + equality tests
   against current builders (`test_extraction`, `test_conforming_block_fe_scheme`,
   `test_block_structured_vector_elements`, `test_nodal_poles`,
   `test_hermite_bezier_blocks`, `test_block_structured_3d(_curved)`).
2. Nodal and vector tails through it; `.extraction()`; `build()` via
   `E.block_table()` (+ `test_dof_map`, `test_unstructured_3d`).
3. Container, `GluedSpace` (`smoothers.py`, `derham.py`),
   `preconditioners._patch_dof_tables` read E; `identity` replaces the two
   identity builders (`test_transfer_conforming_patch`,
   `test_galerkin_coarse_blocks`, `test_weighted_extraction_paths`,
   `test_solvers_through_extraction`, `test_multigrid_hermite_bezier`,
   `test_schwarz_hermite_bezier`, `test_perf_regression`).
4. HB block map as `kron(m).expanded()`.
5. After `spline_multipatch.py` is free: `_signed_classes` (+ plasma
   `SplineDeRham` tests).
6. `BlockDofTable` as a deprecation shim; migrate tests and plasma; delete.

### Tests side
`test_extraction` tests at 176 (21 lines) and 199 (53 lines) on
`from_block_table`/`.dof_table`: -74 when the table goes. DOF map tests per
space (`test_rt_basis` vs `test_nedelec_basis`: unisolvence,
single-valuedness, differentiability through the mapping, 47 lines
each): one parametrised file, -60.

---

## Axis 6. Meshes

### Evidence (code/doc: `mesh.py` 973/389, `unstructured_mesh.py` 928/432,
`point_location.py` 735/339, `block_structured_mesh.py` 721/313,
`quad_fill.py` 676/116, `cell_maps.py` 587/399, `tensor_mesh.py` 326/148,
`manifold_mesh.py` 191/147, `cell_family.py` 126/92)
- The shared layer exists: `StorageModes`, `CellGroups`, the jitted
  geometry helpers in `mesh.py` (`_volume_geometry_batched`,
  `_face_geometry_split`, `_face_expansion_batched`).
  `BlockStructuredMesh`/`ProductBlockMesh` keep no geometry of their own.
- Different on purpose (keep): `_cell_forward` (index arithmetic + mapping
  vs Lagrange nodes), `_cell_to_unit_hypercube` (closed form vs Newton +
  line search vs Gauss-Newton on manifolds), `_local_weights_points`
  (analytic `local_det_jac` vs `jacfwd` vs sqrt det Gram), face tables
  computed (Cartesian, "ne rien stocker") vs stored (unstructured), the
  1D/2D fast paths, `locate` by floor of the inverse map vs `CellLocator`.
- Same algorithm, re-implemented: the storage pipeline (`_run_storage`,
  `fill_face_expansion`, 14 `dynamic()` fields in both `Mesh` 508 and
  `UnstructuredMesh` 170; `_STORAGE_FIELDS`, `_fill_*_storage`,
  `_refill_storage`), `evaluate_mesh_weights_points` + `_weights_points_of`,
  the stored branch of `cell_centroid`, the Taylor inverse
  `local_inverse_expansion` (`mesh.py:1173`, `unstructured_mesh.py:422`,
  `manifold_mesh.py:206`), face pairing (axis 9), outward corner planes
  (`cell_corner_planes:133-147` = `patch_block_planes:819-826`), lattice
  jets (`mesh._host_volume_geometry:222-243` = `cell_family.cell_points:189-200`,
  same cache slot), `face_neighbors_numpy` 2D branch (961-979) copying
  `_2d_face_fidx_to_neighbors_fidx` (987-1013) in numpy, the value-key
  pattern (3 mesh copies).
- Findings that are not duplication: `cell_extent` gives three different
  answers (row norms scaled by 1/n_i, row norms of J_F with a docstring
  that wrongly says "as on the Cartesian mesh", column norms on manifolds);
  bases normalise with it (`analytic_bases.py:132`), so aligning changes
  results: user decision. `UnstructuredMesh.find_cell_index` is brute force
  and still on default routes (axis 8).

### Abstraction
```python
class StorageModes:                                # meshes/mesh.py, grows into the parent
    _STORAGE_FIELDS: ClassVar[tuple]               # declared once
    def _clear_storage(self); def _fill_volume_storage(self, host=None)
    def _fill_face_storage(self); def fill_face_expansion(self)
    def _wants_face_expansion(self) -> bool        # hook
    def evaluate_mesh_weights_points(self, ...)    # shared
def taylor_inverse(forward, x_hat, points, geom=None, order=1)   # square (solve_small) or Gram
def outward_planes(corners, centre); def lattice_jets(mapping, n_cells, y, order)
class ValueKeyed: _identity_key cached, __eq__/__hash__   # = axis 9 KeyEquality
```

### Savings: **-190 code, -90 doc** (storage pipeline -80/-25, Taylor
inverse -30/-35, face pairing -25 (axis 9 overlap removed), planes -18,
lattice -15, `face_neighbors_numpy` -17, keys -6 per class).

### Risks
Speed: none if the Cartesian closed forms and 1D/2D paths stay out of the
shared layer. Treedef: moving `dynamic()` fields into a mixin can reorder
children; check that `ScimbaPytree.__init_subclass__` (scimba_pytree.py
731-799) collects fields of a non-pytree mixin, and assert the treedef
unchanged (`test_cartesian_mesh::test_rebuilding_the_same_mesh_keeps_the_same_treedef`).
`ProductBlockMesh._identity` does not refresh its key on a storage change,
unlike `BlockStructuredMesh`: the mixin must pick the latter. Bit-identity
of `taylor_inverse` only if the square path keeps `solve_small`; the
unstructured mesh ignores `geom` with `exact_hessian`: keep as a flag.
Siblings use only `_cell_forward`, `_unit_hypercube_to_cell`,
`_cell_to_unit_hypercube`, `face_neighbors_numpy`, `_local_weights_points`:
unchanged.

### Steps
1. Pure helpers (`face_neighbors_numpy`, planes, lattice): `test_cartesian_mesh`,
   `test_find_cell_index`, `test_point_location*`, `test_block_structured_mesh`,
   `test_cell_family`, `test_sum_factorisation_mapped`.
2. Face pairing (`mapping/test_macro_mesh`, `test_curved_hex_macro_mesh`,
   `test_mesh_hierarchy`, `test_unstructured_mesh`, `test_unstructured_3d`,
   `test_manifold_mesh`, `test_gmsh_io`).
3. `taylor_inverse` (`test_meshes_derivatives`,
   `test_parametrised_unstructured_mesh`, `test_manifold_mesh`,
   `test_critical_points`), bit-identical assert.
4. Storage pipeline into `StorageModes` (`test_mesh_storage_modes`,
   `test_differentiable_geometry`, `test_fast_assembly*`, treedef test,
   `test_perf_regression` with compile counts before/after).
5. `ValueKeyed` (`test_block_structured_mesh`, `test_tensor_mesh`,
   `test_conforming_multi_space_scheme`).

### Tests side
Mesh builders imported between test files (`test_continuity_g1` imported 13
times, `test_isoparametric_hb` 5): `helpers/meshes.py` (two_boxes, annulus,
square, ogrid_disk, stretch/warp/curved maps). Saves few lines but removes
86 test-to-test imports in 47 files and the second import root. Tests that
use brute-force `find_cell_index` as oracle: axis 8.

---

## Axis 7. Docstrings

### Measurement (whole folder; 22 767 docstring lines)
| part | lines |
|---|---|
| module docstrings | 1 210 |
| class docstrings | 5 116 |
| private function docstrings (1 336 functions) | 4 745, of which Args/Returns/Raises sections 1 515 |
| public function docstrings | 16 293, of which sections 11 142 |
| prose beyond the summary paragraph and the sections (all kinds) | 5 173 |

Sample of 5 files (sections = Args/Returns/Raises/Attributes/Notes blocks):
| file | private fn doc | public fn doc (sections) | class | module | prose beyond summary+sections |
|---|---|---|---|---|---|
| `meshes/mesh.py` | 75 | 287 (181) | 26 | 1 | 50 |
| `galerkin/fem/sum_factorisation.py` | 360 | 352 (229) | 89 | 32 | 206 |
| `basis/continuity.py` | 290 | 350 (236) | 164 | 17 | 195 |
| `solvers/schur.py` (in flight) | 10 | 598 (438) | 248 | 6 | 100 |
| `galerkin/dg/elliptic_dg_scheme.py` | 119 | 196 (145) | 30 | 6 | 30 |

`meshes/` as a folder: prose beyond summary and sections 428 of 2 331
docstring lines. This confirms the user's measurement: on folders an
earlier pass trimmed (meshes, DG scheme), moving reasons to NOTES saves
little; on `sum_factorisation`, `continuity` and the solvers it still
saves 100-200 lines per large file.

### What pydoclint allows today (`pyproject.toml:247-259`, ruff `D` with
google convention, `pyproject.toml:210-220`)
- `skip-checking-short-docstrings = true`: **a one-line docstring is not
  checked**, whatever the function's name. Ruff `D103` only requires a
  docstring on public functions. So private helpers can already have a
  one-line docstring (or none) without any configuration change.
- 934 private functions already have a one-line docstring; 402 have a
  multi-line one (3 811 lines).

### Estimates (docstring lines, not code)
| option | saving | constraint |
|---|---|---|
| A. private functions to a one-line summary, reasons moved to NOTES when not already there | **-3 400** | none: allowed today |
| B. module and class docstrings to summary + Args/Attributes, prose to NOTES (`classes` 5 116 + modules 1 210) | about -2 500 | none (class Args are checked only when present) |
| C. public prose beyond summary + sections, to NOTES | about -1 500 (part of the 5 173 not counted in A and B) | none |
| D. one-line Args entries (wrapped Args descriptions shortened) | about -2 000 of the 11 142 section lines | a judgement call per argument |
| **A + B + C** | **about -7 400 docstring lines (22 767 -> about 15 400)** | NOTES must receive what is a reason and not yet there; much already is |

A pydoclint relaxation for private functions is therefore not needed: the
current configuration already skips short docstrings. The only relaxation
that would remove more is `skip-checking-raises` or dropping the
Args requirement on public functions, which is not recommended (the
docs site reads them).

---

## Axis 8. Slow or superseded paths

Rule given by the user: a very slow path that nobody uses any more goes;
an alternative stays only if it is a real trade-off.

| path | lines (code+doc) | supersedes it | covers all cases? | who selects it | verdict |
|---|---|---|---|---|---|
| DG `use_scan_cells=True` (`elliptic_dg_scheme.py:559-565` + params in DG mono, periodic, time-discrete DG) | -25 | `vmap` + chunks | yes | **nobody** (0 `=True` anywhere); the DG reference oracle reads the attribute 3 times | DELETE now (with the DG oracle, tests below) |
| Lagrange `"product"` form (`analytic_bases.py:276-290`, `LAGRANGE_1D_FORMS`) | -16 | `"dot"` (1.42x faster at Q3, CPU) | yes | nobody (`default_lagrange_form` never returns it) | DELETE now |
| `spline_auxiliary_space` `PI_GROUPS="orientation"` (59-61, 637-642), `MATRIX_LEVELS` (56-58, 1388) | -8 | current grouping (orientation padding 5-12x on JET) | yes | nobody | DELETE now |
| `phi_fem/poisson_dirichlet_phifem_scheme.py` `PoissonDirichletDirectPhiFEscheme` | **-799 (578 code)** | `PhiFEMscheme` (on `EllipticFEschemeMonoSpace`, user weak form, no dense `(n_nodes, n_nodes)` numpy matrix, learnable geometry) | yes for Poisson Dirichlet; PhiFEM NOTES say the new scheme matches it "to the last bit of the residual" | src 3 files (re-exports), tests 1 (oracle), 1 example; siblings 0 | DELETE AFTER: freeze the oracle's values in the test (a small stored array), repoint the example. Hand-written assembly also breaks "écrire avec scimba" |
| BlockJacobi probing path (`preconditioners.py:54-97`, `593-711`, dispatch 419, 457-460) | -165 | reading the DG `element_matrices` cells (6.1 ms vs 1.6-1.8 s) | needs `_level_blocks` to read `element_matrices_and_residual` for any linearization | a DG scheme with `linearization="jvp"` or a functional field without blocks; tests `test_multigrid_dg:290`, `test_block_gauss_seidel_preconditioner:172`, benchmark `per_solve_compliance:241` | DELETE AFTER the precondition |
| point-location walks `"greedy"` / `"rings"` (`point_location.py:457-544, 643-668`, non-bucket branches, `background_grid` 199-245, validation in `unstructured_mesh.py`) | -180 | `"buckets"` (default); walks misplace 6 % on JET silently | yes | tests 2, scimba example 1, plasma 2 files comparing strategies | DELETE AFTER plasma drops its greedy rows |
| `UnstructuredMesh.find_cell_index` brute force (1135-1164) | -22 (main gain is speed) | `locate` / `locate_pointwise`, 55-417x faster | not when `faces_are_built` is False (252) | **default route** of `cell_expansion.py:325,341`, `artificial_viscosity.py:206` (possibly per quadrature point), `plots_galerkin.py:28` | DELETE AFTER locator tables without faces; a perf fix first |
| DG `use_scan_quad=True` (`elliptic_dg_scheme.py:1214-1233` + params) | -45 | `vmap` | NOTES recommend the scan above about 500 cells (memory) | default True on mono/periodic DG, False multi-space (inconsistent); 1 benchmark; tests pass False 16 times | DELETE AFTER a rule-10 measurement at 3D high order; if the scan wins on memory it is a real trade-off and stays, with one consistent default |
| spline ASP `smoother="mass"`, `slip=False` (1141-1180, 339-363, 1412, 1438-1440) | -25 | `"scaled-mass"` + slip frames (`slip=False` iterations grow at corners, rule 9) | yes | one benchopt grid | DELETE AFTER trimming the grid; `"jacobi"` stays (cheaper at p=2) |
| `STORE_GEOMETRY` flag (`sum_factorisation.py:3097-3103, 3134`) | -4 | stored geometry (recompute = 40 of 41 ms) | yes | one benchmark monkeypatch | DELETE AFTER |
| container `coo_from_blocks` per-patch fallback (`conforming_block_fe_scheme.py:2382-2400`) | about -40 | `_group_coo` | not for multi-space or nonlocal patches | default for those cases | LATER (grouped path for them first) |
| `transfer/spline.py` `SplineTransfer` | -150 (audit 1 item 4) | `SplineDerhamTransfer(kind="h1")` | yes | tests (`test_transfer_spline` 283 lines) | in audit 1 batch F |

**Real trade-offs to keep** (each a different cost model, documented):
storage modes `False` / `"faces"` / `"volumes"` / `"all"` ("store nothing"
is the user's example; `False` is forced for trainable maps;
`request_storage` uses the partial ones); `linearization="jvp"` (memory;
plasma 5 uses); the general assembly path (only path for many spaces, and
the oracle); `matrix_free=False` / dense Newton (the only direct Newton;
used by collocation and coarse levels; examples should prefer Krylov,
rule 6); Schwarz `DenseLU` (stability, not speed; could go, user's call,
-50); the single-mesh block Jacobi reshape path; the three global dense
LUs; `masked_poisson` (batched weights vs selected cells: a real
trade-off, measured 40 s -> 0.9 ms for 128 geometries).

**Eager route to fix (perf, not lines):** `_JIT_ASSEMBLY = False` on the
mono-space schemes (1 844 programs, 28 s of the suite's compile time).

**Totals:** DELETE now about -49; DELETE AFTER about -1 240 (of which
phi-FEM reference -799); LATER about -40. Code share about 75 %: about
-960 code.

### Tests side
| deleted path | test lines |
|---|---|
| DG reference oracle (goes with `use_scan_cells`): `reference_schemes/elliptic_dg_scheme_reference.py` 255 + `test_dg_cell_assembly.py` 136 | -391 |
| FE reference oracles (127 + 156) and their tests (`test_cell_assembly_matches...` 38 + 33, one use in nonlocal_boundary 11): optional, the general path is already the oracle | -355 (optional) |
| `use_scan_quad=False` kwargs | -17 |
| BlockJacobi probing (`test_replicating_one_block_is_wrong_at_the_boundary`) | -45 |
| locator walks | -20 |
| `find_cell_index` brute force (agreement test; 42 lines to repoint to `locate`) | -14 |
| `SplineTransfer` (keep about 60 as generic transfer contracts) | -220 |
| phi-FEM direct scheme oracle -> frozen values | about -100 |
| **total** | **about -810 (-1 165 with the FE oracles)** |
Untested options today (`"product"`, `PI_GROUPS`, `MATRIX_LEVELS`,
`smoother="mass"`, `STORE_GEOMETRY`, `BlockDofTable` paths): unverified
code, one more reason to delete.

---

## 10. Summary

### Per folder, code lines (AST count; docstrings, comments, blanks excluded)

"Realistic" = moves of this note with no expected performance loss
(axes 1-9) + the first audit's batches still pending (C-K, about -1 100
code lines if not yet in the baseline: the factorisation agent is applying
them now). "Decisions" = API or feature choices for the user.

| folder | code today | realistic moves | realistic code | + decisions | with decisions |
|---|---|---|---|---|---|
| galerkin | 16 663 | `GalerkinScheme` base -200, dispatch -30, time stage -600 (with collocation part), container item 12 -110, DG scan options -50, axis 9 -10, audit 1 C-K galerkin part -250 | 15 410 | multi-space-native container -300, mono views -500, per-patch COO fallback -30 | 14 580 |
| solvers | 13 286 | axis 4 -69, axis 9 -230, probing path -120, ASP options -25, audit 1 items 16/20 -75 | 12 770 | D1, D2, D3, D5, D6 -470; Schwarz `DenseLU` -40 | 12 260 |
| basis | 10 389 | gluing -120, axis 9 -50, audit 1 E/H/K rest -250 | 9 970 | `cell_extent` alignment 0; D4 -55 | 9 915 |
| meshes | 6 437 | shared layer -190, locator walks -130, brute force -15, axis 9 -40 | 6 060 | | 6 060 |
| transfer | 2 884 | axis 9 -20, audit 1 F (if pending) -170 | 2 690 | | 2 690 |
| variables | 2 124 | audit 1 C (if pending) -210 | 1 910 | | 1 910 |
| phi_fem | 961 | direct reference scheme -578 | 383 | | 383 |
| collocation | 883 | (time stage counted in galerkin) -100 | 783 | | 783 |
| finite_volume | 1 216 | axis 9 colouring -13 | 1 200 | | 1 200 |
| quad, top | 558 | | 558 | | 558 |
| **total** | **55 401** | **about -4 670** | **about 50 700** | **about -1 400** | **about 49 300** |

**The 45 000 target is not reachable by unification alone.** The
realistic moves bring the code to about 50 700 (-8.5 %), and the API
decisions to about 49 300 (-11 %). The code has little copy-paste left
(FE vs DG share 241 lines; the four assembly engines share none;
`schwarz/` already is the patch/local/combine abstraction). The remaining
4 300 lines to 45 000 are features. Candidates, with their users (files):

| feature | code | users |
|---|---|---|
| `schwarz/modes.py` + `frequencies.py` (`ModeBlocks`, `FrequencyMG`) | 1 052 | plasma 3D tokamak examples (3), 1 test, 1 benchmark |
| `spline_auxiliary_space.py` + `spline_hodge.py` | 1 155 | plasma 1, tests 5, benchmarks 5 |
| `patch_fast_diagonalisation.py` | 555 | tests 3, benchmarks 3, src 5 |
| `traced_continuity.py` | 605 | tests 2, benchmarks 2 |
| `galerkin/pointwise.py` + `jet_probe.py` (ROM phase B1) | 907 | src, tests 3-5 |
| `tensor_assembly.py` + `TensorBasis` (section x Fourier) | 275 + basis | plasma 4, tests 7, examples 3 |
| `periodic_homogenisation.py` | 171 | 1 test, 1 example, 2 benchmarks |
| DG `enriched_approach`, `random_network_basis` | about 250 | examples and benchmarks only |
| `vertex_frame_extraction` (part of `vertex_extraction.py`) | about 150 | one test file |
Each is a feature with a user; none is proposed for deletion here.

### Docstrings and tests (separate from the code target)

| item | today | saving | note |
|---|---|---|---|
| docstrings, private functions to one line | 4 745 | -3 400 | allowed by the current pydoclint config |
| docstrings, class/module/public prose to NOTES | 6 326 + 5 173 | -4 000 | partly done already (meshes, DG) |
| **tests** (`tests/test_jax/linear_approximation` 211 files 47 665 lines + `reference_schemes` 538 = 48 203) | 48 203 | **-2 400 conservative** (helpers -1 100 net, parametrisation -600, dead-path tests -730); -3 300 with the FE oracles and the axis 1-2 contract tests | see below |

Shared test helpers (no helpers module exists today; 86 test-to-test
imports in 47 files instead): `tests/test_jax/helpers/`
- `fields.py`: zero (44 copies), one, identity (19), `IDENTITY_MAPPING`
  (51 lines), sin_sin and its source (41 sources, 32 exact solutions);
- `meshes.py`: two_boxes, annulus, square, ogrid_disk, stretch/warp/curved
  maps, the builders now imported from `test_continuity_g1` and
  `test_isoparametric_hb`;
- `spaces.py`: thin wrappers over `lagrange_space`, `dg_taylor_space`,
  `bspline_space` (40 hand-built Lagrange `AnalyticBasis` blocks in 33
  files, 351 lines; the library factory already exists);
- `models.py`: `poisson_model(dim, f, sides, dirichlet)` (93 sites, 62 files);
- `containers.py`: `fe_container`, `dg_container`, `nitsche_container`;
- `hierarchies.py` (35 wrappers of `build_hierarchy_structured`, 521 lines);
- `linalg.py`: `dense_from_matvec`, `dense_jacobian` (17 + 10 inline);
- `solvers.py`: `krylov_iterations`, `mg_rate` (18 copies);
- `errors.py`: on `error_analysis.l2_error` (24 bodies + 42 inline lines);
- `compiles.py`: `count_compiles()` context manager (18 functions + 9 inline).

### Summary table by axis

| axis | verdict | code | doc | tests | risk | when |
|---|---|---|---|---|---|---|
| 9 generic algorithms | real duplication, one home each | -300 DO NOW, -200 LATER | -120 | small | low (assert `array_equal`, compile counts) | **now** |
| 8 slow / superseded paths | 3 dead now, 6 after a precondition | -960 | -330 | -810 | low to medium (phi-FEM oracle frozen; perf fixes first) | now / after |
| 1 FE/DG/FV/collocation | small common base; time stage is the big one | -830 | -320 | -240 | low (base); high (time stage) | base now; time stage own plan |
| 2 single vs containers | base exists; mono views and multi-space-native container | -910 (-110 without decisions) | -405 | -410 | medium (treedef, API) | after in-flight |
| 5 gluing | patch level onto E; cell level stays | -120 | -55 | -130 | low | now (spline part later) |
| 6 meshes | shared layer exists; storage pipeline and helpers | -190 | -90 | small | medium (treedef) | now |
| 4 solvers | abstraction exists in `schwarz/`; five small duplicates | -70 (+ -470 decisions) | -24 | -470 | low | now / schur later |
| 3 assembly | four engines, no copy-paste; dispatch table only | (in 1) | | -95 | low | with 1 |
| 7 docstrings | private to one line, prose to NOTES | 0 | -7 400 | | none (pydoclint allows it) | anytime, per file not in flight |

### Recommended order (saving per risk first)

1. **Axis 9 DO NOW batches** (batch 0 helpers, then A-D in parallel, disjoint
   files): -420 lines, no behaviour change. Approved by the user.
2. **Axis 8 DELETE now** (`use_scan_cells` with the DG oracle, `"product"`,
   ASP switches): -49 src, -391 tests.
3. **Test helpers module** (`tests/test_jax/helpers/`): -1 100, decouples
   47 files; do it before the parametrisations.
4. **Axis 8 DELETE AFTER, phi-FEM reference** (-799 src): freeze values first.
5. **Axis 5 patch-level E** and **axis 6 helpers** (-310 code, low risk).
6. **Axis 1 `GalerkinScheme` base + dispatch** (-230 code).
7. **Axis 8 perf fixes then deletions**: `find_cell_index` default route,
   probing path, locator walks (siblings first), `use_scan_quad` after
   measurement.
8. **Axis 4 small duplicates**, then the schur parts after the schur agent.
9. **Docstrings A** (private to one line, -3 400), file by file outside
   in-flight files.
10. After in-flight work: **axis 2** (item 12, then multi-space-native
    container on decision), **mono views** on decision (with the jit fix).
11. **Time-discrete unification** (its own plan, multi-day, high risk).
12. Feature decisions (table above) if the 45 000 target stands.

### Not to unify (and why)
- Cell-level `DofMap` into `ExtractionOperator`: E per patch would grow
  leaves and treedef with the mesh (rules 1, 4); measured on HB the other
  way.
- SVD continuity vs conforming numbering; traced vs host continuity;
  vertex frames vs null space: different maths or rule 2.
- The four assembly engines: no shared code (ratio <= 0.05), each covers
  cases the others cannot.
- Single-mesh block Jacobi reshape path into Schwarz: measured 300x.
  Generic `PatchSolver` over modes/patch FD: loses memory layouts (rule 6).
- The three global dense LUs (measured blocked substitution, buffer
  donation, equilibration for HB).
- FV as DG p0: separate by measured overhead (FV NOTES).
- Single scheme as a one-patch container: deletes nothing, adds an
  identity gather to every single-patch solve.
- Cartesian closed forms and 1D/2D fast paths in a generic mesh layer.
- FE vs DG Dirichlet: strong vs weak imposition, documented asymmetry.

---

## Done (2026-11-18, applied one batch at a time)

Counts are AST counts (`count.py`) of the touched files against a copy of
`src/` and `tests/` taken at the start of the pass.

### Batch 1: axis 9, generic algorithms (code -148, docstrings +119, tests 0)
- New `utils/host_graph.py`: `greedy_colours` / `greedy_from_csr` (moved
  from `preconditioners`, still re-exported there), `pattern_colours`
  (`P^T C P` patterns), `table_pattern`, `padded_groups` (the former
  `local._padded_rows`), `clique_pairs`, `pair_sides`, `merge_points` (still
  re-exported by `cell_maps`, plasma imports it), `csr_to_ell`.
  New `utils/tensor_product.py`: `row_kron`, `row_kron_all`, `kron_all`,
  `mode_products`. Field-less mixin `LevelHierarchy` in
  `hierarchic_mesh_data.py` for both graph hierarchies (messages unchanged).
- Sites: colouring (FV hand copy, empty-graph guards, `probe_colours`,
  `_sandwich_colours`, modes distance-2, GDSW coarse probes, `overlap_colours`
  without its Python slot-pair loop, CG cell incidence); padded tables
  (`blocks_of_dof` without its Python loop, `PatchSet.idx/mask`,
  `_colour_groups`, `local` lookup tables, GDSW seed sets, bucket table);
  clique pairs (`_space_edges`, `coupling_edges`, `node_colours`, GDSW
  classes); macro-mesh edge and hex face pairing; the three point mergers;
  both ELLPACK builders; mode products (patch FD, `KroneckerInverse`, HB cell
  transfer); row-wise and sparse Kronecker chains (`lagrange.tensor_rows`,
  `field_mapping`, `continuity`, two `dof_map` collocations, `derham`,
  `spline_derham`, interpolation spaces).
- Equivalence: every replaced function run against its old copy with
  `array_equal` (and dtype) on 40 random graphs / tables / point sets, the
  macro-mesh face tables on permuted grids (orders 1, 2; 1-4 x 1-5 quads;
  hexahedra), and `mode_products` bit-identical to the old einsums eager and
  under `jit` (d = 1..3). No difference found.
- Tests: linear_approximation (all), `test_lagrange`, `test_perf_regression`,
  `mapping`, `neural_operator`, interpolation spaces: 2062 passed, 12
  skipped, 1 failed (`test_schwarz_stars::test_the_star_of_a_pole...`, test
  side: `test_nodal_poles._basis` no longer exists, unrelated). Compile-count
  guards pass with unchanged asserted counts.
- Not done in this batch (left for a later pass): `colour_classes`, the
  neighbour-table helpers (`StorageModes`), the `KeyEquality` mixin of value
  keys, Gauss points on breaks, B-spline helpers outside `splines/`, the
  monomial/Horner pair, the remaining clique sites (`frequencies`, `derham`,
  stars), `spline_auxiliary_space._pad` and `point_location` patch padding
  (different shapes), unstructured / surface face pairing (LATER in the
  table).

### Batch 2: dead options of axis 8 (code -51, docstrings -9, tests -391 and a 44-line slow companion)
- DG `use_scan_cells` removed from `EllipticDGscheme`, the mono-space,
  periodic and time-discrete DG schemes; `_cell_map` is the `vmap` alone
  (code -24, doc -5). Its oracle `reference_schemes/elliptic_dg_scheme_reference.py`
  (255 lines), `test_dg_cell_assembly.py` (136) and the slow companion
  `benchmarks/slow_tests/.../dg_cell_assembly.py` (44) deleted. Sibling
  repositories: no `use_scan_cells` anywhere.
- Lagrange `"product"` form removed from `lagrange.FORMS` with
  `_values_product` and `_nodes_weights_tuple` (code -20, doc -3);
  `analytic_bases.LAGRANGE_1D_FORMS` is the same dict (alias) and loses it.
  `test_lagrange.py` now checks the two forms and uses `"dot"` where it used
  `"product"` (jacfwd oracle, tensor table): same line count.
- `spline_auxiliary_space.MATRIX_LEVELS` and `PI_GROUPS` removed (code -7);
  solvers notes and doc_math 09 updated.
- Tests: every DG / periodic / time-discrete / multigrid test file,
  `test_schwarz_dg`, `test_spline_auxiliary_space`, `test_lagrange`, `rom`,
  `test_perf_regression`: 276 passed, 5 skipped. Compile-count guards
  unchanged.

### Batch 3: the two bugs (code +3, docstrings +1, tests +26)
- (a) `UnstructuredMesh.find_cell_index` calls `locate` when the mesh has its
  locator tables, so the default routes (`cell_expansion` post-processed
  evaluation, `artificial_viscosity`, `plots_galerkin`) no longer invert every
  cell. Kept as a name: it is the mesh API every caller uses (Cartesian
  meshes answer it in closed form). The test-every-cell search stays only for
  `build_faces=False` meshes (no adjacency, no locator). Measured: 320-cell
  disk, 2560 points, jitted, 2.82 s -> 0.034 s (x82), identical cells.
  `test_it_agrees_with_the_brute_force_it_replaces` now holds an inline
  brute-force oracle (it compared the method with itself otherwise);
  `test_find_cell_index_matches_the_cartesian_one` runs both paths.
- (b) `_HashableArray`: equality takes `equal_nan` for float/complex arrays,
  the cached hash reads canonical bytes (`-0.0` as `0.0`, one NaN), so equal
  wrappers hash alike and a NaN array equals itself. New
  `test_hashable_array_equal_values_hash_alike` (5 cases).
- Tests: every test file naming unstructured meshes, post-processing,
  artificial viscosity, plots or `find_cell_index` (52 files), utils,
  `test_perf_regression`: 763 + 128 passed, 5 skipped. Compile-count guards
  unchanged.

### Batch 4: private docstrings to one line (code 0, docstrings -3 409, tests 0)
- 402 multi-line docstrings of `_`-prefixed functions and methods in
  `src/scimba_jax/linear_approximation` (70 files, dunders left) reduced to
  their summary: 3 811 -> 402 lines. The summary is the first paragraph, or
  its first sentence when the paragraph does not fit on one line (23 written
  by hand to fit 88 columns, the original sentence moved). Args / Returns /
  Raises sections dropped; the remaining prose (about 1 900 lines with
  headings) moved to the folder notes, section "Reasons moved from private
  docstrings": appended to `NOTES.md` (top level, collocation,
  finite_volume, variables) or written to `notes/private_docstring_reasons.md`
  with an index line where `NOTES.md` is an index (basis, galerkin, dg, fem,
  meshes, solvers, schwarz, transfer).
- No code change: the AST of every module with docstrings stripped is
  identical before / after (151 files compared, 0 differ). ruff and pydoclint
  clean on the 70 files (two pre-existing ruff-format differences in
  `conforming_block_fe_scheme.py` and `schur.py`, unrelated lines, left).
- Final run after the four batches: linear_approximation (all),
  `test_lagrange`, `test_perf_regression`, `mapping`, `neural_operator`,
  `utils`, `rom`, interpolation spaces: 2194 passed, 13 skipped, 1 failed
  (`test_schwarz_stars::test_the_star_of_a_pole_is_the_cells_around_it`,
  test side, `test_nodal_poles._basis` no longer exists; failing before this
  pass too).

## Done, second pass (2026-11-18): items (a), (b), (c), near-duplicates

Counts: AST counts (`count.py`) against snapshots taken before each item
(`scratchpad/facto_snap/<item>/`). Scope of this pass after the split: galerkin,
solvers, variables, phi_fem, collocation, finite_volume (basis, meshes and
transfer go to another agent; spline / multi-space / Stokes files excluded).

### (a) `PoissonDirichletDirectPhiFEscheme` deleted (src code -589, docstrings -100, tests/bench/example code -14)
- Values frozen first: the dense 6x6 Q1 solution of the reference (49 values,
  13 digits, stored as 7 half rows since it is odd about the middle column) and
  its L2 / H1 errors (`REFERENCE_SOLUTION`, `REFERENCE_L2_ERROR`,
  `REFERENCE_H1_ERROR` in `test_phifem_scheme.py`). New fast test: the
  `PhiFEMscheme` residual vanishes at the frozen solution (1.1e-16 at the
  unrounded one, asserted < 1e-11 for the 13 stored digits). The slow
  benchmark `benchmarks/slow_tests/.../phifem_scheme.py` compares the Krylov
  solve and the errors with the frozen values (its residual-vs-dense bench is
  replaced by the fast test). The unused `reference` fixture went.
- `masked_poisson` evaluated the basis and the level set through the dense
  scheme's static helpers: inlined (same flat `(cell, point)` vmap),
  bit-identical eager and jitted (`array_equal` on `K`, `b`, the solve).
- `error_analysis`: the three dispatches to the dense scheme's own error
  methods removed (no other caller; `PhiFEMscheme` has `l2_error` /
  `h1_seminorm_error`).
- Example `solve_dirichlet_circle.py` on `PhiFEMscheme` + BiCGSTAB (run:
  1.99 s at 10x10). doc_math phi_fem page 1 and index repointed, refs
  refreshed; phi_fem NOTES section "The dense reference scheme, deleted".
- Siblings: no use in plasma, climate, waves, waves-fwi. Not touched:
  `doc_dev/graphs/linear_approximation.html` (generated graph).
- Tests: test_phifem_scheme, test_levelset_masks, test_error_analysis_mapped,
  neural_operator/test_phifem_fno: 16 passed; slow bench 1 passed.

---

## Near-duplicates: basis, meshes, transfer (2026-11-18)

### Method
Every function and method of the three folders was normalised on its AST:
docstrings dropped, identifiers, attribute names and constants abstracted
(a constant keeps only its type), nested functions kept as their own units.
Each unit became the sequence of its node types; every pair of units of at
least 40-50 node tokens was compared with `difflib.SequenceMatcher` on those
sequences (length prefilter, then `quick_ratio`, then `ratio`), and pairs at
ratio >= 0.6 were joined into clusters (union-find). Script:
`scratchpad/neardup.py` (not kept in the repository). Every cluster was then
read; the ratio only points at candidates (a cluster of 23 "evaluate a local
table" functions at 0.6 was mostly unrelated, while the outer-product tail
they share was a real duplicate). Every unification below was checked for
bit identity (values, dtypes, shapes) against the files of the start of the
pass, on dedicated probes: 65 DOF-map cases (tables, signs, boundary DOFs,
positions: structured and unstructured RT/Nédélec 2D/3D orders 0-2, nodal,
pole, HB, vector block tables on the O-grid disk and a rotated box,
Lagrange/periodic/B-spline windows, unstructured Lagrange/vertex/nodal,
periodic unstructured), 7 continuity-builder E matrices (nested dissection
with and without separator bisection, HB and B-splines, annulus), 179 basis
tables (eager and jitted, values and derivatives) and 181 mesh / transfer
entries (stored geometry of every storage mode, treedefs, children tables,
quad qualities, vector-element transfers). No difference.

### Clusters found

**basis, gluing files** (`dof_map`, `continuity`, `extraction`,
`vertex_extraction`, `traced_continuity`, `tensor_dof_map`, with
`hermite_bezier`): 31 clusters at >= 0.6, of which these are real.

| cluster | members | ratio | decision |
|---|---|---|---|
| G1 moment DOF maps | `FaceDofMap`, `EdgeDofMap`, `UnstructuredFaceDofMap`, `UnstructuredEdgeDofMap`: `layout` (1.00 between the two edge maps), `build` (0.61-0.69), `boundary_dofs`, `boundary_dof_positions` (0.79), interior block x4 | 0.61-1.00 | **unified**: parent `_MomentDofMap` (layout, build = entity blocks + interior block + one `DofTable`, boundary DOFs, positions), two entity providers `_StructuredMoments` / `_UnstructuredMoments` (`_boundary_entities`, `face_midpoints`, `_edge_midpoints`), each map keeps only `_entity_blocks` |
| G2 "classes then renumber" | `_first_of_class` + `np.unique` tail of `BlockStructuredNodalDofMap.build`, the `np.unique` tail of `BlockStructuredVectorDofMap.build`, `BlockStructuredHermiteDofMap.build` (vertex table times the per-vertex DOFs), `concatenated_dof_table`, the `connected_components` + first member of `PeriodicUnstructuredNodalDofMap.build` | structural | **unified**: `_merged_classes(n, left, right)` (classes numbered by first member, first member of each) and `_glued_table(patch_keys, patch_signs)` (equal keys are one DOF, numbered by first appearance, owner = first copy). Each method now only supplies its keys: node pairs (nodal, poles), entity keys and signs (vector), `vertex * m + q` (HB), distinct keys (concatenated) |
| G3 side names | `if name in ("boundary", "all") ... side_to_axis ... KeyError` in `BSplineDofMap`, `BSplineDerhamDofMap`, `PeriodicLagrangeDofMap`, `HermiteBezierDofMap`, the structured moment maps (`spline_multipatch.boundary_dofs` and `VariablesFE.boundary_dofs` too, not editable now) | 0.71-0.76 | **unified**: `_sides(name, dim)` |
| G4 Lagrange tables | `LagrangeDofMap.build` / `PeriodicLagrangeDofMap.build` (0.76) | 0.76 | **unified**: one `build` with `periodic_axes = ()` by default and the shared `_layout`; `_window_connectivity` and the Lagrange build read `_structured_cells` |
| G5 unstructured nodal | `UnstructuredLagrangeDofMap` / `UnstructuredVertexDofMap`: `build` (0.64), `boundary_dofs` (0.69), positions | 0.64-0.69 | **unified**: the vertex map is the Lagrange map with `_CORNERS = True` (corner columns, corner lattice, Q1 check) |
| G6 nested dissection | `continuity._reduce` / `_reduce_separator` (0.85) | 0.85 | **unified**: one `_reduce` (split by sample place, or by graph bisection without `row_ids`) |
| G7 basis jets | `_cell_basis_jets` / `_patch_basis_jets` (0.94) | 0.94 | **unified**: `_jets(f, y, order)` |
| G8 E copies | `ExtractionOperator.kron`, `section`, `with_left_inverse`, `with_weights`: four 15-argument constructor copies | 0.75 | **unified**: `_replace(**changes)` |
| G9 factor axis | `_factor_apply` / `_factor_transpose` (0.73) | 0.73 | **unified**: `_factor_axis(blocks, width, transpose)` (same ops, same jaxpr) |
| G10 device cache | `_stacked_device` / `_joined_device` (0.64) | 0.64 | **unified**: `_cached_device(key, tables, host)` |
| kept | `gather` / `gather_groups`, `scatter_add` / `scatter_add_groups` (0.60) | | hot path; the joined form exists to make one gather per level, the grouped form serves factors and products: merging changes the traced programs |
| kept | `patch_pattern` / `patch_matrix` (0.70) | | different contract: the pattern is read with traced weights |
| kept | `TensorDofMap` vs `GluedTensorDofMap` (`build` 0.64, `_section_variables`/`_factor_spaces` 0.85) | | `TensorDofMap` is `GluedTensorDofMap` with a `DiscontinuousDofMap` factor, but `variables_fe.py` and `transfer/hierarchy.py` (not editable now) dispatch on `hasattr(dof_map, "_factor_variables")`: making it a subclass would switch the modal factor to the glued solves. LATER, with those two files |
| kept | `_map_jets_body` (continuity) / `_map_jets_one` (traced) (0.63) | | one vmaps three programs, the other jets one point with an optional Hessian; merging changes the continuity jaxprs for 4 lines |
| kept | SVD continuity, traced weights, vertex frames as separate builders | | the audit's "not to unify": their E builder is already shared (`ExtractionOperator.from_matrices` / the constructor); what differs is the maths of the weights |
| kept | `boundary_dof_positions` / `dirichlet_collocation` / `_traced_trace_solver` of `BSplineDofMap` (0.62) | | three outputs of the Greville points; the shared part is already `_greville_points` |

Target asked ("one gluing pipeline, each method supplies its equivalence /
weight rule"): reached for the permutation gluings (nodal, poles, vector,
HB, concatenated, periodic unstructured: rule = keys or pairs, then the
shared `_merged_classes` / `_glued_table`). The weighted gluings (SVD
continuity, traced weights, vertex frames) already share their E builder;
they do not share a renumbering because their global DOFs are SVD columns
or frames, not classes. Converging `BlockDofTable` on E itself (audit axis 5
steps 2-6) needs `conforming_block_fe_scheme.py`, `derham.py` and
`spline_multipatch.py`: not editable in this pass, so `BlockDofTable` and
`build()` stay as they are (no call site changed).

**basis, rest**: 6 clusters at >= 0.6 (one spurious chain of 23).

| cluster | members | decision |
|---|---|---|
| B1 outer products | `lagrange.tensor_table`, `_taylor_table`, `BSplineCells.evaluate_cell`, `_bspline_scalar_from_reference` (+ `_bspline_from_reference` repeat), `_reference_vector_shape_functions`, `_hermite_bezier_on_box`, `local_hermite_bezier_parametric_by_logical`, `HermiteBezierCells.evaluate_cell` (0.70-0.95) | **unified**: `utils/tensor_product.outer_table(factors, out_dim=None)` |
| B2 Piola maps | `local_rt_basis`, `local_nedelec_basis`, both `_by_logical`, the tail of `_bspline_derham_from_reference` (0.84) | **unified**: `_piola(phi_hat, jac, kind)` (square or surface J); the physical RT / Nédélec are their `_by_logical` at the unit-cell point (`_vector_element_at_physical_point` gone) |
| B3 physical point to unit cell | 8 copies of `local_inverse_mapping` + `_cell_to_unit_hypercube` | **unified**: `_unit_point(coords, i, mesh)` |
| B4 point bases | `KernelBasis`, `DeepBasis`, `RandomFeaturesBasis`, `RandomFeaturePOUBasis`: `__call__` (0.78), `derivative` (0.65-0.75), `kernel_function`, `Id` twice | **unified**: field-less mixin `_PointBasis` (`__call__`, `derivative`, `kernel_function` from `_value(i, x)`); `Id` defined once (re-exported) |
| kept | `_matern32_jvp` / `_matern52_jvp` (0.91) | two different formulas of 7 lines; a factory would be longer |
| kept | `local_bspline_derham_basis` / `_by_logical` (0.91) | the physical one reads `x_logical` from the inverse map, the logical one from the cell map: different rounding |
| kept | `_corner_of` / `_side_nodes` (0.74) | the first keeps one corner per node (a collapsed side loses the others) |
| kept | `_rt_dof_rows` / `_nedelec_dof_rows` (0.65), `TensorBasis._by_logical` / `at_unit_cell_point` (0.78), HB `dirichlet_values` / `interpolate` (0.63) | different maths (moments, Taylor jets, a solve) |

**meshes**: 28 pairs at >= 0.65.

| cluster | members | decision |
|---|---|---|
| M1 storage pipeline | `Mesh.fill_face_expansion` / `UnstructuredMesh.fill_face_expansion` (0.95), `UnstructuredMesh._fill_face_storage` / the face block of `Mesh._run_storage` (0.71), `_STORAGE_FIELDS` and three clearing loops | **unified** in `StorageModes`: `_STORAGE_FIELDS`, `_clear_storage`, `_fill_face_storage`, `fill_face_expansion` with the hook `_wants_face_expansion`; treedefs and leaf counts unchanged on every storage mode (probe) |
| M2 corner tables | `point_location._corner_columns` = `unstructured_mesh._corner_positions` (0.92) | **unified** (one function) |
| M3 polygon quality | `quad_fill._corner_quality` / `_cell_quality` (0.88) | **unified**: one polygon is one cell |
| M4 product map | `_ProductMap.__call__` / `backward` (1.00) | **unified**: `_per_factor(z, method)` |
| kept | `_1d_find_cell_index` / `_2d_...` (0.79), `_2d_cartesian_local_unit_normals_interface` / `_cartesian_...` (0.87) | the 1D/2D fast paths (audit "not to unify") |
| kept | `CellLocator._greedy` / `_rings` (0.83) | axis 8: delete both after plasma drops its strategy rows |
| kept | `_local_weights_points` of `Mesh` / `UnstructuredMesh` / `ManifoldMesh` (0.66-0.75), `_local_unit_normals_interface` pairs | analytic `local_det_jac` vs `jacfwd` vs Gram (audit "different on purpose") |
| kept | `certified_bezier` / `certified_cells` (0.69), `InterfaceTrace.__init__` / `ProductBlockMesh.__init__` (0.69) | different objects |
| kept | the volume part of `_run_storage` / `UnstructuredMesh._fill_volume_storage` | the Cartesian mesh has a host lattice path and fills volumes before faces, the unstructured one faces first: the order decides what the jitted fill flattens; left |

**transfer** (the files open to edit): 20 pairs at >= 0.6.

| cluster | members | decision |
|---|---|---|
| T1 children tables | `structured_children` / `structured_children_nd` (0.77) | **unified**: one function, `structured_children` an alias (both names used in src, tests, examples) |
| T2 cell apply | `NestedVectorElementTransfer.prolong` / `restrict_primal` (1.00) | **unified**: `_cell_apply(dofs, gather, per_cell, scatter, weight, shape)` |
| kept | `prolong` of `HermiteCellTransfer`, `NestedTransfer`, `NestedDegreeTransfer`, `CellwiseTransfer`, `LagrangeToHermiteCellTransfer`, `HermiteBezierTransfer` (0.70-0.80) | same gather / einsum / scatter skeleton but one loops over children with per-child matrices, one uses the in-bounds gathers (`rows_in_bounds`), one is unweighted, one scales: a parametrised core would carry four switches for 2-3 lines each |
| kept | `KroneckerTransfer.local_prolongation` / `HermiteBezierTransfer.local_prolongation` (0.66), `NestedTransfer.__init__` / `NestedDegreeTransfer.__init__` (0.60) | different tables |

### Done N1: gluing near-duplicates (code -295, docstrings -107, tests 0)
- `dof_map.py` (code -216, doc -108), `extraction.py` (-55, +1),
  `hermite_bezier.py` (-16), `continuity.py` (-8): G1 to G10 of the table
  above. AST counts against the files of the start of the pass.
- No public name removed or renamed; `BlockDofTable`, `build()`,
  `concatenated_dof_table`, `from_block_table` / `block_table()` unchanged
  (plasma and the containers read them). Private names gone:
  `_first_of_class` (doc_math page 04 updated), `_reduce_separator`,
  `_factor_apply` / `_factor_transpose`; none used in the sibling
  repositories, examples or benchmarks.
- Bit identity: 65 DOF-map cases and 7 continuity E matrices, values,
  dtypes and shapes, against the start-of-pass files: no difference.
- Tests: the 124 test files naming the gluing modules plus
  `test_perf_regression`: 874 passed, 6 skipped, 4 failed
  (`test_guide_fem_optimiser`, `test_galerkin_operator_default_solver` x2,
  `test_galerkin_warm_start`: `SecondDerivativeError` from
  `galerkin/jet_probe.py`; they fail the same way with the start-of-pass
  basis, so they belong to the galerkin work in progress). Compile-count
  guards pass with their asserted counts.

### Done N2: basis near-duplicates (code -82, docstrings -50, tests +17)
- `analytic_bases.py` (code -30), `random_network_basis.py` (-41, doc -71),
  `hermite_bezier.py` (-13), `hermite_bezier_cells.py` (-1), `lagrange.py`
  (-4), `kernel_basis.py` (0, doc +14: the mixin's docstrings),
  `utils/tensor_product.py` (+7, doc +9: `outer_table`): B1 to B4.
- Bit identity: 179 local tables (Lagrange, Taylor, B-spline, spline de
  Rham, RT, Nédélec, L2 Piola, HB, eager and jitted) and the values,
  derivatives and kernel adapters of the four point bases: no difference.
- Tests: one parametrised test `test_the_derivative_is_the_jacobian_of_the_value`
  over the four point bases (the shared `_PointBasis.derivative` had no
  test). The 136 test files naming the touched modules plus
  `test_perf_regression`: 1003 passed, 5 skipped, 3 failed
  (`test_guide_galerkin_method::test_implicit_differentiation_through_the_solve`,
  `test_time_discrete_inverse` x2: the same `SecondDerivativeError`, the same
  with the start-of-pass basis).

### Done N3: meshes and transfer near-duplicates (code -76, docstrings -10, tests 0)
- `unstructured_mesh.py` (code -61), `mesh.py` (+12: the shared pipeline in
  `StorageModes`), `point_location.py` (-6), `quad_fill.py` (-3),
  `tensor_mesh.py` (-8), `transfer/modal.py` (-12), `transfer/vector_element.py`
  (+2): M1 to M4, T1, T2.
- Bit identity: stored geometry of every storage mode on a Cartesian and an
  unstructured mesh, treedefs (object addresses masked) and leaf counts,
  product-map images and preimages, children tables, polygon qualities,
  vector-element transfers (RT, Nédélec): no difference.
- Public names kept: `structured_children` (alias of `structured_children_nd`,
  used by tests and examples), `fill_face_expansion` (now on `StorageModes`).

### Final run (after N1-N3)
- `tests/test_jax/linear_approximation` (whole directory) and
  `test_perf_regression`, `-n 2`: **1496 passed, 12 skipped, 0 failed**
  (6 min). The compile-count guards (20 files) pass with their asserted
  counts unchanged. After that run, `NestedVectorElementTransfer._cell_apply`
  was compacted (same operations, probe bit-identical) and four stale
  `Raises` sections dropped: `test_multigrid_vector_element`,
  `test_multigrid_maxwell` 13 passed.
- ruff, ruff-format and pydoclint (pre-commit) clean on the 18 touched files.
- Totals of the pass (AST counts, touched files against the start of the
  pass): basis code -380, docstrings -166; `lagrange.py` and
  `utils/tensor_product.py` code +3, docstrings +9; meshes code -66,
  docstrings -2; transfer code -10, docstrings -8; **code -453, docstrings
  -167**; tests +17 (one parametrised test).
- Left for later (files not open in this pass): `BlockDofTable` onto E
  (`conforming_block_fe_scheme.py`, `derham.py`, `spline_multipatch.py`,
  whose `_signed_classes` is a fifth "classes then renumber" in a Python
  loop); `VariablesFE.boundary_dofs` (`variables_fe.py`) repeats the
  structured Lagrange side selection that `_sides` / `_side_dofs` give;
  `TensorDofMap` as a `GluedTensorDofMap` with a discontinuous factor
  (`variables_fe.py`, `transfer/hierarchy.py` dispatch on
  `_factor_variables`); `spline_multipatch.boundary_dofs` onto `_sides`.

### (b) Single-array schemes as views (src code -228, docstrings -124, tests 0)
- Measured first, with a compile counter (`jax.monitoring` listener on every
  backend compilation, per test, eager vs jitted, attributed by stack):
  `linear_approximation` + `rom` + `test_perf_regression`, `-n 2`, persistent
  cache off. Baseline: **45 759 programs, 813 s of compilation** (eager
  single operations 20 668 / 195 s; `_point_flux_body` eager 1 635 / 14 s;
  frames in the FE one-space class eager 1 401 / 11 s).
- The audit's first step, jitting the one-space residual, is **refuted**:
  48 580 programs / 928 s (+6 %, +14 %) and 3 failures (jet-order fallback:
  JAX differentiates a jitted residual after the `try/except JetOrderError`
  has returned). Reverted; the eager route stays until the jet-order decision
  moves to plan preparation (galerkin `notes/schemes_and_modules.md`). The
  1 844-program figure of 2026-11-16 is now spread over the containers and
  the eager `solve_pure_batch` callers (top: divergence-conforming Stokes,
  spline Taylor-Hood, ROM lifting), not the one-space classes.
- Applied (no behaviour change, bit-identical on 65 arrays, see the galerkin
  notes): `scheme_api.SpaceList` (FE/DG shared `__new__`, `as_mono_space`,
  `n_spaces`, `n_equations`, `_one_or_all`, DOF concat/split, `_resolve_key`,
  solve hooks), `scheme_api.OneArrayScheme` (one-array solve hooks of FE
  mono, DG mono and FV), `FastAssembly._fast_spaces`, `_test_functions`,
  `_cell_integrals` (the four volume quadratures), FE mono on
  `OneSpaceAccess` and one factory for its five `*_from_blocks` wrappers.
  Class names unchanged (siblings import `EllipticFEschemeMonoSpace`).
- Tests: 41 files covering FE, DG, FV, phi-FEM, periodic, time-discrete,
  containers, jet probes, `test_perf_regression`: 227 passed, 2 skipped.

### (c) First-audit D1-D6, solvers part (src code -308, docstrings -168; tests code -35; D6 callers code -19)
- D1 `ColouredGaussSeidel` + `coloured_gauss_seidel` deleted; the
  geometries benchmark loses its `gs` row (it was out of the default set).
- D2 `solvers/anderson.py`, `solvers/regularized.py` deleted
  (`test_nonfinite_residual` keeps the two Newton strategies).
- D3 `schwarz.HGenEOCoarse` and its test deleted.
- D5, solvers part: `DiagonalSmoother` deleted (the tests build
  `PreconditionerSmoother(ColouredJacobi(1/d))` through a 3-line helper).
  Kept: `smoothers.cell_lines` (now used by `line_patches`, no longer
  test-only). Skipped: `schur.DiagonalInverse` (`schur.py` is edited by the
  spline agent); the basis parts of D5 and D4 `UnstructuredVertexDofMap`
  (basis/ belongs to the other near-duplicate agent now).
- D6 `SchwarzSmoother` and the `smoothers.__getattr__` shim deleted; 20
  callers rewritten to `Schwarz(...)` (8 tests, 6 examples, 6 benchmarks,
  one explicit printed file list, `blocks=` -> `patches=`,
  `multiplicative=False` -> `combine="additive"`, the defaults are equal).
  Siblings: no import of any removed name (grepped plasma, climate, waves,
  waves-fwi).
- doc_math (solvers, schwarz) rows and sections replaced by removal notes,
  refs refreshed (a stale `greedy_colours` row that stopped the refs script
  repointed to `utils/host_graph.py`). Reasons: solvers
  `notes/krylov_and_preconditioners.md`, "Removed on 2026-11-18".
- Tests: smoothers, schwarz, nonfinite residual, every rewritten test file,
  block Jacobi / Gauss-Seidel, Krylov, `test_perf_regression`: 183 passed,
  3 skipped.

### (d) Near-duplicate audit and unification: galerkin, solvers, variables, phi_fem, collocation, finite_volume

Method: every function of the scope normalised by AST (identifiers,
attribute names, keywords and constants abstracted, docstrings and
decorators dropped), exact clusters by equal dumps, near ones by
`difflib` ratio >= 0.78 on the node-type sequence (functions >= 8 lines;
script `scratchpad/neardup.py`), plus the coordinator's shingle scan
(`neardup_scan_04.py`). Parent/nested-function pairs (a closure inside its
own parent) are false positives and were dropped. basis/, meshes/ and
transfer/ (with the DOF gluing) moved to another agent mid-pass and are not
covered here; the spline / multi-space / Stokes files were excluded.

Clusters found and applied (src code / docstrings, AST count; items (b) and
(d) together for the FE/DG scheme pair):

| cluster | copies | single home | code |
|---|---|---|---|
| FE/DG space bookkeeping (`__new__`, `as_mono_space` x2 methods + x2 functions, `n_spaces`, `n_equations`, `_one_or_all`, concat/split, `_resolve_key`, solve hooks) | 2 each, exact | `scheme_api.SpaceList` | in (b) |
| one-array solve hooks (FE mono, DG mono, FV) | 3 | `scheme_api.OneArrayScheme` | in (b) |
| volume quadrature `forms_at` + vmap/scan + weighted sum | 4 (FE x2, DG x2), exact | `FastAssembly._cell_integrals` | in (b) |
| test functions per space (basis, field) | 3 (FE x2, DG) | `FastAssembly._test_functions` | in (b) |
| `_space_functions` + `post_processed` + `local_variables_for_equation` | 2 (FE, DG), 0.81 | `FastAssembly._space_functions` + `_expansion` hook | -40 |
| DG dense Jacobian vs general JVP (scatter of local derivatives) | 2, 0.81, 70/64 lines | `EllipticDGscheme._local_rows_derivative(derive, tail)` | -40 |
| periodic DG Jacobian vs JVP wraps | 2, 0.83 | `PeriodicEllipticDGscheme._add_wraps` | -5 |
| time-discrete stage `jvp` vs `jacobian` | 2, 0.97 | `GalerkinStage._mass_plus_spatial` | -2 |
| jet-probe custom JVP rules (`_slope`/`_hessian`, `jet_probe`/`_slope2`/`jet_probe2`) | 2 + 3, exact | `_terminal(order)`, `_chained(derivative)` | -47, doc -23 |
| Kronecker-sum least-squares fit | 2 (sum factorisation, patch FD `_masked_fit`), 0.89, 41/56 lines | `sum_factorisation.kronecker_sum_fit(..., mask)` | -52 (patch FD) |
| "held DOFs are whole grid lines" | 2, 0.82 | `sum_factorisation.held_grid_lines` | in the above |
| batch padding `split` | 4, exact | `sum_factorisation._chunker` | -8 |
| `as_param_function` vs `collocation_param_function` | 2, exact but `f_type`/`size` | `as_param_function(..., f_type, size)` | -5 |
| FE/DG variables constructor checks | 2, 0.84 (112/74 lines, plus an if/else with equal branches and a dead commented draft) | `CellExpansionVariables._set_bases` | -80 |
| FE `_local_mass_and_rhs` vs `_from_values`; DG `_local_rhs` vs `_from_values` | 2 + 2 | one function with `values=` | -50 |
| L2 vs H1 squares at quadrature points | 2, 0.90 | `error_analysis._quad_squares_jit(derivative)` | -6 |
| block-Jacobi face block `_L` / `_R` | 2, exact | `_jit_face_block(..., side)` (static) | -8 |
| Schwarz star DOFs `__call__` | 2, exact | `patches._CellStars` | -17 |
| group rows by value (argsort + searchsorted) | 3 (two star rules, Vanka) | `utils.host_graph.members_of` | -10 (+8 helper) |

Bit-identity: 93 arrays (FE auto/general on straight and warped maps:
residual eager and jitted, element matrices, diagonal, volume terms per pair
and per cell, dense Jacobian, JVP, solve, L2/H1 errors; one-space multi FE;
DG with and without the scanned quadrature, Jacobian, JVP eager and jitted;
phi-FEM residual) compared with `array_equal` against the code before (b):
all equal. Not dumped bitwise, same operation sequence, covered by tests:
the Kronecker fit, the star rules, the time-discrete stage, the collocation
wrapper, the variables constructors and right-hand sides.

Checked and kept (reason):
- `krylov.arnoldi_cycle` ~ `fgmres_lax`, `local._banded_entry_solve_eager`,
  `nonlocal_boundary.one` and similar: a closure inside its own parent.
- `Schwarz.smooth` / `post_smooth`: two API entry points over one `_sweeps`.
- `coarse.prolong` / `restrict` block path: merged, then reverted: the
  shared helper cost as many lines as it saved (+3).
- collocation `_newton_solve_*` / `_linear_solve_*` ~ `solvers.base`
  `_solve_fwd`: least-squares solves with a Gauss-Newton adjoint and a
  Tikhonov term, another method; only the `custom_vjp` boilerplate matches.
- `collocation_elliptic.parameter_jacobian` ~ `_jacobian_scheme`: derivative
  in the parameters vs in the DOFs, different contracts.
- constructors (`EllipticCollocationScheme` vs `KernelMFS`, time-discrete
  collocation vs FE): a few shared assignments, boilerplate.
- FE/DG `element_matrices` (6 lines each): one dispatches through the
  one-array API, the other through `type(scheme)` for the periodic subclass.
- `dg/flux.py` pairs: spline-agent file.

Totals of (d) (AST, against the snapshot taken before it): src code -314,
docstrings -49, comments -39; `utils/host_graph.py` +8 code. Tests: none
merged in (d) (no test exercised a deleted function directly; the merged
paths are covered by the existing per-scheme tests).

### Final check of the second pass
- `tests/test_jax/linear_approximation` + `rom` + `utils` + `neural_operator`
  + `test_perf_regression`, `-n 2`, persistent cache off: **1937 passed, 13
  skipped, 0 failed** (16 min).
- Compile counts, same counter, on the 1 214 tests run both before (b) and
  at the end: `test_perf_regression` 253 -> 253 programs; tests of the
  touched modules (361) net +7 programs with +418 / -411 per-test scatter
  (xdist assignment and `clear_caches` every 75 tests reorder the caches:
  noise, no systematic change); the whole set 44 594 -> 46 992, of which
  +1 991 in one test, `test_divergence_conforming_stokes::
  test_the_block_preconditioner_is_flat_in_h`, a file the spline agent edits
  during this pass (not touched here).
