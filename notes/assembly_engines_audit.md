# Assembly engines audit: one "jets + tables" engine with contraction strategies (2026-11-18)

Read-only audit, by reading the code in full: `galerkin/fem/fast_assembly.py`,
`galerkin/fem/sum_factorisation.py`, `galerkin/fem/tensor_assembly.py`,
`galerkin/pointwise.py`, `galerkin/jet_probe.py`, the general path of
`fem/elliptic_fe_scheme.py` and `fem/elliptic_fe_scheme_mono_space.py`, the
containers (`block_structured_scheme.py`, `fem/conforming_block_fe_scheme.py`,
`fem/conforming_multi_space_scheme.py`), the DG fast faces
(`dg/elliptic_dg_scheme.py`) and the two outside readers of the point program
(`solvers/schwarz/frequencies.py`, `transfer/hierarchy.py`). Measurements quoted
are from `galerkin/fem/notes/assembly_and_factorisation.md` (written "NOTES"
below) unless stated. Nothing was run except a line counter.

Question asked: is there ONE engine "jets + tables" with several contraction
strategies (dense table, axis-factorised, mode-factorised, pointwise), the
general autodiff path as fallback, the duplication being the ENVELOPE around
each strategy?

Short answer: yes for the structure, but less code is duplicated than the
hypothesis assumes. The point layer (layouts, jet probes, `_point_flux`,
`_point_tangents`, `_perturbed`, `_form_order`, `_probes_for`) is ALREADY
shared: `sum_factorisation.py` imports 11 private names of `fast_assembly.py`,
`pointwise.py` 10, `tensor_assembly.py` and `frequencies.py` 2 each. What is
duplicated is the plan lifecycle, the probes, the point-iteration adapters, the
known-field mechanism, the group machinery and the dispatch in the schemes.
Realistic saving: about 650-700 code lines (about 7 000 AST nodes) of 4 928
(about 14 %). The value of the merge is one lifecycle and one probe (two latent
issues found below), more than the line count.

Counting method (all figures): "code lines" are lines holding a token that is
not a comment, a docstring or blank (`tokenize`); "AST" is the number of
`ast.walk` nodes. Script: a 40-line counter in the session scratchpad, not
committed.

| file | lines | code lines | AST |
|---|---|---|---|
| `fem/fast_assembly.py` | 2 495 | 1 800 | 16 952 |
| `fem/sum_factorisation.py` | 3 018 | 2 012 | 22 593 |
| `fem/tensor_assembly.py` | 449 | 275 | 3 012 |
| `pointwise.py` | 1 173 | 726 | 7 484 |
| `jet_probe.py` | 258 | 115 | 972 |
| total | 7 393 | 4 928 | 51 013 |

(The concept audit, `notes/concept_inventory_audit.md` P17, counts 3 688 for
"the four fast engines" with another counter and without the solver-side part of
`sum_factorisation.py`; its verdict "compute different things, keep; their
output converges in 2.7" stands for the contraction cores and is refined below
for the envelope.)

---

## 1. Map of the paths

### 1.0 The shared point layer (exists today, in `fast_assembly.py`)

- Jet vocabulary: `Layout` (`fast_assembly.py:64`, `"nodal"` or `"field"`,
  `n_rep`, `n_b`, `k`, `size`, `signed`, `order`), `layout_of` (171),
  `_component_jet` (197), `_unpack` (206), `_field_jet` (216), `_split_trial`
  (228), `jet_length` (150): 94 code lines.
- Point program: `_point_flux` / `_point_flux_body` (905/920: builds the trial
  probes with `probe_param_function`, reads the bilinear minus linear form,
  `jacrev` in the test jet; contracts a componentwise form on a vector element,
  NOTES 2026-11-14), `_point_tangents` (1016: one vmapped `jvp` per trial space,
  `N` as the first primal; `jacfwd(has_aux)` on torch), `_over_points` (1067):
  163 code lines.
- Probes: `jet_probe.py` (strict `custom_jvp` probes raising `JetOrderError`,
  relaxed affine probes under `relaxed_probes()` for torch): 115 code lines.

### 1.1 General autodiff path (`assembly="general"`, the oracle)

- Entry points: `EllipticFEscheme._general_volume_rows_eq`
  (`elliptic_fe_scheme.py:1000`, one `vmap` over cells of
  `_assembly_local_volume_cell_pure`, itself `jacfwd` in the test coefficients
  of `_cell_integrals`), `_general_volume_blocks_and_rows_eq` (1375,
  `blocks_and_rows` = one `vjp` per cell, chunked by `resolve_block_chunk`,
  `BLOCK_COLUMNS = 4608`, `BLOCK_BYTES = 256 MB`), `_local_jacobian` (1061,
  dense). DG: `EllipticDGscheme._volume_rows_eq` (`dg/elliptic_dg_scheme.py:1647`)
  general branch, `_interior_face_blocks` (512) general branch.
- Prepares nothing (no plan, no table). The quadrature-point closures
  (`_cell_integrals`, `_space_functions`, `_test_functions`, `_field_k`) live
  in the `FastAssembly` mixin (`fast_assembly.py:1467-1643`, 137 code lines)
  although they are the general path.
- Produces rows and dense element matrices `(n_cells, k_s, o_s, k_t, o_t)`.
- Selected when: `assembly="general"`; `DEFAULT_ASSEMBLY = "general"` of a
  subclass replacing the whole assembly (phi-FEM, reference schemes); no layout
  (post-processed vector element, `n_fields > 1`, unknown element); a third
  derivative (`_FORM_ORDER[key] = None`); a traced space never verified, or one
  traced through a closure (`_captures_traced`, 1271); a learned basis built in
  the trace; points differentiated on torch (`_points_differentiated`, 1318);
  a JetOrderError met at assembly (`_fast_or_general`, 2185).

### 1.2 Fast engine, dense tables (`fast_assembly.py`)

- Entry points: `FastAssembly._fast_rows` (2240), `_fast_blocks_and_rows`
  (2254), reached through `_fast_or_general` (2185) from
  `EllipticFEscheme._volume_rows_eq` (`elliptic_fe_scheme.py:971`) and
  `_volume_blocks_and_rows_eq` (1321), DG `_volume_rows_eq` (1647) and DG
  `element_matrices_and_residual` (about 1864).
- Prepares (lazily, `prepare` 1725, triggered by `tree_flatten` 1675, by the
  `_make_*_fn` wrappers 2134-2167 and by `_fast_ready` 2172):
  - tables: `_space_tables` (309) in chunks of 64 cells (`_TABLE_CELL_CHUNK`,
    ROCm aperture fault), `_family_tables` (425) for a family of patches,
    reduced to the first component (`_reduced_table`, 249);
  - geometry: reference maps `M_c(q)` by least squares (`_reference_maps`,
    585, `pinv`, rebuilt-and-checked, snapped), modes `"ref"` (cell 0 table
    plus maps), `"cell"` (a spline: one table per cell), `"live"` (learned
    basis: recomputed);
  - static plan `TestPlan(s, modes, layouts, pairs)` with
    `PairPlan(t, "gemm"|"point", kept)` (612, 628), frozen dataclasses in the
    aux_data; numeric refs `(x, w, sides, products)` in the children;
  - probes: `_nonzero_pairs` (688, exact, jaxpr DCE; torch keeps every pair),
    `_unfolded_patterns` (799, 3 jitted draws over every point when
    `full_flops >= PROBE_FLOPS = 2e8`);
  - cost model `_strategy` (837: `GEMM_EFFICIENCY = 3`, `GEMM_MIN_CELLS = 4`,
    a `"field"` layout with maps goes point by point).
- Produces rows `(n_cells, k_s, n_eq)` and per-pair dense blocks scaled by the
  Dirichlet slopes; the scheme scatters them.
- Line count: contraction core `_jets`, `_rows`, `_pair_blocks`, `_strategy`,
  `_apply_maps`, `_physical` 134; tables 169; maps 69; ENVELOPE 976 (caches 153,
  plan objects 11, probes 81, trace contexts 80, backend 13, jet order 29,
  lifecycle 179, plan building 244, dispatch 19, output wiring 87, groups 80);
  general path in the mixin 137; shared point layer 257.

### 1.3 Sum factorisation (`sum_factorisation.py`), chosen INSIDE the fast engine's preparation

- Selection: `FastAssembly._prepare_concrete` (`fast_assembly.py:1814-1846`)
  calls `_sum_factorisation_plan` (2462) first; a plan sets `_sumfact_plan`
  and `_sumfact_geometry` and the engine's tables are NOT built
  (`_fast_plan = None`). `plan_for` (`sum_factorisation.py:620`) refuses: more
  than one space or equation, a nonlocal term, no tensor layout
  (`_unchecked_layout` 572: `tensor_factor_of`, structured `Mesh`, untrainable
  map, tensor Gauss rule `_tensor_rule` 312, tensor numbering
  `_tensor_numbering` 220), a known field of another space, then the torch
  switch (`EXTENDED_ON_TORCH = False`, 91, for mapped, vector or order 2), then
  the gate `POINTS_DENSE_RATIO = 5` (83, 701-705: `(nb k)^2 < 5 * kept * q^d`
  keeps the dense engine), then the basis check `_basis_gap` (401). Product of
  one tensor family: `_prepare_product` (`fast_assembly.py:1784`).
- Entry points: `volume_rows` (2966) and `volume_operator` (2983), from the
  same two scheme hooks, `applies` (2755) tested before the fast engine.
- Prepares: `TensorLayout` (105) and `SumFactorisationPlan(layout, kronecker,
  kept, n_comp, order)` (154) in the aux_data; `_sumfact_geometry` = stored
  `(x, M, det J)` per point on a mapped layout (`STORE_GEOMETRY`, 2825); axis
  tables are recomputed in the trace (`_axis_tables`, 1174; a loop hoists them).
- Probes: `_probe_form` (785: 3 draws at one random point per cell, constancy,
  `_structurally_constant` 1015 by NaN propagation, `_point_check` 1064 up to
  `POINT_CHECK_LIMIT = 1e5` points), group variants `_group_kept` (895),
  `_shared_kept` (930).
- Produces rows `(n_cells, nb, k)` and a `SumFactorisedOperator` (1395):
  `apply` (points or Kronecker, 1504), `diagonal` (1627), `element_matrices`
  (1789), `kronecker_patch_blocks` (1856), `with_extra` (1473, flux
  conditions), plus solver-side extras (fast diagonalisation, separable model,
  global FD, `KroneckerCoarsening` 2543, `MaterialisingProjector` 2655).
- Line count: contraction core (interpolate/integrate, points and Kronecker
  applies, bands) 278; axis tables 61; geometry 73; layout detection 322;
  linearised-operator outputs 187; ENVELOPE 529 (plan 80, probes 311, point
  adapter 138); solver side and coarsening 497 (not assembly, stays).

### 1.4 Tensor section x Fourier assembly (`tensor_assembly.py`)

- Selection: `applies` (83: one scalar space, trial = test `TensorBasis`
  without pullback, product rule = product of the factors' rules,
  `assembly != "general"`), tested FIRST in both scheme hooks
  (`elliptic_fe_scheme.py:976`, 1331). Not prepared:
  `FastAssembly._prepare` (1743) skips the engine for it (29 GB of reference
  products at N = 32, NOTES); a product of ONE tensor family goes to sum
  factorisation instead (`_prepare_product`).
- Entry points: `factorised_rows` (201), `factorised_blocks_and_rows` (215),
  both `_factorised` (244).
- Prepares nothing; factor tables `factor_tables` (123) recomputed in the trace.
- Produces rows and dense element matrices `(n, nb, 1, nb, 1)` (the scheme
  applies the slopes, `elliptic_fe_scheme.py:1338`).
- Line count (275): core contraction about 95 (the DFT GEMMs, the two-step
  block contraction, the loop order second factor outside / section inside);
  envelope about 80 (point adapter, known jets, batching `POINTS_PER_BATCH =
  2^20`); applicability 32; known fields 42; tables 13.

### 1.5 Pointwise tangents for the ROM (`pointwise.py` + `jet_probe.py`)

- Entry points: `pointwise` (855), `entity_values` (773), `sampled_state`
  (416), `assemble_from_tangents` (1067), `assemble_from_flux` (1153).
  Callers: `rom/problem.py`, `rom/detect.py`, `rom/hyperreduction/{quadrature,
  operator_eim, residual_deim}.py`.
- Prepares: `EntityGroup` (46) per (kind, equation, boundary batch),
  `SamplePlan` (241, value-keyed); no table cache: every entity recomputes its
  tables (`_cell_geometry` 442 calls `fa._cell_tables` per cell, mode
  `"live"`), DG faces through `_interior_face_tables` /
  `_side_tables`, FEM boundary faces through `jacfwd` of the test field
  (`_fem_boundary_geometry` 653).
- Produces `PointwiseTangents` (N, D per entity group), a `TangentOperator`
  (925, the scheme's `_block_apply.core`) and residuals.
- Selection: explicit call; `check_supported` (105) refuses a subclass, a
  non-nodal or post-processed space, a nonlocal term, a pre-computation, DG
  faces not eligible, a second derivative (`JetOrderError` re-raised as
  `NotImplementedError`).
- Line count (726): entities, state and samples 212 (ROM-specific, keep);
  point programs 224 (cells reuse `_point_tangents`, faces rebuild the DG face
  program); per-entity geometry 72; contraction and outputs 202, which
  re-implement the scheme's own scatter (`_fem_blocks` 970, `_dg_blocks` 1018,
  `_fem_residual` 1089, `_dg_residual` 1122) around `fa._pair_blocks(...,
  "point")` and `fa._rows("live", ...)`.

### 1.6 DG fast faces (part of the fast engine)

`_prepare_extra` (`dg/elliptic_dg_scheme.py:710`) stores `_face_refs =
_jitted_face_tables(concrete)` (320) when the faces are eligible (700);
`_fast_faces_or_general` (338), `_face_point_program` (376),
`_fast_face_rows_and_blocks` (467), `_face_rows` (430), `_face_blocks` (437).
`pointwise.py` reuses `_face_point_program`, `_face_rows`, `_face_blocks`.

### 1.7 Two outside readers of the point program

- `solvers/schwarz/frequencies.py:409` (`_section_operators_body`): the
  section operators of the Fourier split, with `_point_flux` under `known_jets`
  and a tangent by DIFFERENCES of unit jets (`out[1:] - out[:1]`, line 456):
  exact for forms affine in the jet only (acceptable for a preconditioner, not
  written down).
- `transfer/hierarchy.py:1178`: `deferred_preparation()` around the coarse
  Galerkin levels.

---

## 2. The envelope, concern by concern, read side by side

Notation: FA = fast engine, SF = sum factorisation, TA = tensor assembly, PW =
pointwise, DG = DG fast faces, G = general path.

### 2.1 Plan objects

| path | static (aux_data) | numeric (children) | where |
|---|---|---|---|
| FA | `Layout`, `TestPlan`, `PairPlan` (frozen dataclasses), `_jet_order` | `_fast_refs = (x, w, sides, products)` | `fast_assembly.py:64, 612, 628, 1660-1662` |
| SF | `TensorLayout`, `SumFactorisationPlan` | `_sumfact_geometry` | `sum_factorisation.py:105, 154`; `fast_assembly.py:1669-1671` |
| TA | none (`applies` re-tested at each call) | none | `tensor_assembly.py:83` |
| PW | `EntityGroup`, `SamplePlan(KeyEquality)` | `PointwiseTangents.values` | `pointwise.py:46, 241, 812` |
| DG | FA's plan | `_face_refs` | `dg/elliptic_dg_scheme.py:710-722` |

- Same: frozen value-equal dataclasses in the aux_data (NOTES "Plan types are
  frozen dataclasses": a NamedTuple is rebuilt as a tuple by the generic pytree
  classification), float data in the children. Both FA and SF carry a "kept
  entries of D" field: FA per `(e, o)` as flat `(beta, alpha)` indices
  (`PairPlan.kept`), SF as `(f, alpha, g, beta)` tuples. Same information, two
  index conventions; the converters are `_split_trial` and the einsum folds.
- Differs: FA's plan is per test space and per pair (multi-space, the GEMM /
  point choice per pair); SF's is per scheme (one space, one equation) with a
  Kronecker flag. TA has no plan, so the "is it TA" test runs at every trace
  and the preparation must special-case it (`fast_assembly.py:1743-1757`).
- Three attributes on the scheme for one decision (`_fast_plan`,
  `_sumfact_plan`, `_face_refs`) and three `applies` functions
  (`FastAssembly._fast_ready` 2172, `sum_factorisation.applies` 2755,
  `tensor_assembly.applies` 83). `as_space_view`
  (`elliptic_fe_scheme_mono_space.py:750-752`) must clear four attributes.

### 2.2 Geometry storage

| path | what | how | cost (NOTES) |
|---|---|---|---|
| FA | maps `M_c(q)` reference jet -> physical jet, `(n_c, n_q, n_b, n_b)`, or a per-cell table (`"cell"`) | least squares on the tables (`_reference_maps` 585), snapped; identity dropped except for a stable plan (1951) | `_MAPS` keeps `blocks[:1]` (679 MB per-cell table of a 3D vector Q2 16^3 not kept); preparation 1.65 -> 0.61 GB |
| SF boxes | physical 1D tables (derivatives / h) | `_axis_tables` in the trace | none stored |
| SF mapped | `(x, M, det J)` per point, `M` analytic from `jacfwd` of `_cell_forward` (`_jet_map` 1236, Hessian term at order 2) | stored at preparation (`stored_geometry` 2828) | tricubic 16^3: residual 41 -> 5.0 ms for 42 MB |
| TA | factor tables per factor cell | `factor_tables` in the trace | none |
| PW | per entity, recomputed | `fa._cell_tables` per cell inside `vmap` | none stored |
| DG faces | two-sided trace tables per face | `_jitted_face_tables` at preparation | |

- Same: both FA and SF fold the geometry into `D` as `M^T D M` (FA
  `_pair_blocks` 1190-1201, SF `_flux_and_tangents` 2925-2941) and both need
  the SUPPORT of `M` to decide the kept entries: FA `_support` / `_support_if_any`
  (864/871, full support on a stable plan), SF `_structural_support` (886,
  block value / gradient(+Hessian)) on a stable plan and `_geometry_summary`
  (1286) otherwise. Same concept, two codes; SF's structural support is
  TIGHTER than FA's "full" one for stable plans (FA keeps every `(b, a)` pair
  once maps exist).
- Differs, for a reason: FA learns `M` numerically, which covers Piola (RT,
  Nedelec), curved cells and any element whose table on cell `c` is a linear
  image of cell 0; SF computes `M` analytically from the map, which is cheaper
  and exact but requires the basis to be the pull-back of its 1D factors
  (`_basis_gap`). Both are needed; only the fold, the support and the storage
  policy are shared concerns.

### 2.3 Caches and value keys

| cache | key | bound | file:line |
|---|---|---|---|
| `_TABLES` (w, x) | `pytree_value_key((basis, mesh) per space)`, table space, widths, order, reduce | hand LRU, 8 | `fast_assembly.py:342, 492` |
| `_MAPS` | tables key, trial space, layout, signs bytes | hand LRU, 16 | 517, 521 |
| `_ZERO_PATTERNS` | form STRUCTURE (`tree_structure(pde)`), s, layouts, nonzero; then program digest | unbounded dict | 666, 799 |
| `_NONZERO_PAIRS` | form structure, s, layouts | unbounded | 669, 688 |
| `_FORM_ORDER` | `_order_key` (form structure, layouts, test spaces) | unbounded | 1391, 1394 |
| `_VERIFIED`, `_PREPARING`, `_FLUX_TRACES`, `_DEFERRED` | state flags | unbounded / scalar | 672, 675, 1405, 2307 |
| `_FAMILY_BATCHES`, `_GROUP_PLANS`, `_GROUP_COPIES` | `id(concrete)` / `id(scheme)`, during `prepare_stable_groups` | cleared in `finally` | 375, 2303-2304 |
| `_SUMFACT_PLANS` | `(stable, tree_structure(concrete), value key of (pde, mappings))` | `BoundedCache(64)` | 2295, 2462 |
| `_SUMFACT_GROUP_PLANS` | `(tree_structure(first), value key of (pde, every member's mapping))` | `BoundedCache(16)` | 2299, 2435 |
| `_READS_NO_KNOWN_FIELD` | `(_order_key, order)` | `BoundedCache(256)` | `sum_factorisation.py:760` |
| `_band_scatter` | `TensorLayout` | `lru_cache(64)` | 2713 |

- Same: every key is "structure + bytes of what the plan reads", the rule of
  CLAUDE.md (value `__eq__`/`__hash__`, bytes of the geometry). Three
  implementations of the same bounded cache (two hand-written `OrderedDict`
  LRUs, `BoundedCache`, `lru_cache`) and four unbounded dicts.
- `_group_plan` (2435) and `_sum_factorisation_plan` (2462) are the same
  function (24 and 28 code lines: key, `try/except Exception`, get, compute,
  put) with a different member list.
- Differs, inconsistently: `_cached_tables` keys by the VALUE of the meshes
  (every node), while the SF plan cache keys by the mappings only, because
  "the whole mesh's bytes (its stored geometry) were 2.5 s of hashing on a
  128^2 square" (NOTES, sum_factorisation, "basis check"). FA's NOTES say "What
  is left [of a rebuild] is mostly `_value_key`". One key policy would apply
  the cheaper rule to both (to be measured: the mesh value key may be cached by
  identity already).
- Risk read in the code (unverified, to test before the merge):
  `_unfolded_patterns` reuses a zero pattern keyed by the form's STRUCTURE
  (803) across schemes on other meshes. The SF notes refuse exactly this
  ("Keying by structure alone would hand one patch's pattern to another and
  lose terms silently: not done", 2026-11-01). `_perturbed` defeats zeros that
  come from leaf values, so the loss needs a coefficient whose zeros depend on
  `x` and cover the whole first-probed mesh (a container patch, a level),
  with `full_flops >= 2e8`. A test with an `x`-dependent coefficient that
  vanishes on one patch would settle it.

### 2.4 Groups and stable plans (containers)

- FA: `use_stable_plan` (1709) sets `_stable_plan`; effects: maps kept even
  when identity (`_plan_concrete` 1951), full support in `_pairs` (2021-2026),
  SF plan mapped and never Kronecker, structural support. NOTES "Stable plan
  for multi-patch containers": without it the O-grid central patch left its
  group and the coarse projection failed.
- `prepare_stable_groups` (2345, 65 code lines): buckets candidates by `(type,
  treedef, leaf shapes)` of concrete copies, one `_group_plan` per bucket
  (SF only), registers a cell family for `_batch_tables`, then prepares every
  member with the shared plan and copy. Called from
  `block_structured_scheme.py:369-387`; skipped under `deferred_preparation`
  (`fast_assembly.py:2311`; used at `conforming_multi_space_scheme.py:145` and
  `transfer/hierarchy.py:1178`).
- SF group variants (129 code lines): `_unchecked_group_layout` (528),
  `_group_layout_checks` (537), `_group_gaps` (548), `_group_kept` (895),
  `_shared_kept` (930), `_group_hits` (999), `_shared_hits` (989),
  `_group_axis_tables` (1217), `_group_mapped_basis` (463).
- Containers then stack per group: `_group_blocks_and_residual`
  (`conforming_block_fe_scheme.py:2041`, `vmap` of the mono-space
  linearisation over the members, `_group_chunk` 2105); `_block_apply` (2448)
  takes the joined cell product (`_joined_cell_products` 227, which needs plain
  arrays: `hasattr(b, "ndim")`) or vmaps the mono-space `_block_apply` (factorised
  groups).
- Same: "one plan per structure, member axis by `lax.map`, union of the
  members' patterns" is written once for SF and never for FA: the FA dense plan
  of a stable patch is prepared patch by patch (its probe is shared only
  through the structure-keyed cache of 2.3). The family tables are FA-only,
  order 1 only.
- Measurements that fix the shape: `lax.map` over members compiles as one
  patch, `vmap` 40 % longer; host stacking (`stack_pytrees(host=True)`); HB
  elements 11.7 -> 9.4 s cold; shared probe 18 programs -> 1; family tables
  534 -> 152 programs (JET r2); deferral 72.8 -> 41.6 s (JET hierarchy).

### 2.5 Sparsity probes

| probe | path | points | draws | output | file:line |
|---|---|---|---|---|---|
| trial spaces read | FA | none (jaxpr DCE) | 0 | `nonzero` | `fast_assembly.py:688` |
| unfolded pattern of D | FA | every quadrature point | 3, perturbed model, random jets | `(e, b, r, a)` per pair | 781, 799 |
| folded pattern + constancy | SF | one random point per cell, then up to 1e5 points (2 draws) | 3 + 2 | `(f, a, g, b)`, `kronecker` | `sum_factorisation.py:785, 1064, 1100` |
| structural constancy | SF | every cell, NaN point, NaN jets, NaN static fields | 1 | bool | 1015 |
| group / shared pattern | SF | one random point per cell, per member / all patches of a cell family | 3 | union | 895, 930 |
| known fields read | SF, TA, frequencies | one `eval_shape` / one evaluation at a zero point | 0 | list of `(space, dofsl)` | 723, `tensor_assembly.py:150`, `frequencies.py:409` |
| jet order | FA (SF reads it) | `eval_shape` | 0 | 1, 2 or None | `fast_assembly.py:1408-1443` |
| none | PW, DG faces, TA | | | every pair dense | |

- Same: `_perturbed` (765) is already shared; FA `_probe_draw` (781) and SF
  `_probe_draw` (1100) are two functions of the same name doing "copy the
  scheme, perturb the model, take `D` at given points, `any(d != 0)`"; the
  draw loops (`_unfolded_patterns` 819-830, `_probe_form` 805-831,
  `_group_kept` 908-920, `_shared_kept` 972-983) are four copies of "split
  key, draw jets, call a jitted program, OR the hits"; the fold of the pattern
  by the support of `M` is written three times in SF (881, 922, 985) and once
  in FA (`_fold_pattern` 876).
- Differs, for a reason: FA probes at EVERY point (it never needs constancy,
  and a pattern is cheap to keep wrong only on the safe side), gated by
  `PROBE_FLOPS = 2e8` because the probe costs a fixed 0.3-1 s (Helmholtz Q2
  32^2: +0.2 ms per assembly against -0.65 s of set-up); SF must decide
  Kronecker, so it probes cheaply (one point per cell) and then CONFIRMS at the
  quadrature points (the "one coefficient at one Gauss point of one corner
  cell" test). The known-field probe differs only in where it records (SF:
  `eval_shape`, 15 ms per patch, cached per structure since 2026-11-01:
  HB set-up 49 -> 36 s; TA: an actual evaluation inside the trace).
- `_probe_draw` was moved inside one jit for a reason (eager: 0.44 of 1.0 s
  construction); any merged probe must stay one jitted program per structure.

### 2.6 Dense fallback

- G as the universal fallback: FA through `_fast_or_general` (2185, also on a
  JetOrderError met at assembly, recorded in `_FORM_ORDER`); SF through
  `plan_for -> None` and, at assembly, `except JetOrderError:
  scheme_pytree._sumfact_plan = None` (`elliptic_fe_scheme.py:978-982`,
  1341-1351), which falls to FA's branch, whose plan was never built for a
  tensor space, hence to G.
- Dense-from-factorised: `as_element_matrices` (2477) for readers that combine
  blocks (time schemes `M + a dt A`, block Schur), `SumFactorisedOperator.
  element_matrices` for COO (`_block_entries`, `elliptic_fe_scheme.py:1885`),
  `MaterialisingProjector` (2655) for Galerkin levels,
  `KroneckerCoarsening.set_dense_fallback` (2561) for dense fine blocks.
- Factorised-to-dense GATE: `POINTS_DENSE_RATIO` (SF picks FA's dense blocks),
  `EXTENDED_ON_TORCH` (same, on torch).
- TA: no fallback. `_volume_rows_eq` calls `factorised_rows` before any
  `try`: a TensorBasis with a form reading a second derivative raises
  `JetOrderError` instead of falling back (read in the code; unverified).
- PW: no fallback, `NotImplementedError` (correct for a ROM: it must not
  silently go dense).
- Observation: the `_sumfact_plan = None` assignment happens on the traced
  copy inside a trace; the concrete scheme keeps its plan and every later
  trace fails and falls back again. Harmless today (plan_for already checked
  the order), but one central fallback would record it once, as FA does.

### 2.7 Linearisation outputs

| output | FA | SF | TA | PW | DG |
|---|---|---|---|---|---|
| residual rows | `_rows` (1156) | `_rows` (2952, interpolate/integrate) | inline in `chunk_rows` | `fa._rows("live")` | `_face_rows` |
| element matrices | `_pair_blocks` (1169) | `element_matrices` (1789) | inline einsums (360-363) | `fa._pair_blocks("point")` | `_face_blocks` |
| operator apply | scheme `cell_products` | `apply` (1504) | scheme | `TangentOperator` -> scheme | scheme |
| diagonal | scheme `_diagonal_from_blocks` | `diagonal` (1627) | scheme | scheme | scheme |
| triplets | scheme `coo_from_blocks` | via `element_matrices` | scheme | scheme | scheme |
| patch blocks | from triplets | `kronecker_patch_blocks` (1856) | from triplets | | |
| flux-condition blocks | scattered into arrays | `with_extra` (1473) | scattered | `_fem_blocks` re-implements | |

- The contraction cores differ for good reasons (dense GEMM against reference
  products, 1D contractions, DFT GEMMs). The duplication is the DISPATCH on
  their type: 19 `isinstance(..., SumFactorisedOperator)` sites (11 in
  `elliptic_fe_scheme.py`: 1301, 1443, 1485, 1556, 1613, 1712, 1758, 1794, 1841,
  1873, 1890; 3 in the mono-space scheme: 385, 421, 531; 4 in
  `sum_factorisation.py`; 1 in `solvers/patch_fast_diagonalisation.py`), about
  90 code lines, the 2.7 concern of the concept audit.
- PW's `_fem_blocks`, `_dg_blocks`, `_fem_residual`, `_dg_residual` (144 code
  lines) re-implement, around given `(N, D)`, the scatter that the schemes
  already do around computed `(N, D)` (flux conditions behind faces, DG face
  pairs, boundary scales, Dirichlet slopes). They exist because the schemes'
  assembly does not separate "fields at the points" from "contraction and
  scatter".

### 2.8 Preparation contexts

- One lifecycle written in FA: `prepare` (1725, under `strict_probes`),
  `_prepare` (1736), `_prepare_concrete` (1814) via `scimba.run_outside_traces`
  (worker thread on JAX: 191 -> 2 compilations on the ROM Stokes channel),
  `_concrete_copy` (1346, numpy stand-ins: under an outer jit `jnp.ones` is a
  tracer), `_preparation_context` (1848, placeholder pre-computation, ones for
  `patch_fields`), `ensure_compile_time_eval` when the trace cannot be left
  (torch), `_PREPARING` (re-entrancy through `tree_flatten`),
  `_skip_preparation`, `_has_placeholders`, `_prepare_in_trace` (2062, plans of
  verified structures rebuilt from traced tables).
- Copies: `_prepare_product` (1784, 26 code lines) repeats `_prepare_concrete`
  (25) for the TensorBasis product (concrete copy, context, SF plan, geometry,
  `ensure_compile_time_eval` branch). `_prepare_in_trace` (67) repeats
  `_plan_concrete` + `_pairs` (128) for traced tables, with the same GEMM
  product loop (2115-2125 against 2035-2052). `ensure_compile_time_eval`
  branches: 3 (1801-1807, 1828-1834, 1842-1846).
- SF's own contexts: `static_fields_as_zeros` (`_known_fields_supported`,
  `_shared_kept`), `static_fields_as_nan` (`_nan_tangents`),
  `record_known_fields`, `record_cell_context_reads`; TA:
  `static_fields_as_zeros` + `record_known_fields`; FA:
  `known_fields_as_zeros` (`_nonzero_pairs`, `_readable_at`).
- Module-level jits: 3 in FA, 19 in SF (`_jitted_*`), each "one compiled call
  for an eager set-up step" (NOTES: an eager 4^3 HB hierarchy compiled 541
  programs op by op). This is a deliberate pattern: keep.

### 2.9 Backend switches (torch)

| site | switch | reason (NOTES) |
|---|---|---|
| `fast_assembly.py:696` | no jaxpr: every pair kept | no program to read |
| 809 | no program key | same |
| 930 | `_FLUX_TRACES` not counted under dynamo | guard on a mutated list |
| 1036 | `jacfwd(has_aux)` instead of vmapped `jvp` | heat Q1 5.7 -> 4.5 ms |
| 1136 | `math.prod` | graph break on `int(np.prod)` |
| 1318 | points differentiated -> general | torch grads on points |
| 1330 | relaxed probes | custom rule rebuilt per call, 49.8 -> 16.2 ms |
| 1353 | dtype by name | torch dtype |
| 1801, 1828, 1842 | `ensure_compile_time_eval` branches | `torch.compile` traces the calling frame |
| `sum_factorisation.py:91, 698` | `EXTENDED_ON_TORCH = False` | small permuted contractions 5x JAX's |
| 1182, 2210 | no numpy in traced code | dynamo guards |
| 2681 | `_device` tensor cache | |
| 2730 | concat zeros instead of `pad` | Inductor in a while_loop |
| `tensor_assembly.py:282` | GEMMs spelt over the batch | functorch `bmm` per cell |

Same pattern (a `BACKEND DIFFERENCE` comment and a `scimba.has("jaxpr")` /
`get_backend()` / `is_torch_compiling()` test), local to the code it guards.
Nothing to merge beyond moving each with its code. Constraint for the merge:
dynamo inlines nested `vmap/vjp/jacfwd` frames, about 1 100 with one extra
wrapper, Python's limit raised to 4 000 (`RECURSION_LIMIT`): a strategy layer
adds frames on the hot path.

### 2.10 Error and fallback handling

- `JetOrderError` caught at 5 places with 3 behaviours: FA `_prepare` (1776,
  records `None`), FA `_build_fast_plan` (1890, tries order 2), FA
  `_fast_or_general` (2192, records `None`, general), SF `plan_for` (695, no
  plan), scheme hooks (978, 1350, drop the SF plan), `prepare_stable_groups`
  (2412, leave the patch alone), PW (800, 881, `NotImplementedError`).
- `except Exception` used as "no cache" (`_group_plan` 2452,
  `_sum_factorisation_plan` 2484) and "not structural" (`_structurally_constant`
  1045), "no model" (`fitted_plan`), "not the same space" (`_same_space`).
- One warning (`_warn_unprepared`, 1366).

### 2.11 Point-iteration adapters and known fields (the other duplicated envelope)

- Iterating the point program: FA `_over_points` (1067, `vmap` cells x points,
  no batching), SF `_over_points` (2803, flat points, `lax.map` batches of
  `POINTS_PER_BATCH = 2^16`), TA (`chunk_rows`, factor cells outside, section
  cells in batches of `2^20 / (n_qa n_qb (2 + dim))` points), PW (`vmap` per
  entity of `vmap` per point), DG faces (`vmap` per face of `vmap` per point),
  frequencies (`vmap` over unit jets). Six adapters around one function.
- Tangent at a point: FA/SF/PW cells `_point_tangents`; TA `jacfwd` of
  `at_point` after computing the flux separately (one more trace of the form,
  and no torch `jacfwd` choice: NOTES measured the separate primal at 3x the
  eager constant evaluations on the reduced MHD); PW and DG faces `jacrev`
  then `jacfwd`; frequencies differences.
- Known fields: FA reads them through the tables (`_known_field_points` 2218,
  `TablePoint` / `table_point`, nodal order 1 only); TA and SF record them and
  pass their jets by `known_jets` keyed by `id(dofsl)` (`tensor_assembly.py:150,
  272`; `sum_factorisation.py:2876, 2915`); frequencies passes zeros through
  `known_jets`. Two mechanisms for one need.
- Batch sizes differ for measured reasons (SF 2^19 points was most of a 5.6 GB
  peak; TA's loop order took a JVP from 5.9 s to 0.35 s at 201 modes): a
  merged adapter must take the batch policy from the strategy.

---

## 3. Target design

### 3.1 Layers

```
galerkin/assembly/
  points.py      # the point layer (today's shared part of fast_assembly.py + jet_probe.py)
  pattern.py     # FormPattern: order, nonzero pairs, kept entries, constancy, known fields
  lifecycle.py   # prepare / concrete copy / outside traces / in-trace rebuild / caches
  strategies/
    dense.py     # DenseTable   (today FA: modes ref|cell|live, pairs gemm|point)
    axis.py      # AxisFactorised (today SF: boxes|mapped, kronecker|points)
    modes.py     # ModeFactorised (today TA: section x factor)
    faces.py     # FaceTable    (today DG fast faces, read by PW too)
  blocks.py      # LinearisedBlock dispatch (dense arrays | SumFactorisedOperator)
  general.py     # the general autodiff path (moved out of the FastAssembly mixin)
```

`sum_factorisation.py` keeps the solver-side part (fast diagonalisation,
separable model, coarsening: 497 code lines) and `SumFactorisedOperator`.

### 3.2 Interfaces (sketch)

```python
@dataclass(frozen=True)                       # aux_data, value-equal
class FormPattern:
    order: int                                # 1 or 2 (None: general path)
    nonzero: tuple[tuple[int, ...], ...]      # per test space: trial spaces read (jaxpr DCE)
    kept: tuple                               # per (s, t): unfolded entries (e, b, r, a)
    constant: bool                            # D the same at every point (Kronecker)
    known: tuple                              # (space, how) of the known fields read

def form_pattern(scheme_c, points: PointSample, *, members=None,
                 confirm: str = "none" | "constancy", draws=3) -> FormPattern
    # one jitted draw program per structure; members: lax.map over a stacked group

class PointSet(NamedTuple):                   # children (floats), static shapes
    cells: Array; x: Array; x_hat: Array | None; w: Array; geometry: Any

def over_points(sp, s, fn, points: PointSet, jets, *, batch: int | None) -> Any
    # the one adapter: vmap, or lax.map in batches; fn = flux | tangents

class Contraction(Protocol):
    name: ClassVar[str]
    @classmethod
    def plan(cls, scheme_c, layouts, pattern: FormPattern, *, stable: bool,
             group: list | None = None) -> "Plan | None"           # host, concrete; refusals inside
class Plan(Protocol):                         # frozen dataclass, aux_data
    def refs(self, scheme_c) -> Any                                # children: tables, maps, geometry, products
    def refs_traced(self, scheme) -> Any                           # today's _prepare_in_trace
    def map_points(self, sp, refs, thetas, fn, tangents: str) -> tuple   # owns the loop order
    def rows(self, refs, n) -> Array                               # (C, k_s, n_eq)
    def operator(self, refs, d, slopes) -> "LinearisedBlock | tuple[Array, ...]"

class LinearisedBlock(Protocol):              # SumFactorisedOperator; dense blocks via blocks.py
    def apply(self, x, conn): ...
    def diagonal(self, conn): ...
    def element_matrices(self, conn): ...
    def with_extra(self, cells, blocks): ...
    def patch_blocks(self, idx) -> Array | None: ...

# engine entry, what the scheme hooks call
def volume(sp, s, thetas, slopes=None) -> rows | (blocks, rows) | GENERAL
```

`map_points` belongs to the plan because the loop order IS the
performance of the factorised strategies (TA: second factor outside, section
inside, 5.9 s -> 0.35 s; SF: flat batches of 2^16; FA: cells x points with
reference maps fused). The shared part is `over_points` and the point function.

### 3.3 What each path becomes

- FA -> `DenseTable`: `TestPlan`/`PairPlan` unchanged as its plan; `_pairs`
  and `_prepare_in_trace` become one function taking concrete or traced
  tables; tables, maps, `_strategy`, `_pair_blocks` unchanged.
- SF -> `AxisFactorised`: `plan_for` minus the probes (they move to
  `pattern.py` with a `confirm="constancy"` option and the structural NaN
  test), plus the gates `POINTS_DENSE_RATIO` and `EXTENDED_ON_TORCH` written as
  "refuse" (same rules, same order as today). `SumFactorisedOperator` is its
  `LinearisedBlock`.
- TA -> `ModeFactorised`: gets a trivial frozen plan at preparation (so the
  preparation no longer special-cases it), its tangent through
  `_point_tangents`, its known fields through the common mechanism, and a
  fallback on `JetOrderError`.
- DG fast faces -> `FaceTable` on face point sets (two sides); PW faces read
  it.
- PW -> no strategy of its own: an entity selection (`EntityGroup`,
  `SamplePlan`, `_SampledState`, kept) producing `PointSet`s and states, then
  `over_points` with `_point_tangents`, and the SCHEME's own two-phase assembly
  "fields in, blocks out" for `assemble_from_tangents` / `assemble_from_flux`.
  This requires the FE and DG schemes to expose `blocks_from_fields(N, D)` /
  `rows_from_fields(N)` (the flux-condition and face scatters they already do),
  which removes `_fem_blocks`, `_dg_blocks`, `_fem_residual`, `_dg_residual`.
- frequencies.py -> `over_points` + `_point_tangents` (exact tangents, one
  adapter less).
- G stays: the oracle (`assembly="general"`), third derivatives, post-processed
  and multi-field vector spaces, traced closures, learned bases built in a
  trace, a differentiated pre-computation, subclasses replacing the assembly
  (phi-FEM), a TensorBasis with a pullback. It moves out of the mixin into
  `general.py` (137 code lines moved, none saved).

### 3.4 Selection (preparation, unchanged order)

```
if assembly == "general" or traced/closure/learned-in-trace: G
pattern = form_pattern(...)                     # order None -> G
for strategy in (ModeFactorised, AxisFactorised, DenseTable):
    plan = strategy.plan(concrete, layouts, pattern, stable=..., group=...)
    if plan is not None: break                  # Axis refuses under POINTS_DENSE_RATIO / torch
else: G
```

The decision table of today must be reproduced exactly (golden file, step 0
below), including "a product of one tensor family goes to AxisFactorised
before ModeFactorised" (`fast_assembly.py:1743-1757`).

### 3.5 Containers, groups, ROM points

- Groups: `prepare_stable_groups` becomes strategy-independent: bucket by
  structure, ONE `form_pattern(..., members=stack)` per bucket (or the shared
  cell-family probe when the form reads no cell context nor known field), then
  `strategy.plan(..., group=members)`. DenseTable gains what only SF has
  today: one probe per structure instead of the structure-keyed cache, which
  also closes the risk of 2.3.
- Stacked blocks: unchanged (`vmap` of the mono-space linearisation; joined
  cell products for dense arrays).
- ROM: `sample_plan` -> `PointSet` of the sampled entities; `entity_values` =
  `over_points(...)` of the cell/face point function on that set.

---

## 4. Savings, risks, protocol, migration

### 4.1 Lines saved per concern (estimates from the counts above)

| concern | today (code lines) | after | saved | AST saved (about) |
|---|---|---|---|---|
| probes and form pattern (FA 81, SF 311, known-field probes TA 42) | 434 | 310 | 120 | 1 300 |
| point-iteration adapters (FA 32, SF 138, TA about 80, PW cells 23, frequencies about 15) | 290 | 170 | 120 | 1 250 |
| lifecycle, contexts, in-trace rebuild (FA 551, SF `plan_for`/`applies` 73, TA `applies` 18) | 642 | 530 | 110 | 1 200 |
| PW re-implemented scatters (144) against scheme two-phase hooks (+45) | 144 | 45 | 100 | 1 100 |
| groups (FA 80, SF group variants 129) | 209 | 160 | 50 | 550 |
| caches and keys (FA 153 + SF) | 160 | 120 | 40 | 400 |
| dispatch and fallback in the schemes (FE 2 hooks, DG 2 hooks, about 80) | 80 | 40 | 40 | 400 |
| `isinstance(SumFactorisedOperator)` sites (19, about 90) | 90 | 50 | 40 | 400 |
| jet-of-a-basis-at-points kernels (5 copies) | 55 | 25 | 30 | 300 |
| geometry fold and support (FA 3 helpers, SF 3 einsums) | 40 | 20 | 20 | 200 |
| backend switches | 0 net | | 5 | 50 |
| total | | | **about 675** | **about 7 150** |

Not saved (stays, different mathematics or not envelope): the contraction
cores (FA 134 + tables 169 + maps 69, SF 278 + 61 + 73 + layout detection 322
+ operator outputs 187, TA about 95, DG faces), the SF solver side and
coarsening (497), PW's ROM entities and samples (212), the general path (137
moved).

So about 14 % of the five files, 4 928 -> about 4 250 code lines, plus about
80 lines out of the schemes. The hypothesis "the envelope is duplicated per
strategy" holds for probes, adapters, lifecycle and PW's scatters; it does not
for tables and geometry, whose two implementations compute different things.

### 4.2 Risks

1. Performance at p = 2, 4, 6, 2D and 3D: the plan DECISIONS carry the
   performance, and every threshold is a measured break-even:
   `POINTS_DENSE_RATIO = 5` (3D mapped Q2: dense 0.54 against points 1.14 ms;
   tricubic: points 1.88 against 3.51; quintic HB 2D refused, 1 296 against
   900 floats at q = 6), `GEMM_EFFICIENCY = 3` and the one-GEMM grouping (Stokes
   TH 1.8 -> 1.4 ms; grouping a mixed pattern 4.7 -> 7.7 ms on Helmholtz Q4),
   `FUSED_MAPS = 4` (3D Q3 Helmholtz jets 4.35 against 0.46 ms), `PROBE_FLOPS
   = 2e8`, order-2 forms in 3D (factorised linearisation 4-5x faster, product
   3.5-5x slower: the default is the element matrices). A unified pattern with
   ONE kept-entry convention changes FA's stable-plan support from "full" to
   SF's structural one: fewer entries (faster), but a different GEMM grouping
   (`len(set(pair.kept)) == 1`, 1203) can flip from one GEMM to several. The
   main risk is a silent change of decision; the arithmetic itself is
   checked by the equality tests.
2. Compile counts: a strategy object in the aux_data must be a frozen
   dataclass with value equality, or no executable is shared across levels and
   rebuilds (CLAUDE.md, compile section); every set-up step must stay one
   module-level jit (SF has 19 for that reason); group programs must use
   `lax.map` over members (vmap: +40 % compile); the shared probe must stay one
   program for the container (18 -> 1).
3. Memory: the geometry policy must keep FA's "cell 0 table + maps" and SF's
   42 MB stored geometry, never a per-cell table (679 MB at 16^3 vector Q2),
   and the strategy's own batch (2^16, 2^20 / ..., 64 cells).
4. torch: `EXTENDED_ON_TORCH`, `jacfwd` tangents, relaxed probes, no numpy in
   traced code, and the dynamo frame count (each wrapper on the hot path adds
   frames to the about 1 100 already inlined).
5. Traced preparation: `_prepare_in_trace` and `run_outside_traces` are the
   reason the ROM Stokes channel compiles 2 programs and not 191; merging the
   two plan builders must keep the traced variant reachable for verified
   structures only.

### 4.3 Measurement protocol to accept the merge

- Golden decisions (before any change): a script prepares every case of the
  grid below and writes, per scheme, the chosen strategy, `TestPlan` /
  `SumFactorisationPlan` (modes, pair strategies, kept entries, Kronecker
  flag, order), `_jet_order`, and whether the general path served. After each
  step: identical, or the difference listed and measured.
- Equality (rounding level): residual, blocks (dense through
  `element_matrices`), product, diagonal, triplets and solution against the
  pre-merge code AND against `assembly="general"`, relative max-norm <= 1e-13
  (the existing tests assert 1e-15 to 1e-13); MG and Krylov iteration counts
  identical (`test_multigrid_counts_are_the_general_ones`).
- Performance grid (JAX CPU 2 threads, `nice`, A/B in one process where
  possible as the NOTES did; median of 5 warm runs):
  - Laplace and anisotropic diffusion with advection: Lagrange Q2, Q4, Q6 and
    HB1, BS3, BS5; 2D 64^2 and 128^2; 3D 8^3 and 16^3; boxes and the sheared
    cylinder shell (mapped);
  - elasticity Q2 12^3 (Kronecker vector), mapped Q3 8^3 (points vector),
    biharmonic HB1 8^3 (order 2, Kronecker and dense);
  - Stokes Taylor-Hood stretched 32^2 (multi-space, GEMM per pair), RT1
    stretched 32^2 (field layout), Helmholtz Q4 (mixed pattern);
  - DG Q2 with faces; reduced MHD stage (time loop, known fields);
  - containers: `benchmarks/perf_tracking/track.py` (`disk-105k`, `c1`), JET
    g1 r2 flux-aligned B-splines (groups, shared probe, family tables);
  - tensor: JET section x 32 and 201 modes (one JVP, one stage linearisation);
  - ROM: `tests/test_jax/rom/test_hyper_reduction.py` timings.
- Metrics per case: warm residual, warm linearisation (blocks + rows), warm
  product, diagonal; cold preparation; number of XLA programs
  (`JAX_LOG_COMPILES=1` with the `pxla` filter that records the source line);
  peak `phys_footprint`. torch eager and `SCIMBA_TORCH_COMPILE=on` on a subset
  (heat Q1 32^2 implicit Euler, Poisson Q2 32^2, HB1 8^3, Q3 12^3).
- Acceptance: equality as above; every warm median within +5 % (or the run's
  measured noise if larger), no case slower by more than that in the 2D/3D x
  p = 2, 4, 6 grid; compile counts <= before per case (and
  `tests/test_jax/test_perf_regression.py` green); cold set-up and memory
  within +5 %; `track.py` raises no flag.

### 4.4 Step-by-step migration (suite green after each step)

0. Golden decisions script and baseline records (no code change).
1. Pure moves: the point layer to `galerkin/assembly/points.py`, the general
   path out of the `FastAssembly` mixin to `general.py`; re-exports from the
   old names; rename the colliding private names (`_probe_draw`,
   `_over_points`, `_rows`, `_contract`, `_cell_geometry` exist twice with
   different meanings). Tests unchanged.
2. `over_points`: one adapter with a strategy batch policy; FA, SF, PW cells
   and frequencies call it; TA's tangent through `_point_tangents` (measure the
   JET A32 linearisation, 1.2 s warm today, and torch).
3. Known fields: one mechanism (`known_jets` or tables) for FA, SF, TA; keep
   the `_same_space` value comparison (35 s -> 1.5 s per JET step at 201 modes).
4. `FormPattern`: one probe module (all points or one point per cell plus
   confirmation, structural NaN test, group and shared variants, one fold).
   Add the test of 2.3 (x-dependent coefficient vanishing on one patch) first.
   Golden decisions must match, except the documented support change of
   stable FA plans (measure it alone).
5. Lifecycle: one `prepare` with the ordered strategy list; `_prepare_product`
   and `_prepare_in_trace` merged into the concrete path; caches on
   `BoundedCache` with one key policy (measure the mesh value key).
6. Dispatch: `engine.volume(...)` in the FE and DG hooks; one JetOrderError
   handler recording the decision; TA gains its fallback.
7. `blocks.py`: the 19 `isinstance` sites through `LinearisedBlock`
   functions (coordinate with the concept audit's 2.7 "operator in blocks").
8. Groups: strategy-independent `prepare_stable_groups`, one probe per
   structure for DenseTable as well.
9. PW: schemes expose `blocks_from_fields` / `rows_from_fields`; PW drops its
   four scatters; DG faces as `FaceTable` read by both.
10. NOTES and doc_math (bilingual) updated with the measurements of each step.

Steps 1-3 are low risk and carry about 270 of the 675 lines; steps 4-6 carry
the decision risk and need the golden file; step 9 changes the schemes' public
assembly structure and should wait for the 2.7 block-operator work.
