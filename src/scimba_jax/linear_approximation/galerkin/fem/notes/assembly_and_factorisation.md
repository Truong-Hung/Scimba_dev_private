# galerkin/fem: Fast assembly, sum factorisation, set-up programs, plans

Themed part of the design notes of this folder (index: `../NOTES.md`). Sections are verbatim, in chronological order.

## fast_assembly.py

### `_nonzero_pairs` reads the known fields as zeros
- On several spaces, the plan finds the structurally zero blocks by tracing one
  point flux of a concrete stand-in (`_concrete_copy`: traced leaves become numpy
  ones). A form that reads a known field (a time stage's previous state) then
  indexed those numpy DOFs with a traced connectivity: `TracerArrayConversionError`.
  Which trial spaces the flux reads does not depend on the known fields, so the
  trace runs under `known_fields_as_zeros`, as the order probe already does.

### Tables are computed in chunks of cells (`_TABLE_CELL_CHUNK = 64`)
- `_space_tables` used one `vmap` over every cell. On ROCm (MI210) that single
  batched kernel aborts at construction with
  `HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION` (an illegal access, not a lack
  of memory) for some mesh sizes only: 3D Q2 with 6^3, 14^3, 18^3, 20^3, 28^3,
  32^3, 36^3, 40^3 cells per axis fails, 8^3, 12^3, 16^3, 24^3 passes. No
  pattern in the sizes was found; the faulty XLA kernel was not identified,
  the cause is only localised at that `vmap`.
- Now `scimba.map(cell_tables, cells, batch_size=64)`: a loop over chunks of 64
  cells, so the kernel has one shape whatever the mesh, and the peak memory is
  that of 64 cells. It runs once per scheme (the tables are cached in `_TABLES`).
  Measured on the GPU by the issue's author: the 8 failing meshes all run, 3D Q2
  n = 40 solves in 51 s; the CPU sweep was not run. Here (CPU): the sphere C12
  (864 cells) gives the same errors to 3 digits, 67 fast-assembly tests pass.

### Principle of the fast engine
- Existing weak forms are read point by point through jet probes
  (`galerkin.jet_probe`): at every quadrature point of the test space `s`,
  one trial probe per space and one test jet on `s` give the flux `N_s`
  (coefficients of the test jet) and, per trial space `t`, its tangent
  `D_{s,t}`. The basis enters only through tables of jets at the quadrature
  points, obtained by differentiating the element's own contracts
  (`local_test_expansion_pure`).
- One rule covers every element: a space's table on cell `c` is a linear
  image of its table on cell 0, `T_c = M_c(q) @ T_0` (`M_c` solved by least
  squares and checked exact), up to the orientation signs of a vector
  element. `M_c` is `diag(1, J^-T)` for Lagrange, carries Piola for
  Raviart-Thomas and Nedelec, and the curvature of a curved cell. A space
  that fails the check (a spline with its per-cell extraction) keeps one
  table per cell; a learned basis recomputes its tables at every evaluation
  (differentiably).
- Two jet layouts. `nodal` (`VariablesFE`): every component reads its own
  DOFs through the same scalar block `(value, gradient)`; the test field is
  that scalar on every component, so one scalar test jet suffices. `field`
  (`VariablesVectorElement`): one block for the whole vector field, one
  signed coefficient per face or edge.
- The element blocks of a pair `(s, t)` are contracted either as one GEMM
  against reference products `w T_s (x) T_t` (zeros of `D` skipped) or point
  by point through the physical tables, whichever is cheaper. Which pairs are
  zero is read off the jaxpr of the point program, exactly.
- Internal: `EllipticFEscheme` uses it by default (`assembly="auto"`) and
  falls back to the general path, transparently, for what it does not cover:
  a post-processed space, an element without the nodal or vector contract, a
  form reading a second derivative. (A vector element in a multi-space scheme
  was refused too until 2026-11-18; lifted for the H(div) x L2 Stokes pair:
  residual and Jacobian equal to the general path to 1e-16 relative on the
  O-grid, cold residual 12 -> 5.4 s. Its rows are sliced to the space's
  width on both paths: a componentwise form must sum its components itself,
  `StokesWeakForm(vector_element=True)`.) `assembly="general"` forces the general path (the oracle of the
  tests). Measurements: `notes/static_space_plan.md`, section 14.

### Contracts recognised
- `VariablesFE` contracts `iv,qiv->qv` on the trial side and `i,qiv->qv` on
  the test side: component `s` of the trial field reads only the DOFs of
  component `s`, through the basis function the test field uses for that
  component. A subclass overriding either contract is not assumed nodal.
- `VariablesDG` meets its coefficients the same way, the cell's own block
  standing for the gather.

### Plan types are frozen dataclasses
- They travel in the `aux_data`, which needs value equality and a hash. A
  `NamedTuple` is a tuple, and the generic pytree classification rebuilds it
  as a plain one.

### Table cache (`_TABLES`, `_cached_tables`)
- Keyed by structure and bytes of the spaces and the test space: several
  schemes on the same spaces share them (the four Laplacian hierarchies of
  the reduced MHD, its time stages).
- Only the weights and points are kept (2026-10-12). The jet tables are per
  cell, `n_cells x n_q x jet x nb_basis` (679 MB for a 3D vector Q2 at 16^3,
  where the field's three identical components and nine gradients make the
  jet 12 wide), and their one reader is `_cached_blocks_and_maps`, once per
  trial space; a `"ref"` plan then reads cell 0 and the per-cell maps, so
  `_MAPS` keeps `blocks[:1]` (the whole per-cell table only in `"cell"` mode,
  a spline). On a `_TABLES` hit with a `_MAPS` miss the tables are recomputed
  (one jitted call), which a set of spaces seen again does not meet. Kept
  before: about 0.9 GB per prepared set of spaces, 2.3 GB on the 3D Stokes
  run (three sets: the saddle scheme, the velocity hierarchy, the frozen
  velocity block).
- A nodal space's table comes out of the jitted loop as its first component
  only, with per cell the largest gap to the other components and their
  magnitudes (`_reduced_table`, 2026-10-12): the check `_same(component,
  first)` it replaces, same threshold, without the whole table. The vector Q2
  table at 16^3 was 679 MB, of which `_cached_blocks_and_maps` kept the 226 MB
  first component, after copies and `a - b`, `abs`, `maps @ blocks[0]`
  temporaries of that size; `_reference_maps` now checks chunk by chunk
  (`_CHECK_CHUNK` cells). Preparation of the 16^3 Stokes scheme: peak
  footprint 1.65 -> 0.61 GB, RSS 2.8 -> 1.0 GB.
- Keyed by the mesh of the test space, not its index (`_table_space`): the
  tables are the jets of every space at the test mesh's points, so two test
  spaces on one mesh (Stokes' velocity and pressure) share them, and the
  `_MAPS` entries derived from them. Compared by value, a concrete copy of a
  scheme holding one mesh object per space. Stokes 16^3: the second test space
  recomputed tables and maps (1.2 s); preparation 3.4 -> 2.0 s.
- Measured on the reduced MHD: 8 schemes on 2 spaces, 2.4 s of tables at
  setup and 0.4 s at every call of the time loop's `solve` before the cache.
- The blocks and reference maps derived from them (`_MAPS`,
  `_cached_blocks_and_maps`) are cached the same way, keyed by the tables'
  key, the trial space, its layout and its signs. Once rebuilt schemes stopped
  recompiling (`LocalBasis`), the `pinv` and checks of `_reference_maps` were
  most of a rebuild: FEM 64x64 Q1, new scheme + solve 16 -> 4 ms (JAX; a
  reused scheme solves in 0.8 ms). What is left is mostly `_value_key`.

### Snapping the reference maps (`_reference_maps`)
- The support of the maps decides which entries of `D` are kept; least
  squares round-off there keeps them all (9 entries instead of 2 on a
  stretched Laplacian, 1.5x slower). An entry is noise when what it adds is
  negligible against the row it builds; value and gradient rows differ by
  1/h, so one global threshold fails.

### Zero pattern of D: probe thresholds
- `PROBE_FLOPS = 2e8` counts the full block contraction (every pair,
  equation and component). The probe costs a fixed 0.3-1 s (a trace of the
  point program and three compiled draws); below the threshold the full
  pattern is cheaper unless thousands of assemblies follow: Helmholtz Q2
  32^2 (1e8) +0.2 ms per assembly against -0.65 s of setup, Navier-Stokes
  Taylor-Hood 32^2 the same balance; the reduced MHD forms (6e8) and 3D Q3
  (2e9) are probed.
- `_probe_draw` runs entirely inside one jit: eager, the perturbation and
  the reductions compiled operation by operation, 0.44 s of a 1.0 s
  construction (square, Q2, 16 000 DOFs).
- `_unfolded_patterns`: the pattern is a property of the form, independent
  of the mesh. Cached by the form's structure, then by the program computing
  D: a fresh lambda in a form changes the former and not the latter (11
  forms probed for 4 programs, measured on the reduced MHD).
- `_program_key`: the scheme, the point and the jets are inputs of the
  trace, so the model's values (coefficients, a known state) are not in the
  key; only what the form does with them is. Dead code is removed (the
  right-hand side does not depend on `u`), object addresses printed in the
  program are removed, and the true constants left (arrays closed over by a
  lambda) enter by value: a constant matrix with zeros changes the pattern.
- `_nonzero_pairs`: each trial space is a separate input of the point
  program, so a space the flux does not depend on is a structurally zero
  block (the pressure-pressure block of Stokes and Navier-Stokes). A single
  space is its own only pair, without a trace. Cached (`_NONZERO_PAIRS`)
  because a multigrid prepares one scheme per level, and tracing the point
  program for each cost 0.1-0.2 s on Navier-Stokes.
- `_VERIFIED` is what lets a plan be rebuilt in a trace. `_PREPARING`: the
  preparation runs jitted functions on the scheme itself, whose flattening
  must not prepare again.

### GEMM vs point-by-point (`_strategy`, `GEMM_EFFICIENCY`)
- Without a geometry to fold, the GEMM: XLA reduces it to one product when
  `D` is the same everywhere.
- With a geometry, a vector field (`"field"` layout) goes point by point:
  its block `n_b = size (1 + dim)` makes the fold `M_s^T D M_t` and the GEMM
  (`n_b^2 k^2` per point against `n_b^2 k + n_b k^2`) the dearer side.
  Measured on RT0 (3.8 ms against 5.7-6.3) and RT1 (6 ms against 17,
  stretched 32^2).
- Nodal spaces fold a `(1 + dim)` block, cheap, and take the cheaper by
  flops, the GEMM being `GEMM_EFFICIENCY = 3.0` times cheaper per flop
  (measured, CPU): Stokes Taylor-Hood blocks in 2.3 ms with the
  velocity-pressure pair by GEMM, 4.4 ms point by point, although its flops
  are close (stretched 32^2). At these sizes neither side is flop-bound,
  which is why a finer flop model (fold counted in) chose wrong on both.
- One GEMM for all `(e, o)` when they keep the same entries: 1.8 -> 1.4 ms on
  Stokes Taylor-Hood. Grouping the `(e, o)` of a mixed pattern instead costs
  a gather and a scatter (Helmholtz Q4: 4.7 -> 7.7 ms), so those keep one
  GEMM each.
- Point path: the order is fixed by hand (`D X` point by point, then one
  contraction over points x jet per cell). Left to `einsum(optimize=True)`,
  the same product took 12.7 ms against 4.7 (RT1, stretched 32^2).

### Tangents and maps
- `_point_tangents`: per point (inside the vmap over points), one jvp per
  trial-jet entry: 0.68 ms against 1.20 ms for the same tangents taken over
  all the points at once (Helmholtz Q2 32^2).
- `N` is the primal output of the first jvp: computing it apart traces the
  weak form once more (measured on the reduced MHD: 3x the eager constant
  evaluations of the preparation, +1.2 s over 100 steps).
- On torch (2026-10-24) the same columns by `scimba.jacfwd(..., has_aux=True)`
  (`N` as the aux): a torch jvp is two vjps, a double backward per
  direction, where torch's jacfwd takes one backward per entry of `N` when
  `N` is not longer than the jet. Same blocks to the bit; linearisation of
  the stage (heat Q1 32^2) 5.7 -> 4.5 ms, Poisson Q2 32^2 4.5 -> 3.7, Q1
  64^2 8.3 -> 6.6 (one thread, A/B in one process). JAX keeps the vmapped
  jvp, which is what `jax.jacfwd` runs.
- `_apply_maps`: as an einsum (or a matmul), XLA on CPU runs one tiny
  batched product per point, 10x slower for the `(1 + dim)` maps of a nodal
  space (3D Q3 Helmholtz stretched: jets 4.35 ms against 0.46 fused). A
  vector field's `size (1 + dim)` maps applied to one vector per point are
  the exception (RT1 stretched residual 1.5 ms fused, 1.1 as an einsum);
  applied to its `k` basis columns the fused form wins again (blocks 7.4
  against 9.9 ms). Hence `FUSED_MAPS = 4`: fused when the map is small or
  meets at least as many vectors as its size.

### Preparation (lazy plan, `FastAssembly`)
- The scheme gives `_fast_spaces` and `_fast_test_spaces` and routes its
  volume hooks through `_fast_or_general`; the lazy preparation, the plan and
  the caches live in the mixin. A scheme the engine does not cover
  (`_fast_plan is None` after preparation) uses its general path, which is
  correct.
- `DEFAULT_ASSEMBLY`: a subclass replacing the whole assembly (phi-FEM, the
  reference schemes) sets `"general"`, since it would pay a preparation it
  never reads.
- `_prepared` is not set at construction: a multigrid builds one scheme per
  level, and a level whose blocks come from Galerkin never assembles (0.2 s
  of tables per level, measured). `_skip_preparation` marks the copy a
  Galerkin-coarsened level carries (its blocks come from the level above).
- `deferred_preparation()` (2026-11-02): the exception for containers. A
  container prepares ALL its patches when built (`prepare_stable_groups`:
  tables, tensor-layout check, probes, one program per patch structure), which
  a Galerkin-coarsened level never uses. Measured on the JET flux-aligned
  space (B-splines, closed core + fill, 6 x 64, 20 patch structures per
  level), refine 2: the coarse container's preparation was 2/3 of the
  hierarchy (hierarchy 72.8 -> 41.6 s, cold compile 78.7 -> 56.9 s, same 13
  CG iterations and errors). `build_hierarchy_structured(...,
  coarse_blocks="galerkin")` builds the coarse levels inside the context; the
  patches are marked `_skip_preparation` so that flattening them for a `jit`
  does not prepare them either. Such a container must not be assembled
  (general path, correct but slow): under `"auto"` a fallback to rediscretised
  levels needs prepared schemes, so the deferral is only for an explicit
  `"galerkin"`.
- `tree_flatten` prepares because flattening is the one step every `jit`,
  `vmap` or `grad` takes on the concrete object, whatever entry point the
  caller used. `_fast_ready` prepares too because a static method called
  directly on a scheme never flattens it.
- `_has_placeholders`: a backward pass rebuilds pytrees with sentinel
  `object()` leaves; such an object is only a structure and is never prepared.
- Only a traced space stops the preparation: the tables read the spaces
  only, and a traced model or state (DOFs of a time stage) is handled by
  preparing a concrete copy (`_concrete_copy`). Every traced leaf of the copy
  is replaced, because a scheme relinearised in a traced Newton step (the
  reduced MHD's Schur multigrid) carries traced state outside its model too.
- Inside an outer trace (a scheme relinearised in a traced Newton step) the
  plan is built under `jax.ensure_compile_time_eval()`, or the jitted tables
  come back traced. Only there: outside a trace, the same context runs the
  setup op by op, 58 small compilations and +0.3 s on a single 2D solve.
- "Inside an outer trace" is `scimba.outside_traces()`: JAX's
  `trace_state_clean()`, and on torch also no torch.func level. torch wraps
  every tensor made under a `torch.func.grad`, constants included, so a plan
  first prepared inside a grad (a Krylov matvec linearizing the residual,
  ORAS setup in `test_schwarz.py`) kept wrappers that died with the grad.
  Eager torch reads through them; the compiled cell assembly
  (`SCIMBA_TORCH_COMPILE=on`) failed with "Cannot access data pointer of
  Tensor that doesn't have storage" on `_fast_refs` (2026-10-26). The plan is
  now built under `ensure_compile_time_eval` there too (it clears the
  functorch stack), as on JAX; `scimba.jit` also unwraps dead wrappers.
- Shapes under torch.compile: `math.prod(shape)`, never `int(np.prod(...))`.
  Dynamo traces a numpy reduction of a ONE-element constant (`np.prod((3,))`,
  `np.sum`, `np.max` alike; two elements fold) as a tensor op, and `int()` of
  it is a graph break, an error under `fullgraph` (torch 2.14.1, `_apply_maps`
  on the RT0 vertex stars; reproducer in the NOTES of `solvers/schwarz`).
- `_preparation_context`: the preparation traces the weak form (its jet
  order, its zero pairs and pattern) outside any assembly, so a scheme whose
  forms read values the assembly sets up (`pre_computed`) provides them
  there.

### Jet order
- `_form_order` is cached per form structure (`_FORM_ORDER`): a multigrid's
  levels and a time loop's stages pay it once. `None` means a third
  derivative, hence the general path.
- `_build_fast_plan` tries order 1 first, whose zero pairs and pattern trace
  the form anyway, then order 2 if order 1 asks for a derivative the jets do
  not carry. `_FLUX_TRACES` tells the preparation whether it already read the
  form, so a re-read only to learn its order is skipped (measured on the
  reduced MHD: 1.7 s of 23).
- `_fast_or_general`: the jet order is chosen at preparation; a form that
  still asks for a derivative the jets cannot give (met only at assembly) is
  remembered and assembled by the general path from then on.

### Stable plan for multi-patch containers (`use_stable_plan`)
- A container stacks patches whose pytree structures are equal, and the plan
  is in that structure. Left to itself, the plan follows each patch's
  geometry: an affine patch drops its maps, a separable one keeps fewer
  entries of `D`. Measured on the O-grid disk at 2 cells per patch: the
  central patch left the group of the four others, the fine and coarse
  levels of a Galerkin multigrid were grouped differently, and the coarse
  projection failed. A stable plan keeps the maps (identity included) and
  folds `D` on a full support: one group again, at the price of the entries
  a patch could have skipped.

### One sum-factorisation plan per group of patches (2026-11-01)
- A stable plan depends on the discretisation and the form, except the
  zero pattern of `D` (`kept`), probed at random points of the patch: a
  coefficient that vanishes on some patches gives those patches fewer
  entries. The plan cache was keyed by the bytes of each patch's mapping,
  so a container probed every patch on its own: 80 probes on the JET flux
  mesh (B-splines), 1929 on its HB elements (2.5 ms each, 4.3 s). Keying
  by structure alone would hand one patch's pattern to another and lose
  terms silently: not done.
- `prepare_stable_groups` (called by the block container before it groups
  its patches) buckets the unprepared stable patches by structure
  (pytree structure and leaf shapes of their concrete copies), and
  `plan_for(scheme, group=...)` gives each bucket one plan: the layout of
  every patch computed and required equal, the basis checked against its
  factors on every patch (`group_tensor_layout`), and the three probe
  draws of `_probe_form` run on every patch in one compiled call each
  (`_group_kept`), same points and jets as the per-patch probe, the union
  of the patterns kept. The kept entries are those of the per-patch plans
  together (`test_a_group_plan_keeps_the_entries_of_every_patch`). Each
  patch is then prepared as before with that plan (`_GROUP_PLANS`, by id
  of the scheme; the concrete copy is reused). Group plans are cached by
  structure and the bytes of every member's mapping and of the model.
  `GROUP_STABLE_PLANS = False` restores the per-patch probes.
- The group programs loop over the members with `lax.map`: a `vmap` over
  them compiled 40 % longer than the one-patch programs (refine 1 B-spline
  container 0.25 s slower cold); the loop compiles as one patch did.
  Stacking for these calls is done on the host (`stack_pytrees(...,
  host=True)`): a compiled stack is one more program per structure.
- Measured (JET, container build alone, programs compiled vs not): HB
  elements 11.7 -> 9.4 s cold, 7.6 -> 3.8 s once compiled; B-splines
  (4 groups of 20 patches) 10.9 s either way cold, 0.46 -> 0.20 s once
  compiled. `E`, operator and solution bit for bit equal. On B-splines the
  probe's cost is the compilation of one program per structure, which
  grouping does not change.
- `_full_tables` (per-patch geometry tables) is left per patch: on
  B-splines its 3 s are 4 compilations (one per structure; 0.05 s to run
  80 patches once compiled), on HB elements 0.33 s to run 1929 patches. A
  batched pass would gain at most that, and would hold the tables of a
  whole group at once (226 MB per patch for a 3D vector Q2 at 16^3).

### Cheap refusals first (`plan_for`, 2026-11-02)
- `plan_for` takes the layout UNCHECKED, probes the form and applies the cost
  test (`POINTS_DENSE_RATIO`) before checking the bases against the factors
  (`_basis_gap`, `_group_layout_checks`): the check is one compiled program
  per patch structure, and the cost test refuses many plans anyway (mapped
  bicubic B-splines of the C^1 containers: an element matrix of 256 entries
  against 5 x 4 x 16 stored ones). Same plans, same refusals. C^1 container
  of 36 patch shapes (benchmarks/perf_tracking/c1_container.py), cold:
  hierarchy 58 -> 47 s, 36 programs of `_mapped_basis_at` (12 s) not built.

### Plans for traced spaces (`_prepare_in_trace`)
- A time loop compiled with the time scheme as an argument traces its meshes
  and bases too, so every stage scheme reaches the assembly with traced
  spaces: the exact checks and the probe cannot run. Measured on the reduced
  MHD: the stage residual, the operator and the line search of every step
  went down the dense route.
- For spaces whose structure was verified concretely before (`_VERIFIED`),
  the plan is rebuilt in the trace from traced tables (a loop keeps them out
  of its body), with every geometry folded, the cached zero pattern of the
  form or none, and the zero pairs from the jaxpr of a concrete stand-in.
- A learned basis built inside the trace (a neural operator's scheme per
  sample) could not have been prepared before: the "prepare before tracing"
  warning does not apply and the general path is the expected one. Its plan
  is not built in the trace: the plan sits in the scheme's pytree structure,
  and a `custom_vjp` around the solve then sees a cotangent structured
  differently from its input (measured).

### Spaces traced through a closure (`_captures_traced`, 2026-10-25)
- A basis whose `local_basis` closes over a traced value has concrete leaves
  only: the enriched DG basis of a prior frozen at a vmapped parameter
  (`make_prior_fn(pinn, mu)`, or any `x -> g(x; mu)`), the benchmark row
  `dg_enriched_well_balanced` / SW1D `parametric`. `_is_traced` reads the
  leaves, so the preparation went on. On JAX the jitted tables came back as
  batch tracers and `_full_tables` failed on `np.asarray`
  (`TracerArrayConversionError`). On torch it was worse:
  `ensure_compile_time_eval` clears the functorch interpreter stack, the
  `vmap` over the cells opened inside it took the level of the outer `vmap`,
  and the captured `mu` was batched along the cell axis (`size 4 vs 3` for 4
  cells and 3 draws; a silent wrong table when the two sizes agree).
- `_captures_traced` walks closure cells, defaults, bound methods, partials,
  containers and attributes, evaluating nothing (an evaluation on torch would
  meet the same level clash). A space found traced takes the general assembly
  for good (`_prepared = True`, no plan, no warning): its closure is a new
  object per construction, so it can never match a `_VERIFIED` structure, and
  leaving it unprepared would retry the preparation at each use.
- Measured on SW1D (4 cells, P1, RK4, 2 steps, exact prior, 3 draws,
  multiplicative enrichment): the vmapped solve equals the loop over the
  draws to 6e-19 on the DOFs on JAX, exactly on torch. With the additive
  enrichment the DOFs of `q` are not unique (its prior is the constant `q0`,
  so `{1, q0}` is a rank-deficient basis and the cell mass is singular): the
  DOFs then differ between the two paths while the solution does not.

### Known fields read through the tables (`_known_field_points`)
- Order 2: the maps of a rank-deficient table (Q1 has fewer basis functions
  than jet entries) need not be block-triangular, so their gradient block
  alone does not map gradients. A post-processed space: the tables hold the
  expansion itself, without Op applied. Both read known fields the general way.
- A DG space reads known fields the general way: `known_field` reads DOFs
  through a CG connectivity.
- Under relaxed probes (torch, `_probes_for`) a known field read off the
  tables is a plain affine probe too (`table_point(points, x_q)`). The
  strict probe's custom rule made the compiled cell assembly of every FEM
  time loop run eagerly ("calls a custom_vjp/custom_jvp rule"), and cost a
  rebuilt vmap rule per call in eager. Heat Q1 32^2, implicit Euler, 5
  steps, mode `on`: 49.8 -> 16.2 ms (2026-10-24). The order is checked by
  the strict preparation, as for the trial probes: a form taking the Hessian
  of a known field never reaches the relaxed path.

## tensor_assembly.py: sum-factorised rows of a tensor basis (2026-10-23)
- A `TensorBasis` (section x Fourier modes, or any product) seen as a plain
  3D basis costs `(nb_a nb_b)` per point and `(nb_a nb_b)^2` per element
  matrix: Q2 x 401 modes is 3609 functions and 13 million entries per cell.
  The rows are instead computed factor by factor: tables of each factor at
  its own points (`factor_tables`), the jets at the `n_qa x n_qb` points by
  `phi_a theta phi_b^T` and its derivatives, the weak form read point by
  point through the fast engine's `_point_flux` (unchanged physics), the
  rows by the transposes. For Fourier, `phi_b` is the DFT matrix at the
  uniform points: the pseudo-spectral phi integrals of
  notes/fourier_toroidal_plan.md (dense matmuls; an FFT is for later).
- Applies (`applies`): one scalar space, trial = test `TensorBasis`, no
  extra map on the product (its pullback mixes the factors), the product
  rule a `ProductQuad` of the factors' own rules, `assembly="auto"`.
  `assembly="general"` keeps the cell-by-cell path, the oracle of the tests
  (equal to 3e-15 with a phi-dependent coefficient, structured and
  unstructured sections).
- `linearization=None` resolved to `"jvp"` on such a space
  (`default_linearization`) until 2026-10-27; it is `"blocks"` everywhere now
  (user decision: the linearisation is stored, `"jvp"` is the explicit
  choice for a memory limit; see the sum_factorisation section). On a
  section x Fourier space the stored blocks are the product basis's element
  matrices, `(nb_a nb_b)^2` per cell: pass `linearization="jvp"` there for a
  large `N`. And the fast engine's
  preparation is skipped (`FastAssembly._prepare`): it built reference
  products of the product basis, `n_q x nb^2 x k^2` entries, 29 GB at
  N = 32 on 20 disk cells before the solve started.
- Measured (O-grid disk x modes, residual / JVP, CPU): N = 8, 1513 DOFs,
  0.5 ms against 135 ms for the general path; N = 200 on 80 cells, 135 137
  DOFs, the torus Poisson solved by CG in 22 s (485 iterations unpreconditioned,
  3.5 GB). JET section x modes, one JVP: 24 ms at N = 16, 60 ms at N = 32.
- Known fields (the previous stage of a time scheme) are read through the
  same factorised jets (2026-10-23): one point of the form is evaluated while
  `known_field` records what it reads (`record_known_fields`), the fields of
  this space get their value and gradient at all points by `phi_a Theta
  phi_b^T`, and `known_field` reads them at the current point (`known_jets`,
  keyed by `id(dofsl)`: the same objects in both passes, inside one trace).
  Fields of another space keep the cell-by-cell path. Measured on the JET
  stage residual: 413 -> 82 ms at N = 32, 109 -> 36 ms at N = 16 (the
  spatial residual alone 73 and 35 ms). Before, the cell expansion at each
  point was the dense `nb_a nb_b` per point.
- The map over the cells (2026-10-23): `vmap` over the product cells made
  the second factor's tables a function of a traced cell index, so XLA
  gathered one `(n_qb, nb_b)` DFT matrix per product cell (815 copies of
  401 x 401 at 201 modes, 1 GB) and the DFT became batched small products.
  The second factor's cells are mapped outside and the section's inside:
  its tables are then shared by the inner map and every DFT a GEMM over the
  section cells. And the section cells go in batches of `POINTS_PER_BATCH`
  quadrature points (`lax.map`), which bounds the pointwise intermediates.
  JET section x modes, one JVP of the stage operator: N = 32, 67 -> 52 ms;
  N = 100, 795 -> 177 ms (3.3 -> 2.2 GB); N = 200, 5.9 s -> 353 ms (7.2 ->
  2.8 GB). Linear in N now (it grew as N^2.3).
- `chunk_rows` (2026-10-23): the rows of a batch of section cells, every
  product spelt over the batch (the DFTs GEMMs by reshaping), only the
  pointwise form mapped. Under torch a matmul inside the map with an
  unbatched DFT table became a `bmm` over the cells, the table expanded per
  cell (see notes/dual_backend_plan.md); JAX unchanged (49 ms at 33 modes,
  0.37 s at 201).
- Tried and dropped (2026-10-24): the Fourier factor by FFT instead of the
  dense DFT matrices (synthesis `Re ifft((a - i b) e^{i n phi_0})`, analysis
  from `fft`, derivatives `i n`; checked at compile time against the
  tables, equal to 4e-14). No gain: one JVP of the JET stage operator 46 ->
  54 ms at 33 modes, 360 -> 372 ms at 201. The DFTs are not the cost (the
  pointwise form is: the field-aligned tensor alone, a spline gradient, is
  0.29 s at the 5.2M points of 201 modes), and `n_q = 2 N + 1` is often
  prime (401), the slow case of an FFT.
- Known fields compared by value (`_same_space`, 2026-10-23): a time
  scheme's known stages (u_n, the previous stages) live on a copy of the
  stage space, another `TensorBasis` object; the identity test sent them to
  the cell-by-cell path, the dense product basis at every point. JET x 33
  modes, two warm SDIRK2 steps 1.21 -> 0.25 s, 13.3 -> 3.6 GB; at 201 modes
  a step went from 35 s to 1.5 s. Same space: same factor sizes, DOF
  shape, value-equal factor meshes and equal connectivity.
- Tried and dropped: an operator recomputing the residual's primal at every
  product instead of `jax.linearize` storing its intermediates. Same memory
  once the known fields were fixed (the memory had been theirs), and slower:
  3 warm steps at 101 modes 2.74 s against 2.12 s.

## `_concrete_copy`: numpy stand-ins (2026-10-04)

The stand-in of a traced leaf was `jnp.ones`, built before the
`ensure_compile_time_eval` block: under an outer `jit` it is a tracer itself,
so the space tables came back traced and `_cached_tables` failed on
`np.asarray`. Broken since b551383b (found by bisection);
`uq_batched_transport_1d.py`, which factorises inside `jit(vmap(...))`, runs
again with the same batch/loop gap (2.19e-13).


## sum_factorisation.py: factorised operators of tensor spaces (2026-10-26)

### What is factorised, and the detection
- A scalar `VariablesFE` whose basis is one of the tensor families of
  `basis/tensor_factors.py` (Lagrange Q_k, B-splines, Hermite-Bezier), on a
  structured `Mesh` of axis-aligned boxes with the C-order product of one
  Gauss rule, has per axis 1D tables (values, physical derivatives, weights,
  coordinates per 1D cell) and a global DOF set that is a tensor grid
  (`_tensor_numbering`: per axis the 1D index of each local function, read
  off the axis line through the origin, then checked on every cell to be a
  bijection; HB's vertex-major numbering is a permutation of it). Fields at
  the points: `d + 1` jets by `2 + 3 + ... + (d + 1)` 1D contractions;
  rows by the transposed ones (`interpolate`, `integrate`).
- The weak form is read point by point with the fast engine's
  `_point_flux` / `_point_tangents`: any form of order 1 in the jets (value
  and gradient) is covered, linear or not (the blocks are its tangent at the
  linearisation point), coefficients of `x`, regions, known fields of the
  same space (through `known_jets`, as `tensor_assembly`). A known field of
  another space, a nonlocal condition, several spaces, a post-processed
  space, a lambda basis, a trainable mapping and `assembly="general"` keep
  the existing path. Mapped cells, vector fields, forms reading a Hessian
  and container patches: the section of 2026-10-27 below.
- Decided once at the preparation (`FastAssembly._prepare`, on the concrete
  copy), stored as a frozen `SumFactorisationPlan` in the aux_data, so a
  traced scheme reads the same decision. Two forms: `"kronecker"` when `D`
  (the tangent of the flux, `(1 + d)^2` per point) is constant, `"points"`
  otherwise, `D` weighted at every point for the entries ever non-zero in
  the draws (`kept`). Every draw perturbs the model's float leaves (the fast
  engine's `_perturbed`: a constant coefficient stays constant, a trainable
  piecewise one varies) and takes random jets (a nonlinear form varies).
- "Constant" (`_probe_form`, 2026-10-27): the same `D` at one random point
  of every cell in three draws, then confirmed at the quadrature points, the
  only points the operator reads. Up to `POINT_CHECK_LIMIT = 1e5` points:
  all of them, two draws. Beyond: only when `D` is structurally constant
  (`_structurally_constant`), then a random sample of `POINT_CHECK_SAMPLE =
  1e5` points in two draws; otherwise `"points"`. Structural: `D` at every
  cell with a NaN point, NaN jets and every static field read as NaN
  (`abstract_field_model.static_fields_as_nan`), and no known field read:
  finite and the same at every cell means `D` reads no coefficient value,
  neither the point nor the jets arithmetically, nor the cell (a region
  label). A source `f(x)` does not enter `D` and keeps a Laplacian
  structural; a coefficient written as a function, even a constant one
  (`A=lambda x: 2 * eye`), is not structural (the NaN reaches `D`), so on a
  large mesh it takes `"points"`: slower, never wrong. The one dependence
  neither test sees for sure on a large mesh: a comparison of `x` written
  in the form itself, outside any field, that changes `D` at few points (the
  sample may miss it). Before: the three draws at one point per cell decided
  alone, wrong for a coefficient varying where they did not look; the wip
  then checked every point always. Tested by a diffusion of 10 at one Gauss
  point of one corner cell (`test_a_coefficient_varying_in_one_cell_is_not_kronecker`,
  also with the limit set to 0: not structural, `"points"`, same solution
  as the general path).
- The basis check (`_basis_gap`) evaluates the full basis and its gradient
  in forward mode: `basis.derivative` (reverse mode, one pullback per
  function) took 5 GB on the check cells of a quintic spline. The plan cache
  (`_SUMFACT_PLANS`) is keyed by the scheme's structure, the model's and the
  mappings' bytes; the whole mesh's bytes (its stored geometry) were 2.5 s of
  hashing on a 128^2 square.

### The operator (`SumFactorisedOperator`)
- What `linearization="blocks"` stores in place of the element matrices,
  through `linearisation_blocks_and_residual` (the residual from the same
  trace). `element_matrices_and_residual` keeps its contract (arrays): it
  makes them dense (`element_matrices`, sum-factorised per pair of jets),
  for the readers that combine or invert element matrices (block Schur
  inverses, local Neumann problems, a time scheme's `M + a dt A`). The
  readers that only apply them take the factorised form: `Level`,
  `_linearize_scheme`, `pin_affine_operator`, the time scheme's kept stage
  and mass blocks, `newton_krylov_relinearised`.
- `"points"`: gather, `interpolate` (only the jets the kept pairs read),
  `sum_b D_ab J_b` per point, `integrate`, scatter-add; `"kronecker"`: the
  operator is `sum_{a,b} D_ab (x)_axis F_axis^{a,b}` on the tensor grid of
  the DOFs, `F` the global 1D mass, stiffness or mixed matrix (in bands,
  assembled once at construction), applied axis by axis with partial
  products shared between terms, no gather. The Dirichlet lifting's slope
  scales the columns (as in the element matrices), `_block_apply` blends the
  rows as before. Flux conditions (Robin, Neumann) add dense blocks on the
  cells behind their faces (`with_extra`).
- Same diagonal, element matrices, product and residual as the general path
  to 1e-15 (`test_sum_factorisation.py`, 2D and 3D, mass, Laplacian,
  anisotropic variable diffusion with advection and reaction, nonlinear
  diffusion, Robin and Neumann sides), and the solution to 1e-11.

### Coarse levels
- Galerkin coarsening of Kronecker blocks needs no element matrices: with
  `D` constant and a rule exact on the basis products, `P^T A_h P` is the
  coarse space's Kronecker operator with the same `D` (`KroneckerCoarsening`,
  the coarse layout from the fine one by `coarse_layout`, which checks the
  coarse cells and numbering but not the basis family again). It is offered
  before the cell matrices of `P` are formed
  (`galerkin_projector_without_prolongation`): a quintic 16^3 spline's
  `local_prolongation` is 191M floats. Checked equal to the projection of the
  fine element matrices on the free coarse DOFs (1e-14).
- `"points"` blocks: the fine element matrices are made and projected
  (`MaterialisingProjector`), the coarse levels dense as before.
- `galerkin_projector` of the multi-space class refuses factorised blocks
  (`ValueError`): `"auto"` then rediscretises that level.

### Measured (3D Poisson, CPU, 2 threads, JAX; one product warm)
- Product: tricubic HB 16^3 (39 304 DOFs) 3.5 -> 0.29 ms (fast engine JVP
  1.28); quintic HB 8^3 2.0 -> 0.25 ms; C^2 cubic B-spline 16^3 (6 859) 3.5
  -> 0.09 ms; Q3 12^3 (50 653) 1.52 -> 0.36 ms; Q1 128^2 0.27 -> 0.07 ms,
  Q1 32^3 0.85 -> 0.31, Q2 16^3 0.74 -> 0.21 ms. Detection and the first
  assembly cost about what the fast engine's preparation did (setup of a
  Q1/Q2 hierarchy within 0.1 s of before), and the quintic HB fast-engine
  preparation (3.3 s, 4 GB) is gone. Multigrid numbers: solvers NOTES.
- Traps met: the point program over all points of a quintic 16^3 space in
  batches of 2^19 points was the bulk of a 5.6 GB peak: `POINTS_PER_BATCH =
  2^16`. Every eager setup step (axis tables of a coarse level, the
  fast-diagonalisation spectra) is one jitted call: op by op they were 541
  compilations and 4 s of a 4^3-level HB hierarchy.
- Final, 2026-10-27, against 5d893e0e6 (same bench: MG-CG to 1e-8, random
  right-hand side, `prod` one warm product, `solve` a warm solve, `setup`
  hierarchy + MG + first product; JAX):

  | case | prod ms | solve s (its) | setup s | RSS GB |
  |---|---|---|---|---|
  | HB1 8^3 cell | 0.29 -> 0.083 | 0.065 -> 0.022 (9) | 2.5 -> 2.8 | 1.2 -> 0.9 |
  | HB1 16^3 cheb | 3.53 -> 0.29 | 1.49 -> 0.15 (57) | 4.7 -> 4.2 | 4.2 -> 0.8 |
  | HB1 16^3 cell | 3.49 -> 0.28 | 0.71 -> 0.13 (9) | 7.2 -> 4.0 | 5.6 -> 2.9 |
  | BS3 8^3 cell | 0.28 -> 0.030 | 0.072 -> 0.008 (2) | 4.6 -> 2.1 | 1.3 -> 0.6 |
  | BS3 16^3 cheb | 3.46 -> 0.085 | 1.39 -> 0.074 (78) | 3.5 -> 3.2 | 3.6 -> 0.7 |
  | BS3 16^3 cell | 3.49 -> 0.091 | 0.94 -> 0.040 (2) | 26.5 -> 3.3 | 5.8 -> 2.4 |
  | Q3 12^3 cheb | 1.54 -> 0.35 | 0.092 -> 0.044 (11) | 2.6 -> 2.7 | 1.7 -> 0.7 |
  | Q3 12^3 cell | 1.51 -> 0.37 | 0.18 -> 0.051 (6) | 4.2 -> 2.3 | 2.4 -> 1.8 |

  The default smoother of that day (`cell_patch_chebyshev`, replaced on
  2026-10-27 by the fast diagonalisation, solvers NOTES "Smooth tensor
  spaces"): HB1 16^3 0.14 s (20 its), BS3 16^3 0.042 s
  (18), Q3 12^3 0.045 s (11), HB2 8^3 (load right-hand side) 0.044 s (9;
  Chebyshev before: 90 s, 5792 its, not converged), BS5 8^3 0.036 s (27).
  `linearization="jvp"` on the same cases: HB1 16^3 product 3.55 ms, MG
  setup 68 s; Q3 12^3 1.78 ms: `"blocks"` (the default) is the faster.
- Torch (same machine, `prod` not compiled in mode "on"): HB1 8^3 product
  0.78 -> 0.63 ms, BS3 8^3 0.73 -> 0.44, Q3 12^3 2.73 -> 1.36; solves 0.24
  -> 0.23 s (HB1 cell), 0.19 -> 0.13 s (BS3 cell). Mode "on" compiles the
  new block site: setup 8.5 -> 14.4 s (HB1 8^3), 5.8 -> 10.7 s (Q3). The
  solutions equal eager JAX to 2e-16 to 6e-15 (relative, eager and
  compiled; 5d893e0e6 torch: 1e-14 to 5e-14).

### Torch (2026-10-27)
- Eager torch passed the tests from the start; `SCIMBA_TORCH_COMPILE=on`
  failed 25 of 48. `linearisation_blocks_and_residual` is a new compile
  site, so the general path (the tests' oracle) and the flux conditions
  are compiled where before only `element_matrices_and_residual` was:
  - `unravel_index` of the hat called `torch.unravel_index`, which guards
    on the sign of a traced index: now division and remainder;
  - the B-spline extraction table was numpy traced by dynamo with a traced
    cell count: a `constant_function` reading `n_cells_static` (basis NOTES);
  - the face lookup's numpy strides under a torch.func transform: a guard
    failure in dynamo (meshes NOTES);
  - dynamo inlines the nested vmap / vjp / jacfwd / vmap of a cell assembly
    by recursion: about 1100 frames with the extra wrapper of the new site,
    Python's limit is 1000. The torch backend raises it to 4000
    (`RECURSION_LIMIT`, `_configure_dynamo`).
- In a compiled Krylov site (frozen Schwarz, `SCIMBA_TORCH_STRICT_JIT`):
  `_known_fields_of` ran the strict jet probe (a custom rule) in the trace:
  now under the engine's `_probes_for`; `_banded` used `pad`, which
  Inductor lowered inside the `while_loop` with data-dependent sizes
  (`Min(17, u + v + 17) < 0`): zeros concatenated instead.

### Mapped cells, vector fields, Hessians, container patches (2026-10-27)
- Principle unchanged: the operator is `B^T D B`, `B` the 1D contractions on
  the reference cell, `D` everything pointwise. What changed is what `D`
  holds and on which tables `B` runs.
- Mapped cells (`TensorLayout.mapped`): the cells are not axis-aligned
  boxes (`_boxes` false: a curved, rotated or sheared map), or the mesh asks
  for unit-cell points (a block patch), or the plan is a container's stable
  one. The tables are the unit cell's (values, `d/dt`, `d^2/dt^2`, unit
  weights); at every point the geometry comes from the cell map
  (`mesh._cell_forward`, forward mode): `M` with physical jet `= M` times
  the reference jet (`_jet_map`: `grad = J^-T grad_hat`; at order 2 `H =
  J^-T (H_hat - sum_m (grad u)_m d^2 F_m) J^-1`, upper triangles) and `det
  J`, signed as the general path's `local_det_jac`. The form is read at the
  physical point with the physical jets (unchanged physics), and folded:
  rows `M^T N det J`, tangent `M^T D M det J`. Any structured `Mesh` with a
  non-trainable mapping qualifies (analytic maps, quad mappings,
  `FieldPatchMapping`, B-spline patch maps with a Newton inverse), the basis
  check being the gate: the basis is evaluated as the general path evaluates
  it (at the physical point through the inverse map, or at the unit-cell
  point on a block patch) and its gradient compared with `J^-T` times the
  reference one. A basis that is not the pull-back of its factors (the
  physical-frame HB on curved cells, a wrong inverse in
  `test_spaces_the_factorisation_does_not_cover`) has no plan. The
  parametric-frame HB maps to its own factor (basis NOTES).
- Kronecker on a mapped layout: when `D` is constant (the existing probes,
  at physical points) and so is the geometry (`M` and `det J` at every
  quadrature point, `_geometry_summary`): a globally affine map (rotated or
  sheared box), its folded `D` constant, unit-cell 1D matrices. Its Galerkin
  coarsening is not factorised (the coarse `D` differs: `det J` and `J^-1`
  scale with the cell): `MaterialisingProjector`. On a non-affine map
  `"points"`, the kept entries those of `M^T D M`, `M`'s support taken over
  every quadrature point (a sector Laplacian keeps the 4 gradient pairs, a 3D
  shell 9, a mapped biharmonic 26 of 36 in 2D).
- Geometry stored (`STORE_GEOMETRY = True`, `scheme._sumfact_geometry`,
  float children computed once at the preparation): `(x, M, det J)` at every
  point, 20 floats per point in 3D at order 1. Measured on the tricubic HB
  Laplacian, cylinder map, 16^3 (262 144 points): the geometry alone 39 ms,
  the residual 41 -> 5.0 ms and the linearisation (operator and rows) 48 ->
  12 ms with it stored, for 42 MB (the operator's `D` is 19 MB, the dense
  element matrices it replaces 134 MB). The operator itself never reads the
  map: it stores the folded `D` (a product recomputing the geometry would pay
  the 39 ms at every product, against 1.9 ms). Recomputed (`False`) gives the
  same numbers to 1e-13 (`test_stored_and_recomputed_geometry_agree`).
- Vector fields: a `VariablesFE` whose `k` components share one scalar tensor
  basis (nodal contract, basis `out_dim` 1 or `k`, every component checked).
  `D` per point is `(k, n_jet, k, n_jet)` (the fast engine's `_split_trial`
  of the field tangent), kept entries `(f, alpha, g, beta)`; the product
  interpolates each trial component and integrates each test one; the
  Kronecker form shares its partial products per `(component, kinds)`; the
  diagonal, element matrices `(n, nb, k, nb, k)`, patch blocks (flat `node k +
  component`) and the mono-space row product (columns masked) follow. The
  fast diagonalisation stays scalar and of order 1. Several spaces (Stokes,
  a multi-space system) keep the existing path.
- Second derivatives: the jet order is the fast engine's `_form_order` (1 or
  2; a third derivative keeps the existing path), the Hessian its upper
  triangle (fast engine convention), the 1D tables carry `d^2/dt^2`
  (divided by `h^2` on boxes). Kronecker on boxes with constant coefficients
  (a biharmonic: the 1D matrices of orders `(2, 2)`, `(0, 0)`). Not
  factorised: an order-2 form reading a known field (the factorised known
  jets carry the value and the gradient).
- Order 2 on block patches (2026-10-28): the general path's Hessian there
  goes through `local_inverse_expansion`, first order by default (affine in
  `x`: `J^-T H_hat J^-1`, the map's curvature dropped), exact with
  `inverse_expansion_order = 2` (meshes NOTES). `_geometry` folds the map's
  second derivatives into `M` exactly when the general path reads them
  (`_reads_curvature`: always off a block patch, on a block patch only at
  expansion order 2), so both orders are the same discretisation as the
  general path and the plan no longer refuses them. Checked on the annulus in
  four curved sectors glued C^1 (weighted `E`), cubic B-splines and
  parametric HB1, a biharmonic: residual and product to 2e-16 to 6e-16 for
  both expansion orders (8.6e-3 at order 1 with the curvature always read),
  direct solutions to 4e-15 / 1e-13
  (`test_an_order_2_form_on_curved_c1_patches_is_the_general_one`).
  Measured (JAX, CPU, product of the container, 4 patches of 16^2 cells,
  4^2 Gauss points): element matrices 0.058 ms (B-splines) / 0.064 ms (HB),
  forced `"points"` 0.36 / 0.37 ms, linearisation with residual 4.6 against
  6.0 ms. 25 of the 36 entries of `D` kept, 400 floats per cell against 256
  for an element matrix: the `POINTS_DENSE_RATIO` gate keeps the element
  matrices, so the default path and its time are unchanged (0.058 / 0.064
  ms before and after). Quintic HB in 2D does not pass it either (1 296
  against 25 q^2 = 900 floats at q = 6).
- `"points"` gate (`POINTS_DENSE_RATIO = 5`): on the new layouts (mapped,
  vector, order 2) a `"points"` operator replaces the fast engine's element
  matrices only when an element matrix holds at least 5 times the entries of
  `D` per cell (`(nb k)^2` against kept entries times `q^d`). Its small
  contractions lose otherwise (JAX, one product): 3D mapped Q2 16^3 1.14
  against 0.54 ms (ratio 3.0), BS2 1.06 against 0.49, Q2 elasticity 12^3
  1.60 against 1.08 (3.0), mapped biharmonic HB1 8^3 1.12 against 0.30 (0.8),
  2D mapped biharmonic HB1 32^2 0.32 against 0.05; it wins at ratio 7.1:
  tricubic Laplacian 16^3 1.88 against 3.51, Q3 1.75 against 3.61, mapped
  Q3 elasticity 8^3 1.06 against 1.63. Kronecker forms and the boxes' scalar
  order-1 path are not gated (unchanged). The tests force the factorised path
  at every size (an autouse fixture sets the ratio to 0).
- Container patches (`ConformingBlockStructuredFEscheme`): every patch takes
  a stable plan (`use_stable_plan` no longer drops it): mapped layout, never
  Kronecker, kept entries folded with the structural support of `M`, so equal
  discretisations share one plan and one group (the five curved O-grid
  patches stay one group). The container's `linearisation_blocks_and_residual`
  stores per group the stacked `SumFactorisedOperator` (its leaves gain the
  patch axis); `_block_apply` vmaps the mono-space product, `coo_from_blocks`
  and the Galerkin projector take a patch by `tree_map` (the coarse levels are
  dense, `MaterialisingProjector`), the gluing is the extraction operator's
  gather and scatter (permutation case; the weighted case still refuses the
  table readers, as before). The Nitsche container's patches compute their
  element matrices through the factorised path and store them dense. The
  gates of the points operator and of torch apply to the patches (a 2D Q2
  patch keeps its element matrices); checked on the two-patch square and the
  five-patch O-grid disk against `assembly="general"` patches (residual,
  product, triplets to 2e-16, solution, MG count).
- `KroneckerCoarsening` given dense fine blocks (the frozen velocity block of
  a 3D Stokes system, `MultigridInverse.frozen_component`, whose hierarchy was
  built from factorised vector blocks) projects them with a dense fallback
  the hierarchy hands it (`set_dense_fallback`); without one it raises.
- Eager callers: `SumFactorisedOperator.apply` outside a trace is one jitted
  call (a vector Kronecker product op by op was 31 ms against 0.6).
- torch.compile: no numpy in the traced code (`jet_orders`, `_jet_map` read
  Python pairs: `np.triu_indices` became data-dependent guards); the
  parametric HB Dirichlet data (`_logical_vertices`) had `np.unravel_index`
  and numpy of the cell counts, which dynamo traced (unsupported, then a
  data-dependent guard): Python ints and division. `LinearElasticityWeakForm`
  multiplies a ParamFunction by a tensor and does not compile on torch
  (pre-existing, general path included): the tests write elasticity by
  components.

- Measured against 7d761dd55 (JAX, CPU, 2 threads; MG-CG to 1e-8 with the
  cell-closure Schwarz smoother, `local_solver="auto"`, a random right-hand
  side; `prod` one warm compiled product, `solve` a warm compiled solve,
  `setup` hierarchy + MG + first product, `res` one compiled residual; the
  cylinder map is a quarter shell sheared along z):

  | case | DOFs | prod ms | solve s (its) | setup s | res ms | RSS GB |
  |---|---|---|---|---|---|---|
  | map HB1 16^3 Laplace | 39 304 | 3.53 -> 1.90 | 0.58 -> 0.36 (8) | 6.5 -> 6.8 | 4.0 -> 5.0 | 5.8 -> 5.7 |
  | map BS3 16^3 Laplace | 6 859 | 3.44 -> 1.93 | 0.95 -> 0.49 (2) | 6.0 -> 6.4 | 101 -> 4.3 | 7.0 -> 4.6 |
  | map Q3 8^3 elasticity | 46 875 | 1.62 -> 1.12 | 0.51 -> 0.44 (9) | 5.5 -> 6.6 | 3.3 -> 9.5 | 7.5 -> 6.9 |
  | box Q2 12^3 elasticity (Kronecker) | 46 875 | 1.07 -> 0.59 | 0.17 -> 0.10 (7) | 3.9 -> 3.4 | 4.3 -> 5.0 | 3.5 -> 2.9 |
  | box HB1 8^3 biharmonic (Kronecker) | 5 832 | 0.30 -> 0.15 | 0.039 -> 0.023 (6) | 4.0 -> 3.0 | 1.4 -> 1.9 | 1.9 -> 1.2 |
  | box HB1 64^2 biharmonic (Kronecker) | 16 900 | 0.22 -> 0.17 | 0.022 -> 0.018 (6) | 3.1 -> 2.8 | 1.5 -> 1.6 | 1.3 -> 0.9 |

  The MG iteration counts are the same (also `test_multigrid_counts_are_the_
  general_ones`). Gated, unchanged: mapped Q2 16^3 (0.55 ms both), mapped
  biharmonic HB1 8^3 (0.30 both). The RSS of the mapped cases is the MG setup
  (the smoother's patch blocks from the triplets, the dense coarse levels).
  The residual is slower where the fast engine's tables are per reference
  cell (Lagrange, HB) and faster where they are per cell (a spline: 101 ->
  4.3 ms). Eager `Level.matvec` (a product called outside a compiled
  solver): mapped HB1 16^3 7.8 -> 2.7 ms, box Q2 elasticity 7.1 -> 0.87 ms
  (the operator's own jitted call).
- torch (eager; the products of these benches are not compiled in mode
  `"on"`), the extensions forced on (`EXTENDED_ON_TORCH`): mapped HB1 8^3
  product 0.77 -> 2.50 ms, 16^3 7.2 -> 14.1 ms; box Q2 elasticity 8^3 2.60
  -> 2.82; box HB1 biharmonic 8^3 0.79 -> 1.71 (compiled mode: 0.73 -> 1.76).
  Hence off by default on torch, where the same schemes keep the fast
  engine; the tests run the factorised path on torch too (eager and
  `SCIMBA_TORCH_COMPILE=on`). The parametric HB scheme did not compile on
  torch at 7d761dd55 (the Dirichlet data's `np.unravel_index`): it does now,
  whichever path assembles it.

### Separable models: the global fast diagonalisation (2026-10-27)
- What the multigrid smoother of tensor spaces reads (solvers NOTES, "Smooth
  tensor spaces"): a Kronecker sum `c_0 (x)_a M_a + sum_a c_a M_0 (x) .. K_a
  .. (x) M_{d-1}` standing for the level's operator, on the global 1D mass
  and stiffness of the axes (dense, `N_a x N_a`: the eigenvectors are dense
  anyway). Scalar field, first-order form; `None` otherwise.
- From a `SumFactorisedOperator` (`separable_model`): its own tables
  (physical on boxes, so a rectilinear mesh of unequal cells is exact; the
  unit cell's on a mapped layout) and `c` the diagonal of `D`. Exact when the
  plan is Kronecker, every kept entry diagonal (`D_aa`: no advection, no
  off-diagonal diffusion) and no flux condition adds blocks. On `"points"`
  `c` is the mean of `D_aa` over the points (`sum d / sum w`, the tangents
  carrying `D` times the table weights).
- From dense element matrices (`fitted_separable_model`): a Galerkin coarse
  level of a `"points"` operator (`MaterialisingProjector`), or a space
  whose element matrices the fast engine keeps (`POINTS_DENSE_RATIO`, torch's
  mapped layouts). `c` minimises `sum_e ||A_e - sum_j c_j T_j^e||_F`, `T^e`
  the cell's 1D element matrices in Kronecker product, over the cells
  without a held DOF (the others carry the Dirichlet blends and the split
  identity rows of a Galerkin level). It recovers `D` of a Kronecker operator
  to 1e-10 (`test_the_fitted_model_recovers_a_kronecker_operator`). The
  layout is checked again on the concrete space (`tensor_layout`) and the
  form order read (`_form_order`): eager only.
- `global_fast_diagonalisation`: per axis the generalised eigenpairs of
  `(K_a, M_a)` with the held 1D indices set to identity rows (the
  `_generalised_eigh` of the patch solves, equilibrated for HB), the
  denominators `c_0 + sum_a c_a lambda_a`, and for an inexact model the
  scaling `S^2 = diag(model) / diag(A)` (`S K^-1 S`, Montardini, Sangalli
  and Tani's diagonal correction: the operator's own diagonal, which carries
  the local coefficient and `det J`). Held DOFs must be whole lines of the
  tensor grid (a Dirichlet side fully imposed); a partly released side is a
  `None`. The model must be SPD: `c_a > 0` and every free denominator
  positive. Measured trap: a fitted Laplacian has `c_0 = -3e-6` (rounding of
  a zero mass coefficient); refused on `c_0 >= 0`, every bs3 level of the 2D
  sector fell back silently to the Schwarz (11 iterations instead of 4), so
  the test is on the denominators.
- The hook is `EllipticFEscheme.global_fast_diagonalisation_from_blocks`
  (and the mono-space one), reached through `BlockMatvec.
  global_fast_diagonalisation`, which hands it the diagonal of
  `inverse_diagonal` (one compiled call). Eager: under a trace it answers
  `None` (the positivity is checked on values) and the smoother falls back.

### Not done
- Several spaces (each a tensor space): the per-pair operators would need
  rectangular 1D matrices (Kronecker) or two sets of tables; Stokes and the
  multi-space systems keep the fast engine.
- A `"points"` coarse level stays dense (a factorised Galerkin coarse
  operator would keep the fine points), and so does a mapped Kronecker one.
- Patch blocks and Kronecker patch solves of a `"points"` operator come from
  its element matrices (the triplets), the fine setup's peak.
- The weighted extraction (C^1 containers) reads the factorised patch
  blocks through `E` (checked by the order-2 test above); the table readers
  of the permutation views still refuse it.

### Known fields read once per structure (2026-11-01)
- `_known_fields_supported` traces the form once per patch (`eval_shape` of
  the point flux): 15 ms each, 30 s on the 1929 elements of the JET
  flux-aligned HB space. A form that reads no known field reads none on any
  patch of the same structure (`fast_assembly._order_key`, the key of the
  jet order, and the jet order), so that answer is cached; a form that reads
  one is still traced per patch (which space it reads is a value).
  HB set-up 49 -> 36 s.

## The plan prepared outside the trace (2026-10-29)
- A scheme first prepared inside a trace (a batch of parametric solves
  called under `jit`, nothing prepared eagerly) built its plan under
  `ensure_compile_time_eval`, every operation a program of its own: 191
  compilations on the ROM Stokes channel (3.4 s), 5 for the same plan
  prepared eagerly. The plan reads concrete values only (`_concrete_copy`,
  the spaces), so `_prepare` now runs `_prepare_concrete` through
  `scimba.run_outside_traces`: on JAX a worker thread, where no trace runs
  (the trace state is thread-local; the context variables are copied), and
  the jitted `_space_tables` compiles whole: 2 compilations, 1.7 s. On torch
  it runs in place (`torch.compile` traces the calling frame), with the
  `ensure_compile_time_eval` branches kept for that case.

## Fast diagonalisation data: held indices at eigenvalue -1 (2026-10-30)

- `_global_fd_data` decouples the held 1D indices of an axis as identity
  rows of the mass and minus identity rows of the stiffness (eigenvalue
  -1, below the free spectrum), and sets the denominator of the held modes
  to 1. With +1, a free eigenvalue close to 1 (unit-cell tables of a mapped
  patch span `(pi / n)^2` to about 40) let `eigh` mix held and free
  vectors, and the inverse was indefinite on the free DOFs; the positivity
  check read the eigenbasis denominator through the grid's held mask.
  Found with the patchwise smoother of containers (solvers NOTES); the
  global smoother's tests are unchanged.

## Order-2 forms in 3D: factorised or element matrices (2026-10-30)

- Question: does the order-2 factorised path (35bd60ff8, forced with
  `POINTS_DENSE_RATIO = 0`) beat the element matrices in 3D, where it loses
  in 2D (0.36 against 0.058 ms per product)? Measured (JAX, CPU, 2 threads,
  biharmonic `kappa Lap u Lap v + u v` on a sheared cylindrical shell,
  4^2 Gauss points, one product / one linearisation with its residual):

  | case | DOFs | element matrices: lin+res, product | factorised: lin+res, product |
  |---|---|---|---|
  | tricubic HB (parametric), 4^3 cells | 1 000 | 7.9 ms, 0.038 ms | 1.4 ms, 0.203 ms |
  | tricubic HB, 8^3 | 5 832 | 56.4 ms, 0.311 ms | 11.3 ms, 1.131 ms |
  | cubic B-splines, 4^3 | 343 | 6.6 ms, 0.042 ms | 1.4 ms, 0.206 ms |
  | cubic B-splines, 8^3 | 1 331 | 49.9 ms, 0.302 ms | 10.0 ms, 1.058 ms |
  | torus patches (4 C^1 sectors x periodic phi spline), 2 cells | 240 | 8.8 ms, 0.048 ms | 1.9 ms, 0.179 ms |
  | same, 3 cells | 576 | 27.4 ms, 0.130 ms | 5.5 ms, 0.491 ms |

  The factorised path linearises 4 to 5 times faster and multiplies 3.5 to
  5 times slower, on one mapped patch and on block patches glued through a
  weighted `E` alike. The break-even is 35 to 65 products per
  linearisation (e.g. 8^3: 45 ms saved against 0.8 ms lost per product).
  End to end, CG to 1e-8 on the B-spline 8^3 biharmonic: 158 iterations,
  1.85 s factorised against 2.27 s (20 % faster); on the tricubic HB 8^3
  CG does not converge in 3000 iterations (unpreconditioned) and the
  factorised path is 13 % slower (5.4 against 4.8 s).
- Decision: the default stays the element matrices. A preconditioned
  solve of an order-2 form takes well over 60 products (a multigrid cycle
  alone applies the operator in its smoothers and residuals at every
  level), the gate `POINTS_DENSE_RATIO` already follows the entry counts
  in any dimension (tricubic HB in 3D: `(nb)^2 = 4 096` against 55 kept
  entries times `q^3`, ratio about 1.2 < 5), and a dimension rule would
  have to be wrong on one side of the break-even. The factorised path pays
  where the linearisation is rebuilt often and applied few times (a Newton
  on an order-2 form, a time loop with a few Krylov steps per step) or
  where the element matrices do not fit in memory: set
  `POINTS_DENSE_RATIO = 0` there (it reads the module attribute at plan
  time).

## Memory of a 3D hierarchy (2026-10-31)

Case: the C^1 annulus section (cubic B-splines, four sectors) times a
periodic cubic spline in phi, 3 levels, 8 x 16 cells at the finest (6336
DOFs, 4096 cells of 64 local DOFs), MG-CG with the cell-closure Chebyshev
(`test_gk_products.py`, MG count). Peak 9.8 GB RSS before. Profiled stage
by stage (RSS sampled every 10 ms, `jax.live_arrays`):

- the hierarchy (three levels, Galerkin coarse blocks): 0.34 GB of live
  arrays, 1.6 GB RSS; not the cause;
- `coo_from_blocks` of the finest container: 54.9M triplets. Every cell
  entry was spread through the weighted rows of `E_p` (the periodic
  factor makes the seam rows weighted over the whole section, so
  `E = E_section x E_phi` has many weighted rows), duplicates kept: 1.3
  GB of triplets plus the unique of their keys. Now the cells' duplicates
  are summed first (`_summed_pattern`, the distinct local pairs of a
  patch, pattern cached by its bytes) and the spread is summed too
  (`_spread_pattern`, cached): 2.0M triplets, values by two segment sums,
  traceable (numpy pattern, traced weights). Permutation containers sum
  the cells' duplicates as well (same entries up to summation order);
- the closures' dense blocks: solvers/schwarz NOTES ("Dense blocks from
  triplets, by rows");
- the power iteration of the Chebyshev: solvers NOTES (`ChebyshevSmoother`).

After: MG build 20.8 s -> 12.6 s cold, 7.6 s -> 4.5 s warm, the solve
unchanged (14 iterations, 1.8 s); one MG build peaks at 2.3 GB footprint,
the MG count test (both factors) at 4.8 GB RSS / 2.1 GB footprint, the whole
`test_gk_products.py` file 15.6 -> 9.5 GB RSS (18.9 -> 4.9 GB footprint)
before the next item.

- Working memory of the block assembly: `BLOCK_COLUMNS` counts columns,
  whatever their cost, and a container vmaps the patches of a group over
  the batch of each. Section x 5 Fourier modes (80 local functions, 112
  points), 4 patches: 57 cells per patch and batch, 3.1 GB of XLA
  temporaries to produce 13 MB of blocks. `BLOCK_BYTES = 256 MB` now
  bounds a batch with `block_column_bytes` (`n_points nb_basis (dim + 1)`
  reals per column, 287 kB estimated against 170 kB measured), and the
  container passes the group size (`_group_chunk`, `parallel` of
  `resolve_block_chunk`). Fourier: 0.11 GB, 0.45 -> 0.20 s per
  linearisation; spline product: 1.6 -> 0.48 GB, 1.53 -> 1.14 s. The small
  cells of 2D (Q2: 9 MB per batch) and 3D Q2 (107 MB) are below the bound
  and keep their batch.

## A product of one tensor family is sum-factorised (2026-10-31)

- `FastAssembly._prepare`: a `TensorBasis` whose two factors are one tensor
  family with the same parameters (HB x HB of one order, B-splines x
  B-splines) is itself a tensor space; `tensor_factor_of` gives the
  family's factor for it and `sum_factorisation` reads its local functions
  through `TensorBasis._local` (`_local_values`). The layout is checked as
  for any space (`_basis_gap` against the product's own values, the
  numbering `g_a N_b + g_b` read off the axis lines), so a product it does
  not cover keeps the factorised rows of `tensor_assembly` (Fourier modes:
  no factor). Before, `tensor_assembly.applies` returned first and the
  product's blocks were the element matrices of the pulled-back rows.
- Measured, `hermite_bezier_tensor_space` (2D HB x 1D HB, n = 1), 8^3 cells,
  5832 DOFs, CPU 2 threads: JAX matvec 0.33 -> 0.09 ms (the plain 3D HB
  space's), torch relinearisation 2.33 s -> 0.03 s (the blocks were
  `vmap`-ed reverse-mode pullbacks, 68 `run_backward` calls per assembly,
  1.9 s of them), torch matvec 0.68 ms (as the plain space). That was the
  "30x slower under torch" of the solvers NOTES: eager functorch pullbacks,
  not the factorised rows.
- Torch matvec of a sum-factorised operator: 0.7 ms against 0.09 ms on
  JAX at 5832 DOFs (eager contractions, plain HB and product alike).
  `SCIMBA_TORCH_COMPILE=on` fails on the product before and after this
  change (`TensorDofMap.dirichlet_values` builds the factor spaces inside
  the compiled region: a data-dependent shape); not investigated.

## Set-up programs per patch shape, removed (2026-11-06)
- JET wall mesh, B-splines q3 r1, refine 2 (3 MG levels, 245 pieces, 18
  patch shapes): the multigrid set-up compiled 534 programs, most of them
  once per patch shape. Now 152 (doc_math meshes page 5 for the table).
- One family of cells (meshes/cell_family.py): `_full_tables` of every
  patch of a container in one program (`_batch_tables`, registered by
  `prepare_stable_groups`, which then prepares every member of the family
  itself; 18 traces of 0.6 s warm before). Order 1 only (an order-2 form
  keeps the per-patch tables: the Hessian's inverse expansion is not in
  the family kernel).
- `coo_from_blocks` of a weighted container: the patches' triplets in one
  `_weighted_patch_kernel` call, their arrays laid end to end
  (`_weighted_triplets_of_patches`); patch by patch it was one program per
  padded size (39 + 17). Same values (the same sums in the same order).
  Since 2026-11-06 in chunks of about `TRIPLET_CHUNK` (2^23) entries, each
  chunk's terms built, computed and dropped before the next
  (`_flush_weighted`): all patches held at once, the finest level of the JET
  flux-aligned B-spline space at refine 4 went from 2.9 to over 5.2 GB
  (the terms, then their joined and padded copies). Each patch's sums are
  unchanged; refine 2 is one chunk, the same call as before.
- `_on_host`: the per-patch slices of a group's concrete blocks are taken
  in numpy (`galerkin_projector`, `coo_from_blocks`): an eager slice is one
  program per patch shape (29 + 8 + 6), for blocks the projector reads for
  their kind only.
- `EllipticFEscheme.coo_from_blocks`: the Dirichlet blends of concrete
  values in numpy (`np.multiply.at`, same products), 14 + 8 programs.
- `_block_apply` of a conforming container: the cell products of all groups
  in one gather / product / scatter (`_joined_cell_products`, plain blocks
  of one cell shape, node layout, no nonlocal term), then each group's
  patch Dirichlet blend and the extraction's scatter as before. Measured,
  one product of JET's wall container (refine 2, 18 groups): trace 0.43 ->
  0.40 s, compile 0.58 -> 0.39 s, the product bit for bit equal. The
  product is repeated at every operator application a solve's program
  holds (CG and every smoothing step of every level). Its run time is the
  extraction's gathers and scatters plus the dispatch of the container
  (about 25 ms eager, not paid inside a compiled solve).

## Set-up programs independent of the level (2026-11-07, perf pass 4)
- `coo_from_blocks` on concrete blocks computes the lifting's linear part
  (`_keep`: one `np.multiply.at`) and the row and column slopes on the
  host: eager, it was a dozen programs per level (reshape, scatter-mul,
  gathers, concatenations: 45 of the 138 JET g1 r2 multigrid programs,
  repeated by the Schwarz extraction and the coarse operator). `split` of
  a concrete solution reshapes on the host (`ExtractionOperator.apply`
  multiplies there anyway).
- `EllipticFEscheme.__init__`: a side's Dirichlet positions are read off
  the whole boundary's (a side's DOFs are among them) instead of mapped
  again: 4128 -> 1032 mapped batches on the 1032 patch schemes of the
  three levels, `schemes` 2.2 -> 0.7 s.
- Results identical (DOFs, levels, iterations, L2 and H1 printed to 7
  digits); the multigrid set-up's programs 138 -> 58 with the other
  changes of this pass.

## Stable plans' probe shared by the container (`_shared_kept`, 2026-11-07, perf pass 4)
- `prepare_stable_groups` probed the zero pattern of `D` per patch
  structure (`_group_kept`): one `_group_hits` program per structure, 18 on
  JET g1 r2 (0.42 s XLA, about 1.5 s with tracing and the stacks).
- When every candidate shares one model object and the form reads neither
  `current_cell_context` (recorded by `record_cell_context_reads`) nor a
  known field (`record_known_fields`), `D` depends on the point and the
  jets only: one probe with the first concrete scheme at a random
  quadrature point of every cell of every patch (their images from the
  cell family's `cell_points`, computed for the tables anyway), 4096
  points per call, three draws. Each group's plan keeps the union: a
  superset of its own probe's entries when a coefficient vanishes on some
  patches only (the entries are then exact zeros there; same operator).
  Otherwise, or without a cell family, the per-structure probe serves.
- Test: `test_shared_stable_probe.py` (the union of the per-group probes,
  same residual and product, two forms).
- `coo_from_blocks`: whether the weights are concrete is read once, not per
  patch (a walk of every patch's weights for each of the 1032 patches: 0.3 s).
- `_group_coo`: a group's members share the cells' pattern and the
  Dirichlet rows' nodes; host blocks of a one-space scheme give every
  member's blended values in one array and the pattern summed once
  (`coo_from_blocks` did both per patch: 1590 patches over the MAST-U
  hierarchy, 1.15 s of 3.6 s under cProfile). Same products, same order.
- `_spread_patterns`: the weighted spread of a group's members from one
  `np.unique` (the member first in the key: each member's distinct pairs in
  the order its own `_summed_pattern` gives them), no digest per patch.
  COO of JET g1 r1 bitwise the per-patch one (values, rows, cols).

## Declared linear operator: no copies of the element blocks (2026-11-12)
- `linear_operator=True` stored `M`, `A`, one `M + a dt A` per distinct
  `a_ii` (0 included: a copy of `M`), and every stage wrote `stage * slope`
  (another copy, inside the time loop) even without Dirichlet data. Now
  `stages[0]` is `M` itself and, with no Dirichlet condition (slope = 1),
  the stage reads the stored blocks directly. JET A32 (Q2 section x 32
  periodic Q2 cells in phi, 101k product cells, 564 MB per copy): peak 3.9
  -> 3.05 GB (FrequencyMG), 4.3 -> 3.4 GB (Jacobi); A16 at refine 2: 8.1
  -> 6.6 GB (still above 6 GB).
- Measured cost of that store (`_before_solve`, A32): 16.7 s, 6 compiles,
  the largest item of the set-up (section, space, preconditioner and datum
  together about 10 s). For coefficients independent of the factor's
  coordinate the element matrices are `sum_t S_t^K (x) F_t^L` (the split
  of `solvers/schwarz/frequencies.py`, 1.6 s for all section cells): a
  Kronecker path would cut it to a few seconds; not done.

## Element matrices of a tensor space (`factorised_blocks_and_rows`, 2026-11-12)
- On a `TensorBasis` space (`applies`), the stored blocks went through the
  general path: one reverse pass per local function and cell, the product
  basis evaluated at every point (the fast engine's tables are skipped for
  tensor spaces). JET A32 (101k product cells, 27 x 27): 16.7 s, all run
  time (15.9 s again with nothing to compile); B8 (Fourier 0..8, 153 x
  153): 51 s.
- Now `_volume_blocks_and_rows_eq` takes `tensor_assembly.
  factorised_blocks_and_rows`: the tangent of the flux at every product
  point (`jacfwd` in the trial jet, known fields at their values, so any
  coefficient of every coordinate and any form), contracted with the
  factors' tables over the factor's points first, then the section's
  (doc_math page 4, section 7). Section tables once per section cell, the
  factor's once per factor cell; factor cells by `lax.map` (a `vmap` held
  n_cb times the tangents), section cells in batches of `POINTS_PER_BATCH /
  (2 + dim)` points. Blocks scaled by the Dirichlet slopes as the fast
  engine does.
- Equal to the general path to 2e-16..6e-16 (structured and unstructured
  section x modes, 2D unstructured x 1D, 1D x 1D, coefficients of all
  coordinates, Dirichlet data: test_tensor_assembly) and 4e-13..8e-13 on
  JET with the helical perturbation eps = 0.1 (phi-dependent K). Times (warm
  / first call with its compile): A32 1.2 / 2.5 s, A16 helical 0.58 / 1.6 s
  (general 6.0 s), B8 helical 1.1 / 2.0 s (general 51 s). Torch: the test
  passes.

## Componentwise forms on a vector element (`_point_flux_body`, 2026-11-14)

- A vector element (spline H(curl) / H(div), Raviart-Thomas, Nedelec: layout
  `"field"`) has ONE equation per test function, the scalar `a(u, phi_i)`. A
  form written componentwise returns a vector: `MassWeakForm` writes `u * v`,
  and its docstring and the physical_models NOTES said the product "contracts
  the components" of a field space. The engine sliced the form's output to the
  space's `n_eq = 1` entry, so it kept `u_0 v_0` and dropped the other
  components without a word: on a spline H(curl) patch the mass block of the
  second component was exactly zero (found by the spline auxiliary space work,
  the Kronecker mass inverse did not invert it).
- Fix at the root: on a single-space vector element, an output of `size`
  entries (the field's components) is summed (`u * v -> u . v`); any other
  length raises with "write it as a scalar (u.dot(v))". Vector Lagrange spaces
  (layout `"nodal"`, one equation per component) are untouched; RT and Nedelec
  share the path and get the same contraction. Test:
  `test_vector_element_mass.py` (spline H(curl) and H(div), `u * v` equals
  `u . v` to 1e-13).
- Not covered: the general assembly (spaces without a fast layout:
  post-processed or several-field vector elements) was not audited for the
  same slicing.

## Eager `_point_flux_body` compiles: where they come from (2026-11-17)

Full-suite profile (2026-11-16): 1844 single-operation programs (28 s of
compilation) at the `jacrev` of `_point_flux_body`. Stacks: an EAGER
`solve_pure_batch` (ROM `snapshots`, `rom/problem.py`, test_spline_hodge,
test_block_schur_spaces) vmaps the Newton forward without a `jit`, and the
mono-space scheme's residual is not jitted (`_JIT_ASSEMBLY = False`, kept for
the `JetOrderError` fallback), so every operation of the flux probe compiles
alone. `solve_pure_batch` documents "call it inside a `scimba.jit`"; the fix
belongs to its eager callers (or to an eager-path `jit` there), which must
then check the jet-order fallback still triggers. Not done in the test-speed
round 3.

## Audit issues of the assembly engines, checked (2026-11-18)

From `notes/assembly_engines_audit.md`; tests in
`tests/test_jax/linear_approximation/test_assembly_engine_issues.py`.

- Zero pattern of D keyed by the points (`_unfolded_patterns`). The
  "independent of the mesh" premise of "Zero pattern of D: probe thresholds"
  is false for a coefficient of `x` that vanishes on a whole mesh: `_perturbed`
  defeats zeros from leaf values only. Measured: a reaction `where(x0 > 1, 5,
  0)` probed on `[0, 1]^2`, then the same model on `[1, 2] x [0, 1]` got the
  first mesh's pattern by the structure key AND by the program key (the
  points are an input of the traced program): blocks off by 0.17, residual
  right. Both keys now carry a SHA-1 of the probe points (the residual of a
  key without them is what the sum-factorisation plans refused, "One
  sum-factorisation plan per group of patches"). Cost: hashing 0.15 MB 0.15 ms,
  4 MB 2 ms, 50 MB (3D Q3 at 32^3) 24 ms; and a mesh of other points probes
  again (a multigrid's levels above `PROBE_FLOPS` each pay one probe, 0.3-1 s,
  where they shared the first one). Fresh lambdas on one mesh still share one
  probe by the program key. A plan built in a trace (`_prepare_in_trace`,
  traced points) reads the union of the patterns probed concretely for its
  structure: a superset of every mesh seen; a traced mesh whose values no
  concrete preparation saw could still miss a term (as before).
- `tensor_assembly` falls back on a `JetOrderError`: its rows read jets of
  order 1, and a form reading `u.laplacian` on a section x Fourier space
  raised `SecondDerivativeError` from both scheme hooks. The hooks now catch
  it and go on to the next path (sum factorisation, then the fast engine,
  whose plan was never built for a tensor space: the general path). Equal to
  the general path to 0.0 (it IS the general path).
- The `_sumfact_plan = None` in the hooks, on the traced copy: not a bug.
  `plan_for` reads the form's order (`_form_order`), so a prepared scheme's
  plan never meets a `JetOrderError` at assembly: a fresh scheme with a
  second-derivative form gets an order-2 plan. It is reached only by a copy
  of a prepared scheme given a form of higher order (`copy.copy` then
  `.pde = ...`; the library's copies keep the forms: `hierarchy.py` checks
  them, time stages share the template's). Then each new trace tries the
  stale plan, falls back at trace time only (no program compiled for the
  failed attempt), and the residual is the general one; the concrete
  scheme keeps the plan, which is right for the scheme it was built on. Kept
  as a regression test of that branch.

## `N_s` in forward mode when the test jet is short (`_point_flux_body`, 2026-11-28)

- Profile of the 2D Euler DG example (Q1 "vec" Taylor basis, 4 components,
  HLLC, SSPRK3; XLA CPU trace of the compiled loop): the volume rows were
  ~21 ms of a 55 ms step at 128^2 cells, mostly the reverse program of
  `jacrev(integrand)` (transposes, pads and `add_any` of the test jet
  replicated on the 4 components, `(c, q, 4, 12)` intermediates).
- `N_s` is `(n_eq, n_b)`. For a nodal DG system `n_b = 1 + dim` (one scalar
  test jet on every component) and `n_eq` is the number of components: forward
  mode (`n_b` tangents) when `n_b <= n_eq`, reverse mode otherwise. A scalar
  equation (Poisson, `n_eq = 1`) and a `field` element (one output) keep
  `jacrev`, unchanged. Torch keeps `jacrev` (a jvp is two vjps there).
- Measured (ms per SSPRK3 step, limiter on): 7.5 -> 5.2 at 48^2, 54.6 -> 35.4 at
  128^2; final state equal to the printed digits (sum of squares). Compiled
  programs 105 -> 123 (48^2) and 149 -> 154 (128^2): small eager set-up
  programs of the table and mesh preparation (`_full_tables`, mesh index
  arrays) that were already there and read the jvp's extra operations; their
  number does not grow with the mesh. Compile time of the first solve went
  down (~5.0 -> ~3.2 s at 128^2). Test: `test_a_system_volume_matches_the_general_path`
  (`test_fast_assembly_dg.py`).

## Tried for DG systems: interior faces by jets (2026-11-28, not kept)

- The fast face path (`_fast_face_rows_and_blocks`) reads scalar bases only;
  a "vec" system goes through the general face path (a `jacfwd` over the
  `2 nb` test coefficients, basis re-evaluated at every face point, every
  stage), ~30 ms of a 55 ms Euler step at 128^2. Extended to one "vec" space
  (component 0's trace tables, checked equal on the other components;
  N `(o, 1 + dim)` per side by one `jacfwd` over both test jets): equal to
  the general path to 1e-16, but no faster (54.2 against 54.6 ms per step at
  128^2, 7.8 against 7.5 at 48^2) and 29 more compiled programs. As an
  einsum `fqai,fiv->fqva` XLA:CPU ran one tiny matrix product per face
  (5 ms a call, 32k faces); as a broadcast product the `(f, q, o, a, k)`
  intermediate is written to memory. The work per face point (HLLC plus the
  tangents) dominates either way. With artificial viscosity (a `SumFlux` of
  HLLC and SIPG) it gains: explosion example Q1 160^2, 102 -> 87 ms per step
  (64^2: 14.8 -> 11.7), compiled programs 253 -> 307. Reverted for the mixed
  balance (slower without viscosity, more programs); worth taking up with the
  SIPG term written for a vector system. Writing SIPG's small contractions
  (`A @ grad`, `x @ n`) as broadcast products instead made it slower
  (87 -> 102 ms): XLA:CPU's dot was the better of the two there.
