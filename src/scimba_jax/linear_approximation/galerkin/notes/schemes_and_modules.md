# galerkin: One scheme per method and the module-by-module notes

Themed part of the design notes of this folder (index: `../NOTES.md`). Sections are verbatim, in chronological order.

## One scheme per method (2026-10-03)

- `EllipticFEscheme` / `EllipticDGscheme` are the multi-space schemes; the
  one-space case is a thin subclass `...MonoSpace` that keeps the single-array
  API (DOFs `(n, width)`, blocks `(E, k, o, k, o)` in FE, `(cells, couplings)`
  in DG) with `SINGLE_SPACE_API = True`, `_JIT_ASSEMBLY = False`. Before, four
  schemes rewrote the same ~35 methods. Commits b579dffa (FE), cdd5894b (DG),
  6d1f3eae (rename).
- `EllipticFEscheme(pde, variables)` with a single variable returns the
  `MonoSpace` scheme (`__new__`); a list gives the general one.
- `scheme_api.py`: `is_multi_space(scheme)` (never
  `hasattr(scheme, "variables_list")`), `OneSpaceAccess`,
  `one_array_dispatch` (block-structure methods accept the one-array layout,
  the core stays as `.core`), `as_mono_space()` (patch containers convert
  their patches at build).
- Checked by a snapshot of every entry point before/after
  (`notes/runs/static_space_2026-10-02/fe_merge_snapshot.py`,
  `dg_merge_snapshot.py`): 1 015 and 1 353 entries to 3.5e-15. Performance
  equal or better everywhere (DG Stokes example 62.6 -> 55.8 s).

### Traps found during the merge
- Inside `jit` the fast engine's `JetOrderError` fallback no longer fires
  (gradient through the Helmholtz solve broke with `SecondDerivativeError`):
  the one-space residual stays unjitted (`_JIT_ASSEMBLY = False`).
- Restricting the Dirichlet slope to boundary cells created a full copy of
  the blocks (+7-15 % on multi-space blocks); reverted, end-to-end invisible.
- DG: a cross-space ghost term `(1 - mask) u_t` costs AD even when it is
  zero; the mask is dropped when one condition covers the whole batch.
- DG: per-space `ParamFunction` derivatives at faces cost 12 % of the
  tracing; bases are read directly, the `ParamFunction` path is kept for
  post-processed spaces.
- XLA gaps between the two paths came from thread scheduling (folded
  constants), not from the code.

## nonlocal_boundary.py

### The operator
- A `NonlocalBoundaryWeakForm` couples every point of its boundary `G` to
  every other: `1/2 int_G int_G (u(x) - u(y)) k(x, y) (v(x) - v(y)) dx dy`.
  On the `Q` quadrature points of `G`'s faces (weights `w`), the pairs
  `x != y` give `v_q^T L u_q` with `A = W K_sym W`, `L = diag(A 1) - A`: a
  graph Laplacian, symmetric, `L 1 = 0` exactly (the form is blind to
  constants), positive semidefinite when `k >= 0`. The trace `T` maps the
  DOFs of the cell behind each face to its quadrature points, so this part is
  `T^T L T` on the DOFs: dense on the boundary DOFs, zero elsewhere.
- The pairs `x = y` are `0 * inf` in the formula, but the integrand has a
  limit there, `(d_t u)(d_t v) c(x)` with `c = lim |x - y|^2 k`. When the
  condition gives `c` (`kernel_diagonal`, 2D), they contribute `D^T d D` with
  `D` the tangential derivative of the trace and `d_q = w_q^2 c(x_q) / 2`, a
  face-local term. Dropping it (the MFEM solver's choice) is first-order
  accurate; with it, the free-boundary Grad-Shafranov oracle recovers the
  interior's order. `_kernel_laplacian` zeroes the kernel's diagonal with a
  `where`, which also discards whatever the kernel returned there.
- The tangent used for `D` is `(-n_1, n_0)`, a unit tangent in 2D only; it
  is read only there.

### Storage
- Stored as `T`, `L`, `D` and `d` rather than the assembled matrix: a product
  costs `Q^2 + 4 Q m` against `(F m)^2` (`F` faces, `m` basis functions alive
  on a face, `Q = F nq`), nine times less on Q2.
- All are built once, at the scheme's construction: the kernel is data, and
  so is the geometry of `G`, as the Dirichlet node positions already are.
- `rows` is `numpy` (topology), hence `aux_data`.
- Only the basis functions alive on a face are kept: a Lagrange function of
  a node off the face vanishes on it, and so does its tangential derivative.
  That is `(order + 1)` of `(order + 1)^2` on a quad, a factor 9 on the COO of
  Q2.
- `apply` is gathers, small `einsum` and a scatter-add: a Krylov method can
  transpose a scatter-add, a scatter-set it cannot.
- `coo` has `(F m)^2` entries per component, duplicates included (a node
  shared by two faces appears twice). It is only for the consumers that need
  entries (a Jacobi diagonal, a CSR export), never for a product.
- `_face_quadrature_and_trace` is one `jit` for the whole set: run eagerly,
  JAX would compile it op by op.
- Only nodal Lagrange-type spaces without post-processing are accepted
  (`NotImplementedError` otherwise): the kernel acts on the trace of the
  unknown itself.

## jet_probe.py

### Principle
- The fast Galerkin path reads the existing weak forms; it does not ask for
  the physics in another format. At a quadrature point `x_q` it hands
  `bilinear_form` a trial and a test function that only know their value and
  first derivative there (their jet). The integrand is linear in the test
  jet, so its derivative with respect to that jet is the pointwise flux
  `N(x_q, jet_u)` (the coefficients of `v` and of `grad v`); its derivative
  with respect to the trial jet is the pointwise tangent `D_q`. The basis
  never enters: it is applied afterwards, through tables of basis values at
  the quadrature points.
- An order-2 probe also carries the Hessian at `x_q`: what a form reading a
  Laplacian needs, or a post-processed unknown whose operator differentiates
  (`B = grad(psi) x e_phi`, whose gradient is a Hessian of `psi`).

### `custom_jvp` rather than the affine function
- The probe is a `jax.custom_jvp` whose value is `value` and whose derivative
  is `slope`, rather than the affine function `value + slope @ (y - x_q)`.
  Both give the same numbers at `x_q`, but autodiff through the affine
  function leaves `y - x_q` terms that XLA does not fold. Measured on
  Navier-Stokes 3D (Taylor-Hood): the pointwise part 3x slower than a
  hand-written flux, and three zero blocks of `D_q` reported as non-zero.
  With the custom rule: 1.5x, and exactly the zero blocks of the hand-written
  flux (notes/static_space_plan.md, section 14).
- In `_jet_probe_jvp` the term `dslope @ (y - x_q)` (and in `_slope2_jvp` the
  term `hess @ (y - x_q)`) is zero at the point and dropped on purpose: it is
  what keeps the structure of `D` exact.
- `affine_probe` / `quadratic_probe` are the plain-autodiff references:
  equal to the jet probes at `x_q`, correct everywhere else too, slower and
  blind to the structure of `D_q`.

### Two limits, both enforced rather than assumed
- A derivative beyond the jet's order raises `JetOrderError`
  (`SecondDerivativeError` on an order-1 probe, `ThirdDerivativeError` on an
  order-2 one): the jet cannot give it, and returning zero would be silently
  wrong. The fast assembly then takes the next order, or the general path.
- The probe is only valid at `x_q`: its value ignores `y`. A form that
  evaluates the unknown at another point gets `value`. `affine_probe` is the
  reference a caller compares against once to rule that out.

### `probe_param_function`
- The type follows the space as `as_param_function` decides it for the
  general path: a `"field"` space gives a `ParamFieldFunction` (it has a
  divergence and a curl), a `"scalar"` one a `ParamScalarFunction`, any other
  a `ParamVecFunction` of `basis.out_dim` components.
- With `post_processing = (op, accessor)`, the probe is `op` applied to the
  expansion's jet, exactly as the general path applies it to the expansion
  (the accessor reaches the operator, and its fields, through the live
  pytree), as in `EllipticFEscheme.local_variables`: the operator receives
  the expansion as a scalar ParamFunction of x.
- `freeze("dofsl")` (a Picard coefficient: the unknown's value, no derivative
  with respect to its DOFs) stops the gradient on the jet, as the general
  path stops it on the DOFs.

## projection.py

### Pattern and application, split
- Every transfer of the package is local by cell (`local_prolongation`), so
  the coarse blocks of a level are the fine ones sandwiched by small matrices
  and summed into the parents: no coarse assembly, no trace of it. The split
  in two halves is what makes the projectors usable inside a jitted Newton
  step:
  - the pattern (which fine coupling lands in which coarse block, which face
    belongs to which parent) is topology, read off concrete fine blocks once,
    at construction, and kept static (hashable index arrays);
  - the application is a few `einsum` and scatter-adds on traced values, so a
    projector called on traced fine blocks (`MG.relinearise` inside
    `_newton_step`) traces fine.
- A projector is a pytree: its prolongations are children, its pattern is
  `aux_data`, and a hierarchy carries one per pair of levels.

### Traps
- `_static` wraps at call time rather than at construction: a projector's
  pattern sits in its `aux_data`, and the pytree round trip a jit argument
  goes through unwraps `_HashableArray` back to bare numpy
  (`_wrap_static_arrays` does the wrapping on the way out). Wrapping at call
  time accepts both.
- `DGPairProjector.across` (the coarse couplings' index arrays) is topology,
  so numpy in the `aux_data`, like `pattern` and `parent` next to it and like
  the fine couplings (`face_neighbors_numpy` in `element_matrices`). As `jnp`
  children they came back as tracers inside a jit, and a coarse level rebuilt
  in a Newton step could not give its triplets: its smoother probed the
  operator instead.

### Strongly imposed rows (`CellProjector`)
- Two readings of the strongly imposed rows (see
  `EllipticFEscheme.galerkin_blocks`): a nodal space keeps the plain
  projection and lets the coarse scheme re-impose; a vector element projects
  the blended fine rows whole (`local_scale`/`local_weight` set). The blended
  rows are `(1 - s) K`; `local_weight` is `s` divided by the number of cells
  sharing the DOF, so its identity row is counted once.
- `ContainerProjector`: the face groups hold the two sides' gathered
  prolongations and the coarse face addressing, all computed once;
  `coarse_zeros` is the linearisation point the coarse container's affine
  glue is differentiated at.

## galerkin.py

### Why a shared base
- The four elliptic schemes had independently re-implemented the same four
  things: the `solve` entry point, and the three `lru_cache`-d factories that
  wrap their residual / Jacobian / JVP into functions with a stable identity
  (so jit caches keyed on function identity hit instead of recompiling). Only
  three small details differed between them, and those are the hooks
  (`_initial_dofs`, `_store_dofs`, optionally `_JIT_ASSEMBLY`). The boundary
  conditions come from the model the scheme holds, never from an argument.
- The DOFs are an opaque flat vector here: no assumption that a DOF sits on a
  node, no knowledge of connectivity, basis or mesh. Deliberate: it lets
  non-nodal elements (Raviart-Thomas, Nedelec, whose DOFs live on faces/edges
  and carry an orientation sign) and geometric multigrid (a hierarchy of
  resolutions over the same geometry) drop in without touching this layer.
- Every Galerkin scheme is built around one physical model, whatever it
  discretizes it with, so `pde` lives on the base class rather than being
  re-assigned in each subclass.
- The factories are cached per class so every `solve()` gets back the same
  function object and jit caches keyed on function identity (e.g.
  `_newton_step`'s static args) hit instead of recompiling. Nothing is closed
  over (the scheme, and with it the boundary conditions, arrives as an
  argument), so the class is the whole key, and a subclass reuses this solve
  with its own assembly.
- `_JIT_ASSEMBLY`: multi-space schemes jit the residual, mono-space ones do
  not; keep each class's choice, it is a compile-time/run-time trade-off that
  was tuned per scheme.

### `resolve_block_chunk`
- A scheme without `BLOCK_COLUMNS` keeps its plain `BLOCK_CHUNK`: the DG
  schemes were left as they were, the rule being measured on CG-FEM only.
  (As of this rewrite, `EllipticDGscheme` also sets `BLOCK_COLUMNS =
  600_000`.)

### `as_param_function`: one function per space
- A multi-space form receives one function per space rather than one
  concatenated vector, so that each unknown keeps its type: a `"field"`
  space arrives as a `ParamFieldFunction` and can be asked for `divergence`
  or `curl`, a `"scalar"` one as a `ParamScalarFunction`. Concatenating first
  would flatten a velocity into anonymous scalars and force the physics to
  rebuild a field before it could say `div u`.
- Mirrors `EllipticFEscheme._as_param_function` for the single-space case;
  the rule is the same one, applied per space.

### `jitted_solve`: jit the whole solve
- Without it every solve retraces, and the cost is not marginal.
  `solve_with_implicit_diff` is a `custom_vjp` around the strategy's forward,
  and nothing on that path calls `jax.jit`, so the Krylov `lax.while_loop` is
  rebuilt and recompiled on every call, including the second one. Measured on
  a Cartesian DG-SIPG Q2 at 14 400 DOFs, the same 810 iterations either way:
  eager first 14.25 s, then 3.20 / 3.16 s; jitted first 1.90 s, then
  0.91 / 0.92 s. A benchmark that warms up and then times a second call still
  measures 3.4x the arithmetic, and a first solve pays 7.5x.
- Memoised on the functions rather than on the class, because that is what
  determines the graph: `Galerkin._make_assembly_fn` and friends are cached
  per class, so they are stable objects and make a sound key, while a
  subclass that supplies its own gets its own entry.
- The preconditioner goes in as an argument whenever it is a pytree.
  Captured, everything it holds becomes a compile-time constant of the solve:
  a multigrid's blocks on every level, its transfers, its smoother states,
  its coarse factors, a coloured Jacobi's diagonal and the blocks it hands
  over. That is what made the compile column of the geometry benchmark grow
  with the mesh for a graph that does not (0.57 s at 36 864 DOFs, 0.97 s at
  97 344 on the same 4-level cycle), and it is the trap `Level` and
  `SmootherState` were made pytrees to avoid. So the solver is memoised
  without its preconditioner, and the preconditioner is passed at call time:
  two multigrids of the same structure (one relinearised, one rebuilt on the
  same geometry) share the executable. A preconditioner that is not a pytree
  is captured as before.

### `Factorisation`: LU kept by the caller
- What a time loop wants: the operator does not change from one step to the
  next, so the assembly and the factorisation are setup (paid once) and each
  step costs one triangular solve. Measured on a DG-SIPG Q2 patched disk, at
  2 205 DOFs: 0.70 s to assemble, 0.11 s to factorise, 8.65 ms per
  back-solve. `factorise` is the expensive half of a direct solve, separated
  so a caller solving the same operator repeatedly (every step of a time
  loop, every cycle of a multigrid at its coarse level) pays it once.
  `dofsl_init` is irrelevant for a linear problem and the whole point for a
  nonlinear one.
- Held by the caller and handed back, rather than cached anywhere:
  - on the scheme it would be an ordinary attribute, so `ScimbaPytree` would
    classify it and it would land in the pytree (arrays in the `aux_data`, or
    a second copy of the operator among the children);
  - on the solver it would break `solve_with_implicit_diff`, a `custom_vjp`
    whose strategy sits in `nondiff_argnums` and must therefore be hashable,
    which a pair of arrays is not;
  - in a module-level cache keyed on the scheme's shape it would be silently
    stale the moment a coefficient or a mapping moved: the caller is the only
    one who knows whether the operator still is the operator.
- `dofsl` is kept so a caller can check what the factorisation belongs to.
  `solve(transpose=True)` is the adjoint, free from the same factors.
- Dense, because that is what `_jacobian_scheme` builds. Usable at the size
  of a coarse multigrid level (a few thousand unknowns) and not beyond: the
  matrix is 46 MB at 2 400 DOFs, 800 MB at 10 000 and 20 GB at 50 000, and the
  back-substitution grows like `n^2` (8.65 ms at 2 205 DOFs extrapolates to
  seconds at 50 000). Reaching that size needs a sparse assembly and a sparse
  factorisation, neither of which exists here.
- `_make_back_solve_fn` is memoised on the class rather than built per call:
  `jax.jit` returns a new wrapper with an empty cache, so defining it inside
  the caller retraces the residual on every solve, which turns the one
  operation that should cost a millisecond into seconds.

### `check_same_refinement`
- A multi-space scheme integrates every equation cell by cell and reads every
  other variable in that cell, through its own basis and connectivity: the
  bases may differ (order, family, continuity, `out_dim`; Taylor-Hood is the
  canonical case), the cells may not. Reading a variable on another
  refinement would mean locating each quadrature point on the other mesh, a
  geometric coupling. It was supported and removed (2026-09-11): a linear
  saving in DOFs against a quadrature that no longer integrates the cross
  terms exactly, a Jacobian without element blocks, and transfers for
  everything downstream. (fem/NOTES.md already records the removal date.)

### `blocks_and_rows`
- `fn(*thetas)` returns one array of rows or a tuple of them; the pullback
  along every unit cotangent of an output is that output's Jacobian with
  respect to every input, and the primal comes with it: that is what lets a
  residual be read off the same trace as its blocks.
- `_chunked_map`: the peak-memory measurement is in fem/NOTES.md (chunking).

### The model and who owns it
- When a container owns the model (a block-structured domain: one model for
  N patches), each patch keeps it usable but must not expose its leaves:
  flattened once per patch, N identical parameter blocks make the natural
  gradient's Gram exactly singular (a `nan` at the first step in DG, a shape
  error "(337, 337), (2022, 2022)" in FEM). The owner says so by setting
  `pde_owned_by_parent`, and the model is then held in a `StaticRef` (out of
  the pytree, compared by value). Written where the value is stored, rather
  than re-decided by each class's flatten.
- A scheme with `SUPPORTS_NONLOCAL_BOUNDARY = False` would still integrate
  the local part of a `NonlocalBoundaryWeakForm` face by face, like any
  boundary form, and silently solve another problem, so the model is refused
  instead (only `EllipticFEscheme` assembles it).
- A boundary weak form needs `dim` to lift its data into ParamFunctions, but
  asking the user for it would be asking twice: the model already states it.
  Filled in once at construction for every condition that left it out.

### `_make_element_matrices_fn`
- The class's `element_matrices` wrapped in one `jit` and memoised per class,
  so that a multigrid level can assemble its blocks eagerly at setup without
  the op-by-op compilation eager JAX pays, and so that two levels of the same
  class share the executable.
- The jit is for the setup only. Called inside a trace (a multigrid level
  relinearised in a Newton step) it gains nothing (it is inlined) and costs
  the topology: every output of a nested jit is a tracer, including the numpy
  index arrays of a DG block's face couplings, which `coo_from_blocks` then
  cannot read, and the smoother probes the operator instead. Hence the
  tracer check that bypasses it.

### `_linearize_scheme`: one trace
- A linear solve needs residual and JVP at the same point; asking for them
  separately (`assembly_fn` then `jvp_fn`) traces the residual twice, because
  a JVP re-traces the function it differentiates. `jax.linearize` traces it
  once and splits the graph. On a scheme whose residual traces in a second
  the difference is invisible; on a multi-patch container one trace is
  seconds.
- Override it, do not work around it: a scheme whose own
  `_jacobian_vector_product` beats the generic route returns
  `(cls._assembly_scheme_pure(sp, d), lambda v: cls._jacobian_vector_product(sp, d, v))`,
  two traces again by the scheme's choice. Measured on the mono-domain
  reference the two routes cost the same to within noise (0.37 / 4.10 /
  14.68 ms against 0.37 / 4.17 / 15.20 at 576 / 9 216 / 65 536 DOFs), which is
  why the default is the cheaper-to-trace one.
- It holds the linearisation point's intermediates alive for as long as the
  operator lives, where a JVP recomputes them: memory for a trace.

### `solve_pure`
- `solve` is `solve_pure` followed by `_store_dofs`, a Python mutation of
  `variables`, which made `solve` untraceable and forced the batched examples
  to reach for the class's private building blocks. With nothing written, a
  scheme whose source is a pytree (a `ScimbaPytree` holding the parameters of
  `f` as leaves) can be built inside a `jax.vmap` and solved for a batch of
  sources in one program. Measured on the shifted-Laplacian Helmholtz at
  `k = 100` (51 842 DOFs, the multigrid closed over and shared): four sources
  in 6.7 s against 5.9 s for one, results equal to 5e-9. Mesh and variables
  are built outside the `vmap` (their construction is numpy bookkeeping);
  only the model is rebuilt inside.
- `adjoint_init`: under `jax.grad` its cotangent is the new adjoint, the warm
  start of the next evaluation (see `solvers.base.solve_with_implicit_diff`).
- A callable `dofsl_init` is refused: it is what the old signature put in
  that position (the boundary condition), which now lives in the model.

### `solve_pure_batch`
- `build(shared, item)` makes the scheme of one item (every shot of a
  survey, every load case of a structure) from what the batch shares (a
  medium, a coefficient, a network) and what one item owns (a source
  position, a load), `items` stacked on a leading axis:

      def build(slowness, centre):
          scheme = copy.copy(template)
          scheme.pde = make_model(slowness, omega, centre)
          return scheme

      dofs, report = EllipticFEscheme.solve_pure_batch(
          build, slowness, centres, u_prev, solver=solver,
          adjoint_init=lam_prev)

- DOFs, reports and gradient are those of `jax.vmap(solve_pure)` over the
  items (a test checks it). What differs is the backward pass: one pullback
  of `sum_b lam_b^T F_b` through `shared`, instead of one per item before the
  batch is summed (see `solvers.base.solve_batch_with_implicit_diff`, and the
  measurement there: 2.05 s of a 3.6 s FWI gradient, 63 solves).
- The split is the caller's to make, and the gain rests on it: whatever is in
  `items` is batched, whatever is in `shared` is read by every item as one
  value. `AbstractPhysicalWeakModel.create_batch` would stack the network
  once per item, a batch of copies pulled back as many times.
- Not jitted here, unlike `solve_pure`: `build` is typically a closure, and a
  jit keyed on a fresh closure recompiles at every call. Call it from inside
  the caller's `jax.jit`, where it is traced once.
- `grouped=True`: `build` receives `(group, member)`; see
  `solve_batch_with_implicit_diff`.
- `operator_source="preconditioner"` is refused: it reads one linearisation
  point, and a batch has one per item.

### `solve`
- Dispatches on `type(scheme_pytree)`, so a subclass gets this solve driving
  its own assembly, Jacobian and JVP.
- `matrix_free=True` (Newton-Krylov, shorthand for
  `solver=NewtonKrylov(...)`) is the default because the assembled path
  builds a dense `(n_dof, n_dof)` matrix: `jacrev` differentiates each cell's
  rows with respect to the whole DOF vector, so the element's block sparsity
  is never exploited. Measured on a Laplacian, direct against matrix-free:
  3.05 s / 0.39 s at 289 DOFs, 3.72 s / 0.47 s at 4225, 24.04 s / 0.67 s at
  16641, where the matrix alone would be 2.2 GB. No size was found where
  assembling wins. `matrix_free=False` is kept as the reference of the
  equivalence tests. Making that path sparse (block-local jacrev, a sparse
  container, a solver that accepts one) is a project of its own.
- `return_report` is off by default because the common caller (the loss of a
  learned scheme) wants the scheme and nothing else.
- The iteration stops as soon as `||F|| <= tol`, so `max_iter` is a cap: a
  linear problem costs one step whatever it is set to.

## __init__.py
- `galerkin.py` holds what every stationary Galerkin scheme shares (per-cell
  residual/Jacobian/JVP plumbing and the `solve` template); the
  time-discrete module holds what every time-dependent one shares
  (Runge-Kutta stage/outer-loop bookkeeping on top of a stationary scheme);
  `fem` and `dg` only add what differs between the two methods (local terms,
  how local contributions are gathered/scattered, how one RK stage's
  stationary problem is built and solved). The old module docstring also
  named a `solve` module for the Newton-Raphson solvers (which used to live
  under `dg/` even though FEM imported it from there); it no longer exists in
  `galerkin/`.

## block_structured_scheme.py

### Why FEM and DG share one container
- The container ("read space as patch" in the multi-patch plan) keeps one
  ordinary scheme per patch (own mesh, basis, DOF block), assembling its volume
  terms, interior faces and physical boundary faces as it would alone. It adds
  two things: patch models carry boundary conditions only on the sides that
  really are boundary (`physical_boundary_sides`), so an interface is never
  mistaken for one; and the interface term from `interface_flux_rows`,
  scattered into the two patches it touches.
- Nitsche for a continuous element is the interior-penalty flux written at the
  interface, so a CG patch glued by Nitsche and a DG patch glued by SIPG differ
  in one line: where the rows go (`_scatter`). DG adds them to a per-cell
  block; CG scatters them through the connectivity.
- Testing asymmetry: cutting a DG space into patches does not change the
  discrete problem, so patch DG and single-mesh DG on the union agree to
  round-off (a sharp test that finds bugs). Cutting a continuous space and
  gluing it weakly changes the space, so FEM only gets convergence rates. Both
  are needed: the DG test finds bugs, the FEM one checks the intended problem
  is solved.

### Grouping key: patches by treedef, stacked, vmapped (plan step 3)
- The first version looped in Python over patches and interface faces; the
  traced graph grew with the number of faces. O-grid disk, one cell per patch,
  Q1 (twenty DOFs): solve 68 s, and doubling the refinement doubled it again
  while the unknowns barely moved.
- Fix: group patches by pytree treedef, stack each group, `vmap`. A face then
  names its two sides by an index into a stacked scheme (a gather under
  `vmap`), which a pair of Python scheme objects cannot be. Grouping patches
  and batching faces are one change. `lax.switch` was the alternative: under
  `vmap` it becomes `select_n` and executes every branch for every face.
- The key is `jax.tree_util.tree_structure` of the scheme (plus leaf shapes).
  It already contains the identity of every callable (weak form, flux,
  `local_basis`): a Taylor patch and a Lagrange patch of the same order fall
  into two groups with nothing written for it, and two patches JAX would
  retrace never share a group.
- Leaf shapes join the key because stacking needs equal shapes and the
  treedef does not carry them: same basis, different refinements share a
  traced signature but no array shape (a future version could pad them).
- Caller contract: callables and the model sit in the `aux_data`, so they must
  be the same objects between patches meant to group. A `lambda` rebuilt per
  patch gives each patch its own treedef and batching silently does not
  happen. On the disk there are 2 groups: the straight centre patch and the
  four curved petals (plan's O3: the mapping genus splits groups, intended).
  The removed docstring pointed to a `groups` attribute for this check; the
  attribute that exists is `group_members`.
- Measured on that disk, one cell per patch, Q1 (twenty unknowns): solve
  68 s -> 5.4 s, trace construction 9.9 s -> 4.0 s. The sharp DG test (which
  also pays for a single-mesh reference) went from 86 / 179 / 199 s over its
  three sizes to 27.5 / 29.7 / 33.1 s: 2.3x across the row before, 1.2x
  after, because two groups stay two groups.
- The face-group pair count is bounded by the square of the group count, so
  it does not grow with the mesh.
- `_build_groups` returns patch indices, and `_group` rebuilds the stack from
  `schemes` inside the trace (where stacking is free). Groups holding stacked
  pytrees would hold JAX arrays: static, they break `aux_data` hashing; as
  children, they duplicate every leaf of `schemes` and the copies drift apart
  under a transformation (the Helmholtz DG bug, a flatten listing the same
  object twice, seen from the other end). Integer membership is static
  without argument.
- `_group`'s `example` answers the static questions (`order`, `out_dim`,
  connectivity), equal across a group because they live in the `aux_data` the
  key is taken on.

### Cost of the container (2026-08-09, CPU M3, Q2, DG-SIPG, same flux, unpreconditioned CG)
- Wall clock cannot answer this (small problems are all compilation); the
  measure is one matrix-free product per unknown, read against two references:
  mono-patch Cartesian 9 216 DOFs 0.45 us/DOF (etalon); one mesh holding
  exactly the patches' cells 1.47 us/DOF (x3.3); this container, five patches,
  same cells 2.52 us/DOF (x1.7 on top).
- The x3.3 is geometry: a curved patch has no Cartesian fast path, evaluates a
  degree-6 map, needs Nanson on its faces and reaches its basis through the
  logical route. The container's own x1.7 shrinks with size (x1.9 at 180
  DOFs, x1.65 at 720, x1.71 at 2 880).
- The Krylov count is identical between the last two rows (164 / 389 / 783
  over three refinements): cutting into patches does not change the operator,
  hence not its conditioning. A count that grew would mean the interface term
  differs from the interior one.
- Two fixed costs, flat in the refinement: ~4 s of Python (macro mesh,
  interface pairing, grouping) and ~11 s of tracing, against ~2.5 s for the
  single mesh. They follow the number of distinct signatures (two patch
  groups, two face groups on this disk), as the plan asked, but nothing
  amortises them: at 180 DOFs they are the run.
- Refuted: routing the operator through
  `EllipticDGscheme._jacobian_vector_product` (local jvp then vmap) instead of
  `jax.jvp` through the whole assembly. Same cost within noise on the
  mono-patch reference: 0.37 / 4.10 / 14.68 ms against 0.37 / 4.17 / 15.20 ms
  at 576 / 9 216 / 65 536 DOFs. The generic route is free.

### The model: `pde` property and `shared_pde`
- `Galerkin` expects `pde`. Storing `self.pde = schemes[0].pde` is a trap
  both ways: as a pytree child it duplicates an object
  `EllipticDGscheme.tree_flatten` already lists, so a transformation replaces
  the two copies' leaves independently and they drift apart (the Helmholtz DG
  bug from the other end); as `static()` it freezes the model, wrong as soon
  as a coefficient is learned (arrays in the `aux_data` are frozen at best, a
  forbidden tracer at worst). A property is outside `vars(self)`, so the
  pytree never sees it and the gradient reaches the model one way.
- The property must read `shared_pde` first. Once the container owns the
  model, `schemes[i].pde` is the copy parked in the patch's `aux_data`, frozen
  at build time; training updates the container's copy. Reading the patch
  after a solve returned the initial coefficient with no error: on the disk
  `L2(c) = 0.582` for a coefficient actually learned to `0.069`. Measured
  2026-08-14, both containers, identical to four digits across a 4x mesh
  refinement, which is what gave it away.
- `Galerkin.__init__` is not called: it only stores `pde` and fills each
  boundary condition's `dim`, which every patch did at build.
- One model for the container when the patches share it: a pytree flattens a
  shared object once per holder. Five patches: a 337-weight coefficient
  reaches the optimiser as 5 x 337 = 1685 parameters that merely start equal,
  the natural-gradient Gram gets five identical blocks (an exact null space of
  dimension 4 x 337), Cholesky returns `nan` on the first step. Measured:
  containers `nan` at epoch 0 where the same problem on one mesh converges.
  The container holds the model once, the patches drop it, `_group` hands it
  back inside the trace.
- `_group` sets the traced model (the one JAX carries) on the representative;
  it is the single place patches come out of (volume, interface rows,
  finalisation). The model is not broadcast along the patch axis: `_with_pde`
  closes over it at each call site, so it broadcasts for free. Repeating it
  works only if the representative and the stack are both repeated; the
  mismatch otherwise surfaces far away as `dot_general ... (2,) and (16,)`.
- The interface flux must be a separate object from any patch's flux:
  otherwise it sits in the pytree twice and a transformation gives the copies
  separate leaves (raised at construction).

### Construction
- The fast volume plan joins the grouping key, so it must not follow each
  patch's geometry (`FastAssembly.use_stable_plan`); applied on copies so the
  schemes handed in are unchanged.
- Interface traces exist only for a weak gluing. A C0 container
  (`ConformingBlockStructuredFEscheme`) has no face term, and
  `interface_traces` is a jitted computation costing 0.34 s for nothing, plus
  a geometry nothing reads.
- `interface_geometry=False`: a Galerkin coarse level reads the face topology
  (which patch, which cell, to place projected face blocks) and never the
  quadrature. 5-patch disk at 100 000 DOFs, four levels: the three jitted
  geometry kernels cost 0.75 s per level, 3 s of a 9 s setup, three quarters
  of it on levels that assemble nothing. The coarse factory passes it
  (`build_hierarchy_structured`'s `coarse_factory`). See
  `BlockStructuredMesh.interface_traces`.

### Assembly
- `_select` uses `lax.dynamic_index_in_dim` instead of `x[slot]`: a patch
  index is in bounds by construction, and the negative-index and clamping
  arithmetic `x[slot]` traces for a traced index is ~20 equations per leaf:
  624 of the 10 628 of a 5-patch DG block assembly, two `_select` per
  interface face under a vmap (geometry benchmark).
- `_face_weights`: `jnp.stack(per_patch)[slots, cells]` run eagerly compiled
  once per side and per level; one jitted executable instead.
- `_glue_factors`: one jit per patch shape for the three `jvp`. Eager, it was
  three `jax.jvp` per patch per level, each a handful of op-by-op
  compilations: 45 evaluations measured on the 5-patch disk at four levels.
- The interface flux reads the stored expansion `(centre, jac)` per side.
  Without it the flux re-derives it at each of its four basis evaluations (u
  and v, both sides), and that was what remained of the graph after interior
  and boundary faces.
- `_cell_dofs` makes explicit the gather the interface term does through
  `local_variables`, so the face block can be differentiated with respect to
  its result.
- `linearization` is read off the patches so the option is written in one
  place (on the scheme, as for a single domain).

### Blocks, residual and triplets
- `element_matrices` assembles all the quadrature there is: patch element
  matrices and interface face blocks. The lifting the coupling reads
  (`_interface_dofs`) and the re-imposition (`_finalise`) are affine and free
  of quadrature; `_block_apply` applies them as the `jvp` of the functions the
  residual uses, so the operator cannot disagree with the residual.
- `element_matrices_and_residual` (one trace for blocks and residual, via the
  vjp primal). 5-patch disk at 46 080 DOFs: without it a hierarchy level held
  blocks but no residual, so `finest_linearisation` handed nothing over and
  every solve on a container re-traced residual and blocks (`comp` 5-7 s on
  every row of the container tables against 0.3-1 s in mono-domain) and
  re-assembled both per solve (165 ms fixed per solve, half of the `solve`
  column of a 50-iteration multigrid row).
- The default `_patch_element_matrices_and_residual` asks for the two
  separately (two traces); subclasses whose patches do both in one trace
  (`EllipticDGscheme`, `EllipticFEscheme`) override it.
- `galerkin_projector`: each fine face keeps its slots and takes its cells'
  parents, so a coarse interface face appears once per fine face on it, which
  the scatter-add of `_block_apply` and the triplets both accept. The coarse
  container applies its own glue from its own DOFs, as the residual would.
- `coo_from_blocks`: the glue's coefficients come from the same functions
  `_block_apply` differentiates (`jvp` of `_interface_dofs` along ones is a
  face entry's column factor; `jvp` of `_finalise` along `(ones, zeros)` the
  row factor, along `(zeros, ones)` the identity weight), so "constrained" has
  one definition.
- `coo_from_blocks` slices patch blocks eagerly (not `take_slot`): it runs
  under the jit of `_inverse_diagonal`, and a patch's `coo_from_blocks` reads
  its index leaves in Python; a jit boundary would return them as tracers.
- `coo_from_blocks` works per face group. As a Python loop over faces it was
  3 600 small ops in the graph of a 5-patch disk at 11 520 DOFs (four blocks
  a face, three ops a block): 0.6 s eagerly, 0.8 s to compile as one
  function, for index bookkeeping numpy does in a millisecond.

### Solve
- `solve` is the framework's jitted, memoised solve (`jitted_solve`): Krylov,
  preconditioner and nonlinear iteration are the ones every scheme gets.
- Documented divergence: `Galerkin.solve` is a staticmethod taking the pytree;
  the container's is an instance method, so `Container.solve(container, ...)`
  reads as before and `container.solve(...)` works (on a staticmethod it would
  silently pass the first keyword as the scheme).
- `matrix_free` is accepted and ignored so a caller written for an ordinary
  scheme (the approximation spaces) can pass it through.
- A caller printing timings should ask for `return_report`: without the
  Krylov count and final residual, a solve that hit its iteration cap looks
  like one that converged.
- `solve_linear`: the residual is affine, so one matrix-free linear solve is
  exact and a Newton loop would only cost tracing. It is the name examples
  and tests call.
- `_store_dofs` goes through `self.variables.dofsl`, the same assignment an
  ordinary scheme makes: one way of storing a solution.
- `store` exists for a caller holding a vector from elsewhere, so that
  `scheme.variables.evaluate` works patch by patch (error norms, plots).

### `_FaceTrace`
- A plain holder instead of `InterfaceTrace`: inside a `vmap` the fields are
  tracers and the patch indices were already resolved into stacked slots.

### `BlockStructuredVariables`
- A container discretises one domain, so it exposes one `variables`; every
  consumer written against `variables` (approximation spaces, and through them
  `Projector`) takes a container with no special case. A parallel class
  hierarchy ("space, but multi-patch") was tried first and was all special
  cases. Built on access by a property: no state, cannot fall out of step.
- `dofsl` is a view: the container never held the solution, it writes each
  patch's `variables.dofsl` and reads them back.
- Two layouts: stacked when patches agree (same degree, same cell count, the
  case batched into one signature), flat when ragged (centre refined twice as
  fast as its petals, mixed orders). The ragged case used to raise, so every
  reader through `variables` stopped at non-conforming patches although the
  solve handles them (the container's own layout is flat throughout:
  `_initial_dofs`, `split`, `block_sizes`). `local_evaluate_pure` reads
  either; `ndim` is static at trace time.
- The setter exists because `dofsl` is settable on `VariablesDG` and
  `VariablesFE`: a read-only property would be an interface divergence.
- `owner_of`: the round trip is needed because the inverse map does not fail
  outside its patch, it returns a clamped point, so the coordinate test alone
  accepts every patch. Nearest patch by `argmin` of a continuous merit (zero
  for the owner): the earlier `argmax` over booleans returned 0 when no patch
  claimed the point, which happens near the edge since the degree-k discrete
  boundary sits inside the true one. O-grid disk: beyond `r = 0.999` no patch
  claims the point and patch 0's basis was evaluated arbitrarily far away.
  Unnoticed because the test solution `2 - r^2` lies in the Q2 space, so any
  patch extrapolates it exactly (an accident of the manufactured case).
- `local_evaluate_pure` gathers the owner's slice from its stacked group
  (`_select`) instead of a `lax.switch` over patches: under `vmap` a switch
  becomes `select_n` and every branch runs (five evaluations per point for
  five patches). The main caller is the inverse problem, whose natural
  gradient works on the solution at observation points, so no assembly
  measurement could see it. With several groups a switch over groups remains
  (as many as kinds of patch).
- Ragged flat layout: the patches of a group share a block size, so only the
  block start varies inside a group (one dynamic slice).

## time_discrete_galerkin_scheme.py

### Why FEM and DG solve a stage differently
- The stage loop and the outer `lax.scan` are shared with kernel collocation
  and live in `AbstractTimeDiscreteLinearSolver`; `TimeDiscreteGalerkinScheme`
  holds only what is Galerkin-specific (constructor validation, projection of
  the initial condition). How one stage is solved is not shared, even between
  FEM and DG, because the two disagree on what "the spatial operator at one
  stage" is.
- CG-FEM: `a(u, v)` is the whole spatial operator, so a stage is one
  synthesized `AbstractWeakForm` (`mass(u, v) + a_ii dt a(u, v) = ...`), handed
  unmodified to `EllipticFEscheme`'s own Newton solve.
- DG: `EllipticDGscheme` assembles the volume term (from
  `bilinear_form`/`linear_form`) and the face term (from the numerical flux)
  separately, and the flux reads the trial function's raw trace and gradient
  directly, outside `bilinear_form`. A stage is therefore a linear combination
  of whole DG operator evaluations (mass, and each needed spatial operator at
  its own time), rooted by a small hand-written Newton loop instead of
  `EllipticDGscheme.solve`'s `custom_vjp` adjoint.
- The difference is captured by the three hooks of
  `AbstractTimeDiscreteLinearSolver` (`_step_context`, `_stage_data`,
  `_solve_stage`); both call back into the scheme's own assembly, nothing of
  volume/flux/boundary handling is reimplemented.
- IMEX tableaux are rejected: mixing an explicit and an implicit part is a
  different scheme, out of scope.

### Krylov products of a stage: `GalerkinStage.linearize` (2026-10-24)
- Without a linearisation, `NewtonKrylov` applies `GalerkinStage.jvp` at
  every Krylov product: the cell-by-cell JVP of the mass and of the spatial
  DG scheme, the weak form evaluated again each time. Compiled, JAX does it
  in about 0.6 ms a product (SIPG Q1 16 x 16); eager torch re-runs the whole
  evaluation under functorch, about 27 ms.
- `linearize` composes the schemes' own `_linearize_scheme` (DG: the blocks
  of `element_matrices_and_residual`, once per Newton step) into
  `v -> M v + a_ii dt A v`. Heat, SIPG Q1 16 x 16, implicit Euler, 5 steps:
  torch 7.2 s -> 0.26 s, the same states to 12 digits.
- First taken on torch only: it changes the order of the operations of the
  products, and the torch pass was not to change JAX's numbers. The user's
  rule since (performance without loss of generality is taken, differences
  at rounding level accepted) makes it the same on both backends.
  Measured on JAX (one thread, minimum of three alternated rounds, the
  machine loaded), heat SIPG Q1, implicit Euler, 5 steps: 16^2 50.1 ->
  3.7 ms, 32^2 250 -> 18.3 ms, 64^2 1160 -> 132 ms; first call 2.4 -> 2.3 s,
  1.9 -> 1.6 s, 3.1 -> 2.0 s; peak memory at 64^2 809 -> 818 MB. The same
  Newton (1) and Krylov counts at every step (43, 40, 38, 37, 36 at 16^2;
  158, 148, 139, 132, 127 at 64^2), residuals equal to about 7 digits at
  1e-14, the final state equal to 12 digits. The FE time loops do not go
  through `GalerkinStage` (unchanged: heat 1.0 ms, SDIRK3 with Schwarz
  3.2 ms).
- Not taken when the preconditioner reads the operator (`wants_operator`): it
  keeps the stage's own `preconditioner_operator`. A scheme that
  differentiates its pre-computation keeps its JVP (`_scheme_linearisation`):
  no block holds that coupling.

### `_ConstantFactory` replaces `lambda _t: value`
- A plain closure works as well for calling, but its identity ends up in the
  scheme's `aux_data` (a bare callable holds no `jnp.ndarray` leaf, so the
  `ScimbaPytree` auto-classification puts it there, opaque, compared by
  identity). Two schemes built from separately constructed, numerically
  identical weak forms then never hit the same `jax.jit` cache entry, while
  `EllipticDGscheme` (which keeps its `pde` as a child) would share one.
- As a `ScimbaPytree` whose only field is `value`, the array leaves of `value`
  (a weak form whose coefficients are arrays, the common case for a parametric
  sweep) become dynamic children, and two equivalent freshly built schemes
  share the compiled executable.
- When `value` is static all the way down (a plain Dirichlet datum `x -> g`),
  `tree_leaves` of the wrapper is empty, so the wrapper itself lands as an
  opaque value in the caller's `aux_data` (see `_wrap_static_arrays` on why a
  nested pytree stays opaque there). Its equality is then
  `_ConstantFactory.__eq__`, hence the explicit `__eq__`/`__hash__` delegating
  to `value`. Without them, even the same `dirichlet` callable passed to two
  schemes compared unequal because the fresh wrapper differed: one layer worse
  than the lambda it replaced. With them, reusing one stable callable across
  builds (the caller's responsibility: an arbitrary Python function cannot get
  value equality) is enough to share a compile. Same trap as the CLAUDE.md
  entry on nested `ScimbaPytree` without array leaves.

### Initial condition
- `initialize` calls `variables.project_jit` instead of the eager `project`: the
  projector's `jax.vmap` over cells dispatches op by op outside a `jit` (the
  CLAUDE.md "eager JAX arithmetic" trap, here on the mass-matrix solve).
  Measured on the O-grid disk heat-equation setup
  (`test_unstructured_mesh_heat_equation_is_stable`): 2.72 s eager vs 0.41 s
  jitted for this single call, values equal to ~4e-15.
- `u0` follows the convention of every weak form and Dirichlet datum: called
  pointwise on a physical point `(dim,)`, batched internally.
- A stage transform is not needed to correct the initial state: the caller
  owns what it passes to `solve`, so
  `solve(hook(scheme.initialize(u0), ctx), ...)` already does it.

## pointwise.py (2026-10-29, ROM phase B1)

### What it is
- `pointwise(scheme, dofs)`: the flux `N` and its tangents `D` at every
  quadrature point, entity group by group (cells; FEM boundary faces of the
  flux conditions; DG interior faces; DG boundary batches), read with the
  jet probes of the fast engine. `assemble_from_tangents` /
  `assemble_from_flux` contract GIVEN fields into the scheme's own blocks
  and residual (`TangentOperator` applies them with `_block_apply.core`).
  The reduced models interpolate `D` and `N` (`rom/`), but nothing here is
  ROM-specific. Design, refusals and measurements: `rom/NOTES.md`,
  "Pointwise tangents".

### Factored out of the schemes for it (same lines, same results)
- `fem/fast_assembly.py`: `_cell_tables` (one cell of `_space_tables`).
- `dg/elliptic_dg_scheme.py`: `_side_tables`, `_interior_face_tables` (one
  face of `_face_tables`), `_face_point_program` (the jet program of
  `_fast_face_rows_and_blocks`), `jet_side_values`, `_face_side_jets`,
  `_face_rows`, `_face_blocks`. The fast FEM and DG tests pass unchanged.
- New: jet programs for the boundary faces (FEM flux conditions, DG
  Dirichlet flux and boundary weak forms), which only had the general path.
  The schemes do not use them for their own assembly yet.

## block_structured_scheme.py: hooks for a multi-space container (2026-11-18)

- `_as_patch` (default `as_mono_space`), `_patch_dofs_shape` (default
  `variables.dofsl.shape`), `_patch_mesh`, and `groups=` (given groups,
  checked to cover every patch once) let `ConformingMultiSpaceFEscheme` keep
  multi-space patches and give its groups to its space containers. Behaviour
  of the existing containers unchanged (their tests, 2026-11-18).
- The interface traces and face groups are built for a weak gluing OR when
  a flux is given (2026-11-18): a strongly glued multi-space container with
  face terms on top (the tangential penalty of an H(div) velocity) reuses
  `_face_group_rows` (galerkin/fem NOTES, "Face terms on a multi-space
  container").

## Dead scheme code removed (factorisation audit batch D, 2026-11-18)

- No caller in scimba nor the sibling repositories (strings included):
  `galerkin_blocks` of `EllipticFEscheme`, `EllipticDGscheme`,
  `EllipticDGschemeMonoSpace` (the coarse blocks are
  `galerkin_projector(...)(fine_blocks)`; the copies in the in-flight
  containers and FE mono-space wait), `local_fields` (FE, DG),
  `EllipticFEscheme._equation_of_space`, DG mono-space
  `assembly_local_volume_terms`, `_interior_face_geometry`, `_volume_rows`,
  `sum_factorisation.group_tensor_layout`.
- `EllipticDGschemeMonoSpace` no longer redeclares `variables`, `n_cells`,
  `order`, `out_dim`, `w`: `OneSpaceAccess` gives them (it also checks there
  is one space, a trace-time `len`).
- Kept for now: `dg/flux.LaxFriedrichsFlux` (dead too, but `flux.py` had
  uncommitted edits by another agent during this pass).

## FE and DG share their space bookkeeping; single-array schemes as views (2026-11-18)

- `scheme_api.SpaceList` (no field, treedefs unchanged) holds what
  `EllipticFEscheme` and `EllipticDGscheme` wrote twice, byte for byte:
  `__new__` (a bare space builds the one-space class named by `_MONO_SPACE`),
  `as_mono_space`, `n_spaces`, `n_equations`, `_one_or_all`, `_concat_dofs`,
  `_split_dofs`, `_resolve_key`, `_initial_dofs`, `_store_dofs`. The two
  module functions `as_mono_space` went (only the methods called them).
- `scheme_api.OneArrayScheme`: the one-array solve hooks (`_initial_dofs`,
  `_store_dofs`, `assembly_scheme`) of the FE and DG one-space classes and of
  `FiniteVolumeScheme`. `_store_dofs` reshapes to the stored shape (FV did;
  a no-op for FE/DG). `SINGLE_SPACE_API` stays on the one-space classes only:
  FV would otherwise be redirected by `one_array_dispatch`.
- `FastAssembly` (the parent both schemes already had): `_fast_spaces`,
  `_fast_test_spaces`, `_test_functions(eq, cell, value(space, x))` (the FE
  basis and field hooks and the DG ones are all this with another `value`),
  and `_cell_integrals(..., test, scan)`: the volume quadrature of `a(u, v)`
  and `l(v)` that FE and DG each wrote twice (per test function, and for a
  test field under `jacfwd`). DG's `_ambient_dim` was `_x_dim`.
- The FE one-space class lost its own `variables`/`n_cells`/`order`/
  `out_dim`/`w` (`OneSpaceAccess`, as DG already did) and its five
  `*_from_blocks` wrappers are one factory `_from_wrapped_blocks`.
- Bit-identical: 65 arrays (FE auto/general, straight/warped, residual
  eager and jitted, element matrices, diagonal, per-pair and per-cell volume
  terms, solve; one-space multi FE; DG with and without the scanned volume
  quadrature; phi-FEM residual) compared with `array_equal` against the
  code before the change.
- **Refuted: jitting the one-space residual (`_JIT_ASSEMBLY = True`).**
  Measured on `linear_approximation` + `rom` + `test_perf_regression`,
  `-n 2`, persistent cache off, every backend compilation counted: before
  45 759 programs / 813 s (20 668 eager / 195 s); jitted 48 580 / 928 s
  (21 722 eager / 224 s), and 3 failures
  (`test_galerkin_warm_start::test_the_starts_cotangents_...`,
  `test_time_discrete_inverse::test_grad_through_the_fem_time_loop_...`,
  `::test_grad_with_a_multigrid_preconditioner_...`): `SecondDerivativeError`
  raised when JAX differentiates the jitted residual, which happens after the
  `try/except JetOrderError` of `_volume_rows_eq` has returned. Eagerly the
  JVP rules run inside the `try`. The eager compilations at
  `_point_flux_body` (1 635 programs, 14 s) come mostly from the containers
  and the eager `solve_pure_batch` callers, not from the one-space class.
  Removing the eager route needs the jet-order decision taken at plan
  preparation (`_readable_at`) for derivatives in the DOFs too; not done.
- Second near-duplicate pass (same day): `FastAssembly._space_functions` and
  `local_variables_for_equation` (FE and DG differed only by the cell
  expansion, now the per-scheme hook `_expansion`); `EllipticDGscheme.
  _local_rows_derivative` (the dense Jacobian and the general JVP were the
  same scatter with `jacrev` or `jvp`); `PeriodicEllipticDGscheme._add_wraps`
  (same for the periodic wraps); `GalerkinStage._mass_plus_spatial` (stage
  `jvp` and `jacobian`); `jet_probe` / `jet_probe2` / their private slopes
  from two custom-JVP factories (`_terminal`, `_chained`);
  `sum_factorisation.kronecker_sum_fit` (also `_masked_fit` of the patch fast
  diagonalisation, with a cell mask), `held_grid_lines`, `_chunker` (four
  copies of the batch padding); `as_param_function(..., f_type, size)` also
  serves collocation (`collocation_param_function` removed). 93 arrays
  bit-identical, including the general DG Jacobian and JVP and the error norms.
