# utils: design notes

Docstrings say what the code does; this file says why.

## Pytree base class (`scimba_pytree.py`)

### Origin
- The mechanism was first written for `AbstractResidual`
  (`scimba_jax.physical_models.abstract_residuals`) and is the common base
  class for any scimba pytree (`AbstractApproxSpace`, `AbstractResidual`).

### Placement by the value, and why `static()` is a last resort
- A field goes to `children` if it carries a `jnp` leaf, to `aux_data`
  otherwise. The way to say "constant" is to write one: a Python scalar, a
  string, a callable, or a `numpy` array for a table that Python code reads.
  That spelling sits at the assignment, where the reason is visible.
- `static()` forces a field holding `jnp` into `aux_data`. It is kept only for
  the case the writing cannot express, and every use should say in a comment
  why. Measured on the whole test suite, the library needs none today.
- Two reasons, both measured. The marker never kept a value out of the
  optimiser (a leaf is optimised only if its own field declared it
  `trainable`), so it protected nothing. What it did was silent: floats in
  `aux_data` become compile-time constants written into the HLO (31 212 ->
  87 180 jaxpr equations, 3.5 -> 8.7 s of compilation on a 5-patch DG
  container), and nothing raises. The opposite mistake (a value that had to
  stay concrete becoming a child) raises `TracerArrayConversionError`
  immediately, with the field's name. Same asymmetry as `trainable(True)`
  selecting nothing.

- ⚠ A nested pytree's declared `dynamic()` field counts, whatever its value
  (fixed 2026-10-08). `_is_dynamic_value` looked for `jnp` leaves only; a
  model whose `viscosity = dynamic()` holds a Python float has none, so the
  scheme holding it (an unmarked `_pde`) put the whole model in its
  `aux_data`, where `__eq__` compares the aux keys and ignores the dynamic
  fields by design. Two schemes differing by their viscosity had equal
  treedefs and the second ran the first's executable, viscosity compiled in.
  Silent since a6efc73f (every class through the generic flatten), found by
  bisection: the lid-driven cavity continuation solved Re = 100 again at
  Re = 400 (0 Newton iterations, 0.17 from Ghia instead of 4e-3). A fresh
  lambda per scheme (a boundary function) hid it: its identity made the aux
  keys differ. Now a field goes to `children` also when it holds a
  `ScimbaPytree` whose flatten has leaves (`_holds_declared_children`, paid
  only when the leaves found are not `jnp`). Whole JAX suite unchanged.

### `trainable` and `dynamic()` answer two independent questions
```
location   children / aux_data       -> `dynamic()` / `numpy`
role       optimised / not           -> `trainable` / frozen
```
- `dynamic()` says where a field is stored. Measured on its 22 uses in the
  library, it carries `Projector.key`, `losses_history` and `best_loss`:
  fields that live in `children` so they are not compile-time constants, and
  that nobody differentiates.
- Class form (`GaussianKernel.sigma = trainable(True)`,
  `KernelBasis.centers = trainable(False)`): a declared field goes to
  `children` whatever its value, a plain Python float included. It gives a
  name to "batchable, but not differentiated"; the storage no longer encodes
  the role, and a frozen array stays batchable instead of becoming a
  compile-time constant. The instance form cannot express this (a `float` and
  a `dict` refuse `setattr`).
- Instance form (`trainable(self.models[i], i == self.idx_current_flow)`):
  `trainable(obj, False)` is a barrier, the whole subtree is frozen whatever
  it declares and the walk stops there ("train flow i, freeze the others",
  "freeze this block"). `trainable(obj, True)` selects nothing: a leaf is
  active only because the field holding it declared itself. Freezing is the
  safe direction and stays cheap; activating has to be said field by field.
- Why: the first rule painted a whole subtree active from one mark on the
  model, so any array inside a network became a parameter.
  `PeriodicGSymplecticNet.period` (a spatial period, pure geometry) ended up
  in ENG's Gram matrix that way; being the same object in the network and in
  each of its layers, it also made `n_theta` differ inside and outside the
  jit (1145 vs 1170, the identity-based deduplication of active leaves not
  surviving a pytree round-trip).
- Traversal is free: `Rk2Flow.F`, `MLP.layers`,
  `AbstractApproxSpace.models` declare nothing and are walked through, each
  `ScimbaPytree` re-deciding with its own declarations. A plain container is
  transparent and carries the declaration of the field that held it. See
  `partition_parameters._leaf_status`.
- Per-instance field form (`trainable(self, learnable_center_bool,
  field="centers")`): the only form for a role fixed by a constructor argument
  (`KernelBasis(learnable_center_bool=...)`). The class form is the same for
  every instance, and the instance form cannot mark an array (no `setattr` on
  a `jnp.ndarray`). It replaces the old "dynamic -> jnp array, frozen -> numpy
  array" convention, where freezing made a field a compile-time constant and
  therefore un-batchable.
- `TRAINABLE_ATTRIBUTE` is not named `_scimba_*`, because `tree_flatten`
  drops those attributes.
- Overriding `tree_flatten` / `tree_unflatten` by hand makes the class form of
  `trainable` unusable: the field names cannot be lined up with the children,
  and `partition_parameters._leaf_status` raises rather than freeze a field
  someone asked to train. `AbstractApproxSpace` used to override them and no
  longer does.

### Arrays in `aux_data` (`_HashableArray`, `_FlattenWrapped`)
- JAX compares `aux_data` with `==` (jit cache lookup, custom_vjp structural
  check). A raw multi-element `numpy.ndarray` breaks that: `dict`/tuple
  `__eq__` does `array1 == array2`, an elementwise array whose `bool()` raises
  "truth value of an array... is ambiguous", surfaced by JAX as "Exception
  raised while checking equality of metadata fields of pytree... arrays cannot
  be passed as metadata fields!". The wrapper gives frozen arrays (`centers`,
  `collocation_points`) a cheap value `__eq__` / `__hash__`.
- `np.asarray` in the wrapper also normalises a concrete jax array, so a field
  marked `static()` with a jax array is really static. It must never hold a
  tracer: JAX forbids tracers in `aux_data`, and no wrapper should work around
  that.
- The hash is cached: JAX hashes the treedef at every dispatch, and
  `tobytes()` copies the whole array.
- The unflatten used to unwrap every `_HashableArray` it met, including ones a
  class stored on purpose (`StaticTable`, whose `.device` the traced code
  reads; the wrapped indices of `EllipticFEscheme`'s boundary cache). They
  came back as bare numpy arrays, and `.array` or `.device` raised far from
  the cause (the trap `TimeDiscreteFEscheme` had to box its cache in `_Opaque`
  against). Unwrapping only the private `_FlattenWrapped` makes the unflatten
  the exact inverse of the flatten.
- A wrapper is reused when the array is the same object as at the previous
  flatten (`previous`, keyed by `id` and confirmed by identity, `source` kept
  on the wrapper). A fresh wrapper per flatten made JAX compare the bytes of
  every static array at every dispatch; the same wrapper compares by identity.
- `_wrap_static_arrays` is hand-rolled instead of `jax.tree_util.tree_map`:
  `aux_data` can hold nested registered pytrees (a `static()` field that is a
  `ScimbaPytree`, such as `EllipticCollocationScheme.pde`). `tree_map` would
  rebuild them through their own `tree_unflatten`, a new object with a fresh
  identity at every flatten. With no value `__eq__`, that silently broke
  `aux_data` equality and `custom_vjp`'s fwd/bwd structural check. Recursing
  only into plain `dict`/`list`/`tuple` keeps any nested object's identity.
- `_freeze_for_key`: dicts become sorted tuples of pairs (order must not decide
  equality); a closure is kept as is, so it compares by identity, which is
  right (two different lambdas cannot be proven equal).

- Hash consistent with equality (2026-11-18). `__eq__` compares values
  (`array_equal`), `__hash__` hashed raw bytes: `-0.0 == 0.0` held with two
  hashes, so JAX's cache (hash first) never shared the program the equality
  allowed, and an array holding a NaN did not even equal itself. Now equality
  takes `equal_nan` for float and complex arrays, and the hash reads canonical
  bytes (`a + 0.0` turns `-0.0` into `0.0`, every NaN becomes one NaN). The
  equality is the reference: a program compiled for a constant `0.0` may serve
  `-0.0`, as the equality already said. Test:
  `test_hashable_array_equal_values_hash_alike`.

### Value equality (`_scimba_aux_key`, `ValueEquality`, `StaticRef`)
- JAX compares and hashes the treedef (the `aux_data`) at every dispatch:
  without value equality, two objects built identically are different keys
  and no executable is shared. Measured: two `UNet`s built from the same
  arguments differed on one field (`pool`, a `MaxPooling` holding four ints),
  enough to make a second training recompile its whole step.
- The key is cached: recomputing `tree_flatten` per dispatch would put real
  work on the hottest path. `__setattr__` drops the cache, because some
  `aux_data` is filled lazily (`TimeDiscreteFEscheme._bnd_geometry_cache` is
  set on first use).
- The key is over values, byte for byte for arrays, never an approximate
  signature: two objects of the same shape and different contents must not
  collide, or JAX would reuse one's executable for the other.
- The key includes the children's structure. The `aux_data` alone was enough
  while such an object was a node of its parent's treedef, not once it lands
  whole in a parent's `aux_data` (no array leaf) or in a `StaticRef`: two
  models whose weak forms (children, `dynamic()`) held different coefficient
  functions compared equal, and a program compiled for one ran for the other
  (measured: a Helmholtz scheme with a varying `kappa` returned the
  constant-`kappa` blocks).
- Structure only, never leaf values: equal objects must stay equal when one
  holds tracers. A mesh unflattened inside a trace and the same mesh outside
  key the same memoised colouring; with the values in the key, every traced
  lookup missed and recomputed it on the traced path, which cannot.
- Subclasses with their own `__eq__` override it: `Mesh` and `ButcherTableau`
  carry the geometry's bytes, `_ConstantFactory` delegates to the value.
- `ValueEquality`: a `ScimbaPytree` with no array leaf lands whole in
  `aux_data`, and without `__eq__` it compares by identity, so `Tanh() ==
  Tanh()` was False and two `MLP` built separately could not be stacked or
  `vmap`-ed (`tree_map` raised "Mismatch custom node data" while printing two
  textually identical aux_data dicts). Measured: forcing the two networks to
  share their `activation`/`embedding` objects made stacking work, which the
  mixin makes unnecessary. Same trap as `ButcherTableau` and
  `_ConstantFactory`, one layer down. Not for classes holding arrays
  (`AdaptativeTanh.a`, `Rational.p0`, `FourierEmbedding.frequencies_sin`):
  `vars(self) == vars(other)` would raise, and an array leaf sends them to
  `children` anyway. Nor for a bound method attribute
  (`NeumannEmbeddingOnSquare.phi`), which compares by instance.
- `StaticRef`: for a value that carries arrays and must stay a program
  constant, such as a template read for its structure (an optimiser's `space`
  and `losses`, what `ravel_pytree` unravels into) or an object owned
  elsewhere (a container's model seen from each patch). It says at the value
  what `static()` said class-wide. Not a registered pytree nor a container, so
  neither the flatten nor `_wrap_static_arrays` looks inside (same reason as
  `TimeDiscreteFEscheme`'s `_Opaque`); unlike `_Opaque`, equality delegates
  to the value, so equal values share a compiled program.

### Classification kept across flattens (`tree_flatten`)
- `_scimba_dynamic_names` is set by the first flatten of a fresh object and by
  `tree_unflatten`, then kept. Two reasons. JAX's custom_vjp structural check
  unflattens with sentinel `object()` values in place of the arrays;
  `_is_dynamic_value` would answer False for every field, change the
  structure, and raise "bwd structure != primal structure". And cost:
  `_is_dynamic_value` flattens the whole subtree once per enclosing level,
  measured 74 us per flatten of a `VariablesDG` against 8 for the hand-written
  flatten it replaced.
- Re-examined by value: fields assigned since (`__setattr__` records them, a
  real value, never a sentinel: `dofsl` going None -> array across a
  `copy.copy()` + assignment), and what can change in place: mutable
  containers (a boundary condition added to a dict) and nested pytrees (a mesh
  filled by `request_storage` gains its float tables with no assignment on its
  parent; left in the parent's `aux_data`, they would be compile-time
  constants).
- `_scimba_*` attributes stay outside the pytree: an object once compared or
  hashed would otherwise carry its own equality cache in its `aux_data`, a
  different treedef from an identical fresh one.

### Eager flatten read back (`_fast_flatten_record`, 2026-11-05)
- A dispatch of a 245-piece container (scimba-plasma-dev's JET wall mesh)
  flattened it in 33 ms: 2 111 `tree_flatten` calls (the grouped patches'
  cache key walks every patch), each rebuilding its aux_data, 30 000
  `_wrap_static_arrays` calls. Every eager call taking the container paid
  it (an empty jitted function: 33 ms).
- The eager flatten now keeps a signature of its fields with its result
  and returns the result while the signature holds: every field's value by
  identity (an assignment through `__setattr__` already drops the cache;
  `object.__setattr__` and `copy.copy` followed by a write are caught by
  the identity); a field holding a list, dict or set (inside tuples too)
  also by the identities of its content, since those change in place; a
  static nested ScimbaPytree by its own key, which any assignment inside it
  drops. A registered pytree of another class (its classification reads
  its content) disables it for that object. Other objects are pytree
  leaves: they sit in the aux_data as themselves and are compared live.
  Under `torch.compile` the older read back applies unchanged.
- Measured: 33 -> 18 ms per container flatten (the rest is the grouped
  patches' key and the objects that cannot keep a signature: the
  container, its extraction). Tests: `test_scimba_pytree_fast_flatten.py`
  (in-place list and dict changes, a bypassing write, a static nested
  pytree turned dynamic all give the fresh flatten).
- Review 2026-11-06 (why it cannot read back a stale flatten). The full
  flatten's output is a function of: the field names and identities, the
  stored classification (`_scimba_dynamic_names`, sticky for a field not
  assigned through `__setattr__`: the older path already kept a bypassed
  field's class), the content of plain containers and the classification
  of nested pytrees. Identity reuse: every static value stays referenced by
  the cached aux_data, so its id cannot be taken by a new object; a child
  is read back live, and its class is sticky in both paths. The one gap
  found: an in-place change of a container inside a STATIC nested pytree
  (its equality key survives it) gave the old static class. Fixed: each
  static nested pytree is recorded with its own read-back record, checked
  recursively (same 18 ms dispatch). Tests: the in-place nested case
  against a fresh flatten, bypassing writes against the flatten without
  the read back.

### First flatten of a large tree and the compiled solve (2026-11-06)
- Found on the warm solve of the JET flux-aligned container (Lagrange q2,
  refine 2, four multigrid levels): 583 000 `tree_flatten` calls in the
  solve stage, about 13 s of its 20 s. Three causes, three changes.
- The read-back record called `_is_dynamic_value` on every nested
  ScimbaPytree field, children included: a walk of the field's whole
  subtree, once per enclosing level. A child needs no record (it is read
  back live, its class is sticky in both paths): children are now recorded
  by identity only, and every ScimbaPytree inside a STATIC field is recorded
  (they are all static: a static field holds no leaf of its own).
- `_is_dynamic_value` asked `tree_leaves(val)` (the whole subtree) where
  "is there an array leaf / any leaf" is enough: `_has_leaf` stops at the
  first one. Same answers (tests: `tests/test_jax/utils`).
- The compiled solve (`galerkin._jitted_solve`, JAX) takes the scheme and
  the preconditioner as their leaves, the treedef static, flattened once per
  call; the implicit-differentiation `custom_vjp` (`solvers/base.py`,
  `_flat_solve_with_implicit_diff`) likewise. The jit's own argument
  handling and the custom_vjp walked both trees about a dozen times on a
  first call (the call of every new process: the persistent cache keeps the
  executable, never the trace). The cotangent of the scheme is the list of
  its leaves' cotangents, the preconditioner's is None (as before).
- Measured (counts, load-independent): JET g1 r1 Lagrange q2 solve 75 374
  -> 46 421 flattens after the first two (r2: 264 542 after the record
  change alone, 583 514 before). ODE flows and FNO unchanged: eager flatten
  13 / 14 / 65 us and dispatch 16 / 18 / 75 us (rk4, verlet, FNO c1) before
  and after (`perf_wall3/flat_bench.py`).
- Left: `GroupedSchemes._stacked_groups` validates its stack cache by the
  identities of every patch leaf (`tree_leaves` of the patch list) at each
  flatten of the container, a third of what remains.

### Jitted helpers
- `stack_pytrees`: `jax.tree.map(lambda *xs: jnp.stack(xs), *trees)` written
  eagerly is one `broadcast_in_dim` and one `concatenate` compilation per leaf
  shape. Measured on a 5-patch DG container: 94 compilations of a 3-level
  hierarchy build (the patch meshes are stacked at every level), about 15 ms
  each. Under a jit it is one executable per `(treedef, shapes)`, one per
  level. A single tree gets a leading axis of one, as `x[None]` would.
- From `HOST_STACK_FROM` (64) concrete trees, `stack_pytrees` stacks on the
  host (2026-11-01): the compiled call takes every leaf of every tree as an
  input, and its compilation grows with them. Measured: the 1929 element
  meshes of the JET flux-aligned HB space (the block point locator stacks
  them) took 6.7 s to compile; on the host, well under a second. Arrays
  only (a Python scalar leaf would come back strongly typed): otherwise the
  compiled call.
- `take_slot`: `slot` is traced, so the executable is shared by every member
  of a group (one compilation per `(treedef, shapes)` instead of a
  `dynamic_slice` and a `squeeze` per leaf and per member).
- `strip_weak_types`: `jnp.array(0.5)` from a Python float is weakly typed,
  and the jit cache key includes the flag. A trainable scalar enters the first
  training step weak and leaves it strong (`theta - eta * d` is), so the step
  compiled twice: measured on the learned-mapping examples, about 13 s (1D)
  and 30 s (2D) of trace plus XLA. Leaves that only pass through a jit keep
  their flag, so canonicalising once before the first step is enough.

## Functional fields (`functional_fields.py`)

### Registry deduplication (`AbstractFunctionalField.register`)
- The registry is a class attribute that never shrinks, and each entry costs
  2 `select_n` in every traced graph, used or not: measured 137 for a registry
  of 16 entries, 377 for 136, linear. Wrapping the function in a model factory
  re-registers the same catalogue at each call: four builds of a batch of 8
  functions gave 8, 16, 24 then 32 entries. With deduplication: 8, 8, 8, 8.
- Deduplicated on the function's identity, not its code: two inline `lambda`
  with identical code are different objects and stay separate. Deduplicating
  on `__code__` would merge two different closures of the same code, which is
  wrong. Keeping the functions in a module or a structure is enough.
- The table is looked up in `cls.__dict__`, not by inheritance, for the same
  reason `function_registry` is redeclared in each subclass: two fields of
  different natures must not share a table and return each other's indices.
- The key is the function itself, not `id(func)` (an `id` can be reused after
  garbage collection); an unhashable callable falls back to registering
  without memory.

### `FixedFunction`
- What a residual holds for a single source rather than a family. A
  functional field batches a family in one program (one class per family, a
  traced `func_id` per member). Wrapping every single source in a class of its
  own made a class per residual, and the class is part of the treedef: two
  identical residuals never shared a compiled program.
- It keeps the pytree (so `f_rhs` can be handed to a jitted function), with no
  leaf, the function in the `aux_data`, and equality when two instances hold
  the same function object (`ValueEquality`), so a module-level source is
  shared.

## Model types (`model_type.py`)
- Reserved symbols: `t` (time; special vmap/sampler handling), `n` (surface
  normals, injected by `model_type_with_normals`), `mu` (parameters, sampled by
  a `UniformParametricSampler`, never a `DomainSampler`), `dofsl` (local dofs,
  excluded from vmap), `h` (local mesh size, injected by
  `model_type_with_local_size`; reserved so that `state_vars` does not take
  it for a state variable). Any other snake_case component is a free state or
  conditioning variable name (`x`, `v`, `u`, `p`, `q`, `omega`), so an ODE's
  state space can follow its own convention (phase-space q/p, scalar-ODE u)
  instead of the historical x/v.
- The signature helpers work on symbols, never on substrings: `str.replace`
  turned `xi_mu` into `x_ni_mu`, `theta_mu` into `hea_mu`, and added a second
  `n` to `x_n` (found by a review, 2026-10-07).
- `model_type_with_normals(domain_var=...)`: `domain_var` defaults to `"x"`
  and should match the `domain_vars` a `TensorizedSampler` was built with for a
  non-PDE state space (`"q"` for a phase-space ODE on a bounded domain).
- `model_type_with_local_size`: the counterpart for the local mesh size. A
  stabilised form (Nitsche on a boundary, an interior penalty) needs `h` as a
  boundary form needs the normal, and the assembly knows it, not the user.
  Routing it through the signature makes a global `h` impossible to pass by
  mistake; a global one is wrong by a factor 39 as soon as the mesh is not
  uniform.

## Special functions
- `bessel.py`: below `x = 8` a ratio of polynomials, above the asymptotic form
  with polynomial corrections. About `1e-8` relative against `scipy.special`.
  Both branches are finite everywhere, so the `where` between them does not
  poison the gradient. Needed for a Helmholtz point source
  `(i/4) H0^(1)(k |x - x_s|)` inside a compiled, differentiated assembly,
  where `scipy.special` would need a host callback.
- `elliptic_integrals.py`: JAX has no `ellipk`/`ellipe` (`jax.scipy.special`,
  0.9). They make the axisymmetric Green function of the Grad-Shafranov
  operator (the flux of a circular current loop), hence a coil field or a
  free-boundary condition in the poloidal plane.
  `K(k) = pi / (2 AGM(1, k'))`, `k' = sqrt(1 - k^2)`,
  `E(k) = K(k) (1 - sum_n 2^(n-1) c_n^2)`, `c_0 = k`,
  `c_{n+1} = (a_n - b_n) / 2`. A fixed number of iterations and no convergence
  test, so `jit`, `vmap` and `grad` go through with one graph shape for every
  input. The AGM converges quadratically once `a` and `b` have the same
  magnitude, after about `log2(log(1/k'))` steps, so ten steps reach machine
  precision down to `k' ~ 1e-15`. The argument is the modulus `k`, not the
  parameter `m = k^2` of `scipy.special.ellipk`: the Green function formulas
  are written in `k`, and confusing the two is silent (both are in `[0, 1)`).

## Critical points of a smooth field (`critical_points.py`, 2026-10-14)
- `grid_critical_points`: the local minima of `|grad f|^2` on a grid, the
  `n_seeds` smallest, polished by Newton with steps clipped to the grid step
  (a seed cannot jump to another point); kept when the gradient is below
  `tol` of the grid's median, inside the region, not degenerate, found once.
  Jittable: the grid's shape depends on the box and the step only, the
  region is a callable. For any field a space hands out as a function; a
  piecewise-polynomial one is searched cell by cell
  (`linear_approximation/variables/critical_points.py`).
- A field flat over most of the box (a sum of narrow Gaussians) "converges"
  everywhere: `tol` is relative to the median gradient, which is tiny there.
  The test uses a polynomial with two minima and a saddle.
- `seeds`: points polished whatever the grid ranks. On a field still being
  fitted (a PINN in training) the grid can rank spurious minima of
  `|grad f|^2` before a real critical point; a known neighbourhood (the
  magnetic axis of a tokamak equilibrium) is then given as a seed.

- `compiled=True` (2026-11-01) runs the search as one jitted program,
  `fn` and `inside` static (by identity). Eager, the seeding and the vmapped
  Newton (`scan`) compiled op by op: 5.0 -> 1.1 s for the JET equilibrium of
  scimba-plasma-dev (`find_equilibrium`), results equal to rounding. Opt-in:
  a caller handing a fresh closure at every call (an approximation space
  searched during training) would compile at every call, where the eager
  op-by-op programs are cached across calls. A callable that reads
  concrete values (numpy) fails under `jit` and falls back to the eager
  search.
- `params` / `inside_params` (2026-11-10): `fn(x, params)`, `inside(x,
  inside_params)`, the data arguments of the compiled program (only the
  callables are static): fields of one structure share one program. Measured
  in scimba-plasma-dev (`find_equilibrium` on the fitted flux of an equilibrium,
  a closure per flux): about 0.65 s of compilation and 0.4 s of tracing per
  flux, three times per double-null mesh build. The points move at rounding
  (1e-12 relative: XLA folds the closure's constants, not the arguments), so
  plasma's mesh builder, whose discrete choices (SOL ranges, refits) amplify a
  last-digit change, keeps its closure for now (bit-identical meshes asked).

## Factory memo (`memo.py`, 2026-10-26)
- `memo` replaces `functools.lru_cache(maxsize=None)` on the function
  factories (`Galerkin._make_*_fn`, `FastAssembly`'s overrides,
  `_jitted_solve`, the time solvers' `_make_*_fn`). Same contract on both
  backends. Reason, torch only: dynamo does not read an `lru_cache`, it warns
  and traces the wrapped function at every call; under a `classmethod` the
  fast-assembly overrides call `super()`, on which dynamo stops ("Attempted
  to call a super() attribute that is not a function or method"): a compiled
  FEM time step could not get its assembly function. A hit of `memo` is a
  dict lookup, which dynamo traces, and the stored function is inlined.
- No `maxsize`, no `cache_info`: every user was unbounded and none read the
  statistics; `cache_clear` is kept.

## `nnls.py` (2026-10-29)
- Lawson-Hanson with the support in `max_nonzeros` static slots: every shape
  static, a `while_loop` (jit, vmap); the least squares on the slots by
  `lstsq` of `(rows, m)` with the inactive columns zeroed (min-norm puts 0
  there). Written for the ECSW weights of `rom/hyperreduction/quadrature.py`
  (no NNLS existed in scimba; `scipy.optimize.nnls` is not traceable).
- No relative floor on the gradient (`g_j <= 0` stops): a floor of 1e-13
  `||A^T b||` stopped an ECSW fit at 2e-7 (79 columns) while it goes to
  2e-9 (about 120): the columns' spectrum decays fast, the gradient is small
  long before the residual. A column dropped by the solve that added it is
  banned (else it is picked again forever, until `max_iter`).
- Matches `scipy.optimize.nnls` to 1e-12 on random problems (test).

## Persistent compilation cache (`scimba_jax.enable_compilation_cache`, 2026-11-02)

- JAX's own eviction (`jax_compilation_cache_max_size >= 0`) is O(entries)
  at EVERY write: it globs the directory, stats every program and reads its
  `-atime` record, under a file lock, before storing the new one (JAX
  0.7, `lru_cache.LRUCache._evict_if_needed`); every read also writes an
  `-atime` file. A cold run with N compilations into an empty directory
  thus reads ~N^2/2 files, and every new compilation into a big warm cache
  reads all of it. Measured on the 5-patch disk, 105 125 Q2 DOFs, mg-jacobi
  (geometries_2d row 4), 99 programs into an empty directory: 5 562 file
  opens, 2.3 s of `_io.open`, 3.2 s of `put_executable_and_time`, the set-up
  8.0 s against 6.1 s without the cache.
- So the budget is enforced ONCE, when the cache is enabled
  (`prune_compilation_cache`: one pass, least recently used first, by file
  times and the `-atime` record when JAX left one), and JAX runs with
  `max_size = -1` (no lock, no `-atime` writes). Same disk case: set-up
  5.3 s with a fresh cache directory (the writes themselves, ~6 ms each),
  4.7 s without any cache.
- JET flux-aligned C^1 of scimba-plasma-dev (12 x 128 with the wall layer,
  269 pieces, B-splines q = 3 r = 1, 12 471 DOFs, CG + MG 2 levels; CPU, 2
  threads, `nice 19`), fresh cache directory, before -> after this change
  and the coloured-Jacobi / sum-factorisation ones of the same day:
  to_scimba 13.7 -> 5.9 s, hierarchy + MG 176.8 -> 68.0 s, first solve
  69.5 -> 20.0 s, error 18.2 -> 10.3 s, total 279 -> 105 s (1 106 -> 1 068
  compilations); warm 71.6 -> 68.4 s. Same 15 iterations, L2 2.167419e-03.
  Most of the cold gain is this one: ~1 100 writes into a directory that
  JAX rescanned at each of them.

## Set-up programs compiled without optimisation: tried, reverted (2026-11-02)

- Compiling the set-up and diagnostic programs (fast-assembly tables,
  sum-factorisation checks, continuity jets, error norms) with
  `compiler_options={"xla_backend_optimization_level": 0}` cuts their XLA
  time by about 30 % (one patch's `_l2_error_jit`: 0.325 -> 0.229 s; a C^1
  container of 36 patch shapes, cold: 20 s less). But their unoptimised
  code runs much slower on large batches: JET flux-aligned C^1 (269
  pieces, 12 471 DOFs), WARM `to_scimba` 4.5 -> 14.9 s and hierarchy 52 ->
  72 s, cold `to_scimba` 13.7 -> 17.6 s. A set-up kernel is run once but on
  every point of an interface or every cell: its run time is not
  negligible, so the optimised code stays.

## Padded concrete batches (`padded_batch.py`, 2026-11-01)

- Set-up code calls compiled kernels on concrete batches whose length
  changes at every call (a curve sampled at 37 points, then 52). JAX
  compiles one program per shape: measured on the JET flux-aligned mesh of
  scimba-plasma-dev, 3397 compilations and 78 s of compilation in a set-up
  of 85 s, against about 1.5 s for the continuity extraction itself.
- Padding the batch axis to the next power of two (at least 8) bounds the
  programs by the logarithm of the largest batch. The pad repeats the last
  entry (always valid input, no division by zero in a B-spline basis) and is
  cut on the host from the results.
- Only concrete values outside any trace are padded (`is_concrete`): in a
  trace the shapes are fixed, the pad would only add work. The concrete
  path round-trips through the host (`to_numpy`), fine for set-up code.
- Results equal the unpadded evaluation to rounding (XLA fuses differently:
  1e-16 relative on a B-spline basis).
- Minimum 256 (2026-11-01, was 8). A set-up kernel runs as fast on 256
  points as on 8, and each program costs 30 to 300 ms of compilation (XLA
  being most of it). Set-up of the JET C^1 flux-aligned space, spline
  refine 1: minimum 8, 600 programs, 29.2 s; 64 with growth 4, 23.4 s; 128,
  21.8 s; 256, 21.9 s (growth 2), 21.5 s (growth 4), 21.9 s (growth 8);
  1024, 25.0 s (the larger kernels, the weighted triplets, run longer).
  Refine 2: 47.0 -> 35.9 s, HB refine 1: 30.3 -> 28.9 s. Growth stays 2: 4
  gains less than the noise and doubles the worst-case padding. Results
  bitwise equal on that set-up (E and the assembled operator).

## Rollout engine (`rollout.py`, 2026-11-05, plan time_no phase 1b)
- One composition engine for every flow: `rollout_steps` (traced into the
  caller) and `rollout` (module-level jit). Placed in `utils/` because it
  depends on `scimba` only: `funcparam_matrix`, the flow spaces
  and time_discrete can all import it without a cycle (`time_discrete/`
  would cycle through `butcher_tableau`).
- `t` is in the carry only when `t0` is given: the autonomous program is the
  hand-written scan (`test_default_path_adds_no_primitive` compares the jaxpr
  text). The mask index of the dynamic mode is computed only when `n_max` is
  given: an `arange` on the static path added iota/add/concatenate to the
  histogram of the guard (dead code, but visible).
- The library calls `rollout_steps`, never `rollout`, from code that is
  already compiled: an inner `jit` would add a `pjit` equation and change the
  program of the caller for nothing.
- `keep=k` with `remat=j != k` is refused: the checkpointed segments would
  have to end both at the kept states and every j steps; `remat="step"` or
  `remat=k` cover the use.
- `n_max`: `cond(k < n, step, identity)` in a scan of `n_max`; `while_loop`
  has no reverse mode. Padded states repeat `u_n` (the identity branch).
- Memory measured (64 steps, 8-layer map of a 256-vector, gradient
  temporaries): 2.1 MB plain, 0.82 MB segments of 8, 0.17 MB per step.

## `concrete_eval` and `host_zeros` (`padded_batch.py`, 2026-11-07, perf pass 4)
- Set-up code wrapped its compiled kernels in `ensure_compile_time_eval`
  so that a table built inside a trace stays concrete. Outside any trace it
  changes nothing about the result, but JAX then folds the constants of the
  kernel's body op by op (`iota`, `add`, `equal`, `broadcast_in_dim`...),
  each a compiled program, and caches the kernel apart from its plain call.
  `concrete_eval()` is that context inside a trace and nothing outside:
  JET g1 r2 `to_scimba` 69 -> 31 programs (with `host_zeros`).
- `host_zeros(shape)`: an eager `xp.zeros` is one program per shape (a
  `VariablesFE` per patch size: 11 on JET); made on the host and uploaded
  it compiles nothing. JAX only, outside traces (torch: `xp.zeros`).

## `scimba.<name>` resolved once (`src/scimba/__init__.py`, 2026-11-07, perf pass 5)
- The backend layer resolves `scimba.<name>` with a module `__getattr__`: a
  Python call per lookup, 0.47 us against 8 ns for a module global. The
  flux-aligned MAST-U multigrid set-up made 2.6 million of them (`scimba.xp`
  in `_has_leaf`, `scimba.tree_util`, ...), about 1.2 s.
- A public name is now kept as a global of `scimba` once resolved (17 ns);
  `set_backend` drops them all, so a switch of backend is seen at once.
  Names starting with `_` are resolved each time. A backend keeps its state
  behind functions (`get_torch_compile`, the loop statistics), so nothing
  public is rebound in a backend module after it is selected; a test that
  monkeypatches a backend module's public name must patch `scimba` too.

## Host workers (`host_workers.py`, 2026-11-07, perf pass 6)
- Some set-up steps are host numpy / scipy / LAPACK only: the nested
  dissection of `extraction_from_constraints` takes 0.7, 1.0 and 3.1 s on
  the three levels of the flux-aligned JET r2 hierarchy (1.4 + 1.8 + 4.3 s
  on MAST-U). In threads the three MAST-U levels took 6.7 s against 8.2 s
  serial (half of it is Python, under the GIL); in processes 4.95 s, the
  finest alone. So: worker processes.
- A worker is a fresh interpreter, `python -m scimba_jax.utils.host_workers`,
  jobs and results pickled through two pipes. Not `multiprocessing`: `fork`
  copies a process running JAX's threads (and Accelerate's GCD, not fork
  safe), `spawn` and `forkserver` import the caller's `__main__`, which
  reruns an unguarded script (the examples, `prof.py`). Its JAX is on the
  CPU (`JAX_PLATFORMS=cpu`: a GPU would be claimed by every worker), with
  the caller's `jax_enable_x64`; a worker starts no workers of its own.
- Start-up: 0.75 s each (the import of jax and scimba), done once, beside
  the caller (`start(preload)`; the flux-aligned space starts them when it
  is built). Memory: 1.6-1.7 GB resident over the three workers at JET r2.
- The same E bit for bit in a worker (the same code, the same LAPACK;
  checked on the three captured MAST-U levels and in
  `test_continuity.py`). A job is a module-level function (found by name:
  a monkeypatched one is not seen by the worker).
- `SCIMBA_HOST_WORKERS=0`: every job inline, at `submit`.
- Portability (2026-11-07, user's questions):
  - workers by default `min(3, available - 1)`, `available` the cores this
    process may run on (`os.sched_getaffinity(0)`: a Slurm job with
    `cpus-per-task=1` gets none, no oversubscription; `os.cpu_count()` on
    macOS, which has no affinity call); none on one core; none on Windows
    (`pass_fds` is POSIX). `SCIMBA_HOST_WORKERS` overrides.
  - failures: a `Popen` that raises disables the workers (jobs inline); a
    worker that dies (killed, crashed import, an unpicklable result) makes
    its reader thread hand its pending jobs back (`WorkerLostError`), and
    `result()` runs them inline: the same result bit for bit, no hang, no
    error from a dead pipe (`test_a_killed_worker_leaves_its_jobs_to_the_caller`).
    A worker that hangs would hang `result()` (not guarded).
  - GPU machines: the caller keeps its backend; a worker gets
    `JAX_PLATFORMS=cpu`, `CUDA_VISIBLE_DEVICES=""`, `HIP_VISIBLE_DEVICES=""`,
    `XLA_PYTHON_CLIENT_PREALLOCATE=false`: no device visible, nothing
    preallocated (not run on a GPU machine here).
  - memory, JET g1 r2 (phys_footprint peaks): workers 0.51, 0.21, 0.23 GB,
    caller 1.67 GB, 2.61 GB in all.
  - determinism: JET and MAST-U g1 r2, E of the three levels, the masters,
    the solution vector, iterations and L2/H1 identical (hashes) between the
    code before this pass, `SCIMBA_HOST_WORKERS=0 SCIMBA_SETUP_THREADS=0`,
    one worker, and three workers twice.
  - torch and traced set-ups stay sequential.
- Threads reading shared objects: `ScimbaPytree.tree_flatten` iterates a
  snapshot of `__dict__` on its slow path and the fast path's check gives
  up on a concurrent change (an intermittent "dictionary changed size
  during iteration" in `test_multigrid_on_the_pieces`, 2 runs in 6 before,
  0 in 10 after); `BoundedCache.get` is one step against a concurrent
  eviction. Flatten cost unchanged (rk4 / verlet / FNO 11-13 / 13 / 50-53 us).

## ParametricField converts numeric parameters to leaves (2026-11-13)
- `ParametricField(func, params)` used to keep Python floats and numpy arrays
  as they came: a float has no pytree leaf and a numpy array went to the
  `aux_data`, so `create_batch` (which stacks leaves) silently reused member
  0's value for every member. The constructor now turns every `int`, `float`,
  `complex`, numpy scalar and numpy array of the parameter pytree into an array
  leaf (booleans, strings and callables are left alone). Test:
  `test_numeric_parameters_given_as_python_or_numpy_are_leaves`.
- A parameter used as a static Python value (a loop bound, a shape) must not go
  through `params`: under `vmap` it is a tracer now, as the arrays always were.

## `concrete_jit` (`padded_batch.py`, 2026-11-16)

- Wraps a function of pytrees and arrays: concrete arguments outside any
  trace run it as one jitted program (module-level function, so one program
  per argument structure), anything else runs it as is. A function that reads
  concrete values (`TRACE_ERRORS`) falls back to the eager call. No static
  arguments on purpose: a callable argument would make one program per
  closure, where the eager primitives are shared across calls (the trade-off
  measured on `critical_points`).

## Host graph and tensor-product helpers (`host_graph.py`, `tensor_product.py`, 2026-11-18)
- One home for set-up algorithms that were written several times
  (architecture audit, axis 9): first-fit colouring (`greedy_colours`,
  `greedy_from_csr`), colouring of a product pattern `P^T C P`
  (`pattern_colours`: Schwarz probing and overlap colours, the G^T J G
  sandwich, distance-2 mode probes, GDSW coarse probes, CG-FEM cell colours),
  `-1`-padded group tables (`padded_groups`, `table_pattern`), clique pairs,
  side pairing by sorted node keys (`pair_sides`, macro-mesh edges and hex
  faces), point merging and CSR to ELLPACK. `preconditioners.greedy_colours`
  and `cell_maps.merge_points` stay importable (plasma imports the latter).
- The colouring depends only on each vertex's neighbour set (first fit in
  vertex order): building the graph as `P^T C P` instead of an explicit pair
  list, with self-loops or duplicate entries, gives the same colours. Checked
  with `array_equal` against the replaced code on random graphs and tables,
  and on the macro-mesh face tables; `patches.overlap_colours` no longer loops
  over `m^2` slot pairs in Python.
- `pattern_colours` keeps the pattern in `int32` (the CG-FEM case: 40 M
  entries for 3D vector Q2 at 16^3, see `preconditioners._jacobian_colours`).
- `pair_sides` encodes the sorted keys as one integer when `n^c < 2^62`,
  else `np.unique(axis=0)`: the result does not depend on the encoding, since
  the groups are re-sorted by first appearance.
- `mode_products`: the per-axis batched contraction of the fast
  diagonalisation (patch FD, `KroneckerInverse`) and of the HB cell transfer,
  with `...` for trailing axes; bit-identical to the hand-written einsums
  (checked eager and under `jit`, d = 1..3). `row_kron(_all)` / `kron_all`:
  row-wise and sparse Kronecker chains (Lagrange tensor rows, collocation
  rows, field-mapping tables, de Rham incidences).

## Value keys (2026-11-18)
- `KeyEquality`: `__eq__`/`__hash__` on `_eq_key()`, same class required. It
  replaced the hand-written pairs of 17 classes of `linear_approximation`
  (quadratures, meshes, smoothers, coarse spaces, rules). A subclass of a
  keyed class no longer compares equal to its parent (JAX compares the node
  types of a treedef anyway).
- `array_digest` / `pytree_value_key`: the sha1 of shapes, dtypes and bytes,
  used for host cache keys (Schwarz, coarse spaces, sum-factorisation plans,
  conforming triplet patterns). `local._summed_keys` keeps its blake2 (a
  whole operator's keys, hashed on a hot set-up path).

## `log_det` (`log_det.py`, 2026-11-18)

- One function for the maps whose Jacobian enters a density or a volume, such
  as the density flow trained by likelihood (`densityflow_approximation_spaces`).
  Before: separate copies (`log_det_barrier` among them).
- Closed form for `m <= 2`: a batched LU of 4000 `1 x 1` matrices took a
  value-and-grad evaluation from 0.95 to 1.14 ms (+17 %).
- `floor=None` (exact `log |det|`) for a flow step: a strong contraction
  (`nu dt > 2.3`, `det < 0.1`) is legitimate there, the barrier would be wrong.
- The barrier, for a TRAINED map:
  - `log |det|` rewards a fold: a negative `det` of large modulus raises
    `log |det|`;
  - a clamp `log(max(det, 1e-12))` keeps the fold: its gradient is zero below
    the floor;
  - the linear continuation below `floor` (slope `1 / floor`) pulls back to
    `det > 0`; bounded at `-cap` because `floor = 1e-2` and no cap gave, at
    `det = -50`, `log det = -5000`, `f e^{5000} = inf` and a line search
    accepting anything;
  - Density flow by likelihood: `log |det|` lets a non-injective `B` cover
    the samples twice (OU case: mass 2.4 then 2.9, `min B' = -44`).
