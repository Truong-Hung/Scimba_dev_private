# nonlinear_approximation/numerical_solvers: Projectors, partition, evaluator, cleanups

Themed part of the design notes of this folder (index: `../NOTES.md`). Sections are verbatim, in chronological order.

## `Projector` (`projectors.py`)

### Module-level jitted training functions
- `_scan_train` is defined at module level on purpose: a closure rebuilt at
  each call is a different function for JAX, so a training loop that defines
  its step inline never reuses a compiled executable, not even when
  re-training the same projector. Everything that varies is a traced leaf of
  `projector`/`space`/`key` or a static argument. `_scan_train_persistent` is
  a separate module-level function for the same reason (stable identity, one
  executable per structure).
- `_freeze`: `n_colloc` & co. are ints or nested dicts; a dict cannot be a
  static jit argument. The hashable image makes two calls asking for the same
  counts share one compilation.
- `_split_static_leaves`: a projector's children are not all arrays; some
  models keep a callable as a child (a right-hand side, a factory) that `jit`
  cannot abstract. Passing the projector as a jit argument routes the
  non-numeric leaves to the static side.
- `fixed_sample` is traced: two fixed samples of the same shapes share one
  executable. `_draw_sample` (for `resample=False`) goes through
  `Projector.build_sample_func`, so a subclass that transforms the sampled
  points (a time shift) gets the same transformation on the fixed sample.
- The last space returned by `_scan_train` is where a following chunk
  resumes. `_chunk_size` makes every chunk the same length (static in
  `_scan_train`), so one executable serves the whole training.

### Persistent warm state (`_evaluation`, `persistent_step`)
- One `jax.value_and_grad` of the loss with respect to the active parameters
  and the space's `warm_state`: under the solve's warm-start contract
  (`solvers.base.solve_with_implicit_diff`) the "cotangent" of each starting
  point is the next start (the solution for `dofsl_init`, the adjoint for
  `adjoint_init`), whatever solves the loss contains. The same pass gives the
  loss, its details and the gradient.
- A step starts from the point the previous step accepted. If that step's
  line search evaluated it (valid cache), its warm state, gradient and losses
  are installed as they are; otherwise (first step, failed search, a rule that
  evaluates nowhere) one refresh. Either way one branch runs. The point scored
  is the step's start, the one just evaluated. After the scan, the next call
  starts from the last accepted point's solves rather than the previous
  point's.

### `project`: training in chunks
- The epochs run in chunks, each one call of `_scan_train` (the module-level
  jitted scan of `project_scan`); the progress bar, the best-loss bookkeeping
  and the history are updated between chunks. Two costs of the historical
  one-call-per-epoch loop go away: the step was a closure rebuilt at every
  call, so every `project` compiled it again, even on the same problem (1.1 s
  each on the Grad-Shafranov PINN), whereas `_scan_train` is one function
  keyed on the projector's structure and the static counts; and each epoch
  paid a dispatch, a host synchronisation and a few eager operations on the
  history (with the other changes of the same series, the Grad-Shafranov PINN
  epoch went from 119 to 104 ms).
- Same steps, samples and key sequence as the historical loop; the iterates
  agree up to rounding only: XLA compiles the body of a scan differently from
  a lone step, and ENG amplifies the difference (small Laplacian: 1e-11
  relative on the loss at epoch 1, 1e-6 at epoch 10). `scan_chunk=1`
  reproduces the historical loop bit for bit.
- `resample=False` draws the points once, before the first epoch, and trains
  on that sample throughout, across chunks.
- Between chunks the projector carries the optimizer's state; its structure
  does not change, so the executable is reused. Fields are replaced by name on
  a copy: the children's order is the generic flatten's business, and a
  subclass's extra fields (`_ShiftedProjector`'s window) come along untouched.
- `_training_view`: two things would otherwise make every call a new
  signature for `_scan_train` (a new compilation) although nothing the scan
  reads changed: the losses history, a traced leaf whose length is the number
  of epochs trained so far (0, then 3, then 6...), never read by the scan, so
  it goes in empty; and weakly typed leaves (`jnp.array(0.1)`), which the
  first update makes strong (see `strip_weak_types`).
- `project_scan` is a single `_scan_train` call: `n_epochs` and the
  collocation counts are static (scan length, sample shapes), so changing
  either recompiles; everything else is traced, so re-training the same
  projector, or a series of projectors differing only by leaf values, reuses
  one executable.
- `build_sample_func` is an overridable hook: a subclass may wrap the
  sampler's function to apply a traced transformation to the points (a time
  shift), which the sampler itself does not know of.
- DSGNAR receives `assembly_post_sampling` as `lhs_rhs_function`: it
  rebalances the loss weights every step, so it needs the lhs/rhs assembly
  without the weights; `losses_function` closes over `self.losses`, which bakes
  them in as trace-time constants.

### `project_persistent_state`
- For a space whose intermediate values come out of solves (a Galerkin solve
  in the loss, a full-waveform inversion) whose starts should be where the
  previous step ended rather than zero. Before each step the warm state is
  moved to the current parameters, then the optimizer steps as in `project`:
  1. the step's start is evaluated once (`value_and_grad` in the active
     parameters and the `warm_state`, see `_evaluation`);
  2. `space.with_warm_state(state, rebuild=True)` installs it and may rebuild
     what depends on the current point (a preconditioner): at most once per
     step, never at a line search's trial points;
  3. `optimizer.update_with_evaluation` steps from that gradient, and its line
     search evaluates trial points with the same evaluation, so the accepted
     point comes back with its loss, gradient and warm state, and the next
     step's (1) is taken from it. Only the first step, a failed search or a
     rule that evaluates nowhere pays (1) for real. An optimizer without that
     entry (the natural-gradient family) falls back to (1) then
     `optimizer.update`.
- Measured on the camembert FWI (FEM Q2, 3 frequencies x 21 shots), seconds
  per L-BFGS step: 4.3 when each step evaluated its start, the optimizer's own
  gradient, a trial and the loss after the step; 1.5 with one evaluation per
  step (the trial), trajectory identical.
- The cached evaluation used the previous step's samples: exact when the
  samples are the full data (a mean does not see their order), as in an
  inversion; with random subsampling each step's start is scored on the
  previous draw. `resample=False` makes it exact.
- The space's contract: a `warm_state` pytree (frozen, never declared
  trainable) and `with_warm_state(state, rebuild=False)`, which step (1)
  differentiates through.
- `build_one_step_optim(persistent=True)` is the fallback route for a
  hand-written loop (the 3D advection study keeps its own per-epoch
  bookkeeping): step (1) then `optimizer.update`, every step. Spaces that
  carry the contract: `FWIApproximationSpace`, and
  `DGEllipticApproximationSpace(warm_start=True)`.
- It returns the last iterate, not the best scored one: the persistent loop
  scores each step's start, so its best scored point is one step behind, and
  a caller continuing from it would throw that step away (and pair the L-BFGS
  memory with a step it never took). The last iterate keeps its warm state, so
  a following call continues exactly where this one stopped.

### Projectors built alike, new data: no recompilation (2026-11-20)
- Reported by ROM L (`rom/notes/training_l.md`): a new `Projector`
  recompiled its training (2 programs, 4 with a new draw) at equal weights
  and data. Measured causes, from a diff of the treedefs of two projectors
  built on the same objects: `evaluator`, `losses_function`,
  `grad_loss_function` (in the projector's and the optimizer's aux_data)
  compared by identity -- an `Evaluator` is a plain object, the two functions
  were closures over `self` under a fresh `jit` --; the `TensorizedSampler`
  and its samplers by identity too; and a `DataSampler` was no pytree, so its
  data were compile-time constants of `_scan_train` and `_draw_sample`.
- Now (root CLAUDE.md, value equality in the aux_data):
  - `DataSampler` and `TensorizedSampler` are `ScimbaPytree`s: the data are
    traced leaves, the rest static. The samplers of `integration/` compare by
    `value_key` (`SamplerEquality`, integration NOTES).
  - The losses function is `_shared_losses(_ProjectorLosses(self))`: an
    object holding what the loss reads (model, evaluator, weighted losses,
    `one_loss_by_equation`), equal by value, and an LRU cache that hands two
    equal ones the same jitted function. The gradient comes from the
    existing `_memoised_grad_loss_function` (keyed by that function), DSGNAR
    gets the shared object's `assembly_post_sampling`. The body of
    `Projector.assembly_post_sampling` became the module function
    `_assembly_post_sampling`: a subclass that changes the assembly
    overrides `build_losses_function` (the batched projectors already do).
  - `Evaluator` compares by value (`KeyEquality`, key computed on first use).
- What the keys must cover is what the functions bake in (they close over
  the construction-time objects, not over the traced projector): too coarse
  a key reuses an executable with another problem's constants, silently.
  - The model: its whole value (`model_value_key`: treedef, array digests),
    EXCEPT the data of its data residuals (`data_args_dyn`, `data_vals`),
    compared by shape: only the samplers read them (grep of 2026-11-20). A
    residual whose formula reads its own data would have to change this.
  - The space: its structure, its frozen leaves by value, its active ones by
    shape (`space_value_key`, through the partition). An evaluator that baked
    an active parameter would already train wrongly; a frozen table read from
    `self` in `create_variables` (a mesh, a basis) is legitimately baked.
    Active by shape is what lets a warm start (new weights, new projector:
    `sample_fits.project_values`) reuse the training.
  - The weights of the losses, by value (`ScimbaWeightedLoss.weight` is a
    traced child, but the function bakes its own copy):
    `test_other_weights_are_another_loss`.
- A key that cannot be computed (a traced leaf, an unhashable leaf) falls
  back to identity: correct, and recompiles as before.
- Not covered (recompiles, correct): `DataResidual.data_args` of a residual
  built with `batchable_args=False` (the default of `CollocDataResidual`) is
  numpy in the model's aux_data by design (root CLAUDE.md, the batch-axis
  exception), so new observation POINTS recompile; new values do not.
  ROM and `project_values` use `batchable_args=True`: 0. Meshless domains
  (`Square2D`, `Segment2D`) compare by identity: a model rebuilt from scratch
  with new domain objects recompiles (a value equality there is a domains
  decision, not taken here).
- `build_one_step_optim` returns a `partial` of the module-level `_one_step`
  (the projector split as in `_scan_train`): a second build, or a projector
  built alike, compiles 0 (1 before), same losses bitwise, `persistent=True`
  included.
- Measured (CPU, compilations at the first call / second call / new
  projector built alike / new data of the same size; ms/epoch, min of 3):

| case                                       | before        | after         | ms/epoch before -> after |
|--------------------------------------------|---------------|---------------|--------------------------|
| PINN Laplacian 2D, ENG, `project`          | 7 / 0 / 1 / - | 7 / 0 / 0 / - | 1.11 -> 1.06             |
| same, Adam                                 | 7 / 0 / 1 / - | 7 / 0 / 0 / - | 0.23 -> 0.24             |
| ROM coders (`coder_projector`, 20 ENG)     | 3 / 0 / 2 / 2 | 3 / 0 / 0 / 0 | 1.32 -> 1.31             |
| closed scheme (`test_closed_scheme_training`) | 6 / 0 / 1 / 1 | 6 / 0 / 0 / 0 | 1.09 -> 0.79 (noise)  |
| `project_values`, 20 ENG, warm start       | 14 / 2 / 2 / 2 | 14 / 0 / 0 / 0 | 11.3 -> 0.15 (per call / 20) |
| `EnsemblePINNProjector`, 3 members         | 4 / 0 / 2 / - | 4 / 0 / 0 / - | 0.29 -> 0.27             |

  Losses equal bitwise before / after (PINN, ROM, closed scheme, ensemble)
  and between the first and the new projector. Torch (eager and
  `SCIMBA_TORCH_COMPILE=on`): a data fit runs, the losses of JAX to rounding,
  and a new draw costs no compilation either.
- The data now travel in the projector's checkpoint (`save`/`load`): a
  projector with data samplers saved before this change no longer matches
  the structure (`load` warns and returns a copy).

## Partition of the parameters (`partition_parameters.py`)

### `default_partition` moves everything
- Everything is active, `dofsl` included when the space holds variables, and
  `dofsl` is an intermediate variable (solved for, never optimised). It is the
  default of the optimisers called directly; the `Projector` defaults to
  `auto_partition`, which moves only what is declared `trainable`. Pass
  `partition=auto_partition, combine=auto_combine` to an optimiser handed a
  space holding variables.

### Role and location are two markers
- `dynamic()` is deliberately not the marker the partition reads. In
  `ScimbaPytree` it says where a field goes (the pytree children), not what an
  optimiser may move. Measured on its 22 uses in the library, it carries
  `Projector.key`, `losses_history` and `best_loss`: a partition built on it
  would hand the random key and the loss history to the optimiser.
  Location: children / aux_data (`dynamic()` / `static()`); role: optimised /
  frozen (`trainable`).
- There is no default by type (not for `ScimbaModule`, not for anything): a
  leaf is active only because the field holding it declared itself.
- `trainable` and its attribute live in `scimba_pytree` because the class form
  needs `__init_subclass__` to collect it; re-exported here so the partition
  reads as one module.

### `trainable_boundary`: three answers
- `True` (whole subtree active), `False` (whole subtree frozen), `None` (not a
  boundary, keep descending). A negative mark has to be a barrier, not merely
  "not selected": networks nest (an `MLP` is a `ScimbaModule` whose layers are
  `ScimbaModule` too), so a walk that only stopped on the positive answer
  would exclude a network and pick its layers back up one level down. Caught
  by `test_a_marker_overrides_the_default`, which found 105 weights where it
  expected none.
- "A `ScimbaModule` is trainable" was the first version and is wrong: a
  module can hold frozen weights (a LoRA backbone, a fixed random-feature
  block) and a type cannot know. The declaration is per field; an unmarked
  node answers `None`.

### `_leaf_status`: `trainable` is a door, not a paint
- A leaf is active iff the field that holds it was declared `trainable(True)`
  on the class that owns it (`Linear.weight`, `Linear.bias`,
  `SIRVectorField.beta`). Nothing else activates: not the node type, not being
  a `jnp.ndarray`, not inheritance from an enclosing object.
- Why inheritance had to go, measured: the previous rule painted a whole
  subtree active from one mark on the model, so any array inside a network
  became a parameter. That is how `PeriodicGSymplecticNet.period` (the spatial
  period, pure geometry) ended up in ENG's Gram matrix. It is the same object
  in the network and in each layer, and `_split_on_trainable` then
  deduplicated active leaves by identity, which does not survive a pytree
  round-trip: `n_theta` was 1145 outside the jit and 1170 inside, and the Gram
  assembly failed with `add got incompatible shapes (1145, 1145), (1170, 1170)`.
- The walk, at each node: (1) an explicit `trainable(obj, False)` is a
  barrier, the whole subtree is frozen whatever it declares (keeps "train flow
  i, freeze the others" and "freeze this block" expressible; freezing is the
  safe direction); (2) a plain container (list, tuple, dict) is transparent
  and carries the declaration of the field that held it, so
  `w = trainable(True)` over a list of arrays activates the whole list; (3) a
  `ScimbaPytree` re-decides with its own per-field declarations, an undeclared
  field is frozen. Traversal is free: `Rk2Flow.F`, `MLP.layers`,
  `AbstractApproxSpace.models` declare nothing and are walked through.
- `trainable(obj, True)` (instance form) no longer selects anything; kept
  because it reads as documentation and costs nothing.
- Instance roles (`trainable(..., field=)`) are read after the class ones, so
  the instance wins.
- A class that flattens by hand cannot declare per field (no names to match).
  It raises instead of freezing in silence: the class form
  (`dofsl = trainable(True)`) and the instance form
  (`trainable(obj, True, field="dofsl")`) used to go unread there and left the
  field frozen without a word.

### `_FrozenPart` is a pytree class, not a tuple
- The optimisers carry `frozen_params` inside a `jax.lax.while_loop` state
  (the Armijo line search of the physics-informed optimisers, ENG's
  included: `_build_armijo_linesearch_with_diagnostics` in `optimizers.py`;
  named rather than a line number, which went stale), and a `while_loop` accepts only
  JAX types: a raw `PyTreeDef` fails with "is not a valid JAX type", which is
  what the first version did. The frozen arrays are the children, the
  structure (treedef and slot map) is `aux_data`: hashable, compared by value,
  never traced.

### No deduplication of shared active leaves
- An earlier version collapsed active leaves that were the same Python
  object, so that a model handed to five patches reached the optimiser as one
  parameter used five times. That property does not exist inside a `jit`: a
  pytree round-trip replaces the shared object by N distinct tracers. Measured
  on a container of four patches sharing one 129-real network: 129 outside
  the jit, 516 (= 4 x 129) inside, 129 after `auto_combine`. `n_theta` then
  differed between where it is computed and where the Jacobians are built,
  and the Gram assembly failed with `add got incompatible shapes (1044,), (261,)`,
  deep in the optimiser.
- `_reject_shared_active_leaves` refuses it up front, loudly. Genuine sharing
  is structural: the container owns one copy (`shared_pde`). Frozen leaves are
  not checked: never counted as parameters, sharing one costs nothing (a
  spatial period handed to a network and to each of its layers).

### `auto_partition`
- The declarative replacement for the six hand-written partitions this module
  used to carry, which each named the objects to keep or freeze. A list only
  freezes what someone thought of; this asks each node, so adding a dynamic
  field anywhere needs no new partition.
- The invariant to test: the number of active reals equals the sum over the
  declared trainable objects, exactly. A frozen array in the active set is paid
  in the Gram (`O(P^3)`) and, unseen by the residual, is an exact null
  direction. That is what turned a 337-weight coefficient into 1578 active
  reals and let an optimiser deform the mesh instead of learning.
- `auto_combine` puts the active leaves back into every position that held
  them, so the result has the shape of the original space.
## `Evaluator` (`evaluators.py`)
- `_make_value_and_jacrev_theta_partial`: `jax.vjp` returns the primal for
  free, so the residual value costs nothing on top of the reverse-mode
  Jacobian (evaluating it separately would re-run the forward pass). Row
  ordering is identical to `_make_jacrev_theta_partial` (jacrev is itself a
  vmap of vjp over the standard output basis). Used by ENG's
  `grad_from_jactheta` path to get `r` and `J` in one pass.
- The intermediate-value Jacobians use the composed residual's `f_type`
  (after composition with the space's variables), not the PDE's own
  discretization-agnostic `model_type` (e.g. `"x"`). For a bi-level scheme
  (collocation/DG), composition adds a `"dofsl"` slot (`"x"` -> `"x_dofsl"`),
  which is the argument `_jacintval_*_residuals` must detect (vmap axis
  `None`) to wire the theta -> dofsl -> residual chain-rule term of ENG's
  Gram matrix. With the raw PDE `model_type`, `_jacintval_physical_residuals`
  was silently empty whenever the PDE did not mention `"dofsl"` (the usual
  case), and ENG's Gram matrix always missed that term. Same fix for data
  residuals.
- `precomputed`: the residual is rebuilt with the pre-computed values at
  trace time (once per shape change), not at every runtime step. A residual
  that reads pre-computed values (`psi_axis` of a Grad-Shafranov model) must
  read the same ones in its value, its Jacobian and its gradient; without
  them it falls back on its defaults. Without `precomputed`,
  `evaluate_value_and_jactheta_physical_residual` takes the residual value
  from the defaults and the `grad_from_jactheta` gradient is wrong (measured
  1.4e-4 relative on Grad-Shafranov).
- `value_and_jactheta_function` returns the function itself, for a caller
  that applies it batch by batch (a sketched optimizer scanning over
  macro-batches).

## Unknown options are refused (`Projector.__init__`, 2026-10-03)
- The options a `Projector` does not consume go to its optimizer, which reads
  them with `kwargs.get`: a misspelled one was ignored silently. Four examples
  wrote `matrix_reguarization` / `matrix_regulazition` and ran with the
  default; eleven more passed options no class reads (`one_loss_by_equation`,
  `one_loss_per_residual`, `alpha`/`beta`/`learning_rate` to ENG,
  `learning_rate` to SS-BFGS).
- `check_options` (`utils/options.py`) collects the literal names of every
  `kwargs.get/pop/[...]` in the source of the projector's and the optimizer's
  classes (their MRO) and raises a `TypeError` listing the accepted ones. No
  list to maintain: a new option is accepted as soon as a class reads it.
- The dead options were removed from the examples rather than given their
  intended values: applying them made the examples worse (parametric Poisson
  ENG loss 1.3e-6 -> 3.4e-5 on the square and 2.3e-8 -> 1.5e-6 on the disk
  with 5e-4; `heat_nd` L2 5.5e-5 -> 0.36 with 1e-8). The examples had been
  tuned, unknowingly, with the default 1e-6.

- The space is dropped once the key is computed (`__init__`, 2026-11-28).
  The key is all that is read of it after `__init__`, and an `Evaluator` is
  static: it lives on in `_shared_losses`' `lru_cache(256)` and in the jit
  caches (treedefs of the losses), so holding the space there kept every
  space a run ever built. Measured on an FWI ladder (scimba-waves faulted
  survey, 3 stages, 13 frequencies at the end): each stage's starting space
  stayed alive with its preconditioners and frequency caches, live arrays
  3.7 -> 2.6 GB at the last stage and the peak footprint 13.1 -> 8.2 GB.
  The key is computed eagerly, at the cost it had on first use.

## Right-hand side of the wrong size (`Evaluator.evaluate_rhs_physical_residual`, 2026-10-03)
- `f_rhs` must return one value per point or one per component of the
  residual; anything else raises. The MSE broadcast `(n, 1) - (n, 2)`
  silently: `magnetostatic_2d` wrote `lambda x: x * 0.0` (size 2 in 2D) for
  size-1 Laplacian residuals, and only the analytic ENG gradient refused it.
  Shapes are static: the check runs at trace time.
- The `lambda` of the branch without vmap axes closed over the comprehension
  variable `label`: every such right-hand side called the last residual's.
  Bound by `label=label` now.

## Cleanup of 2026-10-04
- `Projector.plot` (deprecated in favour of `plot_abstract_approx_space(s)`)
  had only a commented-out caller; removed with `_format_weight`, which had
  none. `PhysicNOProjector.plot` is still used by the operator examples.
- The JAX projectors took the tqdm width from `scimba_torch.utils.environment`;
  the package `__init__` of `scimba_torch` imports torch, so every JAX run
  loaded torch. The stdlib-only helpers now live in
  `scimba_common.environment`. Importing `projectors.py`: 1.32 s / 351 MB ->
  0.72 s / 204 MB. `scimba_common.plots` still imports `scimba_torch`
  unconditionally (JAX optional, torch mandatory): any JAX script that plots
  still loads torch.
- `EnsemblePINNProjector.project` raised `AttributeError` from d87a3d1d on
  (2026-09-22), which moved `_make_tuple` from a `Projector` method to
  `utils.format_tensor`; the tests only built the ensemble. They now compare a
  member's loss with a plain `Projector`'s and run `project`.
- `partition_parameters` imported the DG space for nothing, hidden from ruff
  by `# noqa E501`: without the colon, ruff reads a blanket `noqa` that also
  silences "unused import". `ruff check --ignore-noqa --select F401` lists
  what that form hides.
- `Evaluator`: physical and data residuals get the same four batched
  functions; `_residual_family` builds them once for both kinds.
- `DiscretePINN.build_pdes`/`rhs_builders` were never read by `solve`, which
  rebuilds each stage at its own time (`build_implicit_pde_for_stage`).
- Open: `PhysicNOProjector` and `EnsemblePINNProjector` repeat
  `Projector.assembly_post_sampling` with the PDE as an extra argument;
  `NOProjector.project` syncs with the host every epoch (best-loss test in
  Python), where `Projector` trains in jitted chunks.

### Persistent warm state across calls, and trial points chained (2026-11-27, FWI)

- `project_persistent_state` called chunk after chunk (the FWI checks its
  stopping rules every 5 steps) evaluated the accepted point again at the
  start of every call: the cache of the accepted point's evaluation lived in
  the scan's carry and died with it. Measured on the camembert (scimba-waves):
  one evaluation in five, 0 Krylov iterations each (warm from the solution)
  but the assembly, the pullback and the reading of the receivers, about
  0.45 s. The cache is now returned by the persistent scan and handed to the
  next call (`Projector._scimba_resume`, `_scimba_` so that the projector's
  pytree, hence the step program's key, does not see it) when that call is
  given the space the previous one returned (`is`); any other space starts
  from an empty cache, built outside the scan (`_empty_cache`, weak types
  stripped: the first call and the next ones share one program). Same
  iterates bit for bit: the refresh it replaces started from the solution
  and returned it.
- `_Evaluate`: a space with a true `chains_trial_states` (and
  `warm_state_for_trial(state)`) has each line-search trial start from the
  previous trial's solutions; the line search hands its carried `aux` to a
  `value_and_grad_fn` whose `chains_aux` is true (`line_search.py`). Without
  it nothing changes.
