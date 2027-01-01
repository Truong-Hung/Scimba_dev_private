# nonlinear_approximation/numerical_solvers: Batched and multi-time projectors

Themed part of the design notes of this folder (index: `../NOTES.md`). Sections are verbatim, in chronological order.

## Batched projectors (`batched_projectors.py`, 2026-11-04)
- The "NO" in `NOProjector` / `PhysicNOProjector` was wrong: the same projectors
  train ROM closures and hybrid FEM/DG models. Two classes by spatial nature of
  the output, one shared base. The loss is the double integral `E_s int_Omega`
  (problems `s`, points `x`); ENG and co. take rows `(s, i)` with the loss's own
  weights.
- `AbstractBatchedProjector` (shared, written once): `_init_losses` (losses,
  `partition`, `combine`), `_build_optimizer` (native, or ENG/MFENG/ANaGRAM with
  a row provider; custom instance with a warning), `_run_epochs` (tqdm, best
  iterate, history, rebuild through `tree_unflatten` + attribute assignment of
  the trained object, losses, optimizer, best loss, key), `save` / `load`.
  Fields stay declared in the concrete classes (the pytree classification is
  per class).
- `DiscreteBatchedProjector` (`discrete_batched_projectors.py`, was
  `NOProjector`): one call gives the whole field, rows `(s, node)`
  (`DiscreteResidualRows`: Jacobian per sample on the fixed entries, `jacfwd` if
  `n_theta <= M` else `jacrev`, vmapped over the minibatch). `inputs` may be a
  pytree (a batch of models); `GridEvaluation` turns a hybrid
  `GalerkinSolverOperator` into such an operator (one solve per model, then the
  expansion on the grid). Data-only by design (decision 2026-11-04, see
  below); node subsampling is `nodes_per_sample`.
- `ContinuousBatchedProjector` (`continuous_batched_projectors.py`, was
  `PhysicNOProjector`): body unchanged, see the section below.
- Old names: `no_projectors.NOProjector` and `physic_no_projectors.PhysicNOProjector`
  are plain aliases (same class objects) with the helpers re-exported. Checked
  against the previous commit on a discrete MLP (Adam, SS-BFGS) and the
  continuous DeepONet (Adam, SS-BFGS, ENG, MFENG): loss histories and final
  parameters bit identical, step times equal (0.9 to 3 ms, same within noise).
- Fixed 2026-11-04: `_memoised_losses_function` was keyed by the
  `ProjectorLosses` value, which ignores the weights' values, so a second
  `DiscreteBatchedProjector` with another `weight` reused the loss (and its
  constants) of the first one: the weight was silently not applied. The key now
  includes the weights as floats (`_weights_key`); same weights still share one
  compiled function. Only the discrete projector was affected: the PINN
  `Projector`, `ContinuousBatchedProjector` and the ensemble build their loss
  as a per-instance closure over `self.losses`, never memoised by value.
  Regression test in `test_discrete_no.py`.
- `nodes_per_sample` (discrete) is `points_per_model` of the continuous
  projector on the entries of the field: `draw_rows_without_replacement` and
  `ROW_INDICES_KEY` live in `batched_projectors.py` and both row providers use
  them. The rows are `(s, n of M entries)`, selected inside the residual
  function (so `jacrev` pays `n` cotangents), the weights come from the
  `S n` row count; the line search still sees all entries. Off (None or
  `n >= M`) the key is not split: bit identical (tested).
- The discrete `ENG` direction was checked against dense `jacfwd`: gradient
  4e-16, direction 3e-14 relative (tolerance 1e-9).
- DECIDED 2026-11-04 (Franck): no physics terms on `DiscreteBatchedProjector`.
  The discrete projector takes data losses only; a physics loss goes through
  `ContinuousBatchedProjector` (as `laplacian_1d_dg_patchwise_bases.py` does).
  The analysis below is kept as the reason, not as a plan.
- Design question for physics terms on discrete fields (rejected, see the
  line above). A discrete projector is data-only: rows `(s, node)` of
  `G_theta(a_s) - u_s`. A FEM/DG residual on DOFs would be rows
  `(s, k) = (A_s(theta) beta_s - b_s)_k`, `beta` the output (DOFs). Open
  points: (1) which operator gives the rows: the model's own weak form
  assembled on the DOFs (the scheme of the hybrid operator, i.e. the
  `GalerkinSolverOperator` encoder), with the output of the network as `beta`
  instead of the solver's solution; for a grid NO there is no scheme and a
  finite-difference/FEM residual of the sampled field has to be provided as a
  `ParamFunction` on the nodes. (2) quadrature weights: the residual of row `k`
  is a coefficient of a test function, not a point value, so the Gauss-Newton
  weights are not `1/(S M)` of a mean; a norm has to be chosen (Euclidean on
  DOFs, or the dual norm `M^-1` of the mass matrix, which makes the loss a
  discrete `L^2` residual norm and the rows `M^{-1/2} r`). With a point
  quadrature of the strong residual the continuous-style weights apply. (3)
  interplay with `GridEvaluation`: `GridEvaluation` evaluates the expansion on
  a grid after a solve, so its output is already the solution; a physics term
  would instead bypass the solve (the network outputs `beta`, or the learned
  basis is kept and `beta` is a free variable) and use the scheme's matrix
  `A_s(theta)` whose dependence on the learned basis is the Jacobian already
  computed by the solver's implicit-function backward.
- The progress bar postfix of the discrete projector is now the continuous one
  ("first loss -> best loss").
- Torch: see the report; nothing changed there.

## `DiscreteBatchedProjector` (`discrete_batched_projectors.py`, ex `NOProjector`)
- The counterpart of `PhysicNOProjector`, deliberately much smaller: no
  physical model, no domain sampler, no residual; pairs `(u, v)` of discrete
  functions and an operator to fit to them.
- What the abstract operator's silence about shapes buys: the operator is
  written for one sample and the module adds the batch axis with `jax.vmap`,
  so nothing needs to know how the points are laid out; the loss compares the
  whole output to the whole target without splitting channels, for the same
  reason. A parametric simulation is the pair (discrete function, parameters);
  everything after the sample axis is the architecture's business.
- The optimisers are the library's own: they take any pytree as their
  "space", so the operator is handed to them directly. `project` mirrors
  `Projector.project` (same argument order, same return).
- `_one_step` is defined at module level on purpose: a step function rebuilt
  at each call is a different function for JAX, and no compiled executable is
  reused, not even between two trainings of the same operator.
- `_memoised_losses_function` is memoised for the same reason: a jitted
  closure rebuilt per projector is a different object to JAX, lands in the
  optimizer's `aux_data`, and identity comparison there means two trainings
  share no compiled step. The cache key works because `ProjectorLosses`
  compares by value (derived by `ScimbaPytree`), which needs the loss
  functions themselves to be shared: hence `_squared_error` and friends at
  module level in `losses.py`.
- The dataset is `jnp` (children, traced) and travels as an argument, never
  as a closure: in the `aux_data` or a closure it would be a compile-time
  constant baked into the HLO.

## `ContinuousBatchedProjector` (`continuous_batched_projectors.py`, ex `PhysicNOProjector`)
- After training, the new projector is rebuilt from `tree_flatten`: the
  children are `(*declared, *dynamic_by_value)`. The five declared fields
  (space, losses, optimizer, best_loss, key, in that order) are replaced and
  the tail is kept as is. A hard-coded 5-tuple assumed nothing came after:
  once `model_sampler` became a child (it carries the batched models, hence
  `jnp`), the tuple dropped it from the rebuilt projector, and the following
  `load` refused the structure without a useful message.

### ENG and co. on a neural operator (`PhysicNOResidualRows`)
- A physics NO loss is a double integral, over the law of the input
  functions and over the physical domain, both by Monte Carlo today: the
  `ScimbaMSE` of a label is a mean over the `(S, N)` entries of the batch. Its
  Gauss-Newton matrix is `sum_s sum_i w r_{s,i}' r_{s,i}'^T` with the weights
  of that mean: rows (model `s`, point `i`) stacked label by label, so that
  `scaled_system` and `_mse_row_scale` (shared with the PINN path) find
  `n_colloc = S N` and apply the loss's own weights. No `1/S` or `1/N` is
  written here. Same structure as a parametric PINN, whose rows are pairs
  `(x_j, mu_j)`: the input function plays the part of `mu`.
- What differs is practical: one operator forward pass gives all the points
  of a model, so the Jacobian is taken model by model (`jacfwd` when
  `n_theta` is at most the rows of one model, `jacrev` otherwise) and vmapped
  over the models. A per-point Jacobian (the `Evaluator` route) would re-run
  the encoder and the propagator at every point.
- The batch of models travels inside the sample dict (`BATCHED_PDES_KEY`):
  the physics optimizers take `(space, sample_dict)` and their line searches
  re-evaluate the loss with that same dict; a third argument would have meant
  touching every line search. The native optimizers keep the third argument.
- The provider takes the evaluator's place in the optimizer (it is in the
  aux_data, compared by identity, built once per projector, so the epochs share
  one executable). `_residual_jacobians` and `ENGOptimizer._n_rows` ask it
  first; the PINN path never has these attributes, so its results are
  unchanged. Its `physical_model` exposes the residual dicts only: the model's
  `pre_computation_without_diff` runs per model inside the assembly, never on
  the packed dict.
- The mini-batch of samples of a step is `n_models` (the `ModelSampler` draws
  that many models per step): the Gram is then an unbiased Monte Carlo
  estimate of the `s` integral, as for the loss. One Gram per sample with
  averaged steps is not offered: it is the natural gradient of no metric.
- DSGNAR (reads the evaluator's per-label functions) and RATATAM (its own
  residual structure) are not wired; asking for them raises.
- `points_per_model` (2026-11-04): the loss points of a step are `n_colloc`
  uniform random points of the domain, drawn afresh each step and shared by
  the `S` models of the step (`DomainSampler`, not the FNO grid). With the
  option, the rows of ENG and co. use `n` of them per model, drawn without
  replacement and independently per model (`draw_row_indices`, in the step,
  from the step's key). The weights follow from `_mse_row_scale` with `S n`
  rows: the subsampled sum is an unbiased estimate of the step's loss (tested
  by exact enumeration). Residuals, Gram and analytic gradient read the same
  rows, which the points-side push-through `A^T (A A^T + eps I)^-1 2 b` needs.
  The line search still evaluates the step's loss on all the points.
  "Full gradient + subsampled Gram" needs no code: `grad_from_jactheta=False`
  gives the autodiff gradient of the full step loss, and the parameters side
  (or Woodbury on the points side) solves with the subsampled Gram; MFENG
  always works that way. The points are gathered before the evaluation (each
  model's decoder runs on its `n` points only), so the cost is that of `n`
  points, not `N`. When no label is subsampled (option None, or a count at
  least every label's) the key is not split: the steps are bit for bit those
  without the option. The parametric PINN (`Projector`) has no counterpart:
  its rows are already independent pairs `(x_j, mu_j)` and `n_colloc` is the
  row count.
- Measured 2026-11-04 (one seed, optimizers doc page 5): adapters (P 299 to
  619, S = 1) ENG reaches 1e-2 in 10 to 30 epochs and rounding level where
  SS-BFGS ends at 7e-3 to 1.7e-1 out of distribution; full FNO pre-training
  (P = 16 878, 128 inputs, 180 s each): Adam 2.3e-2, ENG on S = 4 inputs per
  step (800 rows, points side, 0.35 s/step, +0.5 GB) 3.0e-4, MFENG on S = 32
  (CG capped at 50, never converged to 1e-6) 1.6e-3.

### Forward or reverse mode for the rows (`rows_jacobian`, 2026-11-29)
- Both batched projectors chose `jacfwd` when `n_theta` was at most the rows
  of one model. A solver operator's propagator is a `custom_vjp` (implicit
  differentiation of the solve), which has no forward rule: with fewer
  parameters than rows (a per-cell SUPG `tau` with 256 values against 289
  nodal rows, a single scalar coefficient) ENG failed at trace time with
  `can't apply forward-mode autodiff (jvp) to a custom_vjp function`. The
  SUPG example only escaped with 353 parameters against 289 rows.
- `rows_jacobian(compute, n_theta, n_rows, model)` decides in one place, two
  ways, both generic: a model declares `supports_forward_mode = False`
  (`GalerkinSolverOperator` does, class attribute, read on the model, the
  `models` of a space and the `operator` of a `GridEvaluation`), which skips
  forward mode without tracing it; and a forward trace refused by the
  backend (the JAX `custom_vjp` message, torch's "jvp is not implemented")
  is retried in reverse mode, so a model that holds a reverse-only rule and
  declares nothing still trains. Only those refusals are caught: any other
  error of the forward trace is raised as before.
- Reverse mode costs one cotangent per row (`n_rows` vjps vmapped), forward
  mode one tangent per parameter: the declaration keeps the cheaper choice
  for every model that can take it, and the size rule is unchanged.
- A custom forward rule for the solve (the tangent `du = -J^{-1} dF/dtheta
  dtheta`, a `custom_jvp`) would let forward mode through; not done, the
  reverse fallback answers the case at hand.
- Tests: `test_supg_weak_form.py::test_rows_jacobian_falls_back_to_reverse_mode`
  (a tiny `custom_vjp` of 3 inputs, 5 rows: `jacfwd` raises, `rows_jacobian`
  returns the reverse Jacobian; a space holding a solver operator declares
  no forward mode) and `test_free_tau_fitted_through_the_solve_fewer_params_than_rows`
  (a `FreeSUPGTau` of 1 and of 8 values fitted through the solve on 9 rows,
  which failed before).

## `MultiTimeProjector` (`multi_time_projector.py`)
- `model_factory` captures the PDE parameters by closure: only the time
  window and the IC change per call. `projector_factory` is written in the
  calling file and controls optimizer, weights, etc. per window.
- Typical usage:

```python
spaces = [
    ApproximationSpace({"t": 1, "x": 2}, [(MLP(..., key=k), "field", 2)], ...)
    for k in keys
]

sampler = TensorizedSampler(
    [UniformTimeSampler((0., 1.)), DomainSampler(domain_x), ...],
    model_type="t_x_mu", bc=False, ic=True,
)

def model_factory(t_start, t_end, f_ic_rhs):
    return GrayScottND(..., time_domain=(t_start, t_end), f_ic_rhs=f_ic_rhs)

dt = 0.1
windows = [(i * dt, (i + 1) * dt) for i in range(10)]
mtp = MultiTimeProjector(
    windows=windows,
    model_factory=model_factory,
    spaces=spaces,
    sampler=sampler,
    f_ic_0=my_ic,
    key=jax.random.key(0),
    n_epochs=500,
    n_colloc=5000,
    weights={...},
)
```

## `MultiTimeProjectorScan` (`multi_time_projector_scan.py`): experimental

### Verdict measured on CPU (2026-08-30)
- Gray-Scott 2D, 7 windows x 1000 epochs, MLP [12]*5, ENG. The goal is met
  (7 compilations -> 1, correct initial condition, correct `n_theta`) but the
  net result is negative on CPU: 871 s against 820 s for
  `MultiTimeProjector`, +6 %.
- One compilation costs 2.6 to 3.1 s, not the ~9 s first estimated, so the 7
  compilations weigh 2.3 % of the run: the gain was capped at 2 %.
- The class costs +4.7 % per step: about 4.4 % from the `scan` itself
  (same IC, `project` 109.9 ms against `project_scan` 114.8 ms) and about
  1.1 % from the IC as a data residual. The exact mechanism of the scan
  overhead is not isolated; main suspect: tracking the best space, a
  `jnp.where` over the whole parameter pytree at each step where `project`
  does a Python reference assignment.
- Break-even: `6 C > N_steps x delta_s`; here 18.5 s against 36.4 s, lost by
  a factor 2. It would need `C > 6 s` per compilation.
- On GPU the conclusion probably reverses (not measured, no GPU at hand): `C`
  goes up (slower XLA/GPU compilation), `s` goes down (the step is dense BLAS,
  ~10 GFlop in float64), and `project` synchronises with the host at every
  epoch for its `new_loss < best_loss` test: invisible at 110 ms per step, but
  a pipeline broken 7000 times at 10 ms per step. The `scan` has no sync.
  That is where the class should be re-evaluated.
- The IC points being fixed per window, the first two junctions degrade by a
  factor 4 to 5 on `v` (4.9e-03 against 1.1e-03), where the solution varies
  fastest; from t = 0.30 on it is equivalent.

### Why everything that changes per window goes through `sample_dict`
- `Projector.__init__` builds its `losses_function` as a closure over `self`,
  and the optimiser keeps it in its `aux_data`. The loss reads the model
  captured at construction, never a model handed over later as a traced
  argument. Measured: mutating the captured model's initial condition between
  windows left every window fitting the first window's IC at the first
  window's time, loss `4.5e-08` while the actual junction was `1.5e-01`,
  silently. Hence `model_factory` is called once and the model never mutated.
- The time window travels as a traced offset. The sampler draws a local time
  in `[0, dt]` (it lives in the static aux_data, and `UniformTimeSampler`
  casts its bounds to Python floats, so they cannot be traced) and
  `_ShiftedProjector` adds `t_offset` to the sampled column; the network still
  sees global time. Sampling `tau` uniformly in `[0, dt]` and adding `t_k` is
  the same law as sampling in `[t_k, t_k + dt]`: exact.
- The initial condition travels as data. A physical initial residual gets its
  right-hand side by calling `f_rhs` inside the graph, which bakes the
  previous window's network into it; `_ICDataResidual` reads it from
  `sample_dict[label][-1]` in `assembly_post_sampling`. The previous window's
  network is evaluated outside the graph, so its weights never enter it, and
  the graph cannot tell an analytical IC from a network one: window 0 shares
  the executable too, and the whole run compiles once. The `data` given to
  `_ICDataResidual` only fixes shapes; the values are injected by
  `_ShiftedProjector.build_sample_func`. The IC keeps the label of the
  initial residual so a `weights` dict written for `MultiTimeProjector` works
  unchanged.
- Cost: the IC collocation points are drawn once per window instead of at
  every epoch (precomputing the IC values requires the points). Interior and
  boundary points are still resampled at every epoch, inside the graph.
- What the scan imposes (checked in the constructor): `n_epochs` is the scan
  length and the collocation counts are sample shapes, so both are single
  ints (a per-window value would mean a per-window compilation); the windows
  all have the same length.

### Per-window state
- `MultiTimeProjector` gets a pristine state for free by building a new
  Projector per window; here the projector is reused, so `_reset` restores it,
  and not only for fidelity: the loss history grows (`f64[0,2]` then
  `f64[1000,2]`) and `best_loss` comes back from the jit strongly typed, each
  a new cache key, i.e. a recompilation.
- Rebuild rather than mutate: the previous window's projector is kept in
  `self.projectors`, and mutating it overwrote the loss it had reached
  (measured: every window but the last read back `inf`).
- `project_scan` dispatches asynchronously: without reading `best_loss`
  before the clock, it measures the dispatch (measured: 0.0 s windows).
- `warm_start` defaults to False so that a comparison run changes one thing at
  a time.
