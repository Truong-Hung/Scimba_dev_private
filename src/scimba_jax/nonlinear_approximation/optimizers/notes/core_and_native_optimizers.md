# nonlinear_approximation/optimizers: Core and native optimizers, line search, schedules

Themed part of the design notes of this folder (index: `../NOTES.md`). Sections are verbatim, in chronological order.

## Core optimizers (`optimizers.py`)

### Dense solvers
- `solve_cholesky`: the ENG Gram matrix is SPD once regularised, so Cholesky
  is the cheapest exact solver: O(m^3/3) flops against O(4m^3/3) for QR.
- `GRAM_SOLVERS`: new entries (e.g. preconditioned CG) only need the
  `(A, b) -> x` signature.

### Executable sharing between identical optimizers
- `_memoised_grad_loss_function` is memoised and closes over its arguments,
  not over `self`. Built per instance, as it used to be, it was a fresh
  function object every time; in `aux_data`, where JAX compares by identity,
  that alone made two optimizers built the same way different keys, so no
  compiled step was shared between two trainings. Same reason as `_one_step`
  at module level in `no_projectors.py`.
- `linesearch_fn` and `loss_batched_on_theta_fn` are methods, not closures
  built in `__init__`: stored, they sat in the aux_data and compared by
  identity, so two optimizers built identically never shared a treedef and
  every new optimizer recompiled its step (measured on DSGNAR: 1.5 to 3 s per
  construction). A closure also kept reading the optimizer as it was built,
  not the one it is called on.

### Where the space is stored
- `AbstractOptimizer` reads `space` and does not store it. Only the
  physics-informed branch reads a stored space (four
  `self.partition(self.space)` sites plus ENG's Gram assembly), so it keeps
  its own copy. On the base class it was a frozen snapshot of the initial
  weights that no step read: `tree_unflatten` copies aux_data unchanged, so it
  never followed the training.
- What this does not buy, measured, so nobody re-derives the hope: it does not
  shrink the compiled program. `NOProjector._one_step` is jitted with the
  optimizer as an argument, which suggested the weights would be inlined as
  HLO constants; they were not. An aux_data entry lives in the treedef (hashed,
  used to rebuild the object); it only becomes a constant if the traced code
  reads its arrays, and nothing does. Measured on a 3-level U-Net: 1028 jaxpr
  equations and 0 constants, before and after. Nor did it restore executable
  sharing alone (still one `_one_step` compilation per training), because
  `grad_loss_function` was a fresh `jax.jit` closure per instance: that
  needed the memoisation above, which needed
  `NOProjector.build_losses_function` to stop returning a fresh jit.
- In `AbstractPhysicInformedGradientDescent`, `space` and `losses` are
  templates (what `self.partition(self.space)` unravels into; the losses whose
  weights the traced code reads), not state: the space being trained is an
  argument of every step. They stay program constants whatever arrays they
  hold: boxed out of the pytree (`StaticRef`), where the writing alone would
  put them in the children.

### Line search options (`AbstractPhysicInformedGradientDescent`)
- Options taken from the Lyapunov line searches (LC/LCD) of Bensaid, Poette,
  Turpault 2024.
- `linesearch_on_failure`: `"keep_current"` (default) keeps the current
  parameters, keeps a step accepted at the last trial, and counts a NaN loss
  as a rejection, as the LC/LCD searches do when they run out.
  `"learning_rate"` is the historical behaviour: a fixed step of 0.02 whatever
  it does to the loss, and a step accepted at the last trial treated as a
  failure. "keep_current" only acts when no trial passes, where the historical
  0.02 step could raise the loss. Refused when given explicitly with another
  search, where it would do nothing.
- `linesearch_warm_start`: start each search at
  `min(linesearch_growth * eta_prev, linesearch_max_step)` instead of 1 (the
  LC search, with a bounded step). Opt-in: it changes every trajectory, and on
  the repository's examples it slows short Armijo trainings down. The stored
  step starts at the cap so the first search starts there. `linesearch_eta` is
  a traced `jnp` child with the warm start, None without (then nothing changes
  in the pytree). `linesearch_max_step` defaults to 1, the natural-gradient
  step; above 1, a step can compensate a direction shortened by the Gram
  regularisation. When the search did not move, the next one starts from the
  smallest step it could have tried rather than 0.
- Without the warm start the searches are called with their historical
  arguments (`_warm_start_args`), so a search supplied or replaced from
  outside (a test stub, a subclass) keeps working.
- `adaptive_matrix_regularization=True` needs the diagnostics of Armijo or
  strong Wolfe. The default search is the logarithmic grid, so the constructor
  switches to `"armijo"` (2026-11-30: with a warning naming the option and
  `linesearch="armijo"|"strong-wolfe"` as the explicit choice; stated in the
  ENG docstring).
- `linesearch_keep_current` (logarithmic grid) is opt-in: it changes the
  trajectory of every run that accepted a rising step. With it, `eta = 0` (the
  current point) comes out of the same batched evaluation and the argmin can
  no longer pick a step that raises the loss; first, so a tie keeps it.
- Logarithmic grid: a non-finite trial is never selected. `jnp.argmin` follows
  NumPy on NaN and returns its index, so one grid step landing on a singular
  system handed back NaN parameters and every later epoch reported NaN: a run
  that looks like a diverging optimizer and is a line search picking the one
  point it should have rejected. Non-finite entries are sent to `+inf`
  (nothing changes when all are finite; the smallest step, index 0, when none
  is).

### Strong-Wolfe and Armijo searches on the space
- Strong Wolfe (Nocedal & Wright 3.5/3.6, bisection variant), with
  `phi(alpha) = loss(theta - alpha d)`: Armijo
  `phi(alpha) <= phi(0) + c1 alpha phi'(0)` and curvature
  `|phi'(alpha)| <= c2 |phi'(0)|`. Each candidate costs one
  `jax.value_and_grad` (phi and phi' in one pass); the number of candidates is
  adaptive, bounded by `nb_max_steps`, instead of the fixed grid. Falls back to
  the lowest-loss candidate at the cap, and to a zero step when `d` is not a
  descent direction.
- The trial `alpha = 1` is the cap of the logarithmic grid; the zoom works in
  `(0, alpha1)`. `alpha = 1` is also accepted when Armijo holds and `phi'` is
  still negative (minimum beyond the cap: the best step in `(0, 1]`). Zoom
  bracket: Armijo failed at 1 -> `(0, 1)` with `phi_lo = phi(0)`; Armijo
  holds but `phi'(1) >= 0` -> `(1, 0)`.
- The diagnostics variants return the number of backtracking/zoom steps
  and whether the accepted step decreased the loss: what an adaptive
  (Levenberg-Marquardt style) regularisation needs to tighten or relax the
  damping, so `adaptive_matrix_regularization` keys off either search. Zero
  zoom evaluations means `alpha = 1` satisfied strong Wolfe outright, the same
  "trust the model" signal as `nbsteps <= 1` for Armijo (`i` starts at 1 and
  counts executed zoom iterations, so `i_final - 1`). The plain variants are
  thin wrappers kept separate so the 3-tuple contract of `update()` (and of
  every subclass using `linesearch_fn` without diagnostics) is untouched.
- `_symmetric_gram`: columns split in `blocks` groups; the
  `blocks (blocks + 1) / 2` products `a_i^T a_j`, `i <= j`, are computed and
  the others are their transposes; each entry is the same dot product as in
  `a.T @ a`.

### ENG (`ENGOptimizer`)
- Step scale (user decision 2026-10-31: kept, documented): `G = A^T A +
  eps I` against the gradient `2 A^T b`, so `eta = 1` is twice the
  Gauss-Newton step and `eta = 1/2` the Gauss-Newton one; the docstring now
  says so.
- `_compute_block_diagonal_preconditioner` added `eps I` to blocks of a Gram
  that already holds it (`2 eps` in total); since 2026-10-31 it inverts the
  Gram's blocks as they are, the `eps` once, as the matrix-free
  `block_diagonal_gram`.
- `grad_from_jactheta`: the loss gradient
  `sum_labels sum_i w_i (2/N_i) J_i^T r_i` from the same per-point Jacobians
  and residuals already needed for the Gram, instead of a separate autodiff
  pass. Saves one full trace at build time and one backward pass per epoch
  (Grad-Shafranov PINN, JET: the autodiff gradient cost 7.6 ms of a ~110 ms
  epoch). Exact only for pure quadratic (MSE) losses, and, like the Gram,
  ignores any gradient through `precomputed` values (stop-gradient-ed
  anyway). `"auto"`: on when every loss is a `ScimbaMSE` (the defaults).
- `gram_solver`: the regularised Gram is SPD, Cholesky ~10x faster than QR
  (`"qr"` is the historical behaviour).
- `gram_assembly`: `"gemm"` is one dense GEMM on the `sqrt(w_i/N)`-scaled
  Jacobian flattened to `(N*size, P)` (needs `w_i >= 0`); it replaced `size`
  vmapped matmuls and a `(P, P, size)` temporary (`"vmap"`, removed on
  2026-10-03: no caller, and its only test compared `"gemm"` with itself).
  `"symmetric"` computes the upper triangle in `gram_blocks x gram_blocks`
  column blocks (`(b+1)/(2b)` of the work). Not bit-identical to `"gemm"`, as
  first written: the same dot products in another order, 9e-16 apart at
  `|G| = 30`, and the diagonal blocks are not exactly symmetric (Cholesky
  reads one triangle).
- Default `"symmetric"`, `b = 2` since 2026-10-03. ENG epoch, CPU (Apple
  Accelerate), Poisson 2D parametric: P = 271 6.5 -> 5.7 ms, P = 941
  34.0 -> 27.7 ms, P = 3 481 431 -> 368 ms; other `b` are not monotone (b = 4:
  6.0, 26.5, 430 ms). Earlier measurement: P = 881 57 -> 45 ms (b = 2),
  P = 2 000 288 -> 197 ms (b = 6), P = 300 slower with b = 2 (not reproduced).
  Ten ENG examples, b = 4: same losses and errors, epochs 2 % to 26 % faster
  (Navier-Stokes cylinder 73.9 -> 58.0 s, Laplacian 4D 51.8 -> 38.3 s,
  linearized Euler 5.26 -> 4.18 s). Check on GPU before relying on it there.
- `gram_side`: `"params"` solves the (P, P) Gram `G = A^T A + eps I`, with `A`
  the `sqrt(w/N)`-scaled Jacobian (n_rows, P); `"points"` the
  (n_rows, n_rows) kernel `K = A A^T + eps I`: the same direction, exactly, by
  the push-through identity `G^-1 A^T u = A^T K^-1 u` when the gradient is
  `A^T u` (the analytic MSE gradient), by Woodbury otherwise
  (`(g - A^T K^-1 A g) / eps`, which loses ~`eps_mach ||A||^2 / eps` to
  cancellation). `"auto"` picks the smaller, `"points"` when there are fewer
  rows than parameters (`"params"` with `block_diagonal_preconditioning`,
  which needs the Gram).
- `linesearch_keep_current`: without it the grid's best step is taken even
  when worse than not moving: measured on a wrong-sign direction, the loss
  climbed from 1.45 to 11.6. With it the epoch keeps the current parameters
  and the next one draws new points; one more loss evaluation in the batched
  search.
- `matrix_regularization` is a traced leaf (not aux_data): the adaptive
  regularisation changes it every epoch without a retrace, unlike the truly
  constant hyper-parameters. `initial_matrix_regularization` stays an array,
  not `float(...)`: the constructor can run while tracing (a Projector built
  inside a `lax.scan` time loop), where `float()` on a tracer raises
  `ConcretizationTypeError`.

### Adaptive matrix regularisation
- A la Levenberg-Marquardt: the Gram damping is relaxed (`..._decrease`) when
  the line search accepts the first (undamped) trial step, a sign the local
  quadratic model is trustworthy; tightened (`..._increase`) when the search
  fails to decrease the loss; unchanged when it succeeded with extra steps
  (Armijo backtracking, strong-Wolfe zoom). Floor `..._min`. Requires Armijo
  or strong Wolfe, the only searches reporting an acceptance diagnostic: for
  Armijo "accepted outright" means no backtracking, for strong Wolfe that
  `alpha = 1` satisfied the conditions without zoom.
- "The Gram is trusted": the accepted step is (nearly) the whole
  natural-gradient step. Starting from 1, that is "at most one backtracking",
  as it always was. With the warm start the first trial is no longer 1, so the
  trial count says nothing about the Gram: the test is read on the step,
  `eta >= beta` (0.5), which for Armijo from 1 is exactly `nbsteps <= 1`.
- With `grad_from_jactheta`, `preconditioned_grad` is bypassed as in the
  non-adaptive path (only exact for the dense Gram solve anyway). Otherwise
  the polymorphic `preconditioned_grad` is used so subclasses such as
  `MatrixFreeENGOptimizer` keep their matrix-free CG solve and its state (CG
  exit diagnostics) is threaded through.
- New optimizers are built by name on a copy: slicing `children[:-2]`
  assumed every subclass only prepends its children, and DSGNAR appends six;
  the positional `reset_matrix_regularization` overwrote DSGNAR's `weights`
  and `key`, the last two of them.
- `reset_matrix_regularization`: for reusing an adaptively regularised
  optimizer across independent stages (successive time steps), where the
  damping learned for one stage is not a good start for the next.

### Residuals, gradient and pre-computed values
- `_residual_jacobians` is the one place the Gauss-Newton optimizers (ENG,
  ANaGRAM, RATATAM) evaluate their residuals: values and Jacobian in a single
  vjp pass when both are wanted (the values, the vjp primal, come for free),
  the intermediate-values correction applied, and the model's frozen
  pre-computed values in scope as the loss sees them.
- Ideally the intermediate-values correction of the Jacobian would live in
  the evaluator, but that would re-evaluate the intermediate values for each
  residual (Rémi's note). A former comment also recorded an alternative
  (intermediate values first, then vmap, then the Jacobian of the vmapped
  function): much less efficient in JAX, kept in mind for debugging.
- `_mse_row_scale`: a label's loss is `sum_i w_i mean((lhs_i - rhs_i)**2)`,
  one weight per component and a mean over N points, or a single weight and a
  mean over N * size values. Scaling the residual and Jacobian rows by it
  turns a least-squares method on the rows into one on the loss.
- `_frozen_precomputed` is what `Projector.assembly_post_sampling` hands the
  loss; the Gram and the analytic gradient must see the same values, once for
  the whole assembly. Without them a residual that reads them falls back on
  its defaults, in its Jacobian and, worse, in the value the analytic gradient
  is built on.
- `_grad_contribution`: both sides are shaped to `(N, size)` before
  subtracting, as the loss does (`_make_tuple`): a residual written `(N, 1)`
  and a scalar `f_rhs` giving `(N,)` would otherwise broadcast to `(N, N)`.
- The analytic gradient uses the intermediate-values-corrected Jacobian before
  any SVD truncation (a preconditioning device for the Gram only).
- **A space may build its own residual Jacobians (2026-10-23).** When the space
  has a `residual_jacobians(evaluator, sample_dict, partition, combine,
  precomputed, with_values=, with_jac=)` method, `_residual_jacobians` returns
  what it returns (same list of `(key, is_data, lhs, rhs, jac, n)`). The chain
  `jacintval @ dIV/dtheta` is generic but materialises `d dofs / d theta`,
  `(n_int, P)`: on the camembert FWI (scimba-waves, 63 to 105 solves of 6 498
  DOFs, P = 5 500) that is about 18 GB and one adjoint per DOF, while the rows
  ENG needs are only the receivers' (`2 n_f n_s n_r` of them), which
  `2 n_r` adjoints per frequency give (`FWIApproximationSpace.residual_jacobians`
  in scimba-waves). The hook is the narrow seam: the space knows the structure
  (here, that K_f does not depend on the source), the optimizer stays generic.
- **A row provider in place of the evaluator (2026-11-04).** When the
  evaluator has `residual_jacobians(space, sample_dict, partition, combine,
  with_values=, with_jac=)` (and `n_rows(sample_dict)`, read by
  `ENGOptimizer._n_rows`), its rows replace the generic ones. It is how
  `PhysicNOProjector` hands ENG, MFENG and ANaGRAM the rows (model, point) of a
  neural operator loss (`PhysicNOResidualRows`, numerical_solvers/NOTES.md):
  the batch of models is per step, so it cannot live on the space, and the
  space hook above keeps its signature. A plain `Evaluator` has neither
  attribute; the PINN path is unchanged (checked: the default
  `PhysicNOProjector` and `Projector` results are bit-identical).

## Native optimizers (`native_optimizers.py`)

### Module
- This module used to be one half of a split: `AbstractOptaxOptimizer` held
  the rules optax provided, this one the rest. That class is gone; every rule
  lives here and `src/scimba_jax` no longer imports optax. The contract is
  unchanged: `update(space, sample_dict, batched_pdes)` returns
  `(loss, new_space, new_optimizer)`, the state as pytree children.
- optax remains a test-time dependency on purpose: it is the oracle each rule
  was validated against, and a test that merely restated a formula would pass
  on a formula wrong in the same way as its implementation.
- AdamW is Adam with decoupled weight decay (Loshchilov & Hutter): the decay
  multiplies the parameter in the update rather than being added to the
  gradient, so it does not pass through the second-moment normalisation and
  its strength stops depending on the gradient's scale. Adding `wd * theta` to
  the gradient ("Adam with L2") is a different algorithm, not a rescaling.
- Muon (MomentUm Orthogonalized by Newton-schulz) replaces the momentum
  direction of every 2-D parameter by its closest orthogonal matrix, computed
  by a quintic Newton-Schulz iteration rather than an SVD. Where Adam
  rescales each coordinate, Muon rescales the spectrum: every singular value of
  the step is 1, so no direction of the weight matrix dominates the update
  because it had a large gradient.
- Muon applies to matrices, and scimba hands its optimizers a flat vector
  (`ravel_pytree`). The shapes are recovered with `unravel` and the rule
  applied leaf by leaf: 2-D leaves are orthogonalised, everything else
  (biases, scalars, any coefficient a physical model declared trainable)
  falls back to AdamW. Orthogonalising a vector is meaningless or a no-op, and
  the reference implementation makes the same split.
- The learning rate and friends are plain Python floats, so they land in
  `aux_data` as compile constants. The right place (see CLAUDE.md: could two
  models of one batch hold different values? for a learning rate fixed once,
  no), but a schedule cannot mutate them mid-run without a recompile. A
  schedule is a multiplier on the step count the state carries (`schedule=`
  from `schedules.py`): the learning rate stays constant, the decay is traced
  arithmetic.

### Newton-Schulz (`orthogonalise`)
- For `matrix = U S V^T` the closest orthogonal matrix in Frobenius norm is
  `U V^T`. An SVD would cost more than the whole optimizer step; the quintic
  iteration drives every singular value toward 1 in a handful of products.
- `_NEWTON_SCHULZ_COEFFICIENTS = (3.4445, -4.7750, 2.0315)` (Jordan et al.)
  are not the coefficients converging to the exact polar factor (those would be
  (1.5, -0.5, 0)): they push the singular values into a band around 1 in as
  few steps as possible, which is all the update needs (the direction matters,
  not its exact conditioning). The result is only approximately orthogonal, on
  purpose: enough for a descent direction and much cheaper.
- Written for a wide matrix (`X X^T` is then the smaller product); a tall one
  is transposed in and out. Normalising first makes the iteration stable: it
  is only contractive for singular values below a threshold, which an
  unnormalised gradient has no reason to respect. Five steps is the
  reference value.

### `optimize_pytree`
- The optimizers are written for an `AbstractApproxSpace` and a dict loss,
  split by `partition`. Nothing requires that: `partition`/`combine` are
  injection points, and the identity makes the whole pytree active.
- For scripts that optimize a bare object (DG variables, a basis network)
  outside the projector layer. A real training belongs in a projector, which
  brings sampling, logging and best-loss tracking.
- The default split is the identity: every leaf active. That is what such a
  script usually means, but it is the dangerous direction. Measured on a
  `VariablesFE`: 89 active reals including the int64 connectivity table, and
  `jax.grad` refuses the pytree ("grad requires real- or complex-valued inputs
  ... got int64"). A frozen float array slipping in is worse, since nothing
  raises: it is paid in the Gram and is an exact null direction.
- `partition=auto_partition, combine=auto_combine` applies the door rule; on
  the same `VariablesFE` it gives exactly the declared parameters and freezes
  the connectivity. It is not the default because it changes what is
  optimised: a script fitting `dofsl` directly, which no field declares, gets
  a flat loss with it. Choose knowingly.

### `AbstractNativeOptimizer`
- Subclasses supply `_configure` (hyper-parameters), `_init_state` (state
  from the initial flat vector) and `_rule` (`(theta, gradient, state)` to
  `(updates, new_state)`, `updates` added to `theta`). The state is flat
  vectors of `n_theta` entries, matching the `ravel_pytree` view; a rule that
  needs the real shapes (Muon) gets `unravel` rather than forcing every rule to
  carry a pytree. `value_and_grad_fn` is ignored by the first-order rules; a
  line search cannot exist without it, since it evaluates points the caller
  never asked for.
- `update` reports the loss after the step, the order the optax-backed
  optimizers used before they were removed, so runs across that change compare
  the same quantity.
- `update_with_gradient`: `update` is this preceded by a gradient and followed
  by the loss at the new point. A caller that obtains the gradient anyway (in
  the same pass as the solves' warm starts, as
  `Projector.project_persistent_state` does) hands it over and scores the
  point it already evaluated: when every evaluation is a batch of PDE solves,
  those are two of the four evaluations an L-BFGS step used to cost. A known
  `value` is not evaluated again by a line search.
- `update_with_evaluation`: `evaluate` replaces the loss and gradient at a
  line search's trial points, `aux` being what it computes besides (the
  solutions of its solves). The accepted point comes back with its
  `(value, grad, aux)` and the next step starts from it: one evaluation per
  step instead of two when every evaluation is a batch of PDE solves.

### AdamW, Muon, Adam
- AdamW: the bias correction compensates the zero-initialised moments, which
  early on understate the moments by exactly those factors. The decay is added
  outside the `sqrt(nu)` division: a plain shrinkage of theta, not a gradient
  contribution.
- Muon: `learning_rate` does not mean the same as in AdamW. An AdamW step is
  bounded by roughly the learning rate per coordinate; a Muon step has unit
  singular values, so its size is set by the matrix dimensions. Muon is
  usually run at a larger learning rate than Adam, and the two are not
  comparable at equal values.
- Muon state: `mu` is the momentum buffer for matrix leaves and Adam's first
  moment for the others; `nu` is Adam's second moment, zero wherever Muon is
  in charge. One layout for both rules keeps the state flat.
- A row or column vector stored as 2-D is excluded from orthogonalisation: its
  orthogonal factor carries no information the normalisation does not.
- Nesterov looks one momentum step ahead, as the reference Muon; without it
  the direction lags the gradient by the buffer's time constant.
- The step is scaled by `sqrt(max(1, rows / cols))`: the orthogonal factor has
  unit singular values whatever the shape, so a wide matrix would otherwise
  take a step of the same size as a tall one with far more entries.
- `ScimbaAdam` keeps its own name because `optimizer="Adam"` is what every
  projector and most examples ask for, and "Adam is AdamW at
  `weight_decay = 0`" is exact (the decay is a separate additive term). It
  replaces the optax-backed version, which held an
  `optax.GradientTransformation` in its `aux_data`, a namedtuple of closures
  rebuilt at every construction: the last reason two trainings of the same
  operator could not share a compiled step, and not fixable from outside
  optax. Measured: with this class a second identical training compiles
  `_one_step` zero times.

### Momentum and the Lyapunov line searches (LC, LCD)
- Heavy-ball momentum: `v <- b1 v + eta grad R(theta)`,
  `theta <- theta - eta v`. The friction `1 - b1` does not depend on `eta`.
  The same update is the trial step of LC and LCD, which choose `eta` at
  every epoch. `eta` multiplies the gradient twice (in `v` and in `theta`), so
  at constant `eta` it is Keras's momentum with a learning rate `eta^2`.
- LC (port of Bensaid, Poette, Turpault 2024): energy
  `V(theta, v) = R(theta) + |v|^2 / 2`, dissipation rate along the continuous
  dynamics `dV/dt = -(1 - b1) |v|^2`. A trial at `eta` is accepted if
  `V(theta_{n+1}, v_{n+1}) - V(theta_n, v_n) <= -lambda (1 - b1) |v_n|^2`,
  the right-hand side at the current state and not scaled by `eta`. A NaN
  energy is a rejection (the test is written `<=`). Each epoch starts at `f2`
  times the previous step and divides by `f1` until accepted or
  `eta <= eta_min`. LC's search halves the step whatever its `f1` constant,
  hence `f1 = 2`. Each trial costs one loss evaluation (no gradient), since
  `grad R(theta_n)` does not change between trials. `n_trials` counts every
  loss evaluation since the start; divided by `count` it gives the average
  cost of an epoch.
- LCD: same test, first phase with larger factors (start at `f2 * eta`,
  `f2 = 1e6`, divide by `f1 = 30`). The factor 30 makes it short but coarse,
  so when it took more than one trial the step is refined by `p - 1`
  bisections in `log10` between the accepted step and the last rejected one,
  `p = int(log10(f2) / log10(f1))` (4 with the defaults); the result is the
  largest step accepted during the bisection. Only a step accepted after at
  least one rejection is refined (otherwise there is no rejected bound). The
  stored step starts at `eta0 / f2`, so the first search starts at `eta0`.
- Under `update_with_evaluation` the evaluation also returns the solves' warm
  state, which a trial does not keep (hence `[0]`).

### SS-BFGS and SS-Broyden
- Same algorithm as the optax-backed version it replaces: the recurrences are
  transcribed unchanged from the former `optimizers/ssbfgs.py` (deleted once
  nothing referenced it), without optax's `GradientTransformation` shell and
  zoom line search.
- Self-scaling is the `1/tau_k` factor on the BFGS update. Plain BFGS keeps
  the scale of its initial `H = I`, which on a badly scaled problem makes the
  first steps the wrong size for many iterations; `tau_k` rescales the
  approximation at every step from the curvature just measured.
- At or ahead of the optax version: over 40 steps on five problems, the final
  loss ratio (native / optax) is 0.6, 0.3, 1.2, 0.5, 0.6 for SS-BFGS and 0.4,
  0.7, 14.9, 1.4, 0.2 for SS-Broyden (below 1 is better), no line-search
  failure anywhere. The single outlier, SS-Broyden on the 97-parameter
  problem, is not understood.
- Getting there took two line-search bugs, both found by noticing the gap
  pointed the same way in all ten comparisons, which a difference of constants
  would not do: a bracket whose upper end was never evaluated, and an
  interpolation using one slope where it had two (see the line search notes).
- `hk` is dense, `(n_theta, n_theta)`, inherent to the method: 30k parameters
  is about 7 GB. For small parameter counts, where quasi-Newton earns its
  place anyway.
- The guard is on the Hessian, not the step. `y_s <= 0` makes the
  approximation indefinite and the next direction an ascent direction,
  silently (nothing downstream checks the sign), so that update is skipped.
  The step is kept: the line search still returned a point that decreased the
  loss, and refusing it costs an iteration. Measured, zeroing the step as
  well: 2.7e-04 after 40 steps against 6.6e-07 for the same algorithm through
  optax, a factor of 400, entirely due to this.
- `scale_init_precond` (off by default, so the trajectories above and the
  tests that recorded them stay): the first direction scaled by
  `min(1, 1/||g||)` and `H_0 = (y . s)/(y . y) I` before the first update
  (Nocedal & Wright, eq. 6.20), what L-BFGS does. Reason: with `H = I` the
  first trial step is `-g`; for an objective whose gradient is large (an FWI
  misfit) the line search starts very far, and when every evaluation is a
  batch of PDE solves those trial points are where the solves are hardest
  (scimba-waves inverse NOTES, 2026-11-28: 32-62 s an evaluation against
  1.5-3 s, read at first as compilation).
- `restarted(state, theta)`: the dense `hk` and the count are carried to a
  new objective (a stage of a continuation), as `ScimbaLBfgs.restarted`;
  the count keeps the first-step scaling from applying again.

### L-BFGS
- Same algorithm as `optax.lbfgs`, which it replaces: two-loop recursion,
  circular buffers, `gamma_k = (y . s) / (y . y)`, the first-step heuristic
  `min(1, 1/||g||)` (flagged in optax's docstring as a heuristic, not from
  Nocedal). Only the shell changes: no `GradientTransformation` chain, and
  scimba's line search instead of optax's zoom. Defaults are optax's
  (`max_linesearch_steps` 20, not the 25 of SS-BFGS).
- Two-loop recursion (Nocedal & Wright algorithm 7.4): the approximation is
  never formed but replayed as `2m` inner products against the stored pairs
  (backwards then forwards): `O(m n)` instead of `O(n^2)`. The circular
  buffers are visited in age order through `(memory_idx + arange(m)) % m`.
  Empty slots hold `rho = 0` and contribute nothing, so no branch is needed
  for the first `m` iterations.
- SS-BFGS stores a dense `(n, n)` inverse Hessian; this stores `2m` vectors
  (10 pairs by default): at 30k parameters about 7 GB against about 2.4 MB.
- Against the optax version, over 40 steps on 24 fits: final loss ratio
  (native / optax) median 1.01, range [0.13, 3.18], better in 46 % of them; an
  optax-against-itself control (`curv_rtol` perturbed) has median 1.17 and
  reaches 8.78, and no case falls outside that control's band.
- On the repo's one real L-BFGS example
  (`laplacian_2d_square_alternate_layers`) it is worse in two of three
  regimes: 2.86x on `none`, 1.00x on `last_active`, 1.92x on `last_frozen`.
  Recorded rather than averaged away: all three point the same way, the
  pattern that exposed two line-search bugs in SS-BFGS.
- That gap is not in this class: its preconditioner with optax's zoom line
  search reproduces optax on all 24 fits (median ratio 1.0000, 22 of them
  within 1e-6), and the preconditioner matches `optax.scale_by_lbfgs` to
  1.9e-16 over a 25-step trajectory. The whole difference is the line search,
  shared with SS-BFGS, whose zoom interpolates less accurately than optax's
  near a minimum. Improving it would lift both classes.
- Checked against an oracle owing nothing to optax (where the rule was
  transcribed from, so a miscopied formula would survive every comparison
  against it): versus scipy's L-BFGS-B over 60 to 200 steps, Rosenbrock-10
  reaches 0.0 exactly (scipy 7.4e-18), Rosenbrock-2 0.0 (3.0e-22), Beale 0.0
  (4.9e-25), a 15-parameter logistic fit matches scipy to every digit, and on
  quadratics with `memory_size >= n` it is ahead by nine orders of magnitude.
  No ascent direction was proposed anywhere.
- It does not terminate in `n` steps on a quadratic, which exact BFGS would:
  16 steps at `n = 20`, 31 at `n = 10`, 37 at `n = 5`. optax gives the same
  counts to the step: the Wolfe search accepts inexact steps. With
  `memory_size < n` (10 against 20 unknowns, condition 1e4) this, optax and
  scipy all stall at the same 7e-04: the method's limit.
- A pair is stored even when `s . y` is not positive, as optax does. Safe only
  because the strong-Wolfe search guarantees `s . y > 0` when it succeeds; if
  it exhausts `max_linesearch_steps` a bad pair sits in the buffer for `m`
  iterations. The classical remedy (skip when `s . y <= eps ||y||^2`) is
  deliberately not applied, so this class and optax run the same algorithm and
  a comparison measures the port, not a design difference.
- `learning_rate` scales the direction before the line search, where optax
  puts it (chain: `scale_by_lbfgs`, `scale_by_learning_rate`, search). None
  means 1, the value a quasi-Newton method is built around: the direction is
  already a Newton step, so a learning rate only moves the search's start.
- The pair formed from the step just taken is filed at the previous slot:
  `count` counts steps and the step that produced it was `count - 1`. At
  `count == 0` nothing was stepped, the "difference" is against a zero vector,
  so `rho` is zeroed to make the slot inert. On the first step the trust
  region is capped at the unit ball so the line search does not spend its
  budget shrinking a huge gradient.

### `NATIVE_OPTIMIZERS`
- All rules share the constructor `(space, losses_function, partition,
  combine, **kwargs)`, so a projector builds any of them the same way and a
  new rule becomes available everywhere by being added there.

## Strong-Wolfe line search (`line_search.py`)

### Why a second implementation
- Written for the quasi-Newton rules in `native_optimizers.py`, which work on
  the `ravel_pytree` view. A strong-Wolfe search already exists on
  `AbstractPhysicInformedGradientDescent`, but it is wired for the
  natural-gradient side: it takes `(space, direction, sample_dict)` and
  returns a rebuilt space, which ENG's line search needs. Bending it to a flat
  vector would have made both harder to read for no gain: a second
  implementation on purpose.

### The two conditions
- Sufficient decrease (Armijo), `phi(a) <= phi(0) + c1*a*phi'(0)`: the step
  must buy a decrease proportional to the steepness, ruling out long steps
  that barely improve. Curvature, `|phi'(a)| <= c2*|phi'(0)|`: the slope must
  have flattened, ruling out short steps that stop while the function is
  still falling steeply. The absolute value makes it strong Wolfe: the plain
  condition only bounds the slope from below and accepts points where the
  function climbs again.
- A quasi-Newton method needs both. The curvature condition keeps
  `y_k . s_k` positive, the denominator of the BFGS update: an Armijo-only
  search can return a step that makes the Hessian approximation indefinite,
  and nothing downstream would say so. A caller that treats `done == False`
  as success corrupts its Hessian.
- `c1 = 1e-4` is standard; `c2 = 0.9` for quasi-Newton (`0.1` for nonlinear
  CG, which wants a much more accurate step).
- `alpha_init = 1` is not a tuning choice: a quasi-Newton direction is scaled
  to be a Newton step, so the unit step is the one the method is built to
  accept.
- The result carries the gradient at the accepted point because the
  quasi-Newton caller needs it, and recomputing it would double the cost of
  the most expensive part of the step. Likewise `aux` (the solutions of the
  PDE solves an evaluation made, to start the next ones from) is not
  recomputed by the caller.
- Both phases are `lax.while_loop`s so the search traces: it runs inside a
  jitted optimizer step. The bracketing phase grows `alpha` until an interval
  must contain an acceptable point (the function rose, or stopped falling);
  the zoom phase narrows it until both conditions hold.

### Approximate decrease test (Hager & Zhang)
- The classical Armijo test compares `f(theta + a d)` with
  `f(theta) + c1 a f'(0)`; near a minimum they agree to within roundoff, so it
  only resolves differences down to `sqrt(eps_machine)`. Hager & Zhang (2006,
  eq. 23) switch to a condition on the slope, good to `eps_machine`, once the
  value is within `approx_dec_rtol` of the start.
- Kept because it is right and is what optax does, not because it was
  measured to help: on the SS-BFGS benchmark it changed nothing (the loss
  never got small enough for the classical test to run out of resolution).

### Bugs fixed in the bracketing and zoom
- Both ends of the bracket must be evaluated points. An earlier version
  expanded by setting `hi = 2*alpha` without evaluating it while leaving
  `f_hi` at its previous value, so the zoom interpolated through a (position,
  value) pair that did not belong together. The search then failed its own
  Wolfe test on 28 steps out of 40, each failure dragging `y_s` non-positive
  and stopping the Hessian update: the caller degenerated to gradient descent
  with a bad step, 15x to 3500x behind the same algorithm driven by optax's
  search. The loop now carries the previous evaluated point and only brackets
  between two measured points (Nocedal & Wright, algorithm 3.5).
- Zoom: safeguarded cubic interpolation through both endpoints with both
  slopes (Nocedal & Wright; the minimiser of scipy's `_cubicmin`). The
  quadratic that stood there used `g_lo` only and ignored `g_hi`, and a
  quadratic fitted to a function flatter than itself lands short of the
  minimiser. Measured: the accepted step was smaller than optax's at every
  step past the third (0.030 against 0.070, 0.005 against 0.025, 0.14 against
  1.0), so the caller under-stepped and every one of ten problem/variant
  comparisons came out on the same side.
- The sign: `(f_lo - f_hi) / (a_lo - a_hi)`, and `a_lo - a_hi` is minus the
  width. An earlier attempt divided by +width, which flipped `d1` and returned
  steps whose loss was a million times the starting one; it was reverted as
  "my bug" without the sign being found. It was the sign.
- The fallback is bisection, not the quadratic: bisection cannot fail, and
  the safeguard only fires on degenerate intervals.
- No bracket (2026-10-31): when the bracketing phase ran out (`max_steps`
  or `alpha_max`) the returned state was the bracketing state, whose `alpha`
  had already been doubled after the last evaluation: `alpha`/`step`
  untried, `value`/`grad` of the previous point, and SS-BFGS / L-BFGS took
  that step with a mismatched gradient. The state now holds the last
  evaluated `alpha` (0 before any evaluation, with the caller's value and
  gradient) and the next trial is derived from it (`next_trial`). Test on
  `f(x) = -x`, which never brackets: `alpha = 4` after trials 1, 2, 4, with
  `value = f(theta + step)`.

## Learning-rate schedules (`schedules.py`)
- A schedule is a multiplier on the learning rate, read from the step count
  the optimizer already keeps: `lr_k = learning_rate * schedule(k)`. It costs
  no recompile: `count` is traced, the schedule is arithmetic on it, and the
  learning rate stays the compile constant it was. Nothing is mutated mid-run.
- A schedule lands in the optimizer's `aux_data` (a setting, like the
  learning rate), so it must compare by value: two optimizers built with
  `CosineDecay(9600)` must be one key to JAX, or a second identical training
  recompiles its step (see CLAUDE.md on value equality in the aux_data).
  Frozen dataclasses give that; a `lambda` would not.
- The count is in steps (one per mini-batch), not epochs: a caller thinking
  in epochs multiplies by `ceil(n_train / batch_size)`.
- `ConstantSchedule` returns a Python float `1.0`, so the learning rate keeps
  its dtype and the constant schedule is bit for bit the unscheduled rule.
- `CosineDecay`: the rate stays near its full value early, when Adam still
  needs it, and lands smoothly on the floor where the last steps polish.
  `ExponentialDecay`: the same factor at every step, so the rate halves as
  often in the first hundred steps as in the last; the choice when the early
  plateau is what one wants to leave quickly.

## `train_pytree` (2026-11-12)
- One module-level jitted trainer for the fits that are not projectors: a
  best-epoch scan, generalised to `problem.loss(params, *data)`. `auto_partition`
  picks the declared fields: interpolation weights, networks, the current flow
  of a density-flow space.
- `optimizer_kwargs` is STATIC (a tuple of pairs): a string key in a traced
  argument raised (`Error interpreting argument ... optimizer_kwargs[0][0]`), it
  only worked with an empty tuple. A new learning rate is a new program.
- Program reuse: same problem treedef and data shapes, 0 compilations on new data
  (`test_trainable_fits.py::test_train_pytree_reuses_its_program`).

## float32 parameters and the exponential floor (2026-11-24)
- `_step` casts the new point to the dtype of `theta` before `unravel`.
  Measured: under jit with x64 on (scimba's default, set when `scimba_jax` is
  imported), one step of AdamW, Adam or Muon turned float32 parameters into
  float64; Momentum, LC, LCD, L-BFGS, SS-BFGS and SS-Broyden did not. The
  bias corrections `1 - b1**count` raise a Python float to the int32 count,
  which gives float64 under x64. Eagerly that value is weakly typed and
  `mu / (1 - b1**count)` stays float32; under jit the weak type is lost, the
  update becomes float64, and `ravel_pytree`'s unravel does not cast back
  when every leaf has the same dtype. A float32 network then fails at the
  next forward pass (`conv_general_dilated requires arguments to have the same
  dtypes`). The cast sits in `_step` so that every rule, present or future,
  keeps the dtype; computing the corrections in the gradient's dtype inside
  each rule would leave the next rule exposed. It is a no-op for float64
  parameters. Test: `test_jitted_step_keeps_float32_parameters`, over
  `NATIVE_OPTIMIZERS`.
- `ExponentialDecay` rejects `final_ratio <= 0`. It computes
  `exp(p log(final_ratio))`: at 0 the first step gave `exp(0 * -inf)`, a NaN
  learning rate, then 0; a negative ratio gives NaN at every step. A decay to
  zero is `CosineDecay(n, final_ratio=0.0)`, which has no logarithm. Test:
  `test_exponential_decay_rejects_a_non_positive_floor`.
- `_memoised_grad_loss_function` keeps its 128 most recent entries (it was
  unbounded: each optimizer built on a new loss closure left an entry, with all
  the closure captures, for the life of the process; measured 5 closures out of
  5 alive after `gc.collect()`). An evicted loss is retraced at its next
  optimizer; an optimizer already built holds its own gradient. Weak keys would
  free nothing: the cached gradient closes over the loss. Test:
  `test_the_gradient_cache_releases_old_losses`.

### L-BFGS resumed from another run; a zero step stores no pair (2026-11-27)

- `ScimbaLBfgs.restarted(state, theta)`: the curvature pairs and the scaling
  of another run over the same parameters, `prev_theta = theta`. The first
  step then has `s_k = 0`: the rule stores no pair (`kept`) and keeps the
  stored scaling (new state entry `scale`), so the first direction is the
  previous run's quasi-Newton one, not a gradient step of length
  `min(1, 1/||g||)`. Why: a frequency ladder of FWI (scimba-waves) starts a
  new projector per stage; on the camembert the first trial of the stage that
  adds f = 2 went so far that its Helmholtz solves hit the Krylov cap (500)
  and cost about 60 s, half of that stage (inverse/NOTES.md of
  scimba-waves).
- A zero step from a failed line search used to store an inert pair whose
  `s.y / y.y = 0` became the next scaling (a zero direction); it now keeps the
  previous scaling as well.
