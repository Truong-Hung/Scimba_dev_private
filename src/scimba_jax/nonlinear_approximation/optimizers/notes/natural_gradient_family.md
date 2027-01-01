# nonlinear_approximation/optimizers: DSGNAR, ANaGRAM, RATATAM, losses, ENG systems

Themed part of the design notes of this folder (index: `../NOTES.md`). Sections are verbatim, in chronological order.

## DSGNAR (`dsgnar.py`)

### Origin and method
- A port of the reference implementation accompanying J. Webb, S. Jerad,
  C. Cartis, "An Optimisation Framework for the Well-Conditioned Training of
  Physics-Informed Neural Networks", arXiv:2607.02194 (Mathematical Institute,
  University of Oxford).
- A trust-region Levenberg-Marquardt method. Each step (1) sketches the
  Gauss-Newton system on both sides (an SRCT over the parameters, right; a
  CountSketch over the residual rows, left) into a small dense core
  `B = S_L J S_R^T`; (2) takes one decomposition of the core and reads every
  candidate LM step off it; (3) picks the trust-region radius by the adaptive
  ratio rule: probe a geometric window of radii, monotonise the observed
  reduction ratios, PCHIP-interpolate them against log-radius, and take the
  largest radius whose ratio still meets `target_rho`. Step 3 replaces the
  line search of scimba's other physics-informed optimizers entirely (the
  reference calls it a probe sweep).
- It subclasses `ENGOptimizer` only to reuse the constructor shape, the
  evaluator and the loss weights (`ENGOptimizer` is the one class holding
  both `evaluator` and `losses`). It uses none of the inherited
  `preconditioned_grad`, `linesearch_fn`, `matrix_regularization` or
  `gram_solver`, and never assembles a Gram matrix.

### Fidelity to the reference
- Neither sketch is rescaled by `sqrt(n/k)`: deliberate in the reference (the
  scale is absorbed by the adaptive-radius search), so "fixing" it would
  invalidate `min_radius` / `initial_radius`.
- The defaults follow the reference's `RunConfig`, i.e. its published runs.
  Its `Optimiser.__init__` signature carries a different, unused set
  (residual_sketch 4096, parameter_sketch 2048, n_probes 32, window_scale
  100.0, min_radius 1e-10, max_radius 1e5, pchip_grid 1024, newton_iters 60):
  dead code, since the trainer always builds the optimiser from a
  `RunConfig`. `min_radius = 1e-8` is the reference's float64 value.
- Those defaults are tuned for the reference's sizes (n_pde = 2**14, large
  networks). scimba's PINNs are far smaller (a 32x32 MLP has P ~ 1.2k), so
  `parameter_sketch` and `residual_sketch` should normally be overridden. The
  SRCT subsamples columns without replacement, so a parameter sketch wider
  than the parameter space raises: it is clamped to `n_theta` with a warning.
- The reference's `sub_batch_size` (micro-batching for its blocked `jacrev`)
  has no analogue: scimba's evaluator is a pointwise vjp composed with a vmap,
  so the micro-batch is structurally 1. Dropped rather than ported.
- `_solve_secular` runs a fixed number of iterations with no convergence
  test, as in the reference. (The reference's docstring claims a
  `(coeffs, lambdas)` return; it only ever returned the lambdas, as here.)
- The reference requires `n_colloc % batch_size == 0` and crashes when a label
  has fewer points than one macro-batch. Shrinking the chunk to the sample
  keeps its behaviour whenever `batch_size` bites, without failing on small
  problems.
- Each macro-batch draws fresh CountSketch hashes, as in the reference; the
  partial sums land in the same accumulator by linearity. Every label
  accumulates into the same buffers: the right sketch is shared (drawn once
  per step, so the labels' sketched columns are comparable) while each label
  draws its own CountSketch key.
- Latent bug in the reference's probe sweep: probe and final losses on
  `points[:n // batch * batch]` while `current_loss` uses all points, so when
  the count is not a multiple of the batch size rho compares losses on
  different point sets and is biased (fix: truncate `current_loss`
  identically, or require divisibility). It cannot arise here: every loss goes
  through the same `lhs_rhs_function` over the same `sample_dict`.
  Reproducing it would mean inventing a truncation scimba does not have.
- Suspected bug reproduced from the reference: the `rho_too_high` arm is
  unreachable. `accepted` is `rho_positive`, and `rho > target_rho + 0.1 > 0`
  implies `rho > 0`, so whenever `rho_too_high` holds `accepted` holds too and
  the outer branch wins: the radius never expands to `r_hi` on this path. The
  intended behaviour was presumably `accepted = rho_positive & ~rho_too_high`
  (reject an over-good ratio and expand), or to expand on accept. Kept as is
  so the trajectory matches the paper's.

### Weights and scaling
- The projector's `losses_function` bakes the weights in as trace-time
  constants (it closes over the Projector). DSGNAR reweights every step, so it
  takes the lhs/rhs assembly without weights (`lhs_rhs_function`) and applies
  its own traced weights. `self.losses` (inherited, in the aux_data by
  `AbstractPhysicInformedGradientDescent`) is only a template (f/g and labels);
  the live weights are pytree children, so reweighting is traced rather than
  baked into a compiled closure.
- Gauss-Newton linearises a sum of squares: the sketched system is the loss
  only for quadratic losses, hence `ScimbaMSE` is required.
- `_residual_scale` mirrors `ENGOptimizer._gram_contribution`'s `sqrt(w/N)`
  and `_grad_contribution`'s two weight regimes. Folding it into the rows
  before sketching equals scaling the sketched blocks after (both sketches are
  linear) and generalises the reference's single `sqrt(w_i/n_i)` per
  condition to scimba's per-component weights. `_unsketched_system` exists to
  check that `sum ||r||^2` equals the projector's total loss, which is what
  makes rho meaningful.
- The residual values need the model's frozen pre-computed values (a
  Grad-Shafranov source reads its axis flux).
- Intermediate values: the chunked Jacobian does not apply the correction of
  `ENGOptimizer._assemble_gram_and_grad` (the
  `jac_int_values @ jac_int_values_theta` einsum), written against the
  full-batch Jacobian; it must be re-derived per chunk, refused until then.
  The intermediate values are unbatched (`get_vmap_axes` gives them None
  axes), so the scan closes over them.

### `newton_iters`
- Do not lower it to save time. No convergence test, so an under-converged
  lambda puts the step on the wrong radius and rho becomes meaningless: every
  step is rejected and the radius collapses, silently. Measured on a
  1218-parameter PINN, rho after 3 steps: 10 iters -> -7e13, 30 -> -2.6e5,
  80 -> +0.085 against a target of 0.075. It is a `lax.fori_loop`: the count
  costs no graph.

### Core decomposition (`solver`)
- `"gram"` (default): eigendecomposition of the smaller of `B^T B` and
  `B B^T`, the singular values being the square roots of its eigenvalues.
  The squared condition number is absorbed by the LM damping: the steps are
  the SVD's to 3e-4 or better for `lambda >= 1e-6` (1185-parameter PINN), and
  as `lambda` collapses the Gram's noise floor drops the modes the SVD would
  invert from rounding: over 40 epochs of that PINN, a loss of 5.7e-6 against
  2.5e-1 with the SVD, and 19 % less time per step. Grad-Shafranov JET PINN
  (2000 x 517 core): 114 -> 94 ms per epoch. float64 only.
- Eigenvalues below `n eps` times the largest are numerical zeros, set to
  zero with their gradient component (the SVD's `S U^T r` is zero there too).
- `_ratio`: a mode with a zero singular value has a zero gradient component
  (`S U^T r`), and at `lambda = 0` its step component is `0 / 0`: zero, not
  NaN. The SVD never gives an exact zero; the Gram route does for its
  numerical zeros (measured: a NaN ratio, every step rejected, on the
  Grad-Shafranov PINN before this guard).
- Step and prediction in closed form from the decomposition: probing many
  lambdas costs one decomposition plus O(k) per lambda.

### Sketch performance
- `_dct2_ortho`: `jax.scipy.fft.dct` goes through a complex FFT, which XLA
  runs 12 times slower than `rfft` on CPU: 13.4 ms for the (1000, 1185) core
  of a 1185-parameter PINN, 20 % of a DSGNAR step, against 6.9 ms here
  (5.7e-16 relative). Reorder (evens, then odds reversed), take the real FFT,
  read every frequency off the half spectrum (above `n / 2` by conjugate
  symmetry, real arithmetic, reversed slices rather than a gather). Most of
  what remains is XLA's: an FFT whose input is computed in the same `jit` runs
  ~5 times slower on CPU than one fed a `jit` argument (0.83 -> 4.85 ms for
  `rfft(2 * m)`), and nothing in a step can make the DCT's input an argument.
- `_count_sketch`: the hashes are drawn at once (`vmap` over their keys, the
  same draws as one by one) and summed by one scatter over
  `n_hashes x n_rows` rows, the rows' scale folded into the signs: 2.84 ->
  1.35 ms on 1000 x 517 rows, bit for bit the same sketch.
- The two sketches commute (`S_L (J S_R^T) = (S_L J) S_R^T`), so the right
  one is applied where it has fewer rows: to every macro-batch when the
  residual rows are fewer than `residual_sketch`, else once to the accumulated
  core. Measured on 10 000 rows x 517 parameters: 46 ms of DCT per step for
  the former. With `parameter_sketch == n_theta` the SRCT is only an
  orthogonal rotation (same step, plus a DCT), so it is skipped.
- The Jacobian of one macro-batch is materialised, sketched and dropped, so
  `batch_size` bounds the memory; probes are vmapped within a chunk of
  `probe_batch_size` and scanned across chunks.
- `_with_state` rebuilds by name on a copy: `update` runs under `jit` and must
  stay functional, and the children's order is the generic flatten's
  business.

## ANaGRAM (`anagram.py`)

### Gram route against SVD route (`solver`)
- `"gram"`: eigendecomposition of the smaller Gram, `A^T A` (P, P) when there
  are more rows than parameters (a PINN) and `A A^T` (n_rows, n_rows)
  otherwise, the singular values being the square roots of its eigenvalues:
  the same direction without forming the long singular vectors, at the price
  of a squared condition number. The direction's relative error is
  `~eps (s_max / s_cut)^2`: measured 7e-5 in float64 at a cutoff of
  1e-6 s_max, 8e-9 at 1e-4; a float64 option for moderate cutoffs, not
  float32.
- At an absolute 1e-6 cutoff (`s_max` ~ 90) the Gram direction was wrong by
  28 % to 140 %: the modes it cannot resolve are the smallest kept ones, those
  that dominate `1/s`. A noise floor does not save it.
- Cost, 2500 x 1185 Jacobian (CPU): SVD 284 ms, Gram 118 ms (`eigh` 100 of
  it, as fast as LAPACK's).
- `GRAM_TOLERANCE = 1e-3`, measured on a PINN (1185 parameters, 2560 rows):
  the prediction `eps (s_max / s_cut)^2` bounds the actual gap (1 to 10 times
  below it in 17 cases of 18), and a gap of that order does not change the
  training: at an absolute 1e-4 cutoff (predicted up to 1.9e-4), Gram and SVD
  reach the same loss after 40 epochs (4.99e-9), the Gram 2.4 times faster. At
  1e-6 (predicted up to 1.9) it was 28 % to 140 % off.
- `"auto"` (default): decided once for a relative threshold; for an absolute
  one the Gram route runs, its own largest eigenvalue (`s_max^2`, exact, for
  free) decides, and the SVD runs only when the Gram cannot resolve the
  cutoff. So `"auto"` costs what `"gram"` does at a sensible cutoff (a power
  iteration for `s_max` would have cost 31 ms: 40 memory-bound products with
  a 24 MB `A`). It picks the Gram at the default absolute 1e-4 on the PINNs
  measured, the SVD at 1e-6 where the Gram is wrong.
- `_decomposition`: RATATAM's decomposition returns functions (to apply
  `V^T`), which a `lax.cond` cannot choose between, so `"auto"` is resolved
  once there (an absolute threshold needs `s_max` to decide, hence the SVD).

### Thresholds
- Cutoffs used in practice are 1e-4 to 1e-3. A relative 1e-4 is not an
  absolute one: on a PINN with `s_max` ~ 90 it kept ~140 modes instead of
  ~390, and the training stalled at 2.5e-5 where the absolute cutoff reached
  5e-9.
- The rows are scaled by `sqrt(w / N)` per label (`_mse_row_scale`), so
  `||b||^2` is the projector's weighted loss and `A` its Gauss-Newton
  Jacobian: the loss weights (a boundary weight) enter the direction, not
  only the line search. The threshold therefore applies to the loss-scaled
  Jacobian, whose singular values are `sqrt(N / w)` times smaller than the raw
  ones.

### System assembly
- Values and Jacobian come from one vjp pass, with the model's frozen
  pre-computed values, once for the whole sample. Without them a model that
  pre-computes (the axis flux of a Grad-Shafranov PINN) evaluates its residual
  with its defaults, and the direction solves another problem than the one the
  line search measures.
- `halves` splits every label's points into the first and second halves
  (the train and test halves of RATATAM), each scaled by its own number of
  points, from one evaluation on the whole sample.
- `_residual_minus_rhs`: a one-component right-hand side is broadcast over the
  residual's components, which lets `lambda *args: 0.0` serve a vector-valued
  residual. The checks are on shapes and types only, so they run at trace time
  and leave nothing in the jaxpr.

## RATATAM (`ratatam.py`)
- Train/test halves (`scaled_system(..., halves=True)`): the RCE test needs
  held-out points; collocation points are i.i.d. draws, so halving the batch
  per residual key gives an independent train/test split while keeping the optimizer self-contained
  (no extra sampler).
- The feature matrix is the transposed loss-scaled Jacobian, augmented by the
  proximal block when `delta > 0`. Only `U`, `S` and products `V^T g` are used,
  `V^T g = S^-1 U^T M g` with `M g = A^T b + delta * dtheta` for
  `g = [b, sqrt(delta) dtheta]`. The Gram route eigendecomposes
  `M M^T = A^T A + delta I` (P, P), the proximal block becoming a shift
  (whatever the shape), or `A A^T` (n_rows, n_rows) when there are more
  parameters than rows and no proximal block (`A^T = U S V^T`,
  `U = A^T V S^-1`).
- One RATATAM step: (1) SVD of the (proximal-augmented) feature matrix on a
  train split; (2) `k_opt` = argmin of the test-RCE curve on the held-out
  split; (3) `[0, k_opt)` cut into `divisor` linearly spaced bands, processed
  high-rank first, each with an informed line search penalising the test
  residual unexplained by the already-committed lower-rank modes.
- The proximal term `sqrt(delta_reg) * (theta - anchor)` (anchor = parameters
  at the step start) keeps each step close to where it began, matching the
  delta-regularised variant of the reference notebook; `delta_reg = 0`
  recovers the plain chunked step.
- Faithful to the canonical JAX reference (`compute_state` / `chunk_update`)
  but jit-safe: `divisor` is static (the band loop unrolls), `k_opt` and the
  band edges stay traced (masks over a static index range), and the line
  search is a fixed grid (1.0 down to ~1e-25) evaluated with `vmap`.
- Both halves come from one evaluation (one pre-computation), so the same
  pre-computed values are used and LM's `rho` compares like with like.
- RATATAM-LM: one damped Gauss-Newton step on the kept modes,
  `delta = U_k (S_k / (S_k**2 + lam) * V_k^T g)`, `lam` adapted across steps by
  the LM gain ratio (Nielsen): accept and shrink `lam` when the step reduces
  the loss, else grow it and retry. It replaces RATATAM's ~120 forward evals
  per epoch (divisor bands x 20-point line search x 2 residual evals) with one
  SVD plus a short accept/reject loop (at most `lm_max_trials` residual
  evals). The damping is the natural-gradient analogue of RATATAM's proximal
  anchor: large `lam` gives a small well-conditioned step, `lam -> 0` full
  Gauss-Newton. `lam` is carried across steps (optimizer state).

## Losses (`losses.py`)
- `_squared_error`, `_absolute_error`, `_left_only` are at module level on
  purpose: a closure built per instance (inside `ScimbaMSE.__init__`) is a
  different object every time, and these end up in pytree `aux_data` where JAX
  compares by identity: two `ScimbaMSE(1.0)` would never compare equal, and
  nothing built from them could share a compiled executable. Same reason as
  `_one_step` at module level in `no_projectors.py`.
- `ScimbaMean` returns `w * (1/N) sum_i lhs_i`, a Monte-Carlo approximation of
  the integral of the left-hand side, the right-hand side ignored. For when
  the quantity to minimise is an energy, not a gap: a Deep Ritz loss minimises
  the integral of `0.5*|grad u|^2 - f*u`, whose integrand is already what to
  average. Through an MSE the energy would be squared and its absolute value
  minimised, pushing towards zero instead of the energy minimum, which is
  negative. The sign matters, hence no square nor absolute value. The
  right-hand side is ignored because an energy has none: the source is inside
  the integrand.
- `set_weights` rebuilds `self.losses` through a pytree round-trip rather
  than reconstructing the loss objects: every `ScimbaWeightedLoss` contributes
  exactly one leaf (its `weight`, declared `dynamic`), while `f`/`g` are
  callables in the aux_data; swapping the leaves swaps the weights and keeps
  `f`/`g` exactly. The new leaves are ordered by flattening a mirror dict of
  the same shape: JAX sorts dict keys when flattening, so a flat list built by
  hand in `self.losses`' insertion order would silently mismatch whenever the
  labels are not sorted.
- `reweight`: `l_i` is the unweighted loss of component `i`, i.e.
  `cur_losses[label][i]` as `__call__` returns it (it divides by the weight).
  The renormalisation applies unconditionally, so `alpha = 0` is a no-op only
  on weights that already have mean 1. A first call rescales whatever weights
  were configured (the default bc weight 10.0 becomes ~2.3), and every call
  after is stable, matching the reference whose weights have mean 1 from its
  first step. The global scale is harmless to DSGNAR (scaling every weight by
  c scales both predicted and actual reduction by c, leaving rho unchanged)
  but shifts the reported loss values. The reference (DSGNAR, arXiv
  2607.02194) carries one weight per condition; scimba one per residual
  component, so the rule runs over the flattened (label, component) pairs.

## One least-squares system for ENG and ANaGRAM (`scaled_system`, 2026-10-03)
- ENG built the scaled rows three times (the Gram contribution, the analytic
  gradient, the points-side rows) and ANaGRAM a fourth (`_system`). They are
  one system now: `A` the Jacobian and `b` the residual, each label scaled by
  `_mse_row_scale` so that the MSE loss is `|b|^2`. ENG reads its Gram as
  `A^T A + eps I` (one product over all the rows, `"symmetric"` or `"gemm"`),
  its gradient as `2 A^T b`, and its points side as `(A, 2 b)`; ANaGRAM and
  RATATAM call the same function.
- Fixed on the way: with a single weight for a multi-component residual, ENG
  scaled its Gram by `w / N` and its gradient by `w / (N size)`, a factor
  `size` apart; `_mse_row_scale` gives `w / (N size)` to both. With the
  default weights (one per component) the two agreed already.
- The points side no longer divides by the row scale (it guarded zero
  weights): `u = 2 b` is zero there by construction.
- Performance traps met on the way, measured on the parametric Poisson
  example (P = 941): concatenating every label's rows into one `A` before
  `A^T A` copies the whole of `A` (Navier-Stokes cylinder 62.7 -> 69.2 s), so
  the params side sums the Gram label by label (`stack=False`); `rows.T @ b`
  materialises the transpose, `b @ rows` does not (30.5 -> 29.4 ms per
  epoch). Left: about +3 % per epoch at P = 941 against the previous code,
  none at P = 3 481; end to end -1 % to +4 % (Navier-Stokes cylinder 62.2 ->
  64.6 s, Laplacian 4D 43.8 -> 43.4 s), same losses.

## Matrix-free ENG on the shared system (2026-10-04)
- `build_g_vector_product_mf_func` applies `A^T A + eps I` as the `jvp` of
  `theta -> b(theta)` (the scaled residual of `scaled_system`, over the active
  parameters only) and its `linear_transpose`. The previous product, written
  by hand: unravelled the whole space (frozen leaves included, so any frozen
  field broke the sizes), skipped the data residuals (its Gram differed from
  ENG's as soon as there were some), treated the intermediate values as
  constants, and carried a `use_linearize` option and duplicated debug
  builders. 319 -> 201 lines; the dense-Gram oracle tests pass, plus one with
  strong conditions.
- DSGNAR's `_unsketched_system` (the test oracle of its sketches) is
  `scaled_system` with its live weights (`losses=`).

## MFENG never ran its conjugate gradient (fixed 2026-10-08)
- ENG's analytic MSE gradient (`grad_from_jactheta`, `"auto"` = on for MSE
  losses) sends `update` through `_natural_direction`: the whole Gram,
  assembled and solved directly. `MatrixFreeENGOptimizer` inherited it, so
  in a `Projector` "MFENG" was ENG (CG iteration counter at 0, Gram built),
  and with `block_diagonal_preconditioning` it also inverted the blocks and
  solved `(B G) x = B g` by QR. Found by a colleague, then by measuring an
  FBPINN that the "preconditioner" made slower (6.4 against 2.8 s per
  epoch). MFENG now sets `grad_from_jactheta = False` (the gradient by
  autodiff, `update` through `preconditioned_grad`). The tests called
  `preconditioned_grad` directly; `test_mfeng_projects_by_conjugate_gradient`
  goes through `project` and forbids `gram_matrix_function`.
- Benchmarks that ran "MFENG" measured ENG until then.
- `block_diagonal_gram`: the subdomain blocks `A_i^T A_i + eps I` from the
  rows of `scaled_system`, one `einsum` on `A` viewed as `(n, N, p)`:
  `n P p` operations against `n P^2` for the whole Gram, equal to its
  diagonal blocks to the last bit. MFENG's block preconditioner uses it and
  never assembles the Gram. (`A` itself is still built: the preconditioner
  costs one Jacobian per epoch.)
- Measured, lid-driven cavity FBPINN (9 x 573 = 5 157 parameters, 7 000
  points, CPU): ENG direct 2.8 s per epoch; MFENG with blocks about 20 s
  (about 110 CG iterations per epoch, each a pass over every point and
  network); MFENG without blocks hits its 1 000 iterations every epoch
  (5 005 in 5 epochs, 472 s). The preconditioner divides the iterations by
  more than 9, and the direct solve still wins at this size.
