# nonlinear_approximation/numerical_solvers: Ensemble PINNs, discrete PINNs

Themed part of the design notes of this folder (index: `../NOTES.md`). Sections are verbatim, in chronological order.

## `EnsemblePINNProjector` (`ensemble_projectors.py`)

### What it is
- The PINN counterpart of the batched FEM solve in
  `examples/examples_jax/fem/solve/classical_approach/uq_batched_transport_1d.py`:
  a family of PDEs that differ by an actual function (a transport field, a
  source), solved at once so that a mean and a standard deviation can be read
  off the result. The FEM version batches a linear solve; this one batches a
  training.
- It is not a neural operator. `PhysicNOProjector` trains one network that
  takes the PDE as an input and generalises across it. Here every member keeps
  its own network and never sees the others: N independent PINNs trained in
  one program. Use the operator to predict for an unseen PDE, and this for N
  honest independent solves: for uncertainty quantification, the members must
  not share parameters.

### Why a class rather than a loop over Projectors (both measured)
- `Projector.build_losses_function` returns a jitted closure over
  `self.model`. N projectors are N different functions, and `vmap` cannot map
  over a function. The loss takes the PDE as an argument: the three-argument
  form `(space, sample_dict, model)` that `PhysicNOProjector` already uses,
  with `Evaluator(model, space)` rebuilt inside the traced function
  (`assembly_post_sampling` has the body of `Projector.assembly_post_sampling`
  with `model` replacing `self.model`).
- Projector pytrees do not share a treedef across members (checked), so they
  cannot be stacked. The approximation spaces do: stack the spaces, batch the
  PDEs with `create_batch`, map over both.
- The prototype's optimizer cannot be reused: `Projector` builds it around a
  two-argument loss with the PDE baked in. It is rebuilt from the same class
  the name resolved to, rather than from a second name-to-class table that
  would drift from `Projector`'s. `replicate` gives every member the same
  initial optimizer state, each then evolving on its own.

### Contracts
- `stack_spaces`: every space must have the same treedef (same architecture,
  same aux_data). Different widths, activations or numbers of sub-models fail
  loudly, which is wanted: silently keeping the first member's structure is
  the failure mode `create_batch` documents for aux_data leaves.
- The PDEs must differ only through pytree leaves. A coefficient left as a
  bare callable lives in `aux_data`, and stacking keeps the first member's
  value and discards the rest without raising (see
  `utils/functional_fields.py`).
- The collocation points are drawn once and shared (`in_axes=None`): the
  members differ by their PDE and weights, not by where they are sampled, and
  sharing keeps the comparison between members meaningful.
- Keep each member's best space, not its last (as `Projector.project` does
  through `_scan_train`'s `best_space`). Without it the ensemble looks worse
  than a loop for a reason unrelated to optimisation: on the antiderivative
  example, 7.19e-02 keeping the last against 4.58e-02 for the loop, same
  weights and steps.

### What it buys, measured
- AntiDerivative1D, 32x32 MLPs, 400 collocation points, 3000 epochs, CPU, idle
  machine, against the same training as a Python loop over Projectors:

| N  | ensemble | loop   | ratio | error, both ways |
|----|----------|--------|-------|------------------|
| 10 | 7.3 s    | 31.4 s | x4.32 | 4.584e-02        |
| 20 | 12.2 s   | 60.1 s | x4.94 | 4.312e-02        |

- The errors match to every digit at fixed N: same steps on the same
  weights, only the schedule differs, which is what makes the timing ratio
  meaningful.
- The gain grows with N (the ensemble takes 1.67x longer for 2x the members,
  the loop 1.91x). Two effects: per step, one dispatch instead of N (2.04 ms
  against 10 x 0.46 ms at N=10); at build time the loop compiles one program
  per PDE, because each functional field carries its own index in its
  aux_data and therefore its own treedef (O(N), device independent).
- `select_n` is not the bottleneck: under `vmap` a `lax.switch` on a
  functional-field index degenerates into `select_n`, but at N=20 going from 1
  to 20 distinct sources costs 2.58 -> 3.38 ms/step (+31 %) and saturates at
  two sources; a cost proportional to the branch count would show a factor
  of 20. Quadrupling the network costs 3.34 -> 8.26 ms. The work is in the
  networks and their derivatives.

### When it is worth using (N=10 members, 2000 collocation points)

| network | gain/step | vmap RSS | loop RSS | verdict      |
|---------|-----------|----------|----------|--------------|
| 8x8     | x2.23     | ~700 MB  | ~680 MB  | use it       |
| 32x32   | x2.33     | 697 MB   | 680 MB   | use it       |
| 128x128 | x3.14     | 968 MB   | 699 MB   | use it       |
| 384x384 | x1.18     | 1863 MB  | 844 MB   | loop instead |

- The gain peaks in the middle then collapses, and memory goes the other way.
  Above the baseline the 384x384 ensemble holds 1183 MB against the loop's
  164 MB (7x) for a speed-up of 1.18. `vmap` keeps N sets of activations and
  gradients alive at once; once each member's matmul saturates the machine on
  its own, batching buys throughput it cannot use while paying the memory.
- The gain rising from x2.23 to x3.14 before falling rules out dispatch
  overhead as the explanation: dispatch is a fixed cost per call, so its
  relative benefit can only shrink as the work grows. A rising curve means XLA
  does genuine batched arithmetic (ten (400x128)(128x128) matmuls become one
  batched operation).
- Compilation is a separate constant win: 0.51 s for the ensemble against
  4.15 s for the loop, unchanged across network sizes (it tracks the number of
  programs, one against ten).
- For large members, batch in chunks: a `vmap` whose width stays under the
  memory budget, and a Python loop over the chunks. Not implemented; the
  class batches everything it is given.
- N=1 is the control: ensemble and loop agree (0.95). The first version of
  the benchmark timed the loop while it was still compiling members 1..N-1
  and reported a 146x speed-up.

### Training as a scan, compiled once (2026-11-20)
- Reported: an ensemble of 3 `GalerkinEllipticApproximationSpace` over a
  `ClosedScheme` (Adam, strong residual, 2000 points) ran at 52 ms/epoch over
  20 epochs, against 3 ms for one member under `Projector`.
- Cause, measured: `project` called `build_one_step_optim` at every call, a
  fresh closure under a fresh `jit`, so every `project` recompiled the step
  (1 program, ~0.6-1 s, spread over the epochs of the call: 52 ms/epoch at 20
  epochs, 14 at 100). The step itself was fine: 4.4-4.8 ms/epoch for the 3
  members, 8 ms for 3 Projectors in a row. The vmapped Newton `while_loop`
  of the closed solve is not the problem (it runs until the slowest member
  converges, which costs nothing visible here).
- Now: `project` runs chunks of a `lax.scan` over the epochs (the step, the
  best-member tracking with `_keep_better` inside), jitted once per instance
  and chunk length (`_scan_cache`). The second `project` compiles 0 programs.
  The trained members are bitwise those of the previous Python loop, and equal
  to a loop of `Projector(..., optimizer="Adam")` with the same key to 1e-15
  (note: `Projector`'s default optimizer is ENG, the ensemble's Adam).
- Measured on a loaded machine, interleaved A/B in one process, min of 3,
  ms/epoch (old = previous step without its recompilation):

| case                                  | old  | scan 20 | chunk 1 | Projector x N |
|---------------------------------------|------|---------|---------|---------------|
| closed, B=3                           | 4.79 | 4.46    | 4.21    | 8.05          |
| GRF ParametricField, N=10, 128x128    | 32.7 | 31.4    | 32.5    | 47.7          |
| GRF registry field, N=10, 32x32, 400  | 1.90 | 4.24    | 1.83    | 4.68          |

- The scan itself buys little over a cached jitted step (one dispatch per
  epoch is cheap); what mattered is not recompiling.
- Registry functional fields (`make_functional_field_class`) and a scan do not
  mix: the batched `lax.switch` becomes a `select_n` over the N branches, and
  inside the while body XLA materialises a transpose of every branch's
  `(N, 50, n_points)` GRF table (20 such transposes in the scan body against 1
  in the plain step, from the compiled HLO), x2.2 slower. `scan_chunk=None`
  therefore picks 1 when a PDE holds an `AbstractFunctionalField`, 20
  otherwise. `ParametricField` (one function, coefficients as data) has no
  such branch and scans normally: prefer it for a family.

### Shared by the ensembles built alike (2026-11-20, later)
- The `_scan_cache` per instance is gone: `_scan_train` is a module-level jit
  taking the sampler (a pytree), the stacked space, the optimizer and the
  batched PDEs as arguments, the epochs and counts static. The member loss
  (`_MemberLosses`) compares by value (the weights, `one_loss_by_equation`;
  the model is an argument). A second ensemble built alike compiles 0
  programs (2 before), bitwise the same members (3 members, 64 points:
  0.29 -> 0.27 ms/epoch, noise). Same mechanism as `Projector`
  (`notes/projectors.md`, "Projectors built alike").

## `DiscretePINN` (`discrete_pinns.py`)
- Time is discretised by a Runge-Kutta method (implicit, explicit or IMEX).
  At each stage a PINN solves the spatial problem, the explicitly treated
  terms acting as a source term in its residual. Like `Projector`,
  `initialize` and `solve` return a new instance.
- PDE factories: `explicit_pde` / `implicit_pde` may be a callable
  `t -> AbstractPhysicalModel` when the operator itself (not just `f_rhs`)
  depends on time (a diffusion coefficient `k(t, x)`). It is rebuilt at each
  stage: at the known stage's own time for the known contributions of
  `build_rhs_general_rk`, and at the implicit time
  `current_time + butcher_tableau.compute_c_imp(stage) * dt` for the stage's
  own PDE. For a fixed `implicit_pde`, `build_implicit_pde_for_stage`
  reproduces exactly what `build_pdes` builds, since the factory ignores `t`.
- A fixed PDE becomes a constant factory returning a fresh deep copy on every
  call, matching the "one deep copy per stage" behaviour of `build_pdes`, so a
  fixed instance behaves as before factory support was added.
- The missing half (explicit or implicit) is a zero-residual PDE rebuilt from
  the given one's own factory at `t`, not a frozen snapshot (e.g. built once at
  `time_domain[0]`): a snapshot would silently pin any time-varying data the
  residual override does not touch (boundary conditions, most notably) to its
  value at that one time for the whole run. Zeroing only the interior residual
  leaves everything else, boundary residuals included, as the factory built
  it. So `explicit_pde` alone is enough for a fully explicit run with
  time-varying boundaries.
- `stage_terms(stage)` already encodes whether the stage is intermediate
  (a row of `A_exp`/`A_imp`) or the final combination (`b_exp`/`b_imp`).
- The `kwargs` of `solve` configure the `Projector` (optimiser,
  regularisation); `project_scan` takes none of them and would refuse them.

- The errors over time draw from keys folded off the training key
  (`fold_in(fold_in(key, 0x5EED), step)`), never from the training stream
  (2026-10-04). They used to `split` it inside the `scan`: giving or not an
  exact solution changed every later collocation draw, so the same `solve`
  ended at a loss of 2.05e-10 with the error evaluation and 6.33e-06 without
  (1D heat, 20 implicit-Euler steps). Now identical either way; the
  examples' recorded numbers moved with their random stream.
- `n_error` (constructor, default 150 000) sets the size of that
  evaluation. Measured on the same case: 20 % of the `solve` time (1.93 s
  against 1.56 s, 1 000 training points per stage).

- `mass` (a diagonal, one entry per output component; `None` is the
  identity) weights the identity term of each stage, `mass * rho + a_ii dt
  L(rho)`, and the carried `u_n`. A zero entry makes that component an
  algebraic constraint (the vorticity-streamfunction example's `psi`).
  `solve(keep_space_history=True)` stacks the space of every step, to
  checkpoint after the scan. Both replace a subclass of the double shear
  layer example that copied `build_pdes`, `build_rhs_general_rk` and
  `solve` (about 150 lines): it broke silently when `build_pdes` and
  `self.pdes` were removed on 2026-10-04 (`AttributeError` at the first
  step). The other examples, which pass no mass, are identical to the digit.

## Neural Semi-Lagrangian: removed (2026-11-18)

The old `NeuralSemiLagrangian` (characteristic feet, diffusion by stencils or
SDE paths, reaction splitting) was removed with its examples and tests; the
design notes are in the git history.
