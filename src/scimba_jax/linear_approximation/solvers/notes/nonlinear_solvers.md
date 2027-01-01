# linear_approximation/solvers: Anderson, line searches, LM, nonlinear-solve layer, Newton

Themed part of the design notes of this folder (index: `../NOTES.md`). Sections are verbatim, in chronological order.

## Anderson acceleration (`anderson.py`)

Status 2026-11-30: `anderson.py` is not in the tree (no Anderson solver in `solvers/`); historical design note.

- The fixed-point map is the Newton step itself, `G(u) = u + delta(u)`: this
  is Newton accelerated, with the same `jacobian_fn`. Anderson on a plain
  Richardson map (`u - F(u)`) would avoid the Jacobian but needs that map to
  be a contraction, which an elliptic residual is not without scaling.
- Cost: one least-squares problem per iteration with `depth` unknowns,
  independent of the system size, and no extra assembly (it reuses the steps
  Newton already took). `depth = 1` is NOT plain Newton (corrected
  2026-10-31, docstring and this line said it was): once `k >= 1` the window
  holds the previous iterate, an unmasked column, so `gamma` is in general
  nonzero and the step mixes the current and previous Newton steps
  (Anderson(1)). Plain Newton is `NewtonSolver`.
- The history lives in fixed-size buffers (static shapes, `jit`-able).
  Column j holds the j-th most recent entry, so the differences span the same
  subspace as the successive differences of the textbook form.
- Masking the unfilled columns is required: an empty slot holds zeros, so the
  difference against it is `x_k` itself, a fictitious past iterate at the
  origin that the least squares then uses. Unmasked, the first steps are
  polluted and the iteration takes 12 steps where Newton takes 4, whatever
  the depth. Masked columns make the problem rank-deficient there and the
  minimum-norm solution puts no weight on them.
- `gamma` minimises the predicted residual; the step is
  `u + beta*g - (dX + beta*dG) gamma`. Using `dG` alone in the correction (the
  obvious slip) makes the iteration worse in proportion to the window: 10, 14,
  20, 27 iterations for depths 1, 2, 3, 5 where Newton alone takes 5.

## Line searches (`line_search.py`)

- The merit function is `phi(alpha) = 0.5*||F(u + alpha d)||^2`, the
  residual, not a loss. The names are the optimizers' (`"armijo"`,
  `"logarithmic_grid"`) so the same word means the same thing on both sides of
  the library, but what is minimised differs, and so does the code (no
  sampling, no pytree partitioning).
- `"logarithmic_grid"` is `vmap`-able at a static cost (a fixed set of
  candidates evaluated at once): the per-cell Newton of the DG projection
  needs it, where a backtracking loop would run until the last cell is done.
- The grid keeps the largest acceptable step (Armijo test). Taking the
  smallest residual instead shortens good steps and Newton loses its
  quadratic convergence: on `-div((0.1 + exp(-u^2)) grad u) = f` from
  `u0 = 1`, 16 iterations against 6 for the undamped step. A non-finite
  candidate is never acceptable, so an overflowing full step is skipped.
- Measured effect: on the schemes of this repository the full step is almost
  always accepted, so damping is close to a no-op (identical iteration counts
  on `-div((1+u^2) grad u) = f` from starts as far as `u0 = 10`). Where the
  step is finite but bad it helps a little (5 iterations against 6 on
  `0.1 + exp(-u^2)` from `u0 = 10`). It does not help at all on:
  - a NaN step: the learned-post-processing divergence (DOFs at `8e16`, then
    NaN) comes from the linear solve on a near-singular Jacobian, so `delta`
    is already NaN. That needs a regularized or trust-region step
    (`regularized.py`);
  - an iteration that cycles rather than overshoots (a non-monotone
    coefficient such as `1 + 0.9 sin(5u)`): undamped and damped alike fail.
- Hence the default `"none"`: a line search is worth using when the residual
  increases along the step.

## Levenberg-Marquardt (`regularized.py`)

Status 2026-11-30: `regularized.py` is not in the tree (no LM solver in `solvers/`); historical design note.

- Answers the failure mode above: when `J` is singular or close enough that
  `jnp.linalg.solve` returns garbage, Newton's step is NaN and no shortening
  helps. Measured on a learned post-processing with an untrained network (DOFs
  reached `8e16`, then NaN); neither the line searches nor Anderson touch it.
- `(J^T J + lambda D) delta = -J^T F` is nonsingular for any `lambda > 0` and
  reduces to Gauss-Newton as `lambda -> 0`. Accepted step: `lambda` shrinks.
  Rejected step (the iterate does not move): `lambda` grows, which shortens
  the step and turns it towards `-J^T F`, the steepest descent. A non-finite
  trial is a rejection like any other, which is what makes the method usable
  where Newton produces NaN outright.
- `D = diag(J^T J)` (Marquardt's scaling) rather than the identity: DG mass
  and stiffness blocks differ by orders of magnitude between the constant and
  the high-order modes, so one `lambda` on the identity damps the wrong
  directions.
- Cost: a `J^T J` product per iteration, and the conditioning is squared. It
  is a fallback for when Newton's step is not defined.
- Rejected steps count in `max_iter` (they cost a solve). `lam_max`: beyond it
  the step is essentially steepest descent and growing `lambda` only makes it
  shorter.

## The nonlinear-solve layer (`base.py`)

- A discretization hands over a residual `F(scheme, dofsl)`; how it is
  annihilated (one linear solve, Newton with an assembled Jacobian,
  Newton-Krylov, Anderson, a damped variant) is a strategy, and strategies
  live here so that a scheme does not grow a copy of each.
- The gradient is factored out of the strategies: the adjoint depends on what
  `u*` satisfies (`F(theta, u*) = 0`), not on how it was found, so
  `solve_with_implicit_diff` carries the `custom_vjp` once and a new strategy
  writes only its forward loop. The collocation solver differentiates a
  least-squares stationarity condition `J^T F = 0` instead (`F(theta, u*)` is
  nonzero there): a different adjoint, which belongs beside this one.
- Since the backward never traverses the forward loop, the loop can be a
  `lax.while_loop` with a genuine stopping test: a linear problem costs one
  iteration and a converged state stays put.
- `SolveReport`: without it a caller cannot tell "converged" from "ran out of
  iterations" from "diverged" (all return an array of the right shape; a
  diverged solve shows up much later as a NaN in a loss). `n_linear` is the
  total over the nonlinear steps: it says whether an inexact strategy saved
  work, the last step's count alone says nothing.
- A non-finite final residual gives NaN DOFs (`_forward`, 2026-10-24). Every
  loop tests `||F|| > tol`, which is False for a NaN: a NaN residual at the
  warm start stopped the loop before its first iteration and the warm start
  came back, finite, with only `report.converged = False` to say so. Measured
  on the PIC field solve, where a tabulated source gave a NaN residual: the
  previous step's field was reused, nothing raised. Done once at the entry
  points (single, batch, primal and `fwd`), so every strategy inherits it.
- Solvers are frozen dataclasses: an instance is a non-differentiable
  argument of `custom_vjp`, which requires it to be hashable, and a solver is
  configuration rather than state. `adjoint_solve` defaults to a dense solve
  of `J^T lam = rhs`; a matrix-free strategy overrides it (its whole point is
  never to assemble, and a nonsymmetric Jacobian needs the same Krylov method
  in the adjoint as in the forward). It transposes the forward's
  linearisation rather than differentiating the residual again.
- `needs_linearize`: a linear strategy wants the residual and the JVP
  together; taken apart, the residual is traced twice, since a JVP re-traces
  the function it differentiates.

### Preconditioner as an argument of the `custom_vjp`
- A pytree preconditioner travels as an ordinary argument, outside `solver`
  (a non-differentiable argument). The solve's `jit` passes it that way
  (`galerkin.jitted_solve`), so inside it the preconditioner is made of
  tracers, and a tracer in `nondiff_argnums` is what JAX cannot handle.
  Measured: any gradient through a Krylov preconditioned by a multigrid raised
  "No constant handler for type DynamicJaxprTracer", while the same solve
  without gradient ran. Its cotangent is a symbolic zero (the preconditioner
  shapes the iteration, not the solution), so nothing as big as a multigrid
  is materialised.

### Warm-starting the adjoint (`adjoint_init`)
- An iterative strategy starts its forward from `dofsl_init`; `adjoint_init`
  is the same for the adjoint solve. The backward has only one way out, the
  cotangents of the inputs, so the new adjoint `lam` leaves as the
  "cotangent" of `adjoint_init`:

  ```python
  (loss, dofs), (g_theta, lam) = jax.value_and_grad(
      loss_fn, argnums=(0, 1), has_aux=True)(theta, lam_prev)
  ```

  and `lam` is the next evaluation's `adjoint_init`. That cotangent is not a
  derivative (the solution does not depend on where an iteration starts): it
  is a contract, valid only while each `adjoint_init` feeds one solve (two
  solves would have their adjoints summed). It buys what an optimisation loop
  needs: the medium moves little between two evaluations and the Krylov
  tolerance is absolute, so both solves start close and stop early, which a
  factorisation cannot profit from. `None` keeps the zero start and the zero
  cotangent (the previous behaviour exactly).
- With `adjoint_init` given, the cotangent of `dofsl_init` is the solution
  `u` (it used to be zero). One `jax.grad` with respect to
  `(dofsl_init, adjoint_init)` hands back the next two starting points
  `(u, lam)` without the caller knowing which solves its loss contains:
  `Projector.project_persistent_state` relies on it. Same one-solve-per-start
  caveat.

### A batch of solves sharing data (`solve_batch_with_implicit_diff`)
- Same forward and adjoints as `jax.vmap` of `solve_with_implicit_diff`; what
  differs is where the batch is summed in the backward. Under a `vmap` of
  single solves each VJP of `lam_b^T F(shared, item_b, u_b)` is its own
  `custom_vjp` and runs its own pullback through `shared`. Here one
  `custom_vjp` wraps the batch and one VJP of `sum_b lam_b^T F(...)` is taken:
  the sum happens where shared data meets batched data (a coefficient's values
  at the quadrature points), and the pullback through `shared` (a network
  evaluated at the quadrature points) runs once.
- Measured on the camembert FWI (FEM Q2, 6 498 DOFs, 3 frequencies x 21
  shots, medium a Fourier-feature MLP): the per-solve VJPs cost 2.05 s of a
  3.6 s objective-and-gradient, the network pulled back at 28 000 quadrature
  points 63 times over.
- `grouped`: the frequencies of a survey, each with its own shifted-Laplacian
  cycle. What depends on the group only must be group data: broadcast to every
  member, it becomes batched along the members and everything computed from it
  (a frequency's element matrices) is recomputed per member, measured 21 times
  on the camembert. The pullback through `shared` is still one for all
  `G x B` solves: vmapped over the groups from outside, each group pulled the
  medium's network back on its own (camembert: four 72 MB copies per
  evaluation, 5 frequencies x the Fourier features at 28 000 quadrature
  points).
- `build` is a non-differentiable argument of the `custom_vjp`, and the
  natural one closes over traced values (the frequency of an outer `vmap`,
  the template scheme passed to the caller's `jit`). A tracer in a closure
  escapes the `custom_vjp` (measured: UnexpectedTracerError on the camembert,
  `omega` captured). `jax.closure_convert` hoists them into an explicit
  argument, which travels with `shared` and is differentiated like it: the
  gradient w.r.t. a captured frequency is not lost.
- The 128 small compilations of the first per-solve Jacobi call (reported
  with `coloured_jacobi(per_solve=True)`, 758a671e5) were not the
  preconditioner: they were the FEM fast-assembly plan, prepared INSIDE the
  batched programs (`ensure_compile_time_eval`, op by op) because no scheme
  of the problem had been prepared eagerly. The reference Jacobi prepared
  one by assembling its blocks; the per-solve one does not. Measured on the
  ROM thermal block script: 985 compilations against 850, 131 of them
  `_space_tables` and its geometry. `Galerkin.solve_pure_batch` now
  prepares its first scheme when it is concrete, and
  `ParametricProblem.prepare` the scheme it builds: 854. A batch first
  called inside a `jit` with nothing prepared paid the in-trace preparation
  (191 compilations on the Stokes channel, 3.4 s); fixed at the source
  (2026-10-29): `FastAssembly._prepare` builds its plan through
  `scimba.run_outside_traces` (JAX: a worker thread, whose trace state is
  empty, the context variables copied), so the jitted tables compile whole:
  2 compilations, 1.7 s (the batch and `_space_tables`), without a prior
  eager prepare. The same move for the mesh's stored geometry
  (`StorageModes.request_storage`): a scheme first built inside a `jit` had
  stored tracers on the shared mesh, met by the next solve outside it as an
  escaped tracer.

## Newton strategies (`newton.py`)

- `max_iter` is a cap: the iteration stops as soon as `||F|| <= tol`, so a
  linear problem costs one step whatever it is set to.
- `_flat_operator`: a `BlockMatvec` (what a multi-space block linearisation
  returns) already maps flat vectors to flat vectors and is handed over as is.
  A closure around it would hide its blocks from a preconditioner built at the
  same point, which would then trace the weak form again to rebuild them.

### `LinearSolve`
- For a problem that is linear, Newton converges in one step and every
  further iteration is a wasted Jacobian. Asking for it by name says what the
  problem is, rather than `max_iter=1`, a line that then gets copied into
  examples where the problem is not linear. The residual is still measured
  afterwards, so `report.converged` says whether the problem really was
  linear; `tol` does not stop anything.

### `LinearKrylov`
- `LinearSolve` assembled a dense Jacobian; this stays matrix-free, which is
  what an elliptic Galerkin solve wants. It is `NewtonKrylov` with the outer
  loop removed, and what a loop costs on a linear problem is tracing:
  `NewtonKrylov` traces the residual three times (initial `F`, inside the line
  search, for the report), this traces it once. Invisible on a scheme whose
  residual traces in half a second; on a multi-patch container one trace is
  seconds and nothing amortises it.
- The residual at the solution is reported without a second assembly: the
  problem being linear means `F(u0 + delta) = F(u0) + J delta`, and the Krylov
  loop already carries `||-f_0 - J delta||`. Exact, not an estimate; a problem
  that was not linear still says so, because the identity is then false and
  the number comes out large.
- `operator_source`: `"own"` linearises the scheme, residual and operator out
  of one trace (`Galerkin._linearize_scheme`; a scheme that prefers its own
  route overrides it). `"preconditioner"`: a preconditioner that already holds
  a linearisation at the solve's point (a multigrid whose finest level
  assembled its blocks and its residual, a coloured Jacobi read off those
  blocks) hands both over (`finest_linearisation`), and the solve's jit traces
  no assembly at all. Only valid at the preconditioner's point:
  `Galerkin.solve` checks it eagerly (`linearisation_point_ok`) and refuses
  otherwise; a direct caller of `solve_with_implicit_diff` is trusted. The
  adjoint uses the same operator (the problem is linear, so the operator at
  `dofsl_sol` is the one at the solve's point) and traces no assembly either.
- `needs_jvp` and `needs_linearize` both: the linearisation drives the Krylov
  loop, but a preconditioner is built from the JVP (`NewtonKrylov._precond`)
  and `operator_source` may hand the loop back to it. Asking for a function
  factory costs nothing until it is called.
- The preconditioner is built after the linearisation and handed it. One that
  carries its own copy of the operator (a multigrid, whose finest level is the
  system being solved) would otherwise trace the residual a second time from a
  different code path (`jax.linearize` here against `_make_jvp_base_fn`
  there), which no sharing can merge afterwards. Only preconditioners that
  declare `wants_operator` get it.
- `_precond` is defined rather than inherited, because the class does not
  inherit from `NewtonKrylov`, and its absence was invisible for a long time:
  `forward` called `NewtonKrylov._precond(self, ...)` unbound and worked;
  `adjoint_solve` delegates to `NewtonKrylov.adjoint_solve`, which calls
  `self._precond(...)` bound and did not. Every forward solve was fine and the
  first backward pass raised `AttributeError` inside the VJP, found the first
  time a gradient was taken through a multi-patch container.

### One torch compile site per Krylov solve (`krylov_solve`, 2026-10-24) (torch backend)

All timings of this section are torch-backend measurements (JAX is a fused XLA loop).
- On torch the `while_loop` of a Krylov method is a Python loop: in eager
  mode every iteration pays per-operation dispatch (gather, batched products,
  scatter, a dozen vector operations), 120 to 145 us per plain CG iteration
  at 1 089 DOFs, 570 us with a frozen two-level Schwarz at 289 DOFs, against
  a fused XLA loop. Mode `"on"` compiled only the cell assembly.
- `krylov_solve` (both Newton strategies): when the operator is assembled
  blocks (`BlockMatvec` whose blocks are arrays; a DG block carries numpy
  index tables, which a compiled site would receive as tensors) and the
  preconditioner is none or builds from itself and an operator
  (`builds_from_operator`, `FrozenSchwarz`), the loop and the
  preconditioner's construction run in `_krylov_site`, a
  `torch_compile_site`: one compiled program with torch's `while_loop`
  operator. Inline on JAX (the solve's jit): the JAX results are
  bit-identical. CG and BiCGStab only (`SITE_KRYLOV`); the other methods
  keep the closure path (FGMRES unrolls its rotations, not tried).
- Measured (one thread; site call against the eager loop): plain CG at
  32^2, fixed cost 0.35 ms per call (0.15 ms flattening the operator, whose
  scheme is a child, 75 us hashing a fresh treedef, the rest dynamo's
  guards), then 20 to 30 us per iteration instead of 120 to 145; frozen
  two-level Schwarz at 16^2, 0.64 ms then 85 us per iteration instead of
  570 (two `lu_solve` of torch, 15 us each with their pivot checks, are a
  third of it). The same iterations as eager torch and as JAX; the solutions
  differ from the eager ones at rounding level (inductor fuses reductions).
- First call: a graph holding a `while_loop` is not taken from inductor's
  FX graph cache, so the site compiles in every process (1 to 2 s for the
  Schwarz cases, more with ORAS).
- Tried and dropped: the linearisation and the loop in one site
  (`LinearKrylov`, the cell assembly inlined, the scheme flattened once per
  solve instead of twice). Warm: FE heat time loop 32^2 11.9 -> 8.9 ms,
  SDIRK3 with Schwarz 16^2 62.8 -> 44.7 ms, ORAS k = 20 15.9 -> 14.3 ms.
  But the assembly then sits in a graph with a `while_loop`, out of the FX
  graph cache, and inductor generates it again in every process: first call
  4.6 -> 7.6 s (heat), 9.5 -> 27 s (ORAS). A run of a few hundred steps
  loses more than it gains.
- `cpp_wrapper` (inductor's C++ wrapper) did not lower the per-iteration
  cost (2.5 against 2.4 ms for 20 Schwarz iterations): the time is in the
  kernels and extern calls, not in the Python wrapper.

### Adjoint route (`adjoint`, both Krylov solvers)
- `"transpose"`: Krylov on `J^T` with the forward's preconditioner (exact for
  a symmetric one). `"complex_symmetric"`: for a complex problem in real form
  `u = (u_re, u_im)` (last DOF axis) whose complex matrix is symmetric,
  `A^T = A` (Helmholtz, a PML included), `J^T = P J P` with `P = diag(1, -1)`
  on the components, so `lam = P J^-1 P r`: a forward solve, which the
  forward's preconditioner fits. Measured with a shifted-Laplacian multigrid:
  the `J^T` solve did not converge (2 000 BiCGSTAB iterations, residual 6.7)
  where the forward took 70, and nothing said so: the gradient was just wrong.
- `J^T v` is the transpose of the forward's linearised operator
  (`jax.linear_transpose`), still no matrix. With `linearization="blocks"` it
  is the element matrices applied backwards (gather / `einsum` / scatter). The
  previous version pulled a VJP of the whole residual through the assembly at
  every Krylov iteration (the `"jvp"` route) and rebuilt the preconditioner
  from nothing. Measured on a Laplacian Q2 48x48 (9 409 DOFs, CG to 1e-9): the
  adjoint 153.7 ms against 33.1 ms, the same 340 iterations, `lam` equal to
  seven digits; x5.1 per product on a curved mapping. In a time loop each
  stage is one such adjoint under the `scan`, so the factor repeats `nt`
  times. Without `linearize_fn` the VJP path remains.
- The Krylov method must match the forward one: a nonsymmetric Jacobian has a
  nonsymmetric transpose, and CG misconverges on both alike. The
  preconditioner is built as in the forward, handed the operator (a multigrid
  reuses its trace of the finest level), and applied through its
  `transpose` when it has one (a Schwarz operator, 2026-10-30: the
  multiplicative ORAS sweep applied untransposed left the Maxwell adjoint
  unconverged and the gradient 16 times off, silently), untransposed
  otherwise: exact for a symmetric `M` (Jacobi, a symmetric cycle), a
  preconditioner and not the inverse otherwise. An unconverged adjoint
  still raises nothing.

### `GaugedNewtonSolver`
- An enclosed flow (a cavity, Dirichlet velocity on the whole boundary)
  leaves the pressure constant free: `J` has a one-dimensional kernel and
  `jnp.linalg.solve(J, -F)` returns garbage or `nan`. Bordering with the gauge
  `k` gives a system invertible as soon as `k` is not orthogonal to the
  kernel; the correction carries no constant (the mean is held where it
  starts). `mu` is zero for a consistent system (`F` orthogonal to the left
  kernel), which a FAS coarse level is.
- Meant for small systems (a multigrid coarse level, where a dense LU is the
  right tool). Measured as the coarse solver of the FAS on the lid-driven
  cavity: the same cycle counts as a GMRES-Newton to `1e-11`, and no Krylov
  tolerance to tune.

### `NewtonSolver` / `NewtonKrylov`
- The full step is the right default near the solution and the wrong one far
  from it (see `line_search.py`).
- `cg_solver`: a nonsymmetric Jacobian (advection, cross-coupling) needs
  `"gmres"` or `"bicgstab"`.
- Eisenstat-Walker forcing: far from the solution an exact linear solve is
  wasted work (the direction it computes so carefully points towards a point
  that will be discarded). `forcing_alpha` defaults to the golden ratio, the
  classic choice; `eta_max` is also used at the first iteration (no previous
  residual). A traced linear tolerance costs nothing: the Krylov loops test it
  at runtime, so the solve still compiles once (verified on all three
  methods). The linear tolerance never goes below the caller's `tol`.
- `rebuild_preconditioner`: off by default, a preconditioner built on
  `J(u_0)` is what a mildly nonlinear problem wants and rebuilding costs a
  setup per step. On for a Jacobian that moves far: Navier-Stokes, whose
  convection block and PCD Schur approximation read the current velocity
  (frozen at `u_0 = 0` it is the Stokes preconditioner, and the Krylov count
  climbs with Re). The preconditioner must then be traceable
  (`BlockSchurPreconditioner` is: its inverses relinearise inside the
  solver's trace); it is handed the step's own operator, so nothing is
  assembled twice.
- Each step's operator is the scheme's linearisation
  (`Galerkin._linearize_scheme`): the element matrices for
  `linearization="blocks"`, `jax.linearize` by default. The residual it also
  returns is already in the state; unused, XLA drops it.
- `preconditioner_scheme` / `preconditioner_operator` (2026-10-23): a problem
  that is not itself a scheme (a time stage, `GalerkinStage`) names what the
  preconditioner is built on and the operator handed to a `wants_operator`
  one; residual and JVP stay the problem's. This let the implicit DG time
  stages move onto `NewtonKrylov` with the preconditioner they had.
- A `wants_operator` preconditioner built once (not rebuilt per step) is
  handed the initial linearisation (2026-10-23): a `BlockMatvec` with its
  COO triplets, so a Schwarz reads its blocks by indexing instead of probing.

## Relative tolerance of `NewtonKrylov` (`rtol`, 2026-11-27)
- `NewtonKrylov(rtol=...)`: `tol_eff = max(tol, rtol ||F(u0)||)`, from the
  starting residual inside the trace (no host sync), used for the stop, the
  Krylov tolerance, the forcing floors (`tol` of Eisenstat-Walker, `0.8 tol`
  of the constant forcing and of the chord path) and the report. Why: an
  absolute `tol` had to be computed by the caller from a residual (the liver
  example assembled the residual at the full load once more for it), and a
  batch of problems of different scales had one tolerance for all.
- `rtol = 0` returns `self.tol` (the Python float) from `_effective_tol`: the
  same constants as before, bit for bit (test: a negligible `rtol`, whose
  traced tolerance equals `tol`, gives the same solution, counts and report
  on the plain, Eisenstat-Walker, constant and chord paths).
- The chord path computes the starting residual once more when `rtol > 0`
  (its first residual comes from the first linearisation, inside the loop);
  with `rtol = 0` it is unchanged.
- The adjoint solve keeps `tol`: its right-hand side (the cotangent) has no
  relation to `F(u0)`; a relative adjoint tolerance would be `LinearKrylov`'s
  `rtol` on that right-hand side, not done.
- `SolveReport.tol` (new, last field, default None): the tolerance
  `converged` was tested against; every strategy fills it through
  `make_report`.
- Field `rtol` last in the dataclass, so positional calls keep their order.
