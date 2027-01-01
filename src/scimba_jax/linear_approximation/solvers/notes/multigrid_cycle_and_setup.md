# linear_approximation/solvers: Multigrid cycle, set-up, threads, growth with refinement

Themed part of the design notes of this folder (index: `../NOTES.md`). Sections are verbatim, in chronological order.

## Multigrid cycle (`multigrid.py`)

- One class for every hierarchy. Everything that depends on the kind of mesh
  (how the levels were coarsened, which transfer connects them) is settled in
  `transfer/hierarchy.py`; nothing here branches on it, which is what keeps a
  Cartesian grid, a patch container and a nested GMSH hierarchy from growing
  three multigrids.
- `MG` is an `AbstractPreconditioner`: it can be handed to CG where a Jacobi
  is (usually the mode that wins), and it also solves on its own (`MG.solve`).
- 3D Cartesian hexahedra needed no change here (2026-10-12): the tensor
  transfer, the Galerkin blocks and the damped Jacobi are dimension-free.
  Laplacian, V(2,2), `omega = 2/3` (Q1) or `0.5` (Q2), Galerkin coarse levels:
  Q1 0.098 at 8^3 and 0.099 at 16^3 on two and three levels, PCG 4
  iterations at both sizes; Q2 0.223 at 4^3 and 0.214 at 8^3, PCG 6-7.
  Hierarchy 0.6-1.1 s and smoother setup 0.7-0.9 s (compilation dominated),
  a compiled cycle 0.02-0.03 s at 4 913 DOFs (`test_multigrid_3d.py`).

### Where the cost goes
- Everything expensive happens in `MG.setup`, eagerly, outside any trace: the
  per-level smoother states and the coarsest operator, assembled once by
  `n_coarse` matvecs and factorised once. A cycle costs sweeps, transfers and
  one back-substitution. If the factorisation were redone per cycle, the
  whole thing would be slower than the CG it accelerates: the factors are
  stored, not the matrix.
- `jax.block_until_ready` on the factors: the factorisation is dispatched
  asynchronously, and without it a timer around the constructor reports the
  dispatch. Measured on a 13 122-dof coarse level: "setup 0.9 s" for a 9.1 s
  LU then paid invisibly inside the first solve.
- `assemble_level_operator` is closure-free: `Level.matvec` builds a fresh
  closure on every access, and an assembly keyed on it would never be reused.
- In FAS there is nothing to factorise: the coarse level is solved by the
  injected nonlinear solver, which builds its own Jacobians. Assembling the
  setup one would cost `n_coarse` matvecs for an object the cycle never reads,
  and under `relinearise` once per cycle (measured on 289 coarse dofs: 289
  matvecs).
- The smoother is set up at `level.dofsl_lin`, the point at which
  `level.matvec` linearises: a smoother built elsewhere sweeps a different
  operator than the cycle's. On a linear problem the two coincide, which is
  why the gap stayed invisible until `relinearise`.

### The coarse operators
- Every level's operator is what its `Level` carries: rediscretised, or (the
  builders' default) projected from the finest blocks by Galerkin
  (`P^T A_h P` block by block, `transfer.hierarchy.galerkin_coarse_blocks`).
  The cycle never composes transfers itself. FAS needs rediscretised ones,
  since `F_H` must be a genuine nonlinear operator (`P^T A P` makes no sense
  for a nonlinear operator).
- Every level of a vector (H(div)) hierarchy must be Galerkin:
  rediscretisation does not commute with the transfer there, and one
  rediscretised level amplifies the cycle (measured, a factor 31).

### `coarse="smoother"` (2026-11-12)
- The coarsest level swept by the smoother (`nu_coarse` forward then backward
  sweeps from zero, a symmetric solve) instead of the dense LU: no `n_c^2`
  factor. Written for `FrequencyMG` (schwarz/frequencies.py), which holds one
  cycle per toroidal frequency: on the JET aligned section at refine 1 the
  `Q_1` coarse level of a 2-component section is 6 404 DOFs, 313 MB of LU
  per frequency, 5.3 GB for modes 0..16. The smoother state of level 0 is set
  up and refreshed like the others (`_first_smoothed`).
- A good solve only when the coarse operator is well conditioned: a stage of
  an implicit time step (mass-dominated). Measured (test_frequency_mg, Q2
  8 x 8 section, reaction 100): 8 iterations with the LU and with 4 + 4
  Jacobi sweeps; reaction 1: 11 / 20 against 8 / 8 (4 and 8 cells).

### Pytree layout
- `hierarchy` is a child, so the cycle travels as an argument of a `jit`
  instead of being captured. Captured, every array of every level became an
  HLO constant: on the 5-patch disk with 100 000 dofs XLA was folding a
  302 MiB `gather` out of the stored Jacobians, and `storage=all` cost 31 %
  more compilation than no storage at all.
- `_states` is a child too, now that `SmootherState` carries its data instead
  of its operators: this removed the last big arrays from the graph (for a
  Schwarz, the dense inverses, estimated at 97 MiB per level on a Nitsche
  container with 100 000 dofs).
- `_SmootherStates` is opaque on purpose: states holding callables cannot be
  pytree children, and left as a plain list in the `aux_data` the generic
  classification walks into them (`_wrap_static_arrays` rebuilds containers
  and a NamedTuple comes back a bare tuple). Symptom: `'tuple' object has no
  attribute 'residual'` at the bottom of a smoothing pass. Wrapping in
  something that is neither dict, list, tuple nor array is the remedy the
  framework documents for a nested private protocol.
- `coarse_solver` is built in `__init__`, not at the call: a solver travels in
  the `nondiff_argnums` of a `custom_vjp`, so it must be hashable and stable;
  a fresh one per cycle would be a different object each time.
- `_level_operator` reads the operator from the hierarchy at call time.
  Stored in the smoother state, it was a closure built at setup out of a
  concrete level, which is how every array of every level became a
  compile-time constant as soon as the cycle was captured.

### `own_operator`
- False (default) saves a trace when the hierarchy's finest operator and the
  solver's are the same. True is required when they differ on purpose: the
  shifted Laplacian, a cycle on `M = -Δ - (k^2 + i ε)` preconditioning
  `A = -Δ - k^2`. Taking `A` there swept the indefinite operator with
  `diag(M)^-1` and solved `M` on the coarse level only.
- `relinearise` carries it over: without that, a relinearised CSL cycle
  silently went back to sweeping the solver's unshifted operator (its blocks
  and coarse level still the shifted ones); every relinearised CSL multigrid
  of the FWI ran that way.

### `precision="float32"`
- Level operators, transfers, smoother states and coarse factors are computed
  in the solver's precision (float64) and rounded once; the vector is cast on
  the way in and out, and an operator handed over by the solver is wrapped the
  same way. The level schemes stay in the solver's precision: `relinearise`
  rebuilds from them. The preconditioner only steers the iteration, so the
  solution keeps the Krylov's accuracy: on the camembert FWI, 30 % fewer
  seconds, iterates identical to six digits. Best under a flexible Krylov
  (FGMRES); not for a FAS cycle, which evaluates the true residual.

### The cycle
- Sweeps and residual come from one traced operator
  (`AbstractSmoother.smooth_and_residual`). Asking for the sweeps and then for
  `b - level.matvec(u)` puts the level's residual in the graph twice: the
  compilation of a cycle is `(1 + 3 (L-1)) T` (T one trace; the 3 being
  pre-sweep, this residual, post-sweep); fused, the 3 is a 2.
- `_admissible`: the prolonged correction is zeroed on the dofs the level
  constrains. Without it the cycle is wrong as soon as a scheme imposes
  strongly, and raises nothing: the residual of a Dirichlet row is zero, so
  the restriction carries nothing there, but the prolongation writes an
  order-one value. Measured on RT_0 16x16: 1.13 injected on the boundary
  against 1.18 inside, and the cycle amplifies by a factor 13 instead of
  contracting. Invisible before because the multigrid had only served weak
  conditions (Nitsche for FEM, penalised flux for DG), which constrain no dof.
- The restriction also sees the residual zeroed on the constrained dofs: it
  must be the transpose of what is prolonged, `(Z P)^T = P^T Z`, or the cycle
  is not symmetric. "The residual of a Dirichlet row is zero" holds for an
  iterate that satisfies its rows, not for a cycle used as a preconditioner on
  arbitrary Krylov vectors. Measured on a Q2 velocity block (Stokes 8x8): a
  relative asymmetry of 9.2e-4, enough for MINRES (which needs an SPD
  preconditioner) to stall at 3.7e-2 after 3 000 iterations, against 25 with
  the zeroing.
- The coarse right-hand side is zeroed too: a coarse Dirichlet row is the
  identity but its column (a Galerkin projection of fine interior rows) is not
  zero, so a nonzero coarse right-hand side there would feed a boundary value
  to the free coarse rows and, prolonged, into the fine interior. Zeroed, the
  coarse problem lives on the coarse functions that vanish on the boundary,
  whose operator is symmetric.

### FAS (`_fas_cycle`, `_coarse_nonlinear_solve`)
- The linear cycle transports a correction and assumes
  `A(u + e) = A u + A e`. FAS descends the restricted solution `u_H = R u` and
  corrects the coarse right-hand side by
  `b_H = R (b - F_h(u)) + F_H(R u)`; the second term (Brandt's tau) keeps the
  coarse level from solving a different problem. Check: if `u` already
  resolves exactly, the residual is zero, `b_H = F_H(R u)`, the coarse level
  returns `R u`, the corrected value brought up `v - u_H` is zero, and FAS
  degrades nothing. Neither property holds without the tau term.
- The way back up is `u + P (v - u_H)`, the difference of two coarse
  solutions; `P v` would replace the fine solution with an interpolated one
  and throw away everything the smoothing won.
- Zeroed on the constrained rows, fine and coarse, as in the linear cycle.
  The dual restriction pours the residual of the fine interior rows next to
  the boundary into the coarse Dirichlet rows; the coarse solution then moves
  its boundary values and the correction carries that into the fine interior.
  Measured on the Stokes cavity, Q2/Q1 8x8 -> 4x4, assembled densely: without
  the zeroing the coarse-grid correction amplifies (spectral radius 2.49) and
  the two-grid V(2,2) diverges at 1.14 per cycle (the growth the FAS showed on
  the Navier-Stokes cavity); with it the correction is a projection
  (radius 1). Zeroed, `b_H` keeps `F_H(u_H)` on the coarse Dirichlet rows, so
  the coarse solve leaves `u_H` there.
- The coarse solver is the one given at construction (dense Newton by
  default, matrix-free if asked), not a recipe written here: the FAS needs a
  nonlinear solver, a tested one exists, it uses it. Dense Newton is the right
  default: at a few thousand unknowns, assembling and solving costs less than
  persuading a Krylov; `NewtonKrylov` for a coarsest level that stays large.
- The coarse problem is `F_0(u) = b` (`b` carries the tau term). The shift goes
  through the `assembly_fn` (`F_0(u) - b`), not the right-hand side of a
  linear solve: every Newton iteration must see it. The Jacobian does not
  move (`b` is constant in `u`).
- The coarse level is solved for good, not improved: if it does not resolve,
  the rate never becomes independent of the mesh size.
- `shifted_assembly` subtracts `b` flat: an assembly returns `(n,)` where the
  dofs are `(n, 1)`, and subtracting one from the other raises nothing, it
  broadcasts into `(n, n)`. The symptom appears three frames later, in
  Newton's `linalg.solve`, which compares 83 521 to 289 without naming anyone.
- Only what the coarse solver declares is built (as in `Galerkin.solve`): a
  `_make_jacobian_fn` for a matrix-free solver would be a dense Jacobian traced
  for nothing. On a "blocks" scheme the dense Jacobian comes from the element
  matrices (local `jacrev` per cell, then the block product on the identity)
  rather than `_jacobian_scheme`, whose per-cell `jacrev` is taken with respect
  to the global vector and carries `n_cells x k x n` through the AD for an
  `n x n` matrix.

### `nested_start`
- Solves the coarsest level (cheap even nonlinearly) and prolongs level by
  level, so FAS starts close. At three levels this separates convergence from
  `nan`: a FAS cycle has no damping (no line search, nothing bounding the
  corrected value brought up), and the taller the hierarchy, the larger the
  correction when the iterate is far. Measured on `-div((1 + 10 u^2) grad u)`,
  Q2 32x32, three levels, `omega = 0.6`, relinearising at every cycle: from
  zero, `2.8e+02, 2.2e+01, 6.8e+05, nan`; from a nested start, `5.2e-01,
  3.3e-02, 5.3e-03, 8.8e-04, 1.6e-04, 2.8e-05, 5.2e-06`, a factor 0.17 per
  cycle, exactly the two-level rate (where zero was fine).
- Not the smoother's story: lowering `omega` (0.3, 0.1) delays the divergence
  without preventing it. `relinearise` puts the smoother back on the right
  operator, the nested iteration brings it where the correction is small; on
  this hierarchy both are needed.
- Compiled with the multigrid as an argument (`_nested_start`): eager, the
  coarse Newton and the prolongations were 5.6 s of dispatch on the
  quasi-linear example for 0.1 s of work.

### `relinearise`
- On a nonlinear problem the Jacobian changes at every Newton step and the
  preconditioner ages; half of what it contains does not depend on the
  linearisation point. Redone: each level's point (the fine iterate
  restricted with `restrict_primal`, the restriction of a solution, not of a
  residual); each level's blocks (the finest reassembles, or takes the blocks
  the caller assembled, so the Newton step traces residual and operator once;
  a Galerkin level takes `P^T A_h P` of the level above through its projector,
  a few einsums, its restricted point serving the smoother and FAS only; a
  rediscretised level reassembles at its restricted point); each smoother's
  data (the diagonal or blocks of `J(u)`); the coarse operator, refactored.
  Reused: meshes, schemes, spaces and above all the transfers (a prolongation
  is geometry). On a spline hierarchy this matters most, the transfer there
  costing a pseudo-inverse per direction.
- Returns a new object: a hierarchy is shareable between two solvers (to
  compare them on exactly the same levels), and relinearising in place would
  move the other one's silently.
- The new object is a pytree whose data are children, so passing it to an
  already-compiled `jit` recompiles nothing: that makes a refresh per Newton
  step affordable. Captured, each relinearisation would be a compilation.
- `scheme`: an inverse problem's step changes `theta`, not only `u`, and a
  finest level assembled with the scheme it was built on would follow the old
  coefficient. Only the finest level takes it: a Galerkin coarse level is the
  projection of the finest blocks, a rediscretised one keeps its own scheme
  (and its own copy of the parameters). So an inverse problem wants
  `coarse_blocks="galerkin"`.

### `drift` / `relinearise_if_drifted`
- Same probe as `TimeDiscreteFEscheme._jacobian_drift`: one `jax.jvp` of the
  residual gives the true operator's action without assembling, the kept
  finest level answers with its blocks, and the relative gap on one fixed
  pseudo-random direction is returned. A lower bound on the matrix gap
  (measured at about half of it there) that follows the drift faithfully,
  which is what a threshold needs. Eager: a decision taken outside a trace,
  once per outer step.
- For the kept iteration matrix of an outer loop (gradient descent steps, time
  steps of an implicit scheme): the setup (colourings, coarse factorisation,
  smoother diagonals) is paid once per refresh, decided by measuring. A slow
  phase pays one product per step, a fast one the setup. A multigrid setup of
  2 to 9 s (measured 2026-09-20) against a gradient step of about 100 ms:
  rebuilt every step it would be the whole bill.
- An option: `newton_krylov_relinearised` and `MG.solve(relinearise=True)`
  refresh at every step inside the jit. This is for a caller holding the
  multigrid across an outer loop as the preconditioner of a
  `LinearKrylov`/`NewtonKrylov` (a pytree argument, no recompilation on
  refresh) with `operator_source="own"`: the kept multigrid is not at the
  current point, so it cannot hand its operator over.

### As a preconditioner (`build`, `finest_linearisation`)
- Everything expensive was fixed at construction: rebuilding in `build` would
  re-factorise the coarse level inside the Krylov trace.
- The `operator` argument removes a whole trace of the residual. The finest
  level is the system being solved, so its operator and the solver's are the
  same mathematics obtained two ways (`jax.linearize` in the solver,
  `_make_jvp_base_fn` in the hierarchy). Traced separately they are two copies
  of the most expensive thing the framework compiles, and nothing downstream
  merges them. When the solver offers its own (`wants_operator`) it descends
  into the cycle for the finest level, without capture. The smoother's `M^-1`
  is not rebuilt (it was probed eagerly at setup); only the operator the sweeps
  read is swapped.
- `finest_linearisation` hands the blocks and residual the finest level
  computed at construction to `LinearKrylov(operator_source="preconditioner")`,
  so the solve traces nothing of the assembly. Measured: the finest blocks were
  otherwise compiled twice, once eagerly here and once inside the solve's jit.
  Valid at `finest.dofsl_lin` only (`Galerkin.solve` checks, eagerly).
- A FAS cycle transports a solution, not a correction: `r -> M^-1 r` is not
  something it can answer; use `MG.solve` or a second `MG(fas=False)`.

### `MG.solve`
- `relinearise=True` is what makes a FAS converge on a genuinely nonlinear
  problem. The smoother applies a `D^-1` probed at one point; if `A(u)` varies
  by a factor 7 between that point and the iterate, the sweep over-corrects by
  that much and the cycle diverges. Measured on
  `-div((1 + 10 u^2) grad u) = f` at `omega = 0.6`: without relinearising,
  `2.4e+01` then `1.6e+14` then `nan`; relinearising every cycle, `2.4e+01,
  4.2e-02, 4.0e-03, ..., 8.9e-08`, a factor 0.17 per cycle. Lowering `omega`
  delays the divergence (0.3, 0.1) and a nested start does not prevent it
  either: the smoother smooths the wrong operator.
- In FAS `u0` matters: `nested_start` as soon as the hierarchy has more than
  two levels.
- One jitted step per cycle (`_solve_step`), the multigrid as an argument and
  the relinearisation inside the trace. Eager, a FAS cycle is hundreds of
  dispatches plus an eager relinearisation: on the quasi-linear example at
  16 641 DOFs, 2.5 s per cycle eager against 0.03 s compiled, i.e. 29 s of a
  solve that takes 1.

### Newton with a relinearised multigrid (`newton_krylov_relinearised`)
- Stopping (2026-10-31, user decision): a step returns `||F(u_k)||`, the
  norm before its update; the loop used to stop on it and return
  `u_{k+1}`, one step more and the previous iterate's residual. It returns
  `u_k` with its own residual and the count of updates kept (an
  already converged start: 0 steps, the start itself). The discarded last
  linear solve costs no Krylov iteration (its right-hand side is below the
  absolute tolerance). Test: `test_newton_krylov_relinearised.py`.
- Never redoing the preconditioner degrades the rate until the Krylov costs
  more than it saves; redoing everything pays for meshes, transfers and
  colourings that did not move. `MG.relinearise` does the exact share.
  Measured on `-div((1 + 10 u^2) grad u) = f`, Q2 16x16, same Newton
  trajectory (the `||F||` coincide to the digit), BiCGSTAB iterations per
  Newton step:

  | mg            | per step                    | total |
  |---------------|-----------------------------|-------|
  | frozen        | 5, 59, 36, 22, 14, 11, 6    | 153   |
  | relinearised  | 5, 6, 5, 5, 5, 4, 3         | 33    |

- The loop is in Python, not `lax.while_loop`: what `relinearise` redoes
  (probing the diagonal, assembling and factorising the coarse operator) is
  setup work; in the graph it would enter once per Newton step. Only the step
  is compiled, and `mg` is a pytree argument, so the step compiles once.
  Captured, or stored in a frozen field of the solver (a non-differentiable,
  hashed argument, hence the `jit` cache key), each relinearisation would be a
  recompilation. Measured: the step compiles once, then costs 0.03 s.
- The relinearisation happens inside the step. Done outside, it is eager
  setup (each operation compiled for itself): 0.25 s per step, eight times the
  Newton step it serves. In the trace: relinearising then applying a cycle
  costs 22 ms against 266 ms for the eager relinearisation alone. `every`
  then stays useful only for a cycle whose rebuild is expensive (a deep
  hierarchy on a big mesh). The step hands the multigrid back, so a step that
  does not refresh works with the last relinearisation, not the first.
- On a `"blocks"` scheme the step assembles once: `linearise_fn`
  (`element_matrices_and_residual`) gives the residual, the operator the
  Krylov applies (`block_apply`) and the finest blocks, which `relinearise`
  takes as they are; the coarse levels are projected from them. Without it the
  step traces residual, JVP and finest reassembly separately: three copies of
  the assembly in one graph.
- Default Krylov is BiCGSTAB: the Jacobian of a quasi-linear elliptic is not
  symmetric, it carries `∫ A'(u) w ∇u · ∇v` where `w` and `v` play different
  roles. Measured relative asymmetry 4.2e-01 at the linearisation point, and
  1.1e-03 when probed at a constant `u`, where `∇u = 0` cancels the offending
  term: probing there is how to wrongly conclude that CG fits.

## Levels set up in threads (`MG.setup`, 2026-11-07, perf pass 6)
- The smoother of each level and the coarse factorisation are independent:
  `MG.setup` runs them in a thread each (concrete JAX set-ups; traced or
  under torch, in order as before). Their host COO assembly, the
  compilations of the power iteration and the device runs overlap. JET r2
  flux-aligned (3 levels, Chebyshev over stack Schwarz): 3.8 -> 2.7 s;
  states and factors bitwise (same iterations and errors to the last
  digit). Peak footprint 1.70 against 1.65 GB.

## Coarse solve by blocks (`_blocked_substitution`, 2026-11-07, perf pass 6)
- Measured per call (JET g1 r2 flux-aligned, one program, 10 calls in a
  loop, bandwidth 96 GB/s): the V-cycle took 69 ms, of which the 5436-DOF
  dense coarse solve 16.6 ms against 2.5 ms to read its 236 MB of factors:
  `lu_solve` (two `triangular_solve` on one vector) runs at a sixth of the
  bandwidth on the CPU. The rest: Chebyshev(2) + residual 21 ms (finest,
  4 Schwarz applications of 9.2 ms each, 1.9 x the bound of their 324 MB of
  dense inverses; reformulations of the batched product measured no
  faster) and 4.6 ms (middle), transfers 0.06-0.8 ms, operator 1.2 ms
  (blocks) against 1.3 ms (assembled CSR), CG vector ops 0.05 ms.
- By row blocks of 512: the off-diagonal parts are matrix-vector products,
  the diagonal blocks small triangular solves; the row swaps as one
  permutation, made at set-up. Coarse solve 16.6 -> 4.4 ms, V-cycle 69 ->
  57 ms. Rounding-level: JET 28 iterations, L2 / H1 identical to 7 digits.
- Tried, not kept: the Schwarz inverses in float32 (`precision`): solve
  4.1 -> 3.6 s but 28 -> 30 iterations. An explicit coarse inverse (2.2 ms
  per solve) costs O(n^3) more at set-up (seconds) for 14 ms per cycle.
- Iterations grow with the refinement on these meshes: JET 15 / 28 / 38
  (r1 / r2 / r3, 2 / 3 / 3 levels), ITER 15 / 31 / 39 (open).

## Set-up memory with the threads (2026-11-07, perf pass 6)
- MAST-U g1 r2 peaked at 3.5 GB (main 2.5 + workers 1.0, sum of peaks).
  Two causes, found by the lifetime peak after each step:
  - the blocked coarse solve sliced the packed LU inside the solve: in the
    Krylov loop the slices are loop-invariant and XLA kept them as a second
    copy of the factors (solve stage 2.0 -> 2.5 GB). The factors are now
    stored by blocks of rows at set-up (`(left, diagonal, right)` per block),
    the packed LU dropped: solve stage 1.55 GB;
  - the levels' set-ups side by side (the finest's COO and dense blocks
    with the others'): +0.6 GB in `coo_from_blocks`. The finest is now set
    up first, alone, then the coarse factorisation and the other levels
    together. Tried: the coarse LU after the threads (2.43 GB main), two
    threads (2.48), the finest beside the others in order (2.54): little
    gained. Finest first: main 2.01 GB, the MG stage +0.3 to 0.7 s.
- Measured, sampled every 0.1 s at the same instant (main + workers):
  MAST-U 2.53 GB, JET 1.92 GB (sums of the separate peaks 3.08 / 2.42).
  Results bitwise those of the threaded set-up before (same hashes).

## MG iterations growing with refinement on the flux-aligned meshes (2026-11-07; closed 2026-11-08, see "Star blocks")
- JET g1 B-spline q3: 15 / 28 / 38 CG iterations at r1 / r2 / r3 (ITER 15 / 31 / 39).
- Two-grid factors (power iteration in the A-norm, exact coarse solve of
  `P^T A P`, scratchpad perf_wall5/twogrid.py):
  - pair r1 / r1/2 (12908 / 5436): 0.505, and 0.174 / 0.022 with nu = 4 / 8;
  - pair r2 / r1 (51336 / 12908): 0.864, and 0.761 / 0.580 with nu = 4 / 8;
  - V-cycle 0.527 (r1), 0.881 (r2).
- Ruled out: the transfers are nested (`|P_loc E_c c - E_f P c| / |.|` 1e-11
  for random and smooth `c`); the eigenvalue bounds are per level and the
  same everywhere (0.99, 19.8).
- Where it is: the worst two-grid error mode lives in the C^1 pole's cap
  pieces (p55-p58, p66-p69 on JET, 80 % of its energy). The cap is not
  coarsened below the pieces' cells, so the pair r1 / r1/2 solves it on the
  coarse level and does not see it. The pole couples all cap pieces, and
  each cap piece sits in its own stack (18 stacks, 18 cap pieces): the
  pole's DOFs are in 18 Schwarz subdomains. Additive Schwarz counts them 18
  times, hence `lambda_max ~ 18` and a Chebyshev interval of ratio 20,
  which smooths poorly near the pole.
- Proposed (not implemented): a symmetric multiplicity scaling of additive
  Schwarz, `M^-1 = W (sum_i R_i^T A_i^-1 R_i) W` with `W = diag(m^-1/2)` and
  `m` the number of subdomains covering a DOF. It is generic to the method:
  any DOF shared by many subdomains (poles, extraordinary vertices, weighted
  extractions). Check on a polar disk with a C^1 pole before and after.

## A refresh across geometries: the fast-assembly plan must not follow them (2026-11-10)
- `MG.refreshed(plan, scheme)` reads the new scheme's leaves in the cycle's finest
  scheme's structure. A fast-assembly plan read on the geometry (the kept entries of `D`
  from the maps' support, `_support`) can differ between two meshes of one cell list:
  scimba-plasma-dev's JET flux meshes to the wall, `ref` and `I_p` +10 %, kept 144 and 64
  entries in one table (same leaf count, other shapes), and the refresh failed deep in the
  assembly (`dot_general` 144 against 64). Now refused with its reason (leaf shapes
  compared); building the schemes with `use_stable_plan()` (a full support, the plan
  depends on the discretisation and the form only) makes the refresh apply: next
  equilibrium 1.35-1.40 s with no compilation (hierarchy 0.33 host, scheme 0.13, refresh
  0.54, solve 0.36; Q2 refine 2, 3169 cells), the solution 5e-12 of a fresh set-up's.

## Singular operators: the coarse kernel lifted (`MG(coarse_kernel="constants")`, 2026-11-15)
- A periodic or pure Neumann problem has the constants of each component in
  the kernel of every Galerkin level (the transfers reproduce constants). The
  dense LU of a singular `A_0` returns a kernel component of the size of the
  round-off over the last pivot, unbounded in principle. `coarse_kernel=
  "constants"` factorises `A_0 + s Z Z^T` instead, `Z` the per-component
  constants of the interleaved `(n_nodes, n_comp)` DOF array and `s` the mean
  diagonal over the node count (the lifted eigenvalue is about the mean
  diagonal; the equilibration of `_equilibrated_lu` follows). On a coarse
  right-hand side orthogonal to `Z`, which a restricted residual of a
  consistent system is (`Z_c^T P^T r = (P Z_c)^T r = 0`), this solves
  `A_0 x = b` with `Z^T x = 0` exactly. The fine level stays singular; CG on
  the consistent system is unaffected.
- Applied in the three places that factorise the coarse level (`setup`, the
  refresh body, and carried by `relinearise`), through `_coarse_matrix`.
- A string, not an array of kernel vectors: the case met is constants, and a
  static string keeps the cycle's treedef equal across rebuilds.
