# time_discrete: design notes

Docstrings say what the code does; this file says why.

## Butcher tableaux (`butcher_tableau.py`)

### Value equality (`_eq_key`)
- A `ButcherTableau` sits, unwrapped, in the `aux_data` of a
  `TimeDiscreteGalerkinScheme` (it holds no `jnp.ndarray` leaf). Without a
  value `__eq__`/`__hash__`, two tableaux built by two separate
  `build_rk4_tableau()` calls compare unequal by identity, a treedef
  difference for the jit cache, and the scheme recompiles for no numerical
  reason.
- Keyed on the post-processed arrays (after the `skipped_first_*` /
  `has_final_stage` bookkeeping of `__init__`): they are what every method
  reads, not the raw constructor arguments.

### The rate of the last stage (`final_rate_weights`, 2026-11-24)
- `U_i - u_n = dt sum_j a_ij k_j`, so `w^T A = e_s^T` gives
  `k_s = sum_i w_i (U_i - u_n) / dt` from the stages alone, when the column of
  `u_n`'s own rate drops out (`w^T a_0 = 0`). That condition is the damping at
  infinity: the L-stable stiffly accurate DIRKs (implicit Euler, Pareschi-Russo,
  Alexander, TR-BDF2) have it, Crank-Nicolson does not and is refused.
- For an index-2 system the last stage satisfies `M k_s + A(u_{n+1}) = l` row by
  row, which is what makes the reaction of a constraint computable (galerkin/fem
  notes). A difference quotient of states would only approximate it.
- TR-BDF2 was added for the pressure: stage order 2 (its explicit first stage is
  `u_n`), L-stable, two implicit solves with one coefficient `gamma / 2`.

### The skipped first row and the stage offset
- A trivial leading row of `A` is dropped at construction; `c` is not. So the
  row index shifts and the column index does not.
- `compute_a_imp_ii`: the self-column of stage `stage` is `stage - offset`,
  with the same offset as `stage_terms`. It makes no numerical difference for
  any tableau of the file (Crank-Nicolson is the only skipped implicit one,
  and its two candidate entries are both 0.5), but hardcoding `stage - 1`
  would be the latent mistake `stage_terms` used to make.
- `compute_c_imp` / `compute_c_exp`: `stage` is 1-indexed into the post-chop
  bookkeeping. With `skipped_first_imp_stage`, a naive `c_imp[stage - 1]`
  points one node too early (Crank-Nicolson's only real stage would read
  `c_imp[0] = 0` instead of `c_imp[1] = 1`). The final combination stage reads
  `c_imp[-1]` (`t_n + dt`), by construction of the trailing `1.0`.
- `stage_terms`: every explicit or diagonally implicit RK step writes the
  same way: the stage unknown is `u_n` plus `dt` times a weighted sum of `f`
  at every already-known stage (`u_n` included), plus the implicit diagonal
  self-term. This bookkeeping was duplicated between the FEM and PINN
  time-steppers; it lives with `compute_a_imp_ii` and the `skipped_first_*` /
  `has_final_stage` conventions it depends on.
- In the `(weight, known_idx, c_idx)` triples, `known_idx` indexes the known
  stages every caller keeps (slot 0 is `u_n`, slot `k >= 1` the `k`-th
  computed stage), and `c_idx` is a slot too, read through `slot_node_exp` /
  `slot_node_imp` (2026-10-31; `c_idx == known_idx`). A purely explicit or
  purely implicit tableau (as `TimeDiscreteFEscheme` requires) gets an empty
  list for the unused half.

### Slot nodes and the explicit Euler node (2026-10-31)
- `c` comes in two forms. After a dropped zero first row it is the full
  standard `c` (entry 0 is `u_n`'s node). Without one (explicit and IMEX
  Euler, ARS(2,2,2), every SDIRK of the file) the stored rows are the stages
  after `u_n`, and `c[k]` is the node of row `k`, that is of slot `k + 1`.
  `_slot_nodes_exp` / `_slot_nodes_imp` turn both into one per-slot table
  (`c`, or `(0, *c)`), which `compute_c_*` and the triples read.
- Explicit Euler was written `c_exp=[0]`, the node of `u_n` rather than of
  its one stored row (`u_{n+1}`): the stage data (`dirichlet_factory(t_i)`,
  a weak form rebuilt at `t_i`) were read at `t_n`, a one-step lag of a
  time-dependent Dirichlet datum in CG-FEM and collocation (3.6e-3 on
  `u = (1 + x) t`, exact after). DG was right: it imposes the datum through
  the flux of the known slot. Now `c_exp=[1]`, and IMEX Euler too.
- The explicit triples used `c_idx = j` into `c`, right for the full form
  and Euler's old `[0]` only: in the compressed explicit half of ARS(2,2,2)
  the discrete PINN evaluated the `u_n` term at `gamma` and the first stage
  at `1`. Slot nodes fix both. Implicit nodes are unchanged
  (`c_idx = j - offset` into `c` was already the slot node).
- Test: `tests/test_jax/linear_approximation/test_explicit_stage_times.py`.

## Solver interfaces

### `AbstractTimeDiscreteSolver`
- `TimeDiscreteFEscheme` (CG-FEM, a Newton solve per stage) and
  `DiscretePINN` (meshless, a trained projector per stage) both turn
  `du/dt = F(u, t)` into one stationary problem per stage with the same
  bookkeeping (`ButcherTableau.stage_terms`): each stage's right-hand side is
  `u_n` plus a weighted sum of already-computed stages' residuals, and each new
  stage is fed back as a known value for the next.
- What is shared is that bookkeeping (one tested piece of code) and the
  two-step interface. How one stage is solved is not shared: a Newton step
  needs no PRNG key nor epoch count, a trained space is not a DOF array, and
  unifying `initialize`/`solve` beyond their names would force one solver's
  plumbing onto the other's inputs.
- `initialize` does no time-stepping: a CG-FEM scheme projects, a PINN trains.
- Every stage of every step goes through `stage_terms`, whatever the tableau
  (explicit, diagonally implicit, IMEX).

### `AbstractTimeDiscreteNonlinearSolver`
- `DiscretePINN` (a trained `Projector` per stage) represents `u` by a
  trained network instead of DOFs on a mesh. What lives here: fitting the
  initial condition (`initialize`) and threading the `AbstractApproxSpace`
  through immutably (`_with_space`). (`NeuralSemiLagrangian`, the second user,
  was removed on 2026-11-18.)
- The required attributes (`main_domain`, `sampler`, `out_size`,
  `model_type`) are the ones every concrete solver already carries.
- The `**kwargs` of `initialize` configure the `Projector` (optimiser,
  regularisation); `project` takes none of them and would refuse them.

## Linear stage loop (`abstract_time_discrete_linear_solver.py`)

### Scope
- Three implementations: `TimeDiscreteCollocationScheme` (kernel
  collocation), and through `TimeDiscreteGalerkinScheme`,
  `TimeDiscreteFEscheme` (CG-FEM) and `TimeDiscreteDGscheme` (DG). A spatial
  operator `A(u, t)` (a strong-form residual for collocation, a weak form
  `a(u, v) = l(v, t)` for FEM/DG) becomes a solve of `du/dt + A(u, t) = 0`
  with any explicit or diagonally implicit tableau, by the same recurrence.
- IMEX tableaux are rejected by all three (`_reject_imex_tableau`): mixing an
  explicit and an implicit part is a different scheme, out of scope.
- Shared: the stage loop and the `lax.scan` outer loop. Not shared: the
  operator at one stage (strong-form residual for collocation, synthesised
  weak form for FEM, linear combination of whole DG operators for DG; see
  `time_dependent_galerkin_scheme` and `time_dependent_collocation_scheme`),
  hence the three hooks. Nothing about assembly is reimplemented: every hook
  calls back into `EllipticCollocationScheme`, `EllipticFEscheme`,
  `EllipticDGscheme`. The mesh or collocation points and the basis are reused
  for every stage and step; only the DOFs change.
- The class-level `stage_transforms` default is an empty mapping, only read,
  so a subclass offering no transforms keeps exactly the treedef it had.
- The subclass must be a `ScimbaPytree`: `solve` passes `self` as a `jax.jit`
  argument to a function cached per class, the same discipline as
  `Galerkin.solve`. A plain instance would be rejected by JAX as an invalid
  argument type.

### Hooks
- `_step_context`: called once per step. DG re-flags artificial viscosity
  from `dofsl_n` and assembles the mass of `u_n`, both fixed for every stage
  of the step. Collocation and FEM need nothing.
- `_stage_data`: built once per stage (the `u_n` stage included), reused for
  the stage's own implicit self-term and later as a known term in the
  following stages' sums.
- `_before_solve`: FEM warms its boundary-geometry cache, which must not be
  built for the first time inside the trace. DG builds its mass and spatial
  stage templates there: built in the first step, a template requested the
  mesh's storage inside the loop, the scheme's structure changed during the
  first solve and JAX compiled the second solve again (0.46 s at 8^2,
  `ExplicitTimeDiscreteDGscheme`, RK4); a torch loop body compiled after its
  eager steps would also see another structure (torch backend).
- `_pde_at`: `TimeDiscreteGalerkinScheme` returns its weak form, so a neural
  operator used as a transform sees the source and coefficients it is
  conditioned on.

### Transforms and initial guesses
- `StepTransformContext` is a record rather than extra positional arguments:
  transforms should outlive additions to what they can see (a neural operator
  conditioned on the parameter, a checkpointing flag) without breaking hooks.
- `c`: a predictor trained to advance a whole step must scale itself by the
  stage node. Measured on Pareschi-Russo (nodes 0.293 and 1): handing the
  full-step prediction to both stages made the guess 2.4x worse than plain
  `u_n` at the first one, and the Krylov count went up, 5 iterations to 8.
  Without `c` a hook cannot tell the two stages apart.
- Positions: a tableau with `s` stages has `s + 1` places; `s` is after the
  last stage, which for a stiffly accurate tableau is `u_{n+1}`. Negative
  positions index from the end like a Python list, so `-1` keeps its meaning
  when a 2-stage SDIRK is swapped for RK4, which a hardcoded `2` would not.
  Out-of-range positions raise: a transform that silently never fires costs
  an evening.
- A transform at an intermediate position changes the scheme: a stage value
  altered before the following stages use it is a different method, and the
  tableau's formal order no longer applies. That is the point for a
  stage-wise limiter, a trap for anything else.
- The hook gets the raw DOF vector. Nodal values for Lagrange elements (a
  grid network reads them directly), but modal coefficients in DG and edge
  fluxes for RT/Nedelec, where a network fed them as point values trains and
  produces plausible nonsense. Under a curved mapping the DOFs sit on a grid
  regular in logical space only.
- `guess` versus `dofsl_n` in `_solve_stage`: equal by default, but `dofsl_n`
  is the recurrence's base (it is `u_n` in the stage equation) while `guess`
  only seeds the iteration. Substituting one for the other changes the scheme.
- `_initial_guess` is the one place a learned component cannot corrupt
  anything: the solve converges to the same DOFs from any start, so a wrong
  guess costs iterations only. The absolute stopping test (`||F|| <= tol`,
  `linear_approximation.solvers.newton`) is what makes the gain nonzero: with
  a relative tolerance a warm start buys nothing, the target shrinking with
  the residual. Not to be confused with `stage_transforms`, which enter the
  recurrence and change the answer.
- Measured on the 3D anisotropic diffusion stage operator (4913 DOFs, tol
  1e-10), seeding a linear solve from a guess that closes a fraction of the
  gap to the answer:

  | guess              | Krylov iterations | speed-up |
  |--------------------|-------------------|----------|
  | `u_n` (default)    | 34                | 1.00x    |
  | 90 % of the way    | 28                | 1.21x    |
  | 99 %               | 23                | 1.48x    |
  | 99.99 %            | 15                | 2.27x    |

  Logarithmic, as it must be: CG needs about `sqrt(kappa) log(||e_0|| / tol)`
  iterations, so a decade of predictor accuracy buys about five. These figures
  are a floor: the case is small and well-conditioned at a modest `dt`;
  refinement and harsher anisotropy scale `sqrt(kappa)`, and a larger `dt`
  makes the default guess worse.
- The nonlinear case is where a predictor pays: it changes the Newton count,
  and one Newton iteration costs a Jacobian plus a whole Krylov solve (~30 of
  the iterations above). Three Newton steps down to two is a third of
  everything, and quadratic convergence makes landing in the basin a threshold
  effect.

### Stage times
- The stage time comes from `ButcherTableau.compute_c_imp` / `compute_c_exp`,
  which apply the `skipped_first_*` offset. It used to be an inline
  `c[stage - 1]` with no offset: an O(dt) consistency error as soon as the
  data depended on t. Crank-Nicolson read its source at `t_n` instead of
  `t_n + dt` and converged at order 1.00; RK4's inner stages were mistimed the
  same way. Invisible for autonomous data, which every time-dependent example
  used to have.
- Position 0 runs before `_step_context`, so what the subclass derives from
  `u_n` (DG's artificial viscosity flags) sees the transformed state.
- A final combination stage, when the tableau has one, is one more purely
  explicit (`a_ii = 0`) stage of the loop, so the last stage is always
  `u_{n+1}`.

### Jitted solve (`_make_solve_fn`, `solve`)
- Mirrors `galerkin.jitted_solve`: cached per class (`lru_cache` on a
  `classmethod`, as `Galerkin._make_assembly_fn`), so every `solve` with the
  same static arguments gets the same jitted function, and the scheme arrives
  as an argument, so the jit cache (keyed on the abstract pytree signature)
  hits even for a new scheme instance of matching shape.
- The previous version defined the scan body as a closure over `self` inside
  `solve()` and passed it to a bare `jax.lax.scan`, never jitted.
  `lax.scan`/`lax.while_loop` outside `jit` are cached by identity of the
  traced `Jaxpr` (`jax._src.dispatch.xla_primitive_callable`; `Jaxpr` has no
  structural `__eq__`/`__hash__`), and a fresh closure makes a new `Jaxpr`:
  every call, even the second on the same scheme, retraced and recompiled the
  whole time scan / per-stage Newton / Krylov graph. A Python `for` loop would
  retrace `step` `nt` times. See `jitted_solve` for the measured effect on the
  elliptic side.
- The progress bar (tqdm on stderr) is on by default; `solve(..., no_tqdm=True)`
  silences it (the collocation space already passes `True`). `set_verbosity`
  governs prints only, not the bar: tying the default to it would silence
  every run, so the default stays (2026-11-30).
- Static arguments: `nt` sizes the scan axis; `verbose` and `no_tqdm` decide
  at trace time whether a `jax.debug.print` or `jax_tqdm` call is in the
  graph; `keep_history` changes what the body returns (`None` is a leafless
  pytree for `lax.scan`, so nothing is allocated).
- `keep_history=False`: `history` is `nt + 1` copies of the state, and for an
  explicit integrator on a fine mesh `nt` is CFL-bound, ~2e5 on a 10060-cell
  2D disk (one real run), where this array, not the solve, ran the machine out
  of memory. An implicit integrator's larger stable `dt` keeps `nt` small,
  which is why the same script's implicit tableaux did not show it.
- The scan body is `functools.partial(_scan_body, scheme, verbose,
  keep_history)`, the same function on JAX. (torch backend:) On torch a loop that compiles
  its body (mode `on`) lifts the partial's pytree arguments: the scheme goes
  into the compiled body as `scimba.jit` takes an argument (its leaves as
  tensor inputs, rebuilt inside with its static values). Captured by a
  closure, dynamo traced the real scheme instead: `int(np.prod(n_cells))`
  became a data-dependent size and the cell assembly's vmap stopped on it
  (2026-10-26, see the plan's "FEM and DG time steps compiled on torch").
- The factories (`_make_solve_fn` and the Galerkin `_make_*_fn`) are memoised
  by `scimba_jax.utils.memo.memo`, an `lru_cache` that dynamo reads: dynamo
  traced the function under an `lru_cache` at every call and stopped on the
  `super()` of the fast-assembly factories.
- After the scan, `self.variables.dofsl` holds a tracer from the closed trace;
  it is reset to the concrete final value, as after `nt` eager `step` calls.
- A block-structured discretisation carries one fixed-shape array per patch;
  `lax.scan` supports that pytree state, so the history is concatenated
  leafwise.

## Differentiating the time loop (`time_adjoint.py`, 2026-10-23)
- A scheme's `time_adjoint` decides how `solve` is differentiated; `solve`
  hands it the jitted scan. `AbstractTimeAdjoint.run` is the one method to
  override for another adjoint (continuous, checkpointed...). The adjoints
  are stateless and equal by class, so the scheme's treedef does not depend on
  the instance.
- `AutodiffTimeAdjoint` (default): JAX differentiates the scan. Each stage
  solve's `custom_vjp` (`solve_with_implicit_diff`) runs its adjoint from
  zero; the residuals of every stage of every step are kept.
- `DiscreteTimeAdjoint`: a `custom_vjp` on the whole loop. The forward stores
  `u_0 .. u_{nt-1}`; the reverse sweep pulls the cotangent back through one
  `step` per step, recomputed from `u_n` with `u_{n+1}` as every stage's
  first iterate (`step(..., guess=)`, an exact start for implicit Euler), and
  hands each stage solve `adjoint_init` = the same stage's adjoint one step
  later (`step(..., adjoint_seeds=)`): the cotangent of `adjoint_init` is the
  new adjoint (the warm-start contract of `solve_with_implicit_diff`), so the
  adjoints are carried the way the forward carries `u_n`. Only the floating
  leaves of the scheme are differentiated (index tables get a symbolic zero,
  no `float0` anywhere).
- Every `_solve_stage` takes `adjoint_init`; the implicit Galerkin stages use
  it (`GalerkinStage.solve`, the FEM through `solve_pure`), explicit and
  collocation stages ignore it.
- Measured (FEM Q2, implicit Euler, a learned `k(x)`, CG stage solves at
  `tol = 1e-10`, value + gradient, compile excluded): 200 cells, 100 steps:
  0.041 s autodiff, 0.034 s discrete; 800 cells: 0.470 / 0.400 s; 800 cells
  at `dt = 1e-4`: 0.182 / 0.167 s; 2000 cells, 50 steps: 1.704 / 1.686 s.
  Gradients equal to the CG tolerance (direct solves: 2e-16 to 5e-16, test).
  Never slower, less memory, a modest gain: kept opt-in until measured on a
  stiff or multigrid-preconditioned case.

## The previous stage as a guess (`previous_stage_guess`, 2026-11-12)
- `StepTransformContext.previous` hands an initial-guess hook the last stage
  solved in the step; `previous_stage_guess` starts every stage from it
  (u_n for the first). Same trajectory to 2e-16 (test). On JET A32 SDIRK2
  with FrequencyMG and a relative stage tolerance it gained nothing (0.61 /
  0.62 s a step): the tolerance is relative to the right-hand side, and the
  stage's change from the previous stage is not smaller than the error the
  preconditioner removes in one iteration. Kept as an option.

## Fully implicit tableaux are refused (2026-11-13)
- `ButcherTableau` accepted a fully implicit `A` (Gauss, Radau) and the stage
  loops, which read only the entries on and below the diagonal, misread it with
  no error. The tableau now records `implicit_is_dirk` and
  `explicit_is_lower` (on the matrices as given, before the first row
  is dropped) and `require_dirk(owner)` raises `ValueError`. It is called by
  `AbstractTimeDiscreteLinearSolver._reject_imex_tableau` (collocation, FEM, DG,
  FV time schemes) and by `AbstractDiscretePINN`. Explicit, DIRK and IMEX
  tableaux are unchanged; the tableau itself still builds (it is only data).
  Test: `test_tableau_bookkeeping` in the PDE time-scheme guide.

## Observers of the compiled loop (`solve(observe=)`, 2026-11-24)
- `fn(StepRecord)` is evaluated in the scan body and its outputs stacked: a force
  needs the stages (for the rate) and not only the states of the history, and a
  solver's iteration counts exist only inside the step. A record rather than a
  callback: everything stays in one program.
- The observer is an argument of the compiled loop (`_Observer`): a plain function
  is compared by value (module level, or the loop recompiles), a pytree callable
  carries its arrays as arguments.
- The stage reports are collected through `_stage_reports`, a list set on a copy of
  the scheme made inside the body and dropped with it, so that the signatures of
  the stage solves (FEM, DG, collocation) do not move. FEM fills it.
- With `observe`, the autodiff goes through the scan (no `time_adjoint`).

## Extrapolated stage starts (`ExtrapolatedGuess`, 2026-11-25)
- The scan carries the previous step's states beside `u_n` when the guess asks for them
  (`needs_past`); `solve` keeps the last ones for a call that continues from the array it
  returned (a run in chunks), in a cache outside the pytree.
- The algebraic DOFs (mass weight 0: the pressure) start from the latest state: their
  noise is the solver's divided by `a_ii dt`, and extrapolating it costs iterations. Unsteady
  cylinder, FGMRES per step at dt 1/480: 17.6 from `u_n` (4 Newton steps), 19.3 with every
  DOF extrapolated linearly (2 steps), 23 quadratically, 16.3 and 17.8 with the velocity
  alone. At dt 1/120: 28.0 (4 steps), then 22.4 (4) linear and 21.7 (2) quadratic.
- Linear is the example's default: on 95 128 DOFs (dt 1/200) 21.6 against 25.4 quadratic
  and 20.0 from `u_n`; quadratic is better where the flow moves fast (Re 400: 34 against 44).

## Schur-reduced Crank-Nicolson (`schur_crank_nicolson.py`, 2026-11-24)

`TimeDiscreteFEscheme` builds one weak form per stage and refuses several spaces with Dirichlet
data. Here the eliminated unknowns have no mass to invert (strong derivative, local projection), so
the Schur complement is exact, and the operators (factored `LinearMap` objects) need not be weak forms.
No stage machinery is shared: one implicit solve per step, the time step a leaf.

## The initial state hook (`_initial_state`, 2026-11-28)
- `solve` calls `_initial_state(dofsl_init, t0)` after `_before_solve`; identity
  by default. The DG schemes apply their `limiter` there: an L2 projection of
  discontinuous data leaves the admissible set (negative densities at the
  quadrature points of the cut cells), and a position-0 transform would also
  fire at the start of every step. The returned history starts from the limited
  state. Run through one jitted function of the scheme (`concrete_jit`), not
  eagerly.

### Dissipative eliminated unknowns (2026-11-26)

`w_i' = K_i u - D_i w_i` (resistive MHD: `D = eta C M1^-1 C^T M2`). Choices:
- `D_i = None` everywhere keeps the former code path (`dissipations` stored as `None`), so the ideal stepper
  is unchanged bit for bit (tested).
- `(I + delta D)^-1` by Woodbury through the inner operator `A + delta H G` (`FactoredDissipation`): the mixed
  system of `J` with `b` eliminated. `A = M1` enters exactly, no lumping (a lumped `M1^-1` changes the discrete
  operator), and the inner operator is a sparse SPD `H(curl)` matrix, `M1 + delta eta C^T M2 C`, that every
  existing preconditioner of a curl-curl problem takes. The other elimination (`J` eliminated) would need `M1^-1`.
- `S_eta` is applied (`_DissipativeSchur`), never assembled; `ideal_operator` is the sparse `S` for the outer
  preconditioner. The outer Krylov method must be flexible: inner solves at `rtol` (default 1e-10).
- The inner preconditioner is held by the dissipation, one per mode (`with_inner`): a list indexed by a traced
  mode does not work, and the per-mode copies share one treedef, so one compiled step.
- `rhs` and `finish` need one inner solve each, `S_eta` one per application.

### Coupled preconditioner and Cayley Arnoldi (2026-11-27)

- `coupled_matrix`: the step's sparse system on `(u, w_i)` with `D_i`'s inner operator replaced by its DIAGONAL. Row sums
  were the first choice: on `H(curl)` of degree 1 (scimba-plasma, circular case) some vanish, the coupled matrix had a
  condition 3e8 and its Schur complement was 1e-3 away from `S` at `eta = 1e-8`; with the diagonal, 4.5e-8 (the `eta` itself).
  A direct solve of it as a preconditioner of the exact `S_eta`: 4 to 10 FGMRES iterations over `delta eta / h^2` from 6e-4
  to 51; one coupled V-cycle (vertex stars, `SectionHierarchy` of the two members): 7 to 19 at k = 0 and 1, against 9 to 300
  for the ideal-S multigrid (numbers in scimba-plasma `linear_mhd/NOTES.md`).
- `cayley_eigenvalues`: ARPACK on the step map. The solve inside must be tight (the map must be linear: FGMRES to 1e-12 in
  the test). Not yet run on an MHD case.
