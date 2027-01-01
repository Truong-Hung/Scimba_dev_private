# Time integration (cross-cutting)

Every time-dependent problem in scimba is a spatial operator plus a time
scheme. This page lists the time schemes, how the implicit stage solve is
configured, the loop and compile behaviour, the differentiation through the
loop, and which scheme to take per problem class. Spatial pieces (bases,
meshes, fluxes, preconditioners) are in the method pages of the spatial
method (FEM, DG, FV, collocation, PINN). Paths are relative to the repository
root. Backend: JAX (`src/scimba_jax`).

## 1. What it is, when to use it

Two families.

- **Time-discrete linear spaces** (`TimeDiscreteFEscheme`,
  `TimeDiscreteDGscheme`, `ExplicitTimeDiscreteDGscheme`,
  `TimeDiscreteFVscheme`, `TimeDiscreteCollocationScheme`): method of lines.
  The state is a DOF vector, the time scheme is a `ButcherTableau`
  (explicit or diagonally implicit), each stage is one stationary Galerkin
  (or collocation) problem handled by the elliptic scheme of the same
  spatial method, the whole time loop is one `lax.scan` inside a `jit`.
- **Time-discrete neural methods** (`DiscretePINN`): same tableaux, one
  trained `Projector` per stage, the state is a network.
- **ODE flows** (`ode_approx`): `Rk2Flow`, `Rk4Flow`, Verlet and other
  one-step maps used as learnable or fixed flows of low-dimensional states,
  composed in time by a rollout engine.

Use a time-discrete linear scheme when a mesh solver is acceptable. Use
`DiscretePINN` when the geometry or dimension rules out a mesh or when a
learned component sits in the operator. Use `ode_approx` for ODE systems
(Hamiltonian, SIR, pendulum, gradient flows), including structure preserving
learned flows.

Not available: BDF and multistep methods for PDE schemes (only
one-step tableaux; Adams-Bashforth exists as ODE flows, section 3). IMEX
tableaux are refused by all linear time schemes
(`_reject_imex_tableau`), fully implicit tableaux (Gauss, Radau) are refused
too (`ButcherTableau.require_dirk`, `src/scimba_jax/time_discrete/NOTES.md`).
Neural Galerkin (time-dependent PDE on a network by projection of the
residual onto the tangent space) exists only for torch
(`src/scimba_torch/numerical_solvers/temporal_pde/neural_galerkin.py`), not
in `scimba_jax`.

## 2. Key objects and files

| Concept | Class / function | File |
| --- | --- | --- |
| Tableau (data, value equality) | `ButcherTableau` | `src/scimba_jax/time_discrete/butcher_tableau.py` |
| Tableaux | `build_explicit_euler_tableau`, `build_rk2_tableau` (Heun), `build_ssprk3_tableau`, `build_rk4_tableau`, `build_rk4_38_tableau`, `build_implicit_euler_tableau`, `build_crank_nicolson_tableau`, `build_qin_zhang_tableau`, `build_pareschi_russo_tableau`, `build_tr_bdf2_tableau`, `build_crouzeix_tableau`, `build_alexander_tableau`, `build_dirk_3_4_tableau`, `build_dirk_4_5_tableau` | same |
| IMEX tableaux (DiscretePINN only) | `build_imex_euler_tableau`, `build_midpoint_tableau`, `build_ars222_tableau` | same |
| Stage loop, `solve`, observers, guesses | `AbstractTimeDiscreteLinearSolver`, `StepTransformContext`, `StepRecord`, `ExtrapolatedGuess`, `previous_stage_guess` | `src/scimba_jax/time_discrete/abstract_time_discrete_linear_solver.py` |
| Galerkin stage machinery | `TimeDiscreteGalerkinScheme`, `GalerkinStage` | `src/scimba_jax/linear_approximation/galerkin/time_discrete_galerkin_scheme.py` |
| CG-FEM in time | `TimeDiscreteFEscheme`, `TimeDiscreteFEschemeMultiSpace`, `TimeDiscreteFEschemeContainer` | `src/scimba_jax/linear_approximation/galerkin/fem/time_discrete_fe_scheme.py` |
| DG in time | `TimeDiscreteDGscheme`, `ExplicitTimeDiscreteDGscheme` | `src/scimba_jax/linear_approximation/galerkin/dg/time_discrete_dg_scheme.py` |
| FV in time (explicit only) | `TimeDiscreteFVscheme` | `src/scimba_jax/linear_approximation/finite_volume/time_discrete_fv_scheme.py` |
| Kernel collocation in time | `TimeDiscreteCollocationScheme` | `src/scimba_jax/linear_approximation/collocation/time_discrete_collocation_scheme.py` |
| Neural time stepping | `DiscretePINN` (base `AbstractTimeDiscreteNonlinearSolver`) | `src/scimba_jax/nonlinear_approximation/numerical_solvers/discrete_pinns.py`, `src/scimba_jax/time_discrete/abstract_time_discrete_nonlinear_solver.py` |
| Differentiating the loop | `AutodiffTimeAdjoint` (default), `DiscreteTimeAdjoint` | `src/scimba_jax/time_discrete/time_adjoint.py` |
| Schur-reduced Crank-Nicolson (mixed hyperbolic systems, resistive MHD) | `SchurCrankNicolson`, `FactoredDissipation`, `coupled_matrix`, `cayley_eigenvalues` | `src/scimba_jax/time_discrete/schur_crank_nicolson.py` |
| ODE flows | `ExplicitEulerFlow`, `ImplicitEulerFlow`, `ImexEulerFlow`, `ExponentialEulerFlow`, `ImexExponentialFlow`, `Rk2Flow`, `Rk4Flow`, `AdamsBashforth2Flow`, `AdamsBashforth3Flow` | `src/scimba_jax/ode_approx/basic_discrete_ode_nets.py` |
| Symplectic flows | `SymplecticEulerFlowSep`, `VerletFlowSep`, `SymplecticEulerFlowNonSep`, `VerletFlowNonSep`, `DegenerateVariationalIntegratorFlow` | `src/scimba_jax/ode_approx/symplec_discrete_ode_nets.py` |
| Vector fields | `HamiltonianVectorFieldSpace`, `LagrangianVectorFieldSpace`, `NonCanonicalHamiltonianVectorFieldSpace`, `LagrangianDegenerateVectorFieldSpace`, `GradientFlowVectorFieldSpace`, `GenericVectorFieldSpace`, `GenericVectorFieldWithProjectionSpace`, `GridStateField` | `src/scimba_jax/ode_approx/vector_fields.py`, `src/scimba_jax/ode_approx/grid_state_field.py` |
| Flow approximation spaces and rollouts | `FlowsApproximationSpace`, `MultistepFlowsApproxSpace`, `PhaseSpaceFlowApproximationSpace`, `MultistepPhaseSpaceApproxSpace` (`rollout_trajectory`) | `src/scimba_jax/nonlinear_approximation/approximation_spaces/flow_approximation_spaces.py` |
| Generic rollout engine | `rollout`, `rollout_steps`, `scan_steps` | `src/scimba_jax/utils/rollout.py` |

Design notes: `src/scimba_jax/time_discrete/NOTES.md`,
`src/scimba_jax/ode_approx/NOTES.md`. Math pages:
`src/scimba_jax/time_discrete/doc_math/` (Butcher tableaux, stage loop, time
adjoint, Schur Crank-Nicolson), `src/scimba_jax/ode_approx/doc_math/`
(discrete flows, rollouts, rollout engine, neural operator flows).

## 3. Schemes, spaces and tableaux

### Tableaux

Constructors take no argument. Properties readable from the code and its docs
(order is the classical one of the named method):

| Tableau | Kind | Notes |
| --- | --- | --- |
| `build_explicit_euler_tableau` | explicit, order 1 | |
| `build_rk2_tableau` | explicit, Heun, order 2 | |
| `build_ssprk3_tableau` | explicit SSP, order 3 | used by the DG Euler examples |
| `build_rk4_tableau`, `build_rk4_38_tableau` | explicit, order 4 | |
| `build_implicit_euler_tableau` | implicit, order 1, L-stable | |
| `build_crank_nicolson_tableau` | implicit, order 2, not L-stable | keeps the energy of a linear conservative system (`2d_wave_sphere.py`); refused where an L-stable method is needed (`final_rate_weights`) |
| `build_pareschi_russo_tableau` | SDIRK 2 stages, `gamma = 1 - sqrt(2)/2`, order 2, L-stable | default stiff choice in the examples |
| `build_tr_bdf2_tableau` | implicit, L-stable, stage order 2, one coefficient `gamma/2` | the one that keeps the pressure at order 2 for index-2 systems (Navier-Stokes example) |
| `build_alexander_tableau`, `build_crouzeix_tableau`, `build_qin_zhang_tableau`, `build_dirk_3_4_tableau`, `build_dirk_4_5_tableau` | SDIRK family | `dirk_4_5` has `gamma = 1/4` (anisotropic benchmark) |
| `build_imex_euler_tableau`, `build_midpoint_tableau`, `build_ars222_tableau` | IMEX | accepted by `DiscretePINN` only |

A tableau with a user matrix: build `ButcherTableau` directly; a worked
example (Ralston, a 2-stage SDIRK) is in
`tests/test_jax/dev_guides/test_guide_pde_time_scheme.py`
(`doc_dev/guide_pde_time_scheme.html`).

The stage unknown is `U_i = u_n + dt sum_j a_ij k_j` with the diagonal
implicit self-term; `ButcherTableau.stage_terms` is the one piece of
bookkeeping shared by FEM, DG, collocation and the PINN. Stage times come
from `compute_c_imp` / `compute_c_exp` (a time-dependent source or Dirichlet
datum is read at `t_n + c_i dt`). A trailing `final_rate_weights` gives the
last-stage rate for stiffly accurate tableaux (used by
`TimeDiscreteFEscheme.reaction`).

### Spatial schemes (constructor keywords as in the source)

- `TimeDiscreteFEscheme(spatial_weak_form_factory, variables, butcher_tableau, dt, dirichlet=None, dirichlet_factory=None, mass_lumping=False, stage_transforms=None, linearization=None, linear_operator=False, mass_weights=None, jacobian_steps=1, jacobian_tol=0.0, jacobian_newton=0, solver=None, verbose=False)`.
  The weak form is the stationary spatial operator `a(u, v) = l(v, t)`
  (`du/dt + A(u, t) = 0` form); a `t -> weak form` factory is allowed.
  `mass_weights` with `0` makes a component algebraic (pressure,
  constraint). Dirichlet by lifting (strong). `mass_lumping` applies to
  explicit stages only and changes the scheme, hence off by default.
  Variants: `TimeDiscreteFEschemeMultiSpace(..., variables_list, ...)`
  (Taylor-Hood), `TimeDiscreteFEschemeContainer(..., container, ...)`
  (conforming multi-patch, C^0 or extraction `E`; refuses mass lumping,
  `linear_operator`, `jacobian_steps > 1`, non-Dirichlet conditions).
- `TimeDiscreteDGscheme(spatial_weak_form_factory, variables, flux, butcher_tableau, dt, dirichlet=None, dirichlet_factory=None, scheme_cls=..., artificial_viscosity=None, stage_transforms=None, solver=None, limiter=None, boundary_conditions=None)`
  and `ExplicitTimeDiscreteDGscheme(..., mass_weight=None, ...)` for a purely
  explicit tableau: the cell mass is block diagonal, its inverse (or
  factors) is stored once and a stage is one residual plus one product per
  cell, with no Newton or Krylov loop. `limiter` (e.g. `PositivityLimiter` in
  `galerkin/dg/limiters.py`, built for Euler by `euler_positivity_limiter(gamma)`) is applied to the initial state and
  after each stage. `boundary_conditions={label: condition}` (e.g.
  `Transmissive()`, `Dirichlet(g)`) is exclusive with `dirichlet`.
- `TimeDiscreteFVscheme(spatial_scheme, butcher_tableau, dt)`: explicit only.
- `TimeDiscreteCollocationScheme(spatial_residual_factory, variables, collocation_points, bc_collocation_points, main_domain, butcher_tableau, dt, dirichlet_factory=None, model_type="x_mu", weights=None, solver=None)`:
  stage solver `GaussNewton()` by default, `LinearLeastSquares` for an affine
  residual.
- `DiscretePINN(main_domain, time_domain, sampler, out_size, nt, butcher_tableau=build_implicit_euler_tableau(), explicit_pde=None, implicit_pde=None, model_type="x", exact_solution=None, n_error=150_000, mass=None)`:
  the only scheme taking IMEX tableaux. A missing half of the splitting is a
  zero residual. `initialize` fits the initial condition, `solve` trains one
  `Projector` per stage; both return a new instance. A time-varying operator
  is given as a `t -> PDE` factory, rebuilt at each stage time (see
  `1d_heat_variable_diffusion.py`).

Common methods: `scheme.initialize(u0)` projects the initial condition
(FEM: with the Dirichlet datum, a fix found by the heat benchmark),
`scheme.solve(dofsl_init, t0, nt, verbose=False, no_tqdm=False, keep_history=True, observe=None)`
returns `(dofsl_final, history)` with `history.shape == (nt + 1, *dofsl.shape)`.

### ODE flows

`ode_approx` flows are `ScimbaPytree` objects exposing a step
`ParamVecFunction`, built once from ParamFunction algebra; the vector field
is a callable or a vector-field space and may carry trainable leaves.
`dt` is a runtime leaf (an array `dt` never recompiles). Examples:
`examples/examples_jax/ode/` (`pendulum_flow.py`, `pendulum_flow_rollout.py`,
`sir_batch_integration.py`, `sir_beta_identification.py`,
`nonseparable_hamiltonian_symplectic.py`, `adams_bashforth_multistep.py`,
`implicit_vs_explicit_euler.py`, `gradient_flow_learning.py`,
`degenerate_variational_integrator.py`). For Hamiltonian systems take
`VerletFlowSep` (separable `H = K(p) + U(q)`) or `VerletFlowNonSep`; the
learned symplectic network is `GSymplecticNet`
(`nonlinear_approximation/networks/structure_preserving_nets/symplectic_nets.py`).

## 4. Meshes and geometries

The time scheme does not constrain the mesh; it reuses the spatial scheme's.
Combinations tested in this repository:

| Time scheme | Meshes in the examples / tests |
| --- | --- |
| `TimeDiscreteFEscheme` | Cartesian 1D/2D/3D, unstructured O-grid disk (`2d_heat_equation_unstructured_disk.py`), gmsh disk, cubed sphere surface (`2d_wave_sphere.py`), B-splines (`2d_heat_moving_dirichlet_splines.py`), Taylor-Hood on a curved gmsh channel (Navier-Stokes example) |
| `TimeDiscreteFEschemeContainer` | multi-patch (`tests/test_jax/linear_approximation/test_time_discrete_fe_container.py`) |
| `TimeDiscreteDGscheme` | Cartesian, unstructured disk (`2d_heat_equation_unstructured_disk.py`), periodic |
| `ExplicitTimeDiscreteDGscheme` | Cartesian Euler / shallow water examples |

## 5. Models and weak forms

Stationary weak forms feed the stage: `EllipticWeakForm` (heat:
`A = k I`, reaction `c`; `src/scimba_jax/physical_models/classical_weakform/diffusion_advection_reaction_weak_form.py`),
`LaplacianWeakForm`, `GrayScott` weak form, `EulerWeakForm`,
`ShallowWaterWeakForm1D`, `ShallowWater2DWeakForm`, `ConservationLawWeakForm1D`,
`NavierStokesWeakForm`, `MassWeakForm` (all under `classical_weakform/`).
A user writes a new one by subclassing `AbstractWeakForm` with
`bilinear_form(u, v)` and `linear_form(v)` as ParamFunction expressions
(`examples/examples_jax/fem/solve/time_dependent/1d_heat_inverse_variable_coefficient.py`).
Meshless models for `DiscretePINN` are in `physical_models/temporal_pde/`
(`HeatND`, `AnisotropicHeatND`, `WaveND`, `SteadyAdvectionND`, `euler.py`,
`viscous_burgers.py`, `kdv.py`, `allen_cahn.py`, ...).

## 6. Implicit stage solves

The stage solver is a `solver=` argument of the scheme. Classes in
`src/scimba_jax/linear_approximation/solvers/newton.py`:

| Solver | Use in a time stage |
| --- | --- |
| `NewtonKrylov(...)` (default of FEM and DG) | nonlinear or unknown-linearity stages. Options: `max_iter=20`, `tol=1e-14` (FEM default; DG default `1e-13`), `cg_solver="lax"` (CG; symmetric positive definite only), `"gmres"`, `"gmres:50"`, `"bicgstab"`, `"fgmres:20"`, `preconditioner`, `max_iter_linear`, `line_search`, `forcing="eisenstat_walker"`, `chord_steps=1`, `chord_ratio=0.2`, `rebuild_preconditioner=False`, `rtol=0.0`, `adjoint="transpose"` |
| `LinearKrylov(tol, rtol, cg_solver, preconditioner, max_iter_linear)` | linear problem (heat, wave): no outer Newton loop, the residual is traced once |
| `LinearSolve(tol)` | dense, small problems |
| `NewtonSolver` | dense Jacobian |
| `GaussNewton`, `LinearLeastSquares` | collocation stages |

Choices that matter:

- `cg_solver="lax"` is CG: a non-symmetric Jacobian (advection, convective
  reaction, Gray-Scott, Navier-Stokes) needs `"bicgstab"` or `"gmres"` /
  `"fgmres:20"` (Gray-Scott and the wave on the sphere use
  `NewtonKrylov(cg_solver="bicgstab", ...)`).
- `rtol` (`NewtonKrylov` since 2026-11-27, `LinearKrylov` since 2026-11-12):
  stop at `max(tol, rtol ||F(u0)||)`, no host sync. For a time stage the
  natural scale is a fraction of the local truncation error: the rule of the
  notes is `rtol = 1e-3 dt^p`, `p` the order. Measured on JET A32 SDIRK2
  at `dt = 1e-2`: `rtol = 1e-2 dt^2` leaves 3.2e-5 from the tight solve
  (6 iterations per stage), `1e-3 dt^2` 2.4e-6 (7 iterations)
  (`src/scimba_jax/linear_approximation/solvers/notes/krylov_and_preconditioners.md`,
  "Relative tolerance of a linear solve").
- A relative tolerance buys nothing from a warm start (the target shrinks with
  the residual); the absolute `tol` does (`time_discrete/NOTES.md`,
  "Transforms and initial guesses").
- Warm starts: `stage_initial_guess` hooks, `previous_stage_guess` (start every
  stage from the previous stage, same trajectory to 2e-16, no gain measured
  on JET A32 SDIRK2 with FrequencyMG), `ExtrapolatedGuess` (linear in time
  for the velocity, algebraic DOFs start from the latest state; the
  unsteady-cylinder example takes it as default).
- Jacobian reuse (FEM): `jacobian_steps`, `jacobian_tol`, `jacobian_newton`
  keep a stage operator over several steps; `linear_operator=True` declares
  `a(u, v)` independent of `u` (not checked: a wrong declaration solves the
  wrong system).

### Multigrid and other preconditioners inside a time step

- At fixed `dt` and a linear problem, every implicit stage of an SDIRK solves
  the same operator `M + a_ii dt K`, so a preconditioner built once is
  exact for the whole run. Build it on `scheme.stage_probe(t, dofsl)`
  (`TimeDiscreteFEscheme`, the stationary stage scheme of the first
  implicit stage, without advancing any stage; the anisotropic example
  builds its probe with a local `stage_scheme` helper), pass it as
  `solver=LinearKrylov(preconditioner=...)`. A pytree preconditioner is held
  as a child of the scheme (`_hold_solver`), not as a compile constant
  (17.5 MB of a 64^2 two-level Schwarz were constants before).
- Examples: `fem/solve/time_dependent/advanced_examples/2d_anisotropic_diffusion_disk.py`
  (`LinearKrylov(preconditioner=coloured_jacobi(probe), max_iter_linear=..., tol=...)`,
  Pareschi-Russo); the benchmark
  `benchmarks/benchmarks_jax/anisotropic_diffusion` compares `none`,
  `jacobi`, `mg_jacobi` (2-level V(2,2), damped Jacobi 2/3) and `mg_schwarz`
  (2-level V(2,2), multiplicative Schwarz) on the stage CG, tol 1e-10.
- Schwarz as a stage preconditioner at fixed `dt` is exercised in
  `tests/test_jax/linear_approximation/test_schwarz.py` and in the
  Navier-Stokes example (`Schwarz` smoother, `--smoother`).
- Nonlinear stages whose Jacobian moves (Navier-Stokes): use
  `NewtonKrylov(rebuild_preconditioner=True, chord_steps=k)` with a traceable
  preconditioner (`BlockSchurPreconditioner`); at fixed `dt` a block
  triangular preconditioner with one velocity V(1,1) cycle and a
  Cahouet-Chabat Schur complement, `cg_solver="fgmres:20"`
  (`solve_cylinder_schaefer_turek_unsteady_2d.py`).
- Multigrid refresh across steps (values changed, pattern not):
  `MG.refresh_plan()` reads the structure once on the host and
  `MG.refreshed(plan, scheme)` is one module-level jit with the cycle and the
  plan as arguments (`solvers/notes/multigrid_cycle_and_setup.md`,
  "Structure and values: the refresh"). The time loop does not refresh a
  preconditioner on its own: it is built once from `stage_probe`; a run
  whose operator moves rebuilds it between chunks of the scan (the cylinder
  example sets the stage preconditioner per chunk; the Vanka patch inverses
  are kept over `--chunk` steps).
- `Schur`-reduced steps for mixed hyperbolic systems (eliminated unknowns with
  no mass to invert): `SchurCrankNicolson`
  (`src/scimba_jax/time_discrete/schur_crank_nicolson.py`), with the
  dissipative Woodbury form (`FactoredDissipation`). Measurements in
  `time_discrete/NOTES.md` and in scimba-plasma `linear_mhd/NOTES.md`.

## 7. Time loop, compile cost, batching

- `solve` runs one `jit`ted `lax.scan`, cached per class
  (`_make_solve_fn`, `lru_cache`); the scheme is a jit argument (a
  `ScimbaPytree`), so a new scheme instance of the same shape reuses the
  executable. `nt`, `verbose`, `no_tqdm`, `keep_history` are static.
- `keep_history=False` returns `(dofsl_final, None)` and allocates no history.
  The history is `nt + 1` copies of the state: on an explicit scheme at a
  CFL-bound `dt` the history alone ran a machine out of memory (about 2e5
  steps on a 10 060-cell 2D disk; `time_discrete/NOTES.md`). Read the final
  state or use `observe`.
- `observe=fn`, `fn(StepRecord) -> pytree`, runs inside the scan body and its
  outputs are stacked (forces by `scheme.reaction`, Krylov and Newton
  counts). Use a module-level function (compared by value) or a pytree
  callable, otherwise the loop recompiles.
- Run in chunks (several `solve` calls, each continuing from the returned
  array): the cylinder example uses one compiled program for all chunks;
  `ExtrapolatedGuess` keeps the last states for that.
- `dt` is an array leaf of the scheme (FEM/DG): another time step runs the
  same executable. `t0` is traced.
- Compile-count guard: `tests/test_jax/test_perf_regression.py::test_time_steps_compile_once`
  (container scheme, Pareschi-Russo: first loop 5 compilations in the current
  guard, second loop 0). Same-run invariants are the assertion style of the
  repository (second solve compiles 0), not recorded times.
- Batching: parameters that are `jnp` leaves of the weak form are batched by
  `vmap` over whole `solve` calls: `1d_heat_equation_parametric.py` (FEM and
  DG) solves 2000 diffusivities in one program; the DG explicit scheme has no
  Newton loop, so it vmaps without a ragged iteration count. Under `vmap` a
  Newton or Krylov loop runs until every member converges.
- `lax.scan` hoists geometry out of the loop body: a timing of one isolated
  residual does not predict the cost of a time step (22 us per cell
  isolated against 0.14 us per cell per step, root `CLAUDE.md`).
- Perf trackers: `benchmarks/benchmarks_jax/time_operators` (composition of
  steps in time: `rollout_trajectory`, `self_compose`, with
  compile counts and guard `tests/test_jax/ode_approx/test_rollout_perf_guard.py`,
  see its `README.md`), `benchmarks/benchmarks_jax/time_unification`
  (`reference.py`: saved final states of the time schemes, compared to
  rounding after a refactoring).

## 8. Differentiation through the time loop

- Default `AutodiffTimeAdjoint`: JAX differentiates the scan; every implicit
  stage solve has its own `custom_vjp` (implicit differentiation, one adjoint
  linear solve per stage), residuals of every stage of every step are kept.
- `scheme.time_adjoint = DiscreteTimeAdjoint()`: a `custom_vjp` on the whole
  loop. The forward stores `u_0 .. u_{nt-1}`; the reverse sweep recomputes one
  step at a time and warm-starts each stage adjoint from the same stage's
  adjoint one step later (`adjoint_init`). Less memory, gradients equal the
  autodiff ones to rounding: 2e-16 to 5e-16 with direct solves
  (`benchmarks/slow_tests/test_jax/linear_approximation/time_discrete_inverse.py`).
  Measured FEM Q2, implicit Euler, learned `k(x)`, CG at `tol = 1e-10`,
  value and gradient: 200 cells 100 steps 0.041 s autodiff against 0.034 s
  discrete, 800 cells 0.470 / 0.400 s, 2000 cells 50 steps 1.704 / 1.686 s
  (`time_discrete/NOTES.md`); kept opt-in until measured on stiff or
  multigrid cases.
- With `observe=...` the autodiff goes through the scan and `time_adjoint`
  is not used.
- A preconditioner (MG, Schwarz) in a stage solve is built on a stop-gradient
  copy and not differentiated; the gradient still equals the finite
  difference (`test_grad_with_a_multigrid_preconditioner_not_differentiated`
  in `tests/test_jax/linear_approximation/test_time_discrete_inverse.py`).
- Gradients through the explicit DG loop go through the scan (einsum per
  stage); `test_grad_through_the_explicit_dg_time_loop` (same file).
- Details and the inverse examples: `methods/inverse.md`.

## 9. Time-dependent neural methods

- `DiscretePINN` (section 3): the space dimension of the network is `x` only;
  time stays in the tableau. Convergence study per tableau and dataset:
  `benchmarks/benchmarks_jax/time_discrete_neural_methods` (datasets
  `advection_diffusion_2d`, `advection_imex_1d`, `euler_2d`,
  `linearized_euler_1d`, `viscous_burgers_1d`; solver `discrete_pinns.py`
  loops over every tableau in `ALL_SCHEMES`). Examples:
  `examples/examples_jax/time_discrete_neural_methods/discrete_pinns/`
  (`1d_advection_imex.py`, `1d_euler.py`, `1d_heat_variable_diffusion.py`,
  `1d_viscous_burgers_with_source.py`, `2d_multiscale_euler.py`, `nd_heat.py`).
  Optimiser per stage: the `Projector` default ENG; `**kwargs` of
  `initialize` configure the `Projector`.
- Continuous in time (a network in `(t, x)`): the plain PINN `Projector`
  (see the PINN page), or `multi_time_projector.py` /
  `multi_time_projector_scan.py` in
  `src/scimba_jax/nonlinear_approximation/numerical_solvers/`.
- Learned time steppers as neural operators: `examples/examples_jax/neural_operators/discrete_no/`
  (`fno_rk4_time_stepper.py`, `unet_time_stepper_from_fem.py`),
  `GridStateField` to put a grid operator inside `Rk4Flow`.
- Learned components inside a classical time loop: `stage_transforms`
  (position-indexed hooks that change the scheme, valid for limiters) and
  `stage_initial_guess` (changes iteration counts only; a wrong guess costs
  iterations, never accuracy).

## 10. Decision table

| Problem | Scheme | Stage solver / preconditioner | Source |
| --- | --- | --- | --- |
| Stiff parabolic (heat, diffusion), FEM | implicit Euler (order 1), Pareschi-Russo or TR-BDF2 (order 2, L-stable), `TimeDiscreteFEscheme` | `NewtonKrylov` (default CG) or `LinearKrylov` with MG / Jacobi built once on `stage_probe`, `rtol = 1e-3 dt^p` | heat and anisotropic examples, `time_discrete/NOTES.md` |
| Same, no need for stiff stability | explicit RK4, `dt` below `2.785 / lambda_max` (Q1 FEM with consistent mass: `lambda_max(M^-1 K) = 12 d / h^2`; the benchmark runs at 0.8 of the limit) | CG on the consistent mass (or `mass_lumping=True`) | `heat_time_convergence` docstring |
| Parabolic, DG | implicit Euler or Crank-Nicolson, `TimeDiscreteDGscheme`; explicit limit about 5 times stricter than FEM (`dt_crit/h^2 = 0.0337` on 10-16 P1 cells) | `NewtonKrylov(tol=1e-13)` default | `heat_time_convergence` docstring |
| Hyperbolic conservation law, shocks | DG + Riemann flux + SSPRK3 (`ExplicitTimeDiscreteDGscheme`), limiter or artificial viscosity; FV + explicit RK for robust low order | none (stored cell-mass inverses) | `dg/time_dependent/README.md`, `2d_euler_riemann.py` |
| Advection-diffusion with a stiff diffusion | implicit-explicit by splitting only in `DiscretePINN`; linear schemes take a fully implicit L-stable tableau | `bicgstab` / `fgmres` | `1d_advection_imex.py` |
| Linear wave, energy conservation | Crank-Nicolson (no damping; mixed first-order form, `NewtonKrylov(cg_solver="bicgstab")`), or `SchurCrankNicolson` when the eliminated unknowns have no mass | `bicgstab`, `fgmres` | `2d_wave_sphere.py`, `schur_crank_nicolson.py` |
| Nonlinear reaction-diffusion (Gray-Scott) | Pareschi-Russo fully implicit | `NewtonKrylov(cg_solver="bicgstab", max_iter=30, tol=1e-10)` | `2d_gray_scott_reaction_diffusion.py` |
| Incompressible flow (algebraic pressure, index 2) | TR-BDF2 (second order for velocity and pressure; SDIRK Pareschi-Russo and Alexander lose the pressure to order 1), `TimeDiscreteFEschemeMultiSpace` | `NewtonKrylov` + FGMRES + block triangular preconditioner | NS cylinder example |
| ODE system, structure preserving | `VerletFlowSep` / `VerletFlowNonSep`, `Rk4Flow` otherwise | none | `examples/examples_jax/ode/` |
| No mesh, high dimension, learned operator | `DiscretePINN` with implicit Euler or an IMEX tableau | `Projector` per stage (ENG) | `time_discrete_neural_methods` |

There is no CFL helper in the library. The explicit step is computed from
the operator actually solved: a power iteration or a generalised eigenproblem
(`heat.py` in `heat_time_convergence/benchmark_utils` uses
`scipy.linalg.eigh` of the stiffness and mass Jacobians for DG; the
anisotropic example uses 30 power iterations with an inner CG on `M`). A
hand-picked `dt = 5e-4` on the anisotropic disk gave `T` about 1e58 although
every stage solve converged (`advanced_examples/README.md`). For Euler:
`euler_wave_speed_bound(gamma)` and the Zhang-Shu condition
`dt dim S / h <= 1 / (N (N - 1))`, `N = ceil((p + 3) / 2)`, in
`2d_euler_riemann.py` (`dt = min(cfl h / (dim (2p + 1) S), zhang_shu_dt)`).

## 11. Known traps

- Dirichlet datum timing: before 2026-10-31 explicit Euler read its Dirichlet
  datum one step late (3.6e-3 on `u = (1 + x) t`); fixed. A source read at
  `t_n` instead of `t_n + dt` made Crank-Nicolson converge at order 1.00;
  fixed with `compute_c_imp`. Check the order on a case with a
  time-dependent datum (`tests/test_jax/linear_approximation/test_explicit_stage_times.py`).
- `Rk2Flow` / `Rk4Flow` read stages at `t + c_i dt` since 2026-10-29;
  `ImplicitEulerFlow` and `ImexEulerFlow` read `F` at `t_{n+1}` since
  2026-11-18 (the explicit part of the IMEX at `t_n`); the Verlet half steps
  read `H` at `t`.
- `TimeDiscreteFEscheme.initialize` must use the constrained projection
  (done); an earlier unconstrained one cost a `C h^3 dt` jolt and RK4 read
  order 1.00 (`heat.py` docstring).
- Self-convergence is the clean order test in time:
  `log2(|u_N - u_2N| / |u_2N - u_4N|)`, the spatial error cancels
  (heat benchmark). Observed 2026-09-25 (1D, 16 cells): implicit Euler 0.95,
  Crank-Nicolson 2.00 (FEM Q1/Q2; DG P1 1.93), explicit Euler 1.00.
- Time-dependent Dirichlet on FEM is imposed strongly at every stage;
  on DG weakly through the flux (`dirichlet=` or `boundary_conditions=`, never
  both).
- A plain `lambda` closing over a network in `vector_field=` of an ODE flow
  bakes the weights in as constants (0 trainable reals for an FNO of 7 665);
  `_make_paramfunc` warns. Pass a pytree callable (`GridStateField`).
- A stage transform at an intermediate position changes the scheme (the
  tableau order no longer applies); the hook receives the raw DOF vector
  (modal in DG, edge fluxes in RT/Nedelec), not point values.
- Out-of-range `stage_transforms` positions raise (a hook that silently never
  fires costs an evening); negative positions index from the end.
- Mass lumping, `linear_operator`, `jacobian_steps > 1`: refused or limited on
  the multi-space and container variants.
- Shared model objects in container schemes: read `container.pde`, not
  `schemes[i].pde` (a frozen copy), root `CLAUDE.md`.
- `PositivityLimiter` and artificial viscosity at Q2: the modal artificial
  viscosity moves cell means out of the admissible set; use the limiter
  (`2d_euler_riemann.py`, dg NOTES).

## 12. Examples, benchmarks, tests

| Path | What |
| --- | --- |
| `examples/examples_jax/fem/solve/time_dependent/README.md` | table of the FEM time examples with the stage formulas |
| `examples/examples_jax/fem/solve/time_dependent/1d_heat_equation_parametric.py` | 2000 diffusivities in one `vmap` |
| `.../2d_heat_equation_unstructured_disk.py`, `2d_heat_moving_dirichlet_splines.py`, `2d_gray_scott_reaction_diffusion.py`, `2d_wave_sphere.py` | disk, splines, stiff reaction, wave on the cubed sphere |
| `.../advanced_examples/2d_anisotropic_diffusion_disk.py` | `LinearKrylov` + Jacobi built once from the stage probe, RK4 reference |
| `examples/examples_jax/fem/solve/classical_approach/navier_stokes/solve_cylinder_schaefer_turek_unsteady_2d.py` | TR-BDF2, algebraic pressure, block preconditioner, FAS option, forces by `reaction` |
| `examples/examples_jax/dg/time_dependent/README.md` | DG heat, transport, Sod, 2D Euler, Gray-Scott |
| `examples/examples_jax/dg/enriched_approach/` | well-balanced shallow water, linear advection |
| `examples/examples_jax/time_discrete_neural_methods/discrete_pinns/` | discrete PINN examples |
| `examples/examples_jax/ode/` | ODE flows |
| `benchmarks/benchmarks_jax/heat_time_convergence` | every tableau on Lagrange and B-splines, DG, orders in dt and h, explicit stability limit, local order on `u' = -u` |
| `benchmarks/benchmarks_jax/anisotropic_diffusion` | stage preconditioner comparison, 3D pollution study |
| `benchmarks/benchmarks_jax/time_discrete_neural_methods` | discrete PINN order study per tableau |
| `benchmarks/benchmarks_jax/time_operators`, `time_unification` | composition of steps, before/after states of the time schemes |
| `tests/test_jax/linear_approximation/test_time_discrete_fe.py`, `test_time_discrete_dg.py`, `test_time_discrete_collocation.py`, `test_time_discrete_inverse.py`, `test_time_discrete_compiled_loop.py`, `test_explicit_stage_times.py` | unit tests per scheme |
| `tests/test_jax/dev_guides/test_guide_pde_time_scheme.py` | a new tableau, a new classical time scheme, a new neural time scheme |

## 13. Deeper reading

`src/scimba_jax/time_discrete/NOTES.md` (stage loop, hooks, observers,
adjoint, Schur CN), `src/scimba_jax/ode_approx/NOTES.md`,
`doc_dev/guide_pde_time_scheme.html`,
`src/scimba_jax/linear_approximation/solvers/notes/nonlinear_solvers.md` and
`krylov_and_preconditioners.md` (rtol, chord, rebuild, Navier-Stokes
preconditioners), `src/scimba_jax/linear_approximation/galerkin/notes/schemes_and_modules.md`
(time-scheme reference cases), `src/scimba_jax/time_discrete/doc_math/`.

## 14. Decisions, lessons and open questions (dated)

Details and numbers in `methods/logs/time_integration.md`. Decisions are Franck's unless marked.

Decisions
- 2026-10-29, neural operators use EXPLICIT schemes only; implicit Euler / IMEX, non-separable symplectic, DVI and Lagrangian / NonCanonical / Generic flows use dense `jacfwd` / hessian / solve (O(d^2) memory, O(d^3) time) and are for small ODEs.
- 2026-11-04, rollout API: one step described with `ParamFunction`, one internal rollout engine (`utils/rollout.py`, jitted `lax.scan`, optional remat); hard constraint: no performance loss and identical or rounding-level results on small ODEs and batches of small ODEs (guard `tests/test_jax/ode_approx/test_rollout_perf_guard.py`); the batched projector's model IS a rollout, the reference PDE only generates data.
- 2026-11-01, `TimeDiscreteFEschemeContainer`: per-group gather of E_p g for known fields; no lumping, `linear_operator`, `jacobian_steps>1`, non-Dirichlet BC, learned geometry or weak containers.
- 2026-10-26 (DG), stored mass default by factorisation, then automatic by condition number.

Lessons
- Flows before 2026-10-29: Rk2 / Rk4 read F at t_n (first order for time-dependent fields); explicit Euler stage Dirichlet data read at t_n before 2026-10-31. Results of that period are wrong in order (current `Rk2Flow` uses `F(t + dt/2, ...)`).
- Rollout engine measurements: -0.3..+2.2 % time against a hand scan, remat cut the n=100 gradient temp memory 25.9 GB -> 191 MB at -5 % time; rebuilt identical flows compile 0 programs.
- Time adjoint: `DiscreteTimeAdjoint` exact to 2e-16 but only 1-17 % gain on FEM 1D CG; implicit Crank-Nicolson inverse heat needs 100 steps where explicit RK4 needs 2000.

Open questions
- Proposal only: `ScimbaPytree` flatten costs ~50 us per call (left optional, "later"); the Verlet harness adaptor stays in the harness only.

## Pending library changes (branch fix/silent-bugs, 2026-11-30, not yet on develop)

- The progress bar of time solves is on by default; silence it with `solve(..., no_tqdm=True)` (`set_verbosity` does not control it).
