# time_integration: log

Append only, newest at the bottom. One entry per finding about a tool of this
method that holds independently of the model (performance, memory, compile
counts, CPU / GPU behaviour, options that pay or do not, traps). Model-specific
findings go to `models/<model>/log.md`.

## YYYY-MM-DD, <short title>

- Agent / task: <what was asked>
- Tool: <class / option, file path>
- Script or test: <path>, commit <hash>, command line
- Machine: <CPU model or GPU, backend, float32/float64>
- Measured: <times (set-up / compile / solve), memory, iterations, compile counts, before / after>
- Conclusion: <when to use it, when not>
- Doc fixes: <pages corrected, or "none">

## 2026-11-30, linear stage solve with Jacobi probe, CN on a disk

- Agent / task: newcomer heat-on-disk test
- Tool: TimeDiscreteFEscheme + LinearKrylov(preconditioner=coloured_jacobi(stage_scheme(...))), build_crank_nicolson_tableau
- Script or test: /private/tmp/claude-502/-Users-franck-Desktop-projets-Gitlab-SciML/1da467ec-b6a1-4069-9f10-57bde0edc855/scratchpad/newcomer_a/heat_disk.py, no commit (not a git repo), command line: python heat_disk.py
- Machine: Mac CPU, JAX, float64
- Measured: 745 DOFs, 20 CN steps: 0.5 s first solve incl. compile, 0.02 s warm; L2 error 9.2e-5 vs Bessel solution; 273 MB
- Conclusion: a_ii = float(tableau.A_imp[-1, -1]) is 0.5 for CN; the same stage_scheme probe works for CN as for SDIRK. l2_error accepts the TimeDiscreteFEscheme directly after scheme.variables.dofsl = final
- Doc fixes: none

## 2026-11-30, MG on TimeDiscreteFEscheme.stage_probe, nested disk hierarchy

- Agent / task: recipe g
- Tool: LinearKrylov(rtol=1e-3 dt^2, preconditioner=MG(build_hierarchy_nested(lambda m: scheme_on(m).stage_probe(), unstructured_mesh_hierarchy(...), coarse_blocks="galerkin"), ChebyshevSmoother()))
- Script or test: /private/tmp/claude-502/-Users-franck-Desktop-projets-Gitlab-SciML/1da467ec-b6a1-4069-9f10-57bde0edc855/scratchpad/recipe_g/heat_disk_mg.py (scratch), no commit, python heat_disk_mg.py
- Machine: Apple M3 Pro CPU, JAX float64
- Measured: 2929 -> 11617 DOFs: CG its 11 -> 12-13 per CN step; warm 20 steps 0.05 -> 0.17 s; per-step iterations read with solve(..., observe=lambda rec: rec.reports[0].n_linear)
- Conclusion: stage_probe of a per-level TimeDiscreteFEscheme is a valid hierarchy scheme_factory output; no API gap
- Doc fixes: recipes.md g

The entries below were extracted from the maintainer's session notes (not fresh runs).

## 2026-10-29, ODE flow stage times and one-step rollouts (fixed)

- Tool: `Rk2Flow`, `Rk4Flow`, `ExplicitEulerFlow` (`src/scimba_jax/ode_approx/basic_discrete_ode_nets.py`), `self_compose*`.
- Script or test: commits 80cc6f0d1 (2026-10-29), 3a7814a63..e4eee50b3 (2026-10-31).
- Measured: Rk2 / Rk4 stages used F at t_n instead of t + c_i dt, so time-dependent vector fields were first order; the current code evaluates `F(t + dt/2, ...)`. Also fixed: time not advanced in one-step rollouts (`self_compose*`), callables captured by closure silently frozen as non-trainable (`_make_paramfunc`), `_model_ndof` counting trainable only. 2026-10-31: the explicit Euler tableau used c=0 while the stage value is u_{n+1}, so stage Dirichlet data were read at t_n (one step lag, invisible for time-independent g); fixed (`c_exp=1`). Left then: `ImplicitEulerFlow` / `ImexEulerFlow` read F at t_n, Verlet half steps at t.
- Conclusion: results of time-dependent flows computed before these dates have the wrong order.
- Doc fixes: none.

## 2026-10-29, flow API scope for neural operators, and the rollout constraint (decisions)

- Tool: `ode_approx` flows, `utils/rollout.py` (`rollout_steps`, `n_max`).
- Script or test: commits 59c1f5ea0 (reference tables `results/reference_tables.md`, `benchmarks/benchmarks_jax/time_operators`), 2a9a525ce, b2334fc89, 797dca9fa, eb15e69e2; guard `tests/test_jax/ode_approx/test_rollout_perf_guard.py` (timing ratio <= 1.10, skipped under load > 3).
- Measured: diagnostic (not run): flows were designed for small ODEs under `vmap`; explicit RK / Euler / Adams-Bashforth, separable symplectic and Hamiltonian via one grad suit neural operators and N-body; implicit Euler / IMEX, non-separable symplectic, DVI and Lagrangian / NonCanonical / Generic fields use dense `jacfwd` / hessian / inv / solve (O(d^2) memory, O(d^3) time, unrolled fixed-iteration Newton): do not use them at large d. Rollout engine (2026-11-04/05): FNO inside `Rk4Flow` vs a hand-written scan: time gap -0.3..+2.2 %, memory identical, compile time +4..37 %; API fixed cost ~100 us per call at small n (hand scan 10 us), reduced to 55 us; `lax.cond` with traced n no overhead; remat on the hand step at n=100: gradient temp memory 25.9 GB -> 191 MB at -5 % time; a rebuilt identical flow compiles 0 (`_DerivedStep` equality), Verlet 3 compiles -> 1. Example `fno_rk4_time_stepper.py`: one-step test error 4.3e-3, 12-step rollout 3.1e-2.
- Conclusion: decided by Franck: neural operators always use EXPLICIT schemes (2026-10-29); describe ONE step with the `ParamFunction` API and use one internal rollout engine (jitted `lax.scan`, dt / t / mu runtime, optional remat); hard constraint (2026-11-04): no performance loss and identical or rounding-level results on small ODEs and batches of small ODEs. Time-NO design: the batched projector's model IS a rollout (step applied 1..n times; the reference PDE is only a data generator); dynamic unroll opt-in with static `n_max` and traced n; the trainable-callable guard stays a WARN. Final timing tables (`ab_run.py`) were pending on 2026-11-05. Two Vlasov Fokker-Planck examples (> 25 min) not covered.
- Doc fixes: none.

## 2026-10-23, time adjoint and learned geometry: what is supported

- Tool: `GalerkinStage`, `DiscreteTimeAdjoint`, `learned_geometry(variables)`.
- Script or test: commits 00c969c32, 93fd672fa; `examples/examples_jax/dg/time_dependent/1d_heat_inverse_constant_coefficient.py`, `fem/solve/time_dependent/1d_heat_inverse_variable_coefficient.py`; `test_time_discrete_inverse.py`.
- Machine: not recorded.
- Measured: reverse mode through FEM stage solves and implicit DG stage solves uses `GalerkinStage` (`solve_with_implicit_diff`, same Newton and adjoint as stationary Galerkin); keep `linear_operator=False`, avoid `jacobian_steps>1`. `DiscreteTimeAdjoint` (custom_vjp on the loop, reverse sweep with warm-started stage adjoints) is exact against autodiff (2e-16) and gains only 1-17 % on FEM 1D CG; opt-in, not measured on stiff / MG cases. Learned geometry: templates rebuilt on the current spaces; FEM Dirichlet node positions stay at the starting geometry (a non-zero g on a moving boundary would be wrong). Inverse heat: DG constant k recovered 1.19915 vs 1.2 in 8 steps (5.2 s; implicit Crank-Nicolson NT=100, explicit RK4 needed NT=2000 for stability); FEM variable k(x), softplus MLP 321 weights, rel L2 0.041 in 400 steps, 9.5 s.
- Conclusion: implicit schemes for inverse problems; explicit RK4 needs 20x more steps for stability.
- Doc fixes: none.

## 2026-11-01, FEM time loops on a container: limits

- Tool: `TimeDiscreteFEschemeContainer`.
- Script or test: commit d8ccbabdf; sign bug in `linear_operator` fixed in 110fb9c92.
- Measured: runs time steps on a multi-patch container (known fields through `GlobalSpace` / `PatchFields`); per-group gather of E_p g for known fields (Franck's choice over point location). Not supported: lumping, `linear_operator`, `jacobian_steps>1`, non-Dirichlet BC, learned geometry, weak containers.
- Conclusion: decided by Franck 2026-11-01.
- Doc fixes: none.

## 2026-11-26, Schur Crank-Nicolson with factored dissipation (resistive MHD)

- Tool: `SchurCrankNicolson(dissipations=...)`, `FactoredDissipation`, `DiagonalInverse`, `ChebyshevJacobi`, `coupled_matrix`, `cayley_eigenvalues` (scimba, generic; MHD composition in scimba-plasma-dev).
- Script or test: commits 2728e3b4e, 929505a2d, bd8ab1903; doc_math 04 EN/FR.
- Measured: for w' = K u - D w with D = G A^-1 H (Woodbury for (I+dD)^-1, inner problem SPD in J, no M1^-1, no lumping); `D=None` is bit-identical to the ideal step; `coupled_matrix` (Schur = S_eta with diagonal M1) matches to 4.5e-8. Preconditioner numbers: `models/mhd/choices.md`.
- Conclusion: use it for any mixed hyperbolic system with a dissipation block.
- Doc fixes: none.
