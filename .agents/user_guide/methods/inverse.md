# Inverse problems and differentiation through solvers

Identify a coefficient, a source or a medium from observations by
differentiating a scimba solve. Backend JAX (`src/scimba_jax`). Paths are
relative to the repository root unless they start with `/`.

Where the code is: the generic machinery (implicit differentiation of the
stage and Galerkin solves, time adjoints, `Projector`, optimisers) is in
`scimba_jax`. The acoustic full-waveform inversion (FWI) was moved out of
scimba on 2026-11 into its own repository, package `scimba_waves_jax`
(local checkout `/Users/franck/Desktop/projets/Gitlab_SciML/scimba-waves-fwi`,
`src/scimba_waves_jax/inverse/`, examples `inverse/fwi_camembert.py` and
`inverse/fwi_layers.py`). It is not present in `src/scimba_jax` nor in
`examples/examples_jax` of this repository; section 5 documents it from that
checkout.

## 1. What it is, when to use it

- **Differentiable FEM / DG solve** (sections 2-4): the unknown (a network
  `c_theta(x)`, a scalar `log k`, a field) is a leaf of the scheme; `scimba.grad`
  or an optimiser goes through the solve by implicit differentiation (one
  adjoint linear solve per forward solve). Use when the forward model is a
  PDE you can mesh: accurate forward error, cheap gradient, and the solve is
  already multigrid-preconditioned.
- **PINN inverse** (section 6): the unknown is an extra trainable variable
  next to the solution network; physics, boundary and data are residuals of
  one `Projector`. Use when there is no mesh or the forward solve is
  inconvenient. No discretisation error control.
- **Time-dependent inverse** (section 3): the same, through the whole time
  loop.
- **FWI** (section 5): a batch of Helmholtz solves (frequencies x sources) with a
  medium network, frequency ladder, L-BFGS family.


## 2. Key objects and files

| Concept | Class / function | File |
| --- | --- | --- |
| Solve that stores | `Galerkin.solve(scheme, dofsl_init=None, matrix_free=True, verbose=False, return_report=False, solver=None, **newton_kwargs)` | `src/scimba_jax/linear_approximation/galerkin/galerkin.py` |
| Solve that can sit under `vmap` / `grad` | `Galerkin.solve_pure(scheme, dofsl_init=None, matrix_free=True, solver=None, adjoint_init=None, **newton_kwargs) -> (dofs, report)` | same |
| Batch of solves sharing data, one pullback | `Galerkin.solve_pure_batch(build, shared, items, dofsl_init=None, solver=None, adjoint_init=None, matrix_free=True, grouped=False, stats_init=None)` | same |
| Implicit differentiation (`custom_vjp`) | `solve_with_implicit_diff`, `solve_batch_with_implicit_diff` | `src/scimba_jax/linear_approximation/solvers/base.py` |
| Stage solvers (carry `adjoint=`) | `LinearSolve`, `LinearKrylov`, `NewtonKrylov`, `NewtonSolver` | `src/scimba_jax/linear_approximation/solvers/newton.py` |
| Time loop adjoints | `AutodiffTimeAdjoint`, `DiscreteTimeAdjoint` | `src/scimba_jax/time_discrete/time_adjoint.py` |
| Partition of active leaves | `auto_partition`, `auto_combine`, `n_trainable` | `src/scimba_jax/nonlinear_approximation/numerical_solvers/partition_parameters.py` |
| Gate | `trainable(obj, flag)`, `ScimbaPytree` | `src/scimba_jax/utils/scimba_pytree.py` |
| Fit through a solve | `Projector(model, space, sampler, optimizer="ENG", **kwargs)`, `.project(key, space, n_epochs, ...)`, `.project_persistent_state` | `src/scimba_jax/nonlinear_approximation/numerical_solvers/projectors.py` |
| FEM / DG as an approximation space for the projector | `DGEllipticApproximationSpace(dims, list_assemblers, model_type, newton_kwargs)` | `src/scimba_jax/nonlinear_approximation/approximation_spaces/dg_approximation_spaces.py` |
| Data residual | `CollocDataResidual(size, model_type, data)` | `src/scimba_jax/physical_models/data_residuals.py` |
| Learnable coefficient weak form | `LaplacianReactionWeakFormLearnableCoeff(dim, c, f)` | `src/scimba_jax/physical_models/classical_weakform/laplacian_inverse_linear_problem.py` |
| Scalar parameter for PINNs | `ScalarParam(init=1.0)` | `src/scimba_jax/nonlinear_approximation/networks/scalar_param.py` |
| Optimisers by name | `"ENG"` (Projector default), `"Adam"`, `"AdamW"`, `"Muon"`, `"Momentum"`, `"LC-Momentum"`, `"LCD-Momentum"`, `"L-BFGS"` (`ScimbaLBfgs`), `"SS-BFGS"` (`ScimbaSsBfgs`), `"SS-Broyden"` (`ScimbaSsBroyden`) | `src/scimba_jax/nonlinear_approximation/optimizers/native_optimizers.py` (registry near line 1090) |
| Optimise a pytree directly | `optimize_pytree(optimizer_cls, tree, objective, partition=, combine=, learning_rate=)`, `scan_keep_best`, `train_pytree` | same |
| Parametric functional fields (traceable values under `grad`) | `ParametricField`, `AbstractFunctionalField` | `src/scimba_jax/utils/functional_fields.py` |
| FWI | `acoustic_inversion`, `synthetic_gathers`, `FWIInversion`, `FWIApproximationSpace`, `Gathers`, `SolveLog`, `BoundedSlowness`, `PMLBoxDiscretisation`, `ScatteredHelmholtz`, `band_limited_fourier_network` | `scimba-waves-fwi/src/scimba_waves_jax/inverse/{acoustic,fwi,cli}.py` |

## 3. `solve` vs `solve_pure`, custom adjoint, what is differentiated

- `Galerkin.solve` calls `solve_pure` and stores the solution in the scheme
  (`scheme.variables.dofsl`); it is the eager entry point. `solve_pure`
  returns `(dofsl, report)` and is what goes under `jit`, `vmap`, `grad`
  (build the mesh and variables outside; only the model inside).
- The derivative of the solution with respect to the scheme's leaves is the
  implicit one: forward solve to convergence, then one adjoint solve
  `J^T lam = g` with the solver's own Krylov method and preconditioner.
  The preconditioner is built on a stop-gradient copy: nothing differentiates
  through a multigrid hierarchy, smoother or coarse factorisation (test
  `test_grad_with_a_multigrid_preconditioner_not_differentiated`,
  `tests/test_jax/linear_approximation/test_time_discrete_inverse.py`).
- `adjoint="transpose"` (default of `NewtonKrylov`, `LinearKrylov`: Krylov on
  `J^T`) or `adjoint="complex_symmetric"` (the Helmholtz form is complex
  symmetric, so the adjoint is a forward solve; set by
  `shifted_laplacian_solver`, `src/scimba_jax/linear_approximation/solvers/helmholtz.py`).
- `adjoint_init` (shape of `dofsl_init`): start of the backward adjoint
  solve; the cotangent of `(dofsl_init, adjoint_init)` is the pair `(u, lam)`
  of the next warm start. This is the warm-start contract used by the time
  adjoint and by FWI (`warm_start` policies). `stats_init` gives the
  per-solve iteration counts through its cotangent.
- Trap, the closure: a value differentiated but captured by the model in a
  closure (`lambda x: a * source(x)`, `a` traced) raises `TypeError`
  ("custom VJP of the solve only differentiates what is a leaf of the
  scheme"). Give it through a `ParametricField(func, params)`,
  `func(params, x)`, whose parameters are leaves.
- A solver that takes its operator from the preconditioner
  (`operator_source="preconditioner"`) is refused if the preconditioner is
  linearised away from `dofsl_init` (a stale operator solves another system),
  and refused in a batch.
- Time loop: `TimeDiscreteFEscheme.solve(...)` and the DG schemes are
  differentiable end to end by default (`AutodiffTimeAdjoint`: JAX
  differentiates the scan, each stage solve has its adjoint). Opt-in
  `scheme.time_adjoint = DiscreteTimeAdjoint()` stores only the states and
  warm-starts each stage adjoint. Details, timings and the 2e-16 to 5e-16
  agreement of the two: `methods/time_integration.md`, section 8.

## 4. Trainable coefficients: the gate, and what counts as learned

Rule (root `CLAUDE.md`, "Ce qui s'apprend"): a leaf is active only if the
field that holds it declares `trainable(True)`; `trainable(obj, False)` is
a barrier freezing the whole subtree; model data (coefficients, sources) stay
frozen; the user of an inverse problem writes the class that declares the
field. Two patterns in the repository:

1. A network behind a post-processing, held by the weak form. No marker is
   needed to put a network in a class (an unmarked `MLP` inside a
   `ScimbaPytree` gives all its weights active):
   `ApproximationSpace({"x": 1}, [(MLP(...), "scalar", None)], post_processing=softplus)`
   held as `self.k` by a user `AbstractWeakForm`, read through
   `self.get_fields()["k"]`
   (`examples/examples_jax/fem/solve/time_dependent/1d_heat_inverse_variable_coefficient.py`,
   `LaplacianReactionWeakFormLearnableCoeff`).
2. A scalar with an explicit marker: `log_k: NDARRAY_TYPE = trainable(True)` in a
   weak form class, with `k = exp(log_k)` so that `k > 0`
   (`examples/examples_jax/dg/time_dependent/1d_heat_inverse_constant_coefficient.py`).
   For PINNs, `ScalarParam` is the same thing as a network variable.

Positivity: `softplus` behind the network (FEM examples) or `exp` of a
log-parameter; a bare scalar moves badly in a projection (root `CLAUDE.md`,
post-processing section).

Skeletons (adapt from the real examples; user API only):

```python
# examples/examples_jax/fem/learnable_approach/inverse_reaction_disk_fem_2d.py
coefficient = ApproximationSpace({"x": DIM}, [(network, "scalar", None)],
                                 post_processing=positive)        # softplus
weak_model = AbstractPhysicalWeakModel(dim=DIM)
weak_model.add_weak_form("main", LaplacianReactionWeakFormLearnableCoeff(
    dim=DIM, c=coefficient, f=f_source))
weak_model.add_boundary_condition("boundary", Dirichlet(u_exact))
scheme = EllipticFEscheme(weak_model, lagrange_space(mesh, ORDER, dof_map=UnstructuredLagrangeDofMap))
space = DGEllipticApproximationSpace(dims={"x": DIM, "dofsl": 1}, list_assemblers=[scheme],
                                     model_type="x_dofsl", newton_kwargs={"solver": LinearSolve(tol=1e-7)})
# loss = data misfit only: the physics is inside the differentiable solve
model.data_residuals["data"] = CollocDataResidual(size=1, model_type="x_dofsl", data=(points, observations))
projector = Projector(model, space, sampler, optimizer="ENG", matrix_regularization=1e-6)
key, projector = projector.project(key, space, N_EPOCHS, n_dl_colloc=len(points))
```

```python
# examples/examples_jax/fem/solve/time_dependent/1d_heat_inverse_variable_coefficient.py
active, _ = auto_partition(scheme)                       # n_theta check
optimizer = optimize_pytree(ScimbaLBfgs, scheme, objective,
                            partition=auto_partition, combine=auto_combine, learning_rate=1.0)
@scimba.jit
def step(scheme, optimizer):
    losses, scheme, optimizer = optimizer.update(scheme, {})
    return losses["total"], scheme, optimizer
```

The second pattern is a pytree-level optimisation (the scheme is the
optimised pytree) with the library's own `optimize_pytree`; the time loop is
inside `objective`. Prefer the `Projector` form when the loss is a data
residual (rule 3 of the user guide README).

Data: generate it on a finer mesh and time step than the inversion (the
heat example uses 80 cells and 400 steps for the data, 20 cells and 100
steps for the inversion) so the inversion does not see its own
discretisation. Add noise explicitly. Evaluate the error on the interval
where the data constrain the unknown (the heat example reports `[0.1, 0.9]`
because `u_x` is small near the Dirichlet ends at late times).

## 5. Full-waveform inversion (Helmholtz)

Code: `scimba_waves_jax.inverse` in
`/Users/franck/Desktop/projets/Gitlab_SciML/scimba-waves-fwi`
(`src/scimba_waves_jax/inverse/NOTES.md` has all measurements; read its
sections "Iterative solves of the survey", "The harder surveys" and
"Where to gain time"). Generic pieces it uses stay in scimba: Helmholtz
weak forms (`HelmholtzWeakForm`, `PerfectlyMatchedLayer`), the shifted-Laplacian
multigrid `shifted_laplacian_solver` / `RelinearisedShiftedLaplacian` /
`RefreshedShiftedLaplacian`
(`src/scimba_jax/linear_approximation/solvers/helmholtz.py`), `Schwarz`
(`.../solvers/schwarz`), `solve_pure_batch`.

Structure:

- A survey is frequencies x sources; each pair is one Helmholtz solve of
  `ScatteredHelmholtz` in a PML box (`PMLBoxDiscretisation`, FEM `"fem"` or DG
  `"dg"`), read at the receivers. The medium is `BoundedSlowness` (a
  bounded perturbation of the background, `log m = chi D tanh(MLP/D)`) behind a
  band-limited Fourier-feature network
  (`band_limited_fourier_network`; feature wavenumbers `K_FEAT_MIN` to
  `2 * 2 pi * f_max` in the camembert).
- `FWIApproximationSpace` holds the medium parameters, solves every pair in
  one batch (`solve_pure_batch`, frequencies as groups, one preconditioner per
  frequency) and carries the warm states `(dofsl_init, adjoint_init)` and the
  preconditioners. `FWIInversion` runs a frequency ladder of stages (one
  `Projector` per stage, `project_persistent_state`), each stage from the
  previous medium.
- `acoustic_inversion(gathers, discretisation, n_cells, solver_options=None,
  preconditioner="csl-mg", preconditioner_options=None, **options)` returns
  an `FWIInversion`; `FWIInversion.run(medium, schedule, key, after_stage=None)`
  runs the ladder (`schedule` is a list of frequency groups, e.g.
  `[[0.5, 0.75, 1.0], [0.5, 0.75, 1.0, 1.5], [0.5, 0.75, 1.0, 1.5, 2.0]]` in
  the camembert). Pass a typed key (`jax.random.key(0)`); a raw
  `PRNGKey` recompiled the second chunk (wrapped by `run` since
  2026-11-27).
- `Gathers.with_absolute_noise(...)`: one noise `sigma` for the band; the
  misfit scale is the band-mean energy (`scale_from="clean"` pins it across
  noise levels). Synthetic data: `synthetic_gathers(discretisation, n_cells,
  medium, frequencies, positions, ...)` (same multigrid solves on a finer
  mesh) or an analytic series (the camembert uses a Bessel series).
- Stopping per stage, blind to the truth: discrepancy principle (misfit at
  `tau = 1 + sqrt(2 / dof)` times the noise floor), trailing gain
  (`conv_tol=3e-3`, `conv_window=25`, `conv_min_iters=50`) or `max_iters=600`.
- Regularisation: smoothed TV (`tv_weight`, `tv_eps`) and L1 (`l1_weight`) on
  `penalty_points` (camembert: `4e-2`, `5e-2`, `1e-3`, 32 x 32 grid).

`FWIInversion` options that matter (defaults in `fwi.py`): `optimizer="SS-BFGS"`,
`optimizer_kwargs` (None: `{"memory_size": lbfgs_memory}` for L-BFGS,
`{"scale_init_precond": True}` for SS-BFGS and SS-Broyden), `lbfgs_memory=20`,
`rebuild_every=1` (steps between preconditioner rebuilds; the CLI scripts pass
5), `check_every=5`, `packet_size=None` (frequencies per batched solve; fewer
bounds the solve memory), `warm_start="previous"` (`"none"`, `"previous"`,
`"last"`, `"extrapolated"`, separately for forward and adjoint through a
dict), `carry_optimizer=True` (a stage resumes the previous stage's optimiser
state; only the last stage keeps its state), `solve_log=SolveLog()` (iterations
and residuals per frequency, source, step; `.save(path)` writes `.npz` and
`.json`).

Solver options (`solver_options` and CLI `--help` of the example scripts,
`cli.py`): `krylov="fgmres:20"`, `tol=1e-6` (absolute), `max_iter=500`; for
`"csl-mg"`: `n_levels=2`, `coarse="lu"` (or `"sparse"`, `"auto"`),
`smoother="line-schwarz"` (or `"jacobi"`), `precision="float32"` (cycle in
float32 under the float64 FGMRES). For `"oras"`: `parts=4`, `overlap=1`,
`combine="restricted"` (or `"multiplicative"`), `coarse_cells` (coarse
space from an N x N mesh of the box; `--oras-coarse`). Preconditioners by name:
`PRECONDITIONERS = ("csl-mg", "oras", "jacobi", "none")`.

### Choice of preconditioner and optimiser, with evidence

All numbers: `scimba-waves-fwi/src/scimba_waves_jax/inverse/NOTES.md`.

| Case | Result | Section of NOTES |
| --- | --- | --- |
| Camembert, FEM Q2 28^2 (6 498 unknowns), 21 shots, 3 stages, 20 % absolute noise, CSL multigrid + carried L-BFGS | 145 steps, 161 s, velocity relative L2 error 2.23 % (homogeneous start 8.11 %; October settings 254 s) | "Iterative solves of the survey" |
| Same, SS-BFGS (default since 2026-11-28) | 85 steps, 171 s, 2.09 %; peak footprint 2.9 GB against 2.7 | "Three more levers" |
| Camembert optimisers, 2026-10-23 (P = 5 537, CPU) | L-BFGS 175 iterations 259 s 2.26 %; SS-BFGS 100 iterations 426 s 2.21 % (1.7 s against 0.9 s per iteration then, before the scaled first step fix); ENG not competitive: 40 to 115 s per step for no better progress than a 0.9 s L-BFGS step | "Optimisers" |
| Layers (case00), FEM Q2 32^2 (8 450 unknowns), 9 frequencies 0.5-3 | carried L-BFGS: 380 steps, 1 070 s, 2.63 %; SS-BFGS: 130 steps, 500 s against 1 069 s, 2.79 % | "The harder surveys", "Three more levers" |
| Faulted, regularised, 13 frequencies | L-BFGS 325 steps, 1 285 s, 4.10 % (original 4.14 %); SS-BFGS 125 steps, 690 s, 4.06 %, 8.3 GB | same |
| CSL multigrid iterations | 4.5-6.5 forward and 5-8.5 adjoint iterations per solve on the layers (at most 11 and 12); a 2-level cycle with a 16^2 Q2 coarse level takes 9 / 8 / 9 / 11 FGMRES(20) iterations at f = 0.5 / 1 / 2 / 3 (cold, 1e-6); 3 levels (coarse 8^2) 9 / 8 / 19 and 500 (saturated) at f = 3 | "The harder surveys" |
| ORAS 4 x 4, overlap 1, one shot of the camembert, cold | f = 0.5: no convergence in 500 (152 with a coarse space from 14^2); f = 1: 146, 26 (coarse 14^2); f = 2: 71, 17. In the inversion: CSL 1.1 s per objective+gradient, one-level ORAS 15.9 s, ORAS with coarse 14^2 about 10 s per step against 1 s | "Preconditioners by name" |
| ORAS at high frequency on the layers, coarse 16^2 | 12 iterations (0.21 s) at f = 3 against 9-11 for CSL; 219 (3.5 s) at f = 0.5 | "The harder surveys" |
| Plain FGMRES(20), no preconditioner, PML Helmholtz | stagnates: 2000 iterations, residual 0.05 on 8^2 | "Preconditioners by name" |
| ORAS transmission sign | `complex_robin(0, +k)` does not converge (500 iterations, residual 0.04-0.16); the library uses `complex_robin(0, -1)` scaled by `k = omega / c0` | same |

Reading: the shifted-Laplacian multigrid (`csl-mg`) is the default because
the frequencies of a survey are one batch with one preconditioner and the low
frequencies decide; ORAS with a coarse space is faster only when every
frequency is high. SS-BFGS is the default optimiser since the scaled first
step (`scale_init_precond=True`) removed the line-search evaluations that
hit the 500-iteration Krylov cap (`SS-BFGS` first chunk 32-62 s per
evaluation before, against 1.5-3 s). Without the carried optimiser state the
first trial of the last stage climbed to 176 iterations at f = 3 (11 with
it).

Other measured facts from the same notes: warm starts
(`"previous"`, `"extrapolated"`, `"last"`) do not move the iterations per
solve (7.0 / 6.1 / 5.9 forward at stage 0) and change the seconds only by
trajectory differences (161 / 149 / 155 s); `rebuild_every` trades a
rebuild (0.25-0.43 s) against iterations; absolute Krylov tolerance 1e-6 is
about `1e-3 ||F(0)||` on the camembert (1e-8 gives the same trajectory to 4
or 5 digits, 29 % fewer seconds at 1e-6; 1e-5 drifts); the fixed part of an
evaluation is small (0.03 s forward, 0.06 s adjoint) and a Krylov iteration
of the batch costs 35 ms (stage 0) to 60 ms (stage 2), i.e. 0.56 ms per solve
and iteration.

Memory: the faulted survey (13 frequencies x 21 shots) peaked near 12 to
13 GB until the projector's `Evaluator` stopped holding the space it was
built on (scimba commit `c34fda1ce`, `numerical_solvers/notes/projectors.md`);
use `packet_size` and `source_chunk` of `synthetic_gathers` to bound the
solve memory.

Examples: `scimba-waves-fwi/inverse/fwi_camembert.py` (`--help` lists solver
options; `python fwi_camembert.py --no-plots --log run` is the 161 s
reference; `--preconditioner oras --parts 4 --oras-coarse 14`),
`inverse/fwi_layers.py` (env `FWI_MEDIUM`, `FWI_CASE`, `FWI_DISCRETISATION`,
reference data cached in `inverse/fwi_layers_data/`).

## 6. PINN inverse problems

`examples/examples_jax/pinns/inverse_problems/helmholtz_inverse_nu.py` (README
in the same folder): `-Delta u + nu u = f` on `(0,1)^2`, `u = sin(2 pi x)
sin(2 pi y)`, `nu_true = 2`. `nu` is a `ScalarParam` (init 1) as a second
variable of the `ApproximationSpace` next to an MLP [20, 20, 20]; the
`Projector` (ENG) optimises both. Loss: PDE residual (weight 1, 2000
points), Dirichlet residual (weight 10, 500 points), `CollocDataResidual`
(weight 50, 300 observations), 200 epochs. No result is recorded in the
README. The same pattern for the FEM / DG route is section 4.

## 7. Optimisers and the Gram

- `Projector(optimizer="ENG")` is the default. Natural gradient needs data
  rows `d u(x_r) / d theta`: for FEM / DG spaces the generic chain
  materialises `d dofs / d theta`; `FWIApproximationSpace.residual_jacobians`
  overrides it with adjoint rows. ENG on the FWI camembert (stage 0, 2 646
  data rows): 31 s to build rows, 65 to 115 s per step, penalty rows
  removed from the Gram diverge (28.9 then 9.97, 90 % velocity error)
  (`inverse/NOTES.md`, "Optimisers"). For problems with few data rows and a
  small network (`inverse_reaction`, 337 weights) ENG is the default and works:
  100 epochs.
- Quasi-Newton (`"L-BFGS"`, `"SS-BFGS"`): robust when the forward solve has a
  noisy or expensive Gram (FWI); SS-BFGS stores a dense `P x P` inverse
  Hessian (234 MB at P = 5 537, float64). `scale_init_precond=True` gives a
  first step of length at most 1, as L-BFGS.
- Comparing two cases with two different optimisers loses days (root
  `CLAUDE.md`); fix the optimiser when comparing discretisations.

## 8. Known traps

- **Mesh nodes must not be trainable.** A mesh is not a learnable object; its
  `mapping` is. A parameter that is a node is an accident. Seen: the
  inverse reaction on the disk had 1 578 active reals for a 337-weight
  network, the optimiser deformed the mesh to pass through the
  observations: data loss 1e-7, `c` unchanged, network size without effect
  (`benchmarks/benchmarks_jax/inverse_reaction/benchmark_utils/inverse_reaction.py`,
  history). A wrong coefficient next to a tiny loss looks like
  ill-posedness; the parameter count told them apart. Freeze by rule
  ("everything is data except what the user declared learned"), never by a
  list of fields.
- **`n_theta` check.** Acceptance criterion: `n_theta == sum of declared
  trainable leaves`, exactly. Compute `n_trainable(tree)` or
  `auto_partition(scheme)` before the run and compare with the network weight
  count (examples print `active parameters: N (the network has M)`; the
  benchmark rows carry `n_theta` and `n_declared`; test
  `test_grad_through_the_fem_time_loop_with_a_learned_field` asserts it).
  A frozen array among the active leaves costs `O(P^3)` in the Gram and
  gives a kernel direction (Cholesky `nan`).
- **Shared active leaf.** The same active object used by several patches or
  layers is refused (a shared leaf is not shared under `jit`); frozen
  shared leaves are fine. Use `jnp.array`, not `jnp.asarray`, to make an
  independent copy.
- **Read the container model, not a patch copy:** `scheme.pde`, not
  `scheme.schemes[i].pde`, after training a multi-patch container (the patch
  copy is frozen at build time and reports the initial coefficient).
- **Identifiability.** Choose manufactured data so that the unknown is
  determined: with `-Delta u + c u = f`, `c = (f + Delta u) / u` pointwise, so
  `u` must not vanish (the benchmark uses `u = 2 - r^2`, not `1 - r^2`), and
  the reaction term must be audible (`A = 10` in `c = A r (1 - r)`; `A = 1`
  gave a constant 0.8 and error 3.2 against 0.35 for the best constant).
- **Dirichlet DG / FEM asymmetry** with an operator `Op` in the weak form:
  DG imposes `g` on `Op(u_h)`, FEM imposes on the dofs (needs `Op^-1 g`).
- **No damping in Newton:** the Galerkin solve is a Newton without line
  search; a nonlinear stage needs a starting point that solves.
- Closure over a traced value in the model: section 3.
- Keys: use `scimba.random.key` / `jax.random.key`, typed keys, for
  projector-based loops (raw `PRNGKey` changed the carried leaf type and
  recompiled the second chunk in FWI).
- Time-dependent inverse: observe on a time grid inside the objective and
  use the same `dofsl_init` outside the objective (the initial projection does
  not depend on the unknown, project it once).

## 9. Performance options

| Switch | Effect | Evidence |
| --- | --- | --- |
| `DiscreteTimeAdjoint()` on a time scheme | memory: states only, warm stage adjoints; never slower measured | `time_discrete/NOTES.md` (0.041 s autodiff, 0.034 s discrete, 200 cells x 100 steps) |
| `linearization="blocks"` (default) vs `"jvp"` | blocks store the linearisation (more memory, faster adjoints); jvp on explicit request for memory | `TimeDiscreteFEscheme` docstring (`linearization`: `"blocks"` default or `"jvp"`) |
| `solve_pure_batch` / `grouped=True` | one pullback through `shared` for all items; preconditioner stacked per group | `galerkin.py` docstring |
| `adjoint_init`, warm starts | adjoint iterations start from the previous one; exact fixed point re-evaluated does 0 iterations | `inverse/NOTES.md` |
| absolute `tol` of the forward and adjoint Krylov | looser is faster; on the camembert 1e-6 (about `1e-3 ||F(0)||`) follows the 1e-8 trajectory to 4-5 digits with 29 % fewer seconds, 1e-5 starts to drift | comment in `scimba-waves-fwi/src/scimba_waves_jax/inverse/cli.py` |
| `precision="float32"` cycle under float64 Krylov | about 30 % faster on the camembert, iterates identical to six digits | `fwi_camembert.py` comments |
| `carry_optimizer=True` | 254 s to 161 s on the camembert | `inverse/NOTES.md` |
| `packet_size`, `source_chunk` | bound memory of the batched solves | `inverse/NOTES.md` |
| `jax.config.update("jax_enable_x64", True)` | every inverse example sets it | examples |

## 10. Closest examples, benchmarks, tests

| Path | What |
| --- | --- |
| `examples/examples_jax/dg/time_dependent/1d_heat_inverse_constant_coefficient.py` | constant `k = exp(log_k)`, DG Crank-Nicolson; `k = 1.19915` (relative error 7.1e-4) in three L-BFGS steps from 0.5, misfit at the noise floor 5.10e-6 against 5.26e-6, 8 steps in 5.2 s (docstring, measured 2026-10-23) |
| `examples/examples_jax/fem/solve/time_dependent/1d_heat_inverse_variable_coefficient.py` | `k(x)` as `softplus(MLP)`, FEM implicit Euler, 321 weights; relative L2 error of `k` 0.52 to 0.057 in 150 L-BFGS steps and 0.041 in 400 (9.5 s); the gradient through 100 steps equals a central difference to 8 digits (docstring, 2026-10-23) |
| `examples/examples_jax/fem/learnable_approach/inverse_reaction_disk_fem_2d.py` | `c(x)` on the disk, Q2 FEM O-grid, `Projector` ENG |
| `examples/examples_jax/dg/learnable_approach/dgelliptic_inverse_reaction_coeff.py` | 1D DG; data loss 6.24e-10 after 100 epochs, RMS 8.5e-4 on `u`, 5.5e-2 on `c`, about 9 s (docstring, 2026-09-25) |
| `benchmarks/benchmarks_jax/inverse_reaction/` | benchopt: four discretisations (`dg_unstructured`, `fem_unstructured`, `dg_block`, `fem_block`), 100 ENG epochs, `c` MLP [16, 16] 337 weights, 200 observations, best constant 0.349. Recorded: DG unstructured error on `c` 2.39e-2 (7.08e-1 before), `n_theta = n_declared = 337`, 16 s; after the partition fix at `BLOCK_N = 4`: err(c) 4.70e-2 DG unstructured, 4.53e-2 FEM unstructured, 3.06e-2 DG block, 3.79e-2 FEM block (ms per epoch 146 / 51 / 654 / 262); `make run_test` is the short check |
| `examples/examples_jax/pinns/inverse_problems/helmholtz_inverse_nu.py` | PINN with `ScalarParam` |
| `tests/test_jax/linear_approximation/test_time_discrete_inverse.py` | gradient through FEM, explicit DG, implicit DG loops; with MG preconditioner |
| `benchmarks/slow_tests/test_jax/linear_approximation/time_discrete_inverse.py` | `DiscreteTimeAdjoint` against autodiff, learned geometry |
| `scimba-waves-fwi/inverse/fwi_camembert.py`, `fwi_layers.py`, `tests/inverse/` | FWI |

## 11. Deeper reading

`src/scimba_jax/time_discrete/NOTES.md` ("Differentiating the time loop"),
`src/scimba_jax/linear_approximation/solvers/notes/krylov_and_preconditioners.md`
(Helmholtz, CSL, what each solve did through the warm-start channel),
`src/scimba_jax/linear_approximation/solvers/notes/nonlinear_solvers.md`
(adjoints, `rtol`), `src/scimba_jax/linear_approximation/solvers/schwarz/notes/oras_neumann_robin.md`,
`src/scimba_jax/nonlinear_approximation/numerical_solvers/notes/projectors.md`
(`project_persistent_state`, evaluator), `src/scimba_jax/linear_approximation/solvers/doc_math/02_krylov_and_adjoints.html`,
`src/scimba_jax/time_discrete/doc_math/03_time_adjoint.html`,
`scimba-waves-fwi/src/scimba_waves_jax/inverse/NOTES.md`.

## 12. Decisions, lessons and open questions (dated)

Details and numbers in `methods/logs/inverse.md`. Decisions are Franck's unless marked.

Decisions
- 2026-10-23, FWI optimisers: keep L-BFGS, SS-BFGS and ENG selectable, L-BFGS the choice for larger cases (SS-BFGS the default since 2026-11-28); ENG with the receiver-adjoint Jacobian costs 40-115 s per step and progresses worse than L-BFGS.
- 2026-11-27, FWI solver: keep the iterative solver; sparse LU only for the MG coarse level; ORAS as a named option; 3D camembert after the harder 2D cases.

Lessons
- Carrying the L-BFGS memory across stages (`ScimbaLBfgs.restarted`) was the main camembert win (stage 2: 128 -> 53 s); warm starts did not change iteration counts; sparse coarse only 1682 unknowns (no gain).
- FWI memory: the shots vmap broadcast the smoother line inverses per shot; a custom_vmap einsum cut the temp 9.1 -> 2.3 GB; DG face Jacobians are chunked by `BLOCK_BYTES`; a line-banded smoother plus `RefreshedShiftedLaplacian` removed the cubic dense inverses (DG P3 48^2 one-frequency solve > 12 GB -> 5.5 GB).
- Reverse mode through implicit DG stages needed `GalerkinStage`; never rebuild the scheme per objective call.

Open questions
- A per-band preconditioner (CSL at low frequency, ORAS at high) is an idea only.
- `ParametricProblem.solve_batch`: `nonlocal_face_data` still numpy (`LaplaceCircleFarField`); adjoint iteration count not exposed; an MG frozen at the initial coefficient may precondition worse as it moves (not verified).
