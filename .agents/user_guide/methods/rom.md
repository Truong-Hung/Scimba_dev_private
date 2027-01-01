# Method: reduced-order models (ROM) on top of FEM / DG schemes

All paths are relative to the repository root. Code: `src/scimba_jax/rom/`. Design notes: `src/scimba_jax/rom/NOTES.md` (index) and `src/scimba_jax/rom/notes/*.md` (one file per phase). Math: `src/scimba_jax/rom/doc_math/*.html` (index.html, 12 pages). Concept map: `doc_dev/map_rom.html`.

## 1. What it is, when to use it

A ROM approximates the solution of a parametric FEM/DG problem `mu -> u(mu)` in a low-dimensional space: offline, solve the full-order model (FOM) for training parameters, build a basis (POD or greedy), precompute reduced operators; online, solve an `r x r` problem per new `mu`. The online cost does not depend on the mesh size (only on `r` and on the number of sampled entities of the hyper-reduction).

Use it when many parameter queries are needed on a problem a FEM/DG scheme already solves (parameter sweeps, inverse problems, control, uncertainty). Do not use it for a single solve, for solutions whose parameter set has slowly decaying Kolmogorov width (advection-dominated transport with moving fronts: the linear basis needs many modes; see section 3 for manifolds), or when no scheme exists yet (write the scheme first).

Scope (from `src/scimba_jax/rom/NOTES.md`): JAX only. Stationary problems (`LinearROM`, `NonlinearROM`) and time-dependent problems (`TimeProblem`, `ReducedModel`, `ReducedTimeScheme`).

## 2. Key objects and files

| concept | class / function | file |
|---|---|---|
| parametric FOM: `build(shared, mu) -> scheme` + FOM solver | `ParametricProblem(build, shared=, solver=, matrix_free=True)`; `.snapshots(mus)`, `.solve_batch(mus)` | `src/scimba_jax/rom/problem.py` |
| snapshot container | `Snapshots`, `snapshots(...)` | `src/scimba_jax/rom/snapshots.py` |
| inner products X | `InnerProduct` (`"l2"` consistent mass default, `"lumped"`, `"identity"`, `InnerProduct.energy`) | `src/scimba_jax/rom/inner_product.py` |
| basis builders | `POD`, `StrongGreedy`, `WeakGreedy` | `src/scimba_jax/rom/basis.py` |
| basis objects | `ReducedBasis`, `StructuredReducedBasis` (one block per space) | `src/scimba_jax/rom/basis.py` |
| DEIM collateral basis | `CollateralBasis`, `CollateralReducedBasis` | `src/scimba_jax/rom/hyperreduction/collateral.py` |
| linear ROM (affine in `mu` or interpolated) | `LinearROM.build(problem, basis, mus, ...)`, `.solve_batch(mus)`, `.field(a, mus)` | `src/scimba_jax/rom/linear.py` |
| nonlinear ROM | `NonlinearROM.build(problem, basis, mus, snapshots=, ...)`, `.solve_batch(mus, return_report=)` | `src/scimba_jax/rom/nonlinear.py` |
| structure detection (affine? linear?) | `detect`, `ProblemStructure` | `src/scimba_jax/rom/detect.py` |
| supremizers (Stokes inf-sup) | `supremizers`, `enrich`, `supremizer_enrichment`, `inf_sup_constant` | `src/scimba_jax/rom/supremizer.py` |
| hyper-reduction | `OperatorEIM`, `EmpiricalQuadrature` (ECSW), `ResidualDEIM`, `NonlinearTermDEIM`, `CollocatedResidual`, `LearnedCoefficients`, `LearnedQuadrature` | `src/scimba_jax/rom/hyperreduction/` (exported by `scimba_jax.rom.hyperreduction`) |
| point selectors (DEIM family) | `DEIMPoints`, `QDEIMPoints`, `SOPTPoints`, `GivenPoints`, `GappyPOD` | `src/scimba_jax/rom/hyperreduction/points.py` |
| LSPG residual metric | `PreconditionedMetric`, `residual_metric=` | `src/scimba_jax/rom/residual_metric.py` |
| time problem, time snapshots | `TimeProblem(build, initial_state, space)`, `TimeSnapshots.compute(problem, mus, t0, dt, steps, flow=)` | `src/scimba_jax/rom/time_snapshots.py` |
| time bases | `TimePOD`, `NestedPOD`, `PODGreedy`, `DMD`, `ParametricDMD`, `SymplecticPOD` | `src/scimba_jax/rom/time_bases.py`, `src/scimba_jax/rom/symplectic.py` |
| time reduced model | `ReducedModel.build(problem, basis, snapshots, structure=, projection=, hyper_reduction=, time_stride=, manifold=)`; `.flow(FlowCls, dt)`, `.trajectories(...)`, `.decode_states(...)` | `src/scimba_jax/rom/dynamics.py` |
| reduced implicit time step (Galerkin / LSPG, BDF2) | `ReducedTimeScheme(rom, dt, projection, n_iter, scheme, closure)` | `src/scimba_jax/rom/time_scheme.py` |
| structured time models | `ReducedEnergy`, `ReducedGradientFlowSpace`, `ReducedHamiltonianSpace`, `ReducedNonCanonicalSpace` | `src/scimba_jax/rom/time_structures.py` |
| nonlinear trial manifolds (autoencoders, closures) | `FeatureManifold(phi, modes=None, ...)`, `LinearManifold`, `PODClosureManifold`, `CenteredManifold`, `SampledManifold`, `ConvDecoder`/`ConvEncoder`, `GraphDecoder`/`GraphEncoder`, `FullDecode` | `src/scimba_jax/rom/manifold/` |
| training of coders (Projector) | `CoderSpace`, `coder_data`, `coder_projector` | `src/scimba_jax/rom/training.py` |
| learned reduced dynamics | `LearnedReducedField`, `LearnedClosure`, `LearnedReducedFlow`, `LearnedReducedModel`, `LearnedROMSpace`, `project_learned` | `src/scimba_jax/rom/learned_dynamics.py` |
| ROM of a physics-informed neural operator | `ReducedPhysicNO` | `src/scimba_jax/rom/physic_no.py` |

## 3. Spaces, bases, elements

- The ROM reads the FE/DG space of the scheme (`space=` of the basis builder). Any space the schemes support works as the structure is read from the variables: scalar Lagrange (Q1, Q2 in the examples), vector Lagrange (elasticity), mixed spaces (Stokes Taylor-Hood Q2/Q1), DG P1 (advection-diffusion). Evidence: the example table in `examples/examples_jax/rom/README.md`.
- Basis structure (`structure=` of every builder): `"auto"` follows the spaces (one block per space; a vector space with k components shares ONE scalar basis between components, `u_c = Phi a_c`), `"monolithic"` gives one block of vector modes (one per space as a tuple). Per-block `r`, `tol` and `inner_product` are allowed (`r=(6, 6)` in `examples/examples_jax/rom/stokes_supremizers.py`). Measured in `src/scimba_jax/rom/notes/basis_greedy_and_solve.md` (elasticity Q1 4x4, E and nu): at equal number of reduced unknowns the monolithic basis is better, 2 unknowns 3.3e-01 shared against 7.6e-04 monolithic, 12 unknowns 4.8e-05 against 1.4e-08; the shared basis keeps the component structure and costs k times less training. The same note lists Nedelec (curl-curl) and Stokes cases, so H(curl) spaces are covered.
- Inner product: the default is the consistent L2 mass of the space; an energy product (`InnerProduct.energy`) goes with `structure="monolithic"` on that space (notes, Bases section).
- Masked bases (structure following, traced rank): give `tol=` with `r_max=` (POD, StrongGreedy, WeakGreedy; refused on `CollateralBasis`). The rank is computed inside the build (works under `jit` and `vmap`, one rank per batch member), the modes beyond it are zero and the basis carries `mask` (`ReducedBasis.reduced_mask()`). Reduced solves put the identity on masked unknowns (`apply_mask` in `src/scimba_jax/rom/linear.py`). Use it for a batch of bases of different ranks without recompiling. Test: `tests/test_jax/rom/test_masked_basis.py`.
- Lifting: snapshots are homogeneous (Dirichlet data lifted by `snapshots.py`); `rom.field(...)` adds the lifting back.
- Supremizers for Stokes: `POD(r=(6, 6), space=list(spaces)).build(S)` then `supremizer_enrichment(problem, basis, train_mus[:1], inner_product=energy)` (`examples/examples_jax/rom/stokes_supremizers.py`; `B` does not depend on `mu` for Stokes, so one parameter suffices). `inf_sup_constant(...)` checks the pair; validation script `examples/examples_jax/rom/validation/stokes_supremizers.py`.
- Time bases: `TimePOD` pools every `(mu, t)` state (same arguments as `POD`); `SymplecticPOD(r=...)` gives `2r` columns for a `(q, p)` system (`method="cotangent_lift"` default or `"complex_svd"`).
- Nonlinear manifolds (autoencoders): everything is `decode(z) = B phi(z)` (`FeatureManifold`): `B` fixed POD modes, `phi` a feature map or any scimba network; `modes=None` means `B = Id` (full autoencoder; hyper-reduction then goes through `decode_at`, an `O(N)` decode when the network cannot evaluate rows). Writing rule from the class docstring: put in `B` everything linear and fixed at the end of the decoder, keep `phi` small. Closure manifold `u = Psi_r a + Psi_s g(a)`: `PODClosureManifold`. Convolutional and graph coders: `ConvDecoder`, `GraphDecoder` (notes `manifolds_m3.md`). Pass them as `manifold=` to `NonlinearROM.build` and `ReducedModel.build`.

## 4. Meshes and geometries

The ROM is mesh-agnostic: it works on whatever the scheme works on. The examples use structured Cartesian meshes (`cartesian_mesh`) with `build_hierarchy_structured` for the FOM multigrid. There is a test on unstructured problems (`tests/test_jax/rom/test_problem_unstructured.py`). `ConvDecoder` / `ConvEncoder` require a node grid (`GridStateField` adapter); graph coders use nodal graphs with multigrid transfers as pooling (`manifold/graph_autoencoder.py`).

## 5. Physical models and how to write a new one

The FOM is any scheme returned by a user function `build(shared, mu)`; the physics is written as in the FEM guide (weak forms in `scimba_jax.physical_models`). Rules from `src/scimba_jax/rom/problem.py`:

- `build` must be a stable module-level function (it is static in every compiled program of the problem).
- `mu` must be a leaf of the scheme it returns (a `jnp` value or `dynamic()` field), never a value captured by a closure. Otherwise each `mu` recompiles.
- Examples of models: thermal block with 3x3 conductivities (`examples/examples_jax/rom/thermal_block.py`), elasticity `(E, nu)`, DG advection-diffusion with velocity angle and speed, non-affine reaction `1/|x - mu|`, nonlinear diffusion `-div((1 + mu_0 u^2) grad u) = f` using `nl_diffusion_advection_reaction_weak_form`, Burgers, Allen-Cahn, nonlinear wave.
- `detect(problem, mus)` finds out whether the problem is linear in `u` and affine in `mu` (`ProblemStructure`); `LinearROM` calls it for you.

## 6. Solvers

- FOM (offline snapshots and reference): `LinearKrylov(tol=..., preconditioner=per_solve(MG(hierarchy, setup=False)))` for linear problems (CG for symmetric positive definite, BiCGStab for DG advection-diffusion, MINRES for Stokes saddle point); `NewtonKrylov(...)` for nonlinear (`examples/examples_jax/rom/nonlinear_diffusion.py`). Always preconditioned (repo rule). The solver preconditioner is set up per `mu` inside the batched program (`per_solve`).
- Online reduced solve: `LinearROM.solve_batch(mus)` solves the dense `r x r` system. `NonlinearROM.solve_batch(mus, return_report=True)` runs a reduced Newton (class `ReducedGaussNewton` for LSPG) on the sampled entities, `n_iterates=3` training iterates by default in `build`.
- Projection: `projection="galerkin"` (default) or `"lspg"`. LSPG is the choice for DG advection-dominated cases (`examples/examples_jax/rom/dg_advection_diffusion.py`: LSPG error 2.44e-02 in the README table). LSPG hyper-reduced needs `ResidualDEIM` (or `CollocatedResidual`) for nonlinear problems; the residual norm can be measured in `residual_metric=` (an `InnerProduct`, or `PreconditionedMetric` with `Y = P^T P`).
- Time: `rom.flow(ImplicitEulerFlow, dt, newton_iter=n)` and `rom.trajectories(flow, mus, t0, dt, n)`, or `ReducedTimeScheme(rom, dt, "galerkin" | "lspg", n_iter, scheme="implicit_euler" | "bdf2")`. No integrator is written in a script; the same flow is used for the FOM (`TimeSnapshots.compute(..., flow=ImplicitEulerFlow)`) and the ROM, otherwise the gap mixes time scheme and reduction (7e-4 on Burgers, `notes/time_roms_t1.md`).
- `structure=` of `ReducedModel.build`: `"generic"`, `"semilinear"`, `"gradient_flow"`, `"hamiltonian"`, `"noncanonical"` (`STRUCTURES` in `src/scimba_jax/rom/dynamics.py`). Gradient flow keeps energy decrease; Hamiltonian with `SymplecticPOD` and Verlet keeps bounded energy drift.

## 7. Hyper-reduction choice (replaces the preconditioner table)

Input `hyper_reduction=` of `.build`. Defaults and signatures (checked in code):

| problem | use | signature / default | note |
|---|---|---|---|
| linear, affine in `mu` | `None` (exact affine decomposition) | `LinearROM.build(hyper_reduction=...)` default is `"auto"`: exact when affine, `OperatorEIM()` otherwise | `None` is refused with `ValueError` when `detect` does not find the problem affine |
| linear, non-affine in `mu` | `OperatorEIM(m=None, tol=1e-14, exact=False)` | `m` = number of terms | `examples/examples_jax/rom/nonaffine_reaction_eim.py` |
| any, cheaper online | `EmpiricalQuadrature(n_entities=None, tol=1e-10, full=False, max_iter=None, max_fit_bytes=2e9)` (ECSW) | nonnegative weights on cells and faces fitted by NNLS | default for `NonlinearROM` (`hyper_reduction=None` or `"ecsw"`) |
| nonlinear, Galerkin | `NonlinearTermDEIM(m, tol=1e-10, method="deim", n_points=None, snapshots="solutions", linear=None)` | string `"deim"` selects it for Galerkin | recommended DEIM default (notes): no spurious root seen, no `m >= n` requirement |
| nonlinear, LSPG | `ResidualDEIM(m=None, tol=1e-10, method="deim" or "qdeim", n_points=None, oversampling=None, points=None)` | string `"deim"` selects `ResidualDEIM(oversampling=2.0)` for LSPG | `m >= n` enforced |
| LSPG on few rows | `CollocatedResidual` with a point selector | `src/scimba_jax/rom/hyperreduction/collocation.py` | notes `hyperreduction_autoencoders.md` |
| learned weights | `LearnedCoefficients`, `LearnedQuadrature` | `hyperreduction/learned.py` | |
| manifold, no hyper-reduction | `"none"` (`FullDecode`) | online cost `O(N)`, stated in the report | |

Evidence for DEIM sizing (`src/scimba_jax/rom/notes/nonlinear_rom.md`, validation case, r = n = 8): ResidualDEIM plain with m = 2n had spurious roots (2 to 8 of 20 parameters stuck at 30 Newton iterations); m = 3n converged everywhere in 6 iterations; oversampling `n_points = 2m` removed the spurious roots at m = n and m = 2n. `examples/examples_jax/rom/nonlinear_diffusion.py` takes `ResidualDEIM(m=24)` for r = 8 (comment in the script: with 2r the Galerkin DEIM system has spurious roots for some parameters).

## 8. Optimisers (learned parts)

Every network (autoencoder, closure, learned propagator, learned hyper-reduction) is trained by the `Projector`, never by a hand loop. ENG is the default (`notes/training_l.md`). Entry points: `coder_projector(...)` + `coder_data(key=, n_draws=)` for autoencoders (`src/scimba_jax/rom/training.py`), `project_learned(...)` for learned dynamics (`src/scimba_jax/rom/learned_dynamics.py`), `projector_fit` for learned hyper-reduction. Losses for coders: `"reconstruction"`, `"decoder"`, `"kl"` (VAE). Losses for learned dynamics: latent, decoded, physics, derivative. A new noise draw is new data of the same size (0 compilation) but needs a new `Projector` (notes). Example: `examples/examples_jax/rom/burgers_trained_autoencoder.py`.

## 9. Performance

Cost structure:

- Offline: FOM solves of the training set (one batched program via `problem.snapshots(mus)`), basis (POD of an `N x Ns` matrix), hyper-reduction fits (EIM greedy, ECSW NNLS with `max_fit_bytes=2e9` memory bound, DEIM LU), reduced operator assembly (`LinearROM.build` is eager and needs no FOM solve).
- Online: independent of the mesh size. The online model is a light `_OnlineModel` pytree so no array of size `N` is flattened per call.

Switches that matter:

- `r` or `tol`: the main accuracy knob. `tol` alone is eager (the rank is a static shape); `tol` + `r_max` is traced (jit/vmap friendly, masked).
- `POD(method="auto" | "svd" | "snapshots")`: `"auto"` takes the SVD for a diagonal inner product (lumped or identity) and the method of snapshots otherwise.
- `n_entities` (ECSW), `m` (EIM, DEIM), `oversampling` / `n_points` (DEIM): size of the sampled set. Online cost grows with the number of sampled cells.
- `time_stride` of `ReducedModel.build`: fits the hyper-reduction on every k-th stored time.
- `proxy_rank=16` of `NonlinearROM.build` and `ReducedModel.build`: rank of the proxy used to fit a hyper-reduction on a manifold.
- `n_iter` of `ReducedTimeScheme`: Newton or Gauss-Newton iterations per step (default 1).
- `without_fom_preconditioner()` of `ParametricProblem`: drops the FOM multigrid arrays for programs that never solve the FOM; measured 0.36 to 1.36 ms per online batch saved on the thermal block (`src/scimba_jax/rom/problem.py` docstring).
- Batch everything: `solve_batch` over parameters is one compiled program; new parameter values, `dt`, `t0` or new ECSW weights do not recompile (validation scripts count compilations: `examples/examples_jax/rom/validation/heat_time_pod.py`).

Documented numbers (README of the examples, CPU, two threads, wall time incl. compilation):

| example | accuracy | online |
|---|---|---|
| `thermal_block.py` (Q2, 1681 DOFs, r=16) | max rel L2 error 1.09e-01 (9 conductivities with contrast up to 100) | 20 solves: FOM 41.0 ms, ROM 0.37 ms |
| `elasticity.py` (882 DOFs) | 1.24e-03 | |
| `stokes_supremizers.py` (1953 DOFs) | velocity 6.15e-04, pressure 2.32e-04 | |
| `dg_advection_diffusion.py` (1600 DOFs, LSPG) | 2.44e-02 | |
| `nonaffine_reaction_eim.py` (441 DOFs) | 6.75e-04 | |
| `nonlinear_diffusion.py` (441 DOFs, r=8) | ECSW 48 cells 1.37e-03, DEIM 86 cells 8.57e-04 | 20 solves: FOM 66.72 ms, ECSW 2.14 ms, DEIM 2.78 ms |

Source for all rows: `examples/examples_jax/rom/README.md`.

## 10. Traps

- `build` capturing `mu` in a closure: each value recompiles and the batched solve is wrong. Make `mu` a pytree leaf of the scheme (`src/scimba_jax/rom/problem.py`).
- `LinearROM` on a problem nonlinear in `u` raises `NotImplementedError`; use `NonlinearROM`. A nonlinear manifold with `LinearROM` raises `ValueError`; use `NonlinearROM.build(..., manifold=...)`.
- More modes asked than the numerical rank of the snapshots: `LinearROM.build` refuses a basis with zero modes (`ValueError`).
- `ResidualDEIM` needs `m >= n` (Galerkin map has rank at most `m`: with m = 4, n = 6 relative errors 1e5) and `m` at most the rank of the residual snapshots. m close to n gives spurious roots; use `n_points` oversampling or `NonlinearTermDEIM` (notes `nonlinear_rom.md`).
- Residual DEIM snapshots must be training states (projected snapshots plus unreduced Newton iterates), because the residual vanishes at FOM solutions (`nonlinear_rom.md`). Pass `snapshots=S` to `NonlinearROM.build` to avoid re-solving the FOM.
- Time models: compare FOM and ROM with the same flow; a FOM stepped by RK4 and a ROM stepped by implicit Euler differ by 7e-4 on Burgers from the scheme alone (`notes/time_roms_t1.md`).
- Time snapshots store `states` of shape `(B, T, N)`; `POD._snapshot_values` reads `(N, Ns)`: use `TimePOD` for time data (`notes/time_roms_t1.md`).
- Rank-one stationary solutions: heat with source `s g(x)` and diffusivity `kappa` gives `(s/kappa) u_0`, so a stationary `LinearROM` test needs r = 1.
- Parametric DMD error is the interpolation of `log(A_j)/dt` in `mu`, amplified by `1/dt` for fast nearly singular modes (`notes/time_roms_t1.md`).
- Plain POD + RK4 on a Hamiltonian system drifts: energy drift 4.33e-03 / 1.11e-02 (first/last quarter) against 1.44e-03 / 1.65e-03 for symplectic + Verlet (`examples/examples_jax/rom/README.md`, `wave_symplectic.py`). Use `SymplecticPOD`.
- Dirichlet data: snapshots are homogeneous (lifting); compare with `rom.field(...).dofs()`, which adds the lifting.
- Learned parts: a network used twice in the model pytree creates duplicate parameters (notes `manifolds_m2.md`, "Traps met"). Hyper-reduction on a manifold with `B = Id` and a network that cannot evaluate rows falls back to the full decode (`O(N)` online).
- Online cost of a new sampled set on a manifold: one compilation per new sample (HR2, "Not done" in `notes/hyperreduction_autoencoders.md`).
- The LSPG floor at r = 9 on Burgers is the residual DEIM, not the basis (README).
- Error on the whole pipeline: the benchmark reports error against the projection of the FOM on the basis (best possible) for linear ROMs and the distance to the unreduced Galerkin ROM for hyper-reductions (`benchmarks/benchmarks_jax/rom_convergence/objective.py`). Report both when writing a study.

## 11. Closest examples, benchmarks, tests

Examples (`examples/examples_jax/rom/`, README gives the five-step workflow):

- `thermal_block.py`: minimal linear ROM, MG-preconditioned FOM. Start here for any elliptic parametric problem.
- `elasticity.py`: vector FEM, shared versus monolithic basis.
- `stokes_supremizers.py`: saddle point, MINRES + block-diagonal preconditioner, supremizers.
- `dg_advection_diffusion.py`: DG, BiCGStab with DG multigrid, LSPG.
- `nonaffine_reaction_eim.py`: operator EIM.
- `nonlinear_diffusion.py`: `NonlinearROM`, ECSW against residual DEIM.
- `heat_time_pod.py`: `TimePOD`, `PODGreedy`, `NestedPOD`; `allen_cahn_gradient_flow.py`: gradient flow structure; `wave_symplectic.py`: symplectic; `burgers_reduced_time_scheme.py`: `ReducedTimeScheme`, LSPG against Galerkin.
- `burgers_trained_autoencoder.py`, `burgers_cnn_autoencoder_rom.py`, `burgers_learned_closure.py`, `tp_closure_preconditioned_residual.py`: manifolds, learned closure, residual metric.
- `validation/*.py`: finer sweeps with PASS / FAIL lines (e.g. `validation/nonlinear_diffusion.py`, `validation/1d_diffusion_advection_prom.py`).

Benchmark: `benchmarks/benchmarks_jax/rom_convergence/` (benchopt; `make run`, `make run_test`). Solvers `LinearROM` (rank in 1, 2, 4, 8, projection galerkin or lspg) and `NonlinearROM` (ECSW or DEIM, rank, `n_entities`); datasets `fem` (Q1 diffusion-reaction), `dg` (advection-diffusion), `nonlinear` (Q1 nonlinear diffusion); tracks error, reference error, offline and online time. Results are not committed in the folder; run it (the user runs comparisons, see the README rules).

Tests: `tests/test_jax/rom/` (about 30 files: `test_reduced_models.py`, `test_nonlinear_rom.py`, `test_hyper_reduction.py`, `test_masked_basis.py`, `test_structured_basis.py`, `test_time_rom.py`, `test_reduced_time_scheme.py`, `test_feature_manifold.py`, `test_training_l.py`).

## 12. Deeper reading

- `src/scimba_jax/rom/NOTES.md` index, then the phase file: `notes/basis_greedy_and_solve.md`, `notes/linear_rom_phase_b.md`, `notes/nonlinear_rom.md`, `notes/time_roms_t1.md`, `notes/time_roms_t2.md`, `notes/manifolds_m1.md` to `manifolds_m3.md`, `notes/manifold_time_m4.md`, `notes/residual_metric_pc.md`, `notes/hyperreduction_autoencoders.md`, `notes/learned_roms_t3.md`, `notes/training_l.md`. Each ends with "Not done / open".
- `src/scimba_jax/rom/doc_math/index.html`: 01 reduced bases, 02 basis construction, 03 hyper-reduction, 04 reduced models, 05 nonlinear models, 06 time models, 07 structured time models, 08-11 manifolds, 12 training.
- `doc_dev/map_rom.html`.

## 13. Decisions, lessons and open questions (dated)

Details and numbers in `methods/logs/rom.md`. Decisions are Franck's unless marked.

Decisions
- 2026-10-28 (Q1-Q7): tolerance eager to r; L2 mass inner product; Dirichlet by lifting; network ROM predicts the reduced coefficients from mu (inference only); LSPG norm M^-1 by default; ECSW and DEIM both offered; JAX only, elliptic first.
- 2026-11-01: ECSW is the default hyper-reduction; the string "deim" selects `NonlinearTermDEIM` (Galerkin) or `ResidualDEIM(oversampling=2)` (LSPG). The learned ROM (H1 / H2 objective, ENG) and phase C are postponed.
- 2026-11-08, time and manifold ROMs: continuous default; hyper-reduce E / H not F; every ROM batchable and wrappable as a physics NO (`rom_coders="outside"|"inside"`); HR points fixed during training; symplectic decoder linear PSD only for now. Mostly implemented.

Lessons
- ECSW is less accurate than `OperatorEIM` at equal cost on a non-affine reaction and refuses LSPG; the online solve costs 0.5 ms independent of N (2026-11-01).
- A FOM solve at small mu (0.01, 0.05) did not converge with the default matrix-free Newton-Krylov (CG on a non-symmetric system) and returned `converged=False` silently: use `matrix_free=False` (`examples/examples_jax/rom/README.md`).
- B1/B2 refusals documented in `src/scimba_jax/rom/notes/linear_rom_phase_b.md` (vector elements RT / Nedelec, post-processed spaces, nonlocal conditions, forms needing a second derivative); they may have been lifted since, check the notes before relying on them. `pytest -n 0` for ROM tests.

Open questions
- Refusals of 2026-10-29 (periodic DG, PhiFEM) not re-verified in code in this pass.

## Pending library changes (branch fix/examples-docs, 2026-11-30, not yet on develop)

- `from scimba_jax.rom import LinearROM, NonlinearROM, POD, ReducedBasis, ParametricProblem, OperatorEIM, EmpiricalQuadrature, ResidualDEIM, NonlinearTermDEIM` (package re-exports); `hyper_reduction="auto"` is exact when the problem is affine and builds `OperatorEIM()` otherwise.
