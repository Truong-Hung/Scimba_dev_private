# rom: log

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

The entries below were extracted from the maintainer's session notes (not fresh runs).

## 2026-11-01, nonlinear ROM hyper-reduction defaults (decision)

- Tool: `NonlinearTermDEIM`, `ResidualDEIM`, `OperatorEIM`, `EmpiricalQuadrature` (`src/scimba_jax/rom/hyperreduction/`).
- Script or test: commits b493bdbca, 758a671e5, bdb47078f.
- Machine: not recorded.
- Measured: ECSW is the default; "deim" -> `NonlinearTermDEIM` (classical, snapshots at FOM solutions, linear part exact via `OperatorEIM`, no spurious roots) for Galerkin and `ResidualDEIM(oversampling=2)` for LSPG; `ResidualDEIM(n_points=p)` gappy option removes spurious roots at p=2m (plain `ResidualDEIM` with m = n showed spurious roots). Online 0.5 ms per solve independent of N. Linear ROM: ECSW is less accurate than `OperatorEIM` at equal cost on the non-affine reaction and refuses LSPG. FOM examples use `per_solve` MG (17 its).
- Conclusion: decided by Franck 2026-11-01. The learned ROM (H1 / H2 objective, ENG) and phase C are postponed.
- Doc fixes: none.

## 2026-10-28, ROM design decisions Q1-Q7 and later plan

- Tool: `rom/` (notes `rom_plan.md`, commits 1a63793e3, 2f95e777f, 15ff6d01e; time plan `rom_time_and_manifold_plan.md`).
- Measured: Franck's answers 2026-10-28: tolerance eager to r (Q1); L2 mass inner product (Q2); Dirichlet by lifting (Q3); network ROM predicts the full reduced coefficients from mu, inference only (Q4); old `rom/pod.py` and `prom.py` replaced (Q5); LSPG norm M^-1 by default, any weighting as an argument (Q6); ECSW and DEIM both, user's choice (Q7). Structure-following bases: scalar one basis; vector one shared scalar basis pooled over components; vector elements vector modes; multi-space block diagonal with own r / tol each; monolithic override. Stokes per block works only with supremizers. JAX only, elliptic first. 2026-11-08 for time ROMs: continuous default; canonical Hamiltonian via symplectic basis, non-canonical via a learned vector potential A_theta (`LagrangianDegenerate` + DVI); hyper-reduce E / H, not F; DMD both; conv coders on structured grids, GNN otherwise; one HF space per ROM; every ROM batchable and wrappable as a physics NO (encoder / propagator / decoder, `rom_coders="outside"|"inside"`); HR points fixed during training (optional `refit_every(k)`), HR only at fine-tuning; reduced-residual loss accepted as a third loss; symplectic decoder linear PSD only for now. Mostly implemented (the page lists `ReducedPhysicNO`, manifolds, time schemes).
- Conclusion: refusals of 2026-10-29 still documented in `rom/notes/linear_rom_phase_b.md` (RT / Nedelec, post-processed spaces, nonlocal conditions, second-derivative forms in the B1/B2 reading); a FOM solve at small mu (0.01, 0.05) did not converge with the default matrix-free Newton-Krylov and returned `converged=False` without raising: use `matrix_free=False` (`examples/examples_jax/rom/README.md`). `pytest -n 0` for ROM tests.
- Doc fixes: none.

## 2027-01-01, continuous decoder D(z, x) on FeatureManifold (phase C1)

- Agent / task: implement a stationary continuous-decoder ROM (Galerkin / LSPG through a frozen decoder of (latent, point)) and validate it on three parametric elliptic benchmarks.
- Tool: `ContinuousDecoderManifold`, `CoordinateFeatures` (`src/scimba_jax/rom/manifold/continuous.py`), `train_continuous_decoder` (`continuous_training.py`), reused `NonlinearROM.build(manifold=, hyper_reduction="none"|EmpiricalQuadrature)`, `FullDecode`, `closure_fit`.
- Script or test: `tests/test_jax/rom/test_continuous_decoder.py` (`pytest -n 0 -s`, 17 passed, 92 s); `examples/examples_jax/rom/continuous_decoder_{poisson,anisotropic,annulus}.py` (+ `--small`, `--quick`), branch `feature/continuous-decoder` on base 41d5eaf.
- Machine: cloud sandbox, 2 x86_64 CPUs, 7 GB RAM, JAX 0.10.2 CPU, float64.
- Measured: structure exact (linear-in-z decoder = linear ROM 7.6e-16 Galerkin / 1.4e-15 LSPG; ECSW(full) = J^T R 2.8e-17; 0 recompilations; du/dmu vs FD 2.6e-9). Training 20000 Adam steps = 1200-1370 s at N = 2176-4225. Online full decode per solve: 41-2749 ms Galerkin, 420-1794 ms LSPG (N = 2176-4225). Memory: ECSW closure route in 2D killed at N = 1089 (7.9 GB) and unfinished after 25 min at N = 4225; `NonlinearROM.build` at 400 training mu x 4225 DOFs needed > 14 GB even with `hyper_reduction="none"`; batched FOM of 400 mu on a mu-dependent operator 14.6 GB.
- Conclusion: the route works and is cheap to add (a `FeatureMap` with `at`); accuracy is limited by training (reduced error ~ training reconstruction error). On 2D meshes use `hyper_reduction="none"` or a small capped ECSW (<= 300 DOFs here) until `retarget` uses a sparse closure selection; build on a subset of training mu (`n_iterates=0`); chunk FOM batches. LSPG in the default M^{-1} metric was 4-8x worse than Galerkin on P1 and converged less often.
- Doc fixes: none.

## 2027-01-02, continuous decoder: model saving (continuous_io) and validation checkpoints

- Agent / task: save trained continuous decoders so they reload without retraining (npz + spec.json primary, torch .pth optional), best-validation and last checkpoints, load_and_solve script.
- Tool: `save_model`, `load_model`, `load_spec`, `build_problem` (`src/scimba_jax/rom/manifold/continuous_io.py`); `train_continuous_decoder(..., validation=)`; `experiments/continuous_decoder/load_and_solve.py`.
- Script or test: `tests/test_jax/rom/test_continuous_io.py` (S1-S4 + best-checkpoint test, 5 passed, 22 s); all three example runs retrained with held-out validation mu (seed 2) and checkpoints under `examples/examples_jax/rom/outputs/<run>/checkpoints/{best,last}`.
- Machine: cloud sandbox, 2 x86_64 CPUs, 7.9 GB RAM, JAX 0.10.2 CPU, float64, torch 2.10.
- Measured: S1 decode gap 0, z* gap 0 Galerkin / 3.4e-15 LSPG; S2 pth = npz bitwise; S3 wrong mesh / r / edited spec raise; S4 fresh process OK. Best checkpoint = last in every run (validation error still falling at the end). Retrained results: P1 Galerkin mean 1.084e-2 max 2.04e-2 (previous run 1.07e-2: training is not bitwise reproducible across runs at this size); P1 --small 4.02e-2; P2 Galerkin median 1.11e-1 (45/50 converged, 2 NaN); P3 Galerkin 2.06e-2. load_and_solve on P1 best, mu = (0.1, -0.2): 9.5e-3 vs FOM, 4 iterations.
- Conclusion: checkpoints of 1-9 MB per run, no pickle; P2 ran out of 7.9 GB during training after the 32 POD ROMs until `jax.clear_caches()` was added before training.
- Doc fixes: none.
