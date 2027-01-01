# poisson: log

Append only, newest at the bottom. One entry per task that wrote or ran an
example, a benchmark or a study for this model.

## YYYY-MM-DD, <short title>

- Agent / task: <what was asked, by whom>
- Script: <path>, commit <hash>, command line used
- Machine: <CPU model or GPU, backend, float32/float64>
- Set-up: <mesh / resolution, degree, method, solver, PC, time scheme, options>
- Results: <error (norm), iterations, set-up / compile / solve times, memory>
- Conclusion: <what works, what does not, in which regime>
- Doc fixes: <pages of methods/ or overview.md corrected, or "none">

## 2027-01-01, continuous decoder ROM on a low-frequency parametric Poisson problem

- Agent / task: phase C1 validation P1 (paper Sec. 7.5): -Lap u = f on (-pi/2, pi/2)^2, u = exp(-r2/2) sin(2x) sin(2y), mu in [-0.5, 0.5]^2.
- Script: `examples/examples_jax/rom/continuous_decoder_poisson.py` (and `--small`, `--quick`), branch `feature/continuous-decoder` (base 41d5eaf).
- Machine: cloud sandbox, 2 CPUs, JAX CPU float64.
- Set-up: Q1 FEM 65 x 65 nodes (N = 4225), LinearSolve FOM; 400 LHS train / 50 test; decoder MLP 4 x 64 tanh on [z, x], r = 2, Adam 20000 steps.
- Results: FOM vs exact 8.5e-4. Decoder Galerkin mean 1.07e-2 / max 1.87e-2 vs FOM (target < 1e-2: missed by 7%), 13x better than POD-Galerkin r = 2 (1.42e-1); POD needs r = 5 (1.19e-2) to match. LSPG (M^{-1}) 8.8e-2. 33 x 33, 5000 steps: 4.0e-2.
- Conclusion: the decoder beats POD at equal r = p; its error equals the training reconstruction error (1.1e-2); more training / capacity is the lever.
- Doc fixes: none.

## 2027-01-01, continuous decoder ROM on a Laplace annulus with Dirichlet / Robin conditions

- Agent / task: phase C1 validation P3 (paper Sec. 7.7): -Lap u = 0 on 0.25 < |x| < 1, Dirichlet outer, Robin du/dn + u = g_R inner, mu in [2.4, 2.6].
- Script: `examples/examples_jax/rom/continuous_decoder_annulus.py`, branch `feature/continuous-decoder` (base 41d5eaf).
- Machine: cloud sandbox, 2 CPUs, JAX CPU float64.
- Set-up: Q1 quadrilaterals of an `UnstructuredMesh` wrapped in angle (16 x 128 cells, N = 2176), `label_boundary("inner"/"outer")`, `Dirichlet` + `Robin(1.0, g)` on named groups; 100 train / 20 test; decoder r = 1.
- Results: FOM vs exact 3.4e-3 / 7.9e-4 / 1.9e-4 on 8x32 / 16x64 / 32x128 (order 2). Homogeneous snapshots rank 2 (s3/s1 1.3e-16): POD r = 2 1.6e-14 (target < 1e-10 met), centred r = 1 2.1e-16 (test). Decoder r = 1: 2.06e-2 (target < 1e-4 missed by 200x; worse than POD r = 1, 1.16e-2); training reconstruction 1.8e-2.
- Conclusion: an annulus with Robin is buildable with the repo's unstructured mesh. A tanh MLP decoder does not reach the exact affine-in-ln(mu) structure by Adam training; a decoder with an affine-in-z head would.
- Doc fixes: none.
