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

## 2027-01-02, continuous decoder ROM on P1 (moving Gaussian x sines) and P3 (annulus, Robin)

- Setting: P1 -Laplace u = f on (-pi/2, pi/2)^2, 65 x 65 P1 nodes, mu in [-0.5, 0.5]^2, r = 2; P3 annulus 0.25 < |x| < 1, gmsh quads h = 0.05, Dirichlet outer + Robin inner, mu in [2.4, 2.6], r = 1. Helpers `tests/test_jax/helpers/rom_continuous_cases.py`. Seed 0 numbers (test split, rel. L2 mass norm vs FOM).
- P1: POD-Galerkin r = 2: 0.178; r = 5: 1.1e-2; r = 16: 1.4e-5. Decoder r = 2, Galerkin: POD-coef. encoder 1.65e-2 (lambda 0) / 1.49e-2 (lambda 0.1); PointNet 2.1e-2 / 1.9e-2. Target < 1e-2 missed; 8-12x better than POD at r = 2.
- P3: POD r = 2 = FOM to 1.9e-15 (the exact line); decoder r = 1 Galerkin 1.2-4.5e-3 for all encoders (target 1e-4 missed; training-limited).
- Use Galerkin or energy-metric LSPG; the L2-metric LSPG is 10x worse on P1.
