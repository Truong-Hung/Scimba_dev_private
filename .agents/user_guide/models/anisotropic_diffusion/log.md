# anisotropic_diffusion: log

Append only, newest at the bottom. One entry per task that wrote or ran an
example, a benchmark or a study for this model. Code lives in scimba-plasma-dev.

## 2026-11-12, 3D anisotropic diffusion on the JET aligned mesh: levers (extracted from session notes)

- Agent / task: 3D variants A (fem1d) and B (fourier), from the maintainer's notes of 2026-11-12 / 11-13, not a fresh run.
- Script: plasma `examples/anisotropic_diffusion/3d_anisotropic_diffusion_tokamak_jet_aligned.py` (`--kind fem1d|fourier`), `run_3d_aligned_full.sh`; scimba e43d5ceb5, 33f4dc031, df2506fdc, ba1117c34, 67c5b75d6, d8a67c0e9; plasma 99597b8, d12c83f.
- Machine: 12-core M3 Pro, CPU, float64.
- Set-up: JET aligned mesh r1, SDIRK2, stage rtol 1e-3 dt^2, additive cell Schwarz + Chebyshev V(1,1), single copy of stage blocks, tensor (Kronecker) block assembly (A32 blocks 16.7 -> 1.2 s).
- Results: `FrequencyMG` B N16 r1 104 -> 3 its, 3.06 -> 1.47 s/step; A32 r1 93 -> 7 its. Targets met: A32 r1 100 steps 1.0 min (was 4.1 with Jacobi 2.5), B16 1.4 min (was 7.5). T=2: A32 0.30 s/step, B16 0.62 s/step.
- Conclusion: phi-structured PCs (DFT block-circulant + per-mode poloidal MG) and `FrequencyMG` are what matters; full size does not fit a laptop (see choices.md).
- Doc fixes: none.

## 2027-01-01, continuous decoder ROM on anisotropic diffusion with a moving Gaussian source

- Agent / task: phase C1 validation P2 (paper Sec. 7.6): -div(D grad u) = f, D = [[eps x^2+y^2, (eps-1)xy], [(eps-1)xy, x^2+eps y^2]], mu = (mu1, mu2, eps, sigma).
- Script: `examples/examples_jax/rom/continuous_decoder_anisotropic.py`, branch `feature/continuous-decoder` (base 41d5eaf).
- Machine: cloud sandbox, 2 CPUs, JAX CPU float64.
- Set-up: Q1 FEM 65 x 65 (N = 4225), FOM by chunks of 20 mu (400 at once: 14.6 GB); 400 LHS train, 3 paper sets + 47 LHS test; decoder r = 4, 4 x 64 tanh, 20000 steps.
- Results: POD-Galerkin r = 4 1.23e-1, r = 16 3.2e-2 (slow decay; POD-LSPG 2.6e-1 / 1.0e-1). Decoder training reconstruction 1.68e-1; Galerkin median 1.11e-1, 45/50 converged, 2 NaN, max 26.8; mu_c (eps = 0.05, sigma = 0.12) 1.12. LSPG median 6.4e-1.
- Conclusion: not competitive with POD here: the decoder does not resolve the narrow source (sigma down to 0.1) at this capacity / budget; Newton diverges off the learned manifold.
- Doc fixes: none.
