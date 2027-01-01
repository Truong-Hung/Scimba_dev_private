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
