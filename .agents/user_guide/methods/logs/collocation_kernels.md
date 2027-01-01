# collocation_kernels: log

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

The entry below was extracted from the maintainer's session notes (not a fresh run).

## 2026-10-30, random-feature POU basis settings

- Tool: `RandomFeaturePOUBasis` (`src/scimba_jax/linear_approximation/basis/random_network_basis.py`, `weight_scale` argument), collocation Jacobian by per-point reverse rows in chunks (`JACOBIAN_CHUNK = 256` in `src/scimba_jax/linear_approximation/collocation/collocation_elliptic.py`; the DG approximation spaces have their own `JACOBIAN_CHUNK = 16`).
- Script or test: commit 51223e472; `examples/examples_jax/fem/learnable_approach/advection_3D_fem_patchwise.py` comparison.
- Machine: not recorded, cold fresh process, CPU.
- Measured: 2^3 patches at grid nodes x 400 features, collocation least squares: 2.6e-3 in 19 s on the 3D corner-layer advection-diffusion, worse than the learned basis (1.3e-4 in 16 s) and than FEM 32^3 (6.8e-4 in 18 s).
- Conclusion: Franck chose pure random features as the classical "meshless" family in the comparison. Learned vs FEM comparison details: `methods/fem.md` section 13.
- Doc fixes: none.
