# inverse: log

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

The entries below were extracted from the maintainer's session notes (not fresh runs). FWI code lives in scimba-waves-fwi (`src/scimba_waves_jax/inverse/`).

## 2026-10-23, FWI camembert: optimisers on a real inverse problem

- Tool: L-BFGS, SS-BFGS, ENG with a receiver-adjoint residual Jacobian (`space.residual_jacobians` hook).
- Script or test: scimba-waves-dev `inverse/NOTES.md` "Optimisers"; scimba commits eaba4f17d (ENG hook), waves 9f956ff.
- Machine: not recorded, CPU, single case.
- Measured: L-BFGS 175 its / 259 s / 2.26 %; SS-BFGS 100 its / 426 s / 2.21 % (1.7 s/it, compiles twice). Gradient profile: forward / adjoint solves 94 %, parameter pullback 0.045 s (6 %): a hand-written dF/dtheta cannot speed up L-BFGS. ENG: 31 s per Jacobian, 40-115 s per step, worse progress than L-BFGS in every variant (default; `gram_weights` 0 diverges; lighter + keep_current).
- Conclusion: decided by Franck 2026-10-23: keep the three optimisers selectable, L-BFGS the choice for larger cases (SS-BFGS default since 2026-11-28, see `models/helmholtz/choices.md`).
- Doc fixes: none.

## 2026-10-23, gradient traps through FEM / DG time stepping

- Tool: `TimeDiscreteFEscheme`, implicit DG stages (`GalerkinStage`), `optimize_pytree(ScimbaLBfgs, ...)`.
- Script or test: commits 93fd672fa, 2d5a374f7..00c969c32.
- Measured: reverse mode worked through `TimeDiscreteFEscheme` but failed through implicit DG before `GalerkinStage` (Newton in `while_loop`, no adjoint); fixed. DG with a scalar coefficient needs `get_fields` "A" = k I for SIPG. Each mu rebuilds closures, so a plain JAX loop recompiles (~33 s per solve): use batched solves.
- Conclusion: never rebuild the scheme per objective call as a workaround (the old `copy.copy(variables)` workaround was removed by root fixes).
- Doc fixes: none.

## 2026-11-28, FWI memory fixes and faulted case

- Tool: `batched_matvec` (custom_vmap einsum), `BLOCK_BYTES`, line-banded smoother, `RefreshedShiftedLaplacian`, `ScimbaLBfgs.restarted`.
- Script or test: scimba `feat/fwi-csl-sparse-coarse` 1ce909833, ad670d169; waves cee4885, df8f109, 45d6e91, 44cb366, 99053d5, d5819e8, 80db319.
- Machine: not recorded, CPU.
- Measured: the DG P3 48^2 one-frequency solve went from > 12 GB to 5.5 GB: (1) `batched_matvec` under the shots vmap broadcast the smoother line inverses per shot (f64[shots, lines, w, w]); a custom_vmap einsum cut the temp 9.1 -> 2.3 GB at 9 frequencies, time unchanged; (2) DG face Jacobians in one batch: `BLOCK_BYTES` 256 MB chunking; (3) dense line inverses are cubic: a line-banded smoother (block-tridiagonal LU on host) + `RefreshedShiftedLaplacian` (values in one jit; 20 % slower with dense inverses, so `refresh="auto"` only for banded); (4) DG reference with 2 levels: sparse coarse fill N^1.9 -> 3 levels (solve 129 -> 13 s). Faulted inversion: 325 its, 1285 s, 4.10 % (original 4.14 %), layer velocities 1.001 / 1.261 / 1.484 / 1.785, fault x 0.54-0.60 (true 0.55), peak 11.8 GB. Layered case00 (8450 unknowns, 9 frequencies): Oct 385 its 1103 s 3.01 %; carried optimiser 380 its 1070 s 2.63 %. Solves do not saturate (4.5-6.5 its mean, max 11-12 at 3 Hz); CSL 2 levels (coarse 2178) fine; sparse coarse = same its; 3 levels saturates at 3 Hz; ORAS 2-level beats CSL at 3 Hz (0.21 vs 0.35 s) but saturates at 0.5 Hz, so CSL stays default. Carried L-BFGS memory across stages (`ScimbaLBfgs.restarted`; stage 2 128 -> 53 s) was the main camembert win; time = ~26 s compile + ~130 s of solves, 0.56 ms per solve-iteration.
- Conclusion: Franck 2026-11-27: keep the iterative solver; sparse LU ONLY for the MG coarse level; ORAS as a named option; 3D camembert after the harder 2D cases. A per-band PC is an idea only.
- Doc fixes: none.

## 2026-11-12, batched / inverse loops over an MG Poisson solve: gaps seen

- Tool: `ParametricProblem.solve_batch` (`src/scimba_jax/rom/problem.py`).
- Script or test: commit c24917f1a.
- Measured: `solve_batch` raised `TracerArrayConversionError` on unstructured meshes (the jitted `_solve_batch` took the problem so mesh nodes became tracers; `boundary_dof_positions` did `np.asarray(mesh.nodes)`); fixed, but `nonlocal_face_data` is still numpy (`LaplaceCircleFarField`). Batched assembly memory ~120 MB per member (N=32 -> 5.5 GB, packets of 16); ~5 GB peak even at N=1 for 52k DOFs Q2 (suspicious).
- Conclusion: closures for kappa and the source must be pytree leaves.
- Doc fixes: none.
