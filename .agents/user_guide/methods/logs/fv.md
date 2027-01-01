# fv: log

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

## 2026-11-29, `normal_flux(w, n)` on conservation laws (user-decided perf pass)

- Agent / task: perf pass asked by Franck: give conservative PDEs a closed-form `normal_flux(w, n)` (default `flux(w) @ n`, overridden in Euler, isentropic, linearised Euler, shallow water); FV Rusanov/HLL/HLLC/BC and DG faces call it.
- Tool: `normal_flux` in `src/scimba_jax/physical_models/conservative_pde/`, `FVFaceContext`, `has_fast_normal_flux`
- Script or test: FV examples Sod / explosion / Rayleigh-Taylor / NACA (before/after table in src/scimba_jax/linear_approximation/finite_volume/NOTES.md), commits a26d5c9a9 + b42bb6c06
- Machine: Mac M3 CPU, float64
- Measured: exact to 1e-14, compile counts flat; NO time-step gain with HLLC (all examples neutral); gain only on isolated Rusanov (2D 2.41 -> 1.25 ms) and some Roe/HLL.
- Conclusion: removing the flux tensor alone does not pay inside a full FV step (XLA already removed dead work); the cost is in the Riemann solver arithmetic. Keep `normal_flux` (cleaner, needed by the scalar solvers below); do not expect speed from it alone. The flux tensors stay in the face context (`physical_flux_left/right`), XLA drops them when unused.
- Doc fixes: none

## 2026-11-29, Euler Riemann solvers rewritten on scalars (HLLC, then Roe / HLL / Rusanov)

- Agent / task: follow-up asked by Franck after the neutral `normal_flux` result: rewrite the Euler solvers on scalar components (primitives computed once per side, one star state, one stack).
- Tool: `EulerHLLCFlux`, `EulerRoeFlux`, new `EulerHLLFlux`, `EulerRusanovFlux` (generic `HLLFlux` / `RusanovFlux` unchanged)
- Script or test: same FV examples; commits 1183fba54 (HLLC), 22bc1e897 (Roe/HLL/Rusanov); 124 FV tests green
- Machine: Mac M3 CPU, float64, idle
- Measured (ms per step): HLLC explosion 40k 1.71 -> 1.03, explosion 2 12.6 -> 10.5, RT 6.7 -> 4.07, NACA1 0.73 -> 0.50, NACA2 2.04 -> 1.85, Sod 0.191 -> 0.137; HLLC kernel 3D 1.52 -> 0.59. Explosion 200: Roe 2.7 -> 1.2, HLL 1.4 -> 1.0, Rusanov 1.4 -> 0.9.
- Conclusion: in FV the Riemann solver arithmetic is the step cost; writing it on scalar components (no small vectors, no matrix ops per face) gives 1.2x to 2.6x. Do this for any new system flux. TRAP: `where(scalar_condition, u_left, u_right)` selecting a whole state vector inside the jitted FV step gave garbage energy (~1e17) although it worked eager/isolated; select component-wise (root cause investigated on debug/hllc-select).
- Doc fixes: methods/fv.md sections 9 and 10

The entries below were extracted from the maintainer's session notes (not fresh runs).

## 2026-11-29, XLA:CPU in-place aliasing bug with one-point face quadrature

- Tool: `FiniteVolumeScheme._quadrature_sum`, `RusanovFlux`.
- Script or test: commit 2c5ddc7b2 (debug/hllc-select); regression test `test_one_point_faces_compile_to_the_eager_residual`; pure-JAX repro `xla_cpu_inplace_alias_repro.py` in a scratch directory.
- Machine: Mac arm64 CPU, jax / jaxlib 0.12.0.1, float64.
- Measured: with `quad_order=1` the face vmap adds a size-1 axis; a fusion reads the gathered G and `bitcast(G)` and writes its output in place over G. The generic `RusanovFlux` was wrong by ~1 % on wall cells (P0, quad_order 1, CPU); a state selected by `where(scalar, u_left, u_right)` inside the jitted step gave garbage energy (~1e17), fine eager. The fix calls the point kernel directly for one-point faces (FV and block).
- Conclusion: DG one-point face loops were NOT checked. Franck decides whether to report upstream.
- Doc fixes: none (`methods/fv.md` already lists the where-selection symptom).

## 2026-11-29, FV perf pass 2: MUSCL face layout, steady march

- Tool: `FVFaceLayout` (Cartesian array shifts / gather per cell, `wants_face_expansion` on `UnstructuredMesh`), SSPRK rate recompute.
- Script or test: scimba perf/fv merge, commits 65394ff72, 53d3863dd; `src/scimba_jax/linear_approximation/finite_volume/NOTES.md` "After".
- Machine: Mac M3 CPU, float64.
- Measured: Rayleigh-Taylor 100x400 CFL 0.6: 32 580 steps in 314 s, mass 1e-16, 9.6 ms per step at 40k cells after the SSPRK rate-recompute fix. MUSCL steps /2: explosion BJ 26.8 -> 14.2 ms at 40k, NACA MUSCL 24.2 -> 14.3 ms at 65k; steady march 0 compiles (it re-jitted `residual_norm` at each report before). First-order step unchanged: flux arithmetic is 80 % of the step, 3.4x faster on component arrays but needs a model API change (open). Removed API: `MUSCLReconstruction.face_states`, `ghost_slots`, `boundary_ghosts`. NACA wall pressure ghost bug fixed via `boundary_face_states`. Sod MUSCL errors /3.6-4.5 vs first order.
- Conclusion: open: ~45 eager programs at FV build (`VariablesFV.projector`); the compile-count test `test_fv_muscl` is order dependent (fails after test_finite_volume / face_layout in one process, passes alone, also on the baseline).
- Doc fixes: none.
