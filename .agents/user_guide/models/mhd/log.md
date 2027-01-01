# mhd: log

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

The entries below were extracted from the maintainer's session notes (not fresh runs); code lives in scimba-plasma-dev (`src/scimba_plasma_jax/linear_mhd/`), generic bricks in scimba. Scratch paths (`wip_*`) are outside the repositories.

## 2026-11-26, JET reduced-operator S: k=1 per-step cost and preconditioner menu

- Agent / task: performance pass on the JET separatrix and wall cases at k=1, 12x128 mesh, 2 toroidal modes.
- Script: `wip_jet_mhd/perf_k1/diagnosis.md` (scratch); scimba ce4265efb f6a037ce4 7587a9b5a 063509081 a64a7d38a 94e8ddce5; plasma bcb6b66 7dc9508 8ca940f.
- Machine: CPU (laptop), float64.
- Set-up: mixed degrees k=1, outer FGMRES on S, PC built on the symmetric part (skew 2.3e-6 separatrix, 8.3e-8 wall), `RowMatvec` fixed-width rows, Piola reference-space prolongation, p-step coarse level.
- Results: 90 % of a stars iteration was the full COO residual per colour (S nonsymmetric at 1e-6 so local residuals were refused; `segment_sum` 6x slower than fixed-width rows on CPU). `RowMatvec` x6.4 per step in the experiment. Wall 69 s -> 4.06 s per step (modemg 23/21 its, V-cycle 96 ms of which fine sweeps 64 ms, 3.9 GB); separatrix 20 -> 1.52 s (modemg 14/13 its). Stars with `RowMatvec`: wall 6.5 s, separatrix 1.87 s, 18/22/46 its, no coarse space. `modemg` was first refused because `NestedVectorElementTransfer` fitted in physical space needs exact nesting (gap 2.8e-5); the Lagrange `NestedTransfer` works in reference space.
- Conclusion: `modemg` is the fastest PC on JET at k=1; the host-callback coarse LU was 18-21 % of the V-cycle, replaced by `coarse="auto"` / FFI (see choices.md decision).
- Doc fixes: none.

## 2026-11-26, JET core / annulus conformity and the k=0 slow-wave lock

- Agent / task: diagnose the p/rho jump at the O-grid core / annulus interface.
- Script: `wip_jet_mhd/jump/diagnosis.md`, `wip_jet_mhd/long/compare_conforming_final.png` (scratch); plasma e6d69be, c650fba, ef1b358; scimba bc181282f.
- Machine: CPU.
- Results: no interface bug (conformity 1e-15, equilibrium residual 2e-16). RT_0 cannot represent flow parallel to B0 in non-aligned core cells, spurious magnetic cost ~400x (n c_s / R)^2; k=1 removes the lock (numbers in choices.md, Do not use). Moving the core to psi_N = 0.3 also flattens the jump. Mesh artefacts (rays, dots) came from a row of tiny cells (area 8.6e-6 vs median 1.4e-3) and seam columns of aspect up to 48: graded ring + merged seams, aspect near the axis 29-87 -> 7-13.
- Conclusion: use k=1 for slow dynamics on JET. Whether "k=1 for all JET physics" is the policy is an open question in choices.md.
- Doc fixes: none.

## 2026-11-27, resistive inner solve and the large dt eta / h^2 regime

- Agent / task: resistive step on the current hole and the tearing smoke case.
- Script: `wip_resistive/tearing/smoke.log` (scratch); plasma 4940b48, 964d33c, 389fd0b, 8fc36c2; scimba bd8ab1903.
- Machine: CPU.
- Results: see the resistive rows of choices.md (inner PCs none 465 ... mg 5 its; coupled PC 7-15 its up to dt eta / h^2 = 51 vs `modemg` 9 -> 300). Smoke run 5.4 s/step at 14656 unknowns per mode.
- Conclusion: ideal-S PC is only valid while dt eta / h^2 is small at the layer. The `cayley_eigenvalues` route is the cheaper way to get gamma than ~3 h of stepping per eta but was too slow on the MHD operator at the last test.
- Doc fixes: none.

## 2026-11-06, reduced MHD merging rope (Nicolas's test ported to CG-FEM)

- Agent / task: port the merging-rope test with the current-hole scheme.
- Script: plasma `examples/reduced_mhd/2d_merging_rope_reduced_mhd.py`, plasma 4c79b1f, a04dd97; scimba df33de768.
- Machine: CPU.
- Results: see choices.md (52k DOFs, 0.5 s/step, 13.8 BiCGSTAB per step at 3 levels, Krylov its double per level). Current hole 27k DOFs, 3000 steps, 2 min 45 s.
- Conclusion: the `BlockSchurPreconditioner` is not mesh independent here; reconnection needs >= 4 levels. J noise is real under-resolution.
- Doc fixes: the docstring said 5.9 GB, measured 3.0 GB RSS.
