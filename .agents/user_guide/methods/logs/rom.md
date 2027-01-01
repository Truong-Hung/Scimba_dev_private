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
