# helmholtz: log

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

## 2026-11-30, newcomer test: k=40 point source, square, absorbing (FEM Q1 + CSL MG)

- Agent / task: newcomer agent following the guide; user asked "Helmholtz k~40, point source, absorbing square, NN if it makes sense".
- Script: /private/tmp/claude-502/-Users-franck-Desktop-projets-Gitlab-SciML/1da467ec-b6a1-4069-9f10-57bde0edc855/scratchpad/newcomer_b/helm.py (adapted from solve_helmholtz_shifted_laplacian_precond_heterogeneous_hard.py), commit unknown (worktree without git), args `120 240`
- Machine: CPU (Darwin, JAX cpu), float64 assumed
- Set-up: unit square, Q1, Gaussian source sigma=0.02 at centre, Sommerfeld(40) on 4 sides, shifted_laplacian_solver(shift=2k, n_levels=2, omega=0.5, BiCGStab tol 1e-8). NN not chosen: indefinite wave problem, k=40 is cheap by FEM; PINNs not competitive here.
- Results: N=120 (15 ppw): set-up 2.9 s, solve 1.4 s, 7 its, res 6.2e-10. N=240: set-up 133.7 s, solve 6.5 s, 6 its, res 7e-10, peak RSS 12 GB (!). Rel. difference of u at 4 probe points between N=120 and N=240: 3.3e-2 (pollution-type error, N=120 not converged to 1e-2).
- Conclusion: the 2-level CSL coarse level is a DENSE LU: N=240 means coarse N=120, 29k complex dofs, minutes and GBs. Use N<=160 on a laptop, or n_levels/sparse coarse option if it exists. Probes: N=240 u(0.7,0.5)=0.03919-0.03328i.
- Doc fixes: none to pages (logged friction in report); guide does not state the memory/time cliff of the dense coarse LU in choices.md for N=240.

## 2026-11-30, k=40 point source, Sommerfeld, CSL, N=120 (recipe h)

- Agent / task: recipe h (source contract and point evaluation)
- Script: /helm_g.py (scratch), adapted from newcomer_b/helm.py; no commit
- Machine: Apple M3 Pro CPU, JAX float64
- Set-up: unit square 120x120 Q1 vec (29282 DOFs), Sommerfeld(40), shifted_laplacian_solver shift 2k, n_levels=2, omega=0.5, tol 1e-8
- Results: 7 BiCGStab its, res 6.2e-10, set-up 2.7 s, solve 1.4 s, peak RSS 2.97 GB; f_source traced with x of shape (2,) (one point), evaluate((4,2) points) -> (4,2)
- Conclusion: source/kappa/shift callables take ONE point; dense coarse LU makes memory the limit (N=240 reported at 12 GB)
- Doc fixes: recipes.md h, overview.md (point evaluation)
