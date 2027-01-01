# heat: log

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

## 2026-11-30, heat on the unit disk, fast default (newcomer test)

- Agent / task: "heat equation on a disk, fast, any method" (guide usability test)
- Script: /private/tmp/claude-502/-Users-franck-Desktop-projets-Gitlab-SciML/1da467ec-b6a1-4069-9f10-57bde0edc855/scratchpad/newcomer_a/heat_disk.py, commit unknown (worktree scimba-agent-docs, not a git repo), `python heat_disk.py`
- Machine: Mac CPU (JAX_PLATFORMS=cpu), float64
- Set-up: O-grid disk n=4 (80 cells, 745 DOFs), isoparametric Q3, TimeDiscreteFEscheme, Crank-Nicolson dt=0.01, 20 steps, LinearKrylov (CG) with coloured_jacobi(stage_scheme(...)) tol 1e-12; exact u = exp(-j01^2 t) J0(j01 r), j01 = 2.404825557695773
- Results: L2 error 9.2e-5 at t=0.2 (dominated by CN time error), set-up 1.2 s, first solve (compile) 0.5 s, second solve 0.02 s, peak footprint 273 MB
- Conclusion: works at first run from the unstructured-disk example; no MG tried (the anisotropic example uses Jacobi at this size)
- Doc fixes: none

## 2026-11-30, heat on the unit disk with an MG-preconditioned CN stage

- Agent / task: recipe g (MG for time stepping, after the newcomer test fell back to coloured Jacobi)
- Script: /private/tmp/claude-502/-Users-franck-Desktop-projets-Gitlab-SciML/1da467ec-b6a1-4069-9f10-57bde0edc855/scratchpad/recipe_g/heat_disk_mg.py (scratch, not in the repository), commit unknown (worktree not a git repo); LEVELS=4 variant v4.py
- Machine: Apple M3 Pro, CPU, JAX float64
- Set-up: O-grid disk N0=2 refined 1-to-4 (3 and 4 levels), isoparametric Q3, CN dt=0.01, 20 steps, LinearKrylov(rtol=1e-3 dt^2, tol=1e-14) + MG(build_hierarchy_nested of stage_probe(), ChebyshevSmoother, galerkin coarse)
- Results: 3 levels (320 cells, 2929 DOFs): 11 CG its/step, L2 6.44e-5, set-up 4.3 s, first 0.72 s, warm 0.05 s, 0.68 GB; 4 levels (11617 DOFs): 12-13 its, L2 6.48e-5, set-up 6.1 s, first 1.0 s, warm 0.17 s, 1.06 GB
- Conclusion: MG on the stage operator works with the current API, iterations flat in h; error is the CN time error (mesh-independent)
- Doc fixes: recipes.md section g, overview.md section 6 (special functions)
