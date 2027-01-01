# grad_shafranov: log

Append only, newest at the bottom. One entry per task that wrote or ran an
example, a benchmark or a study for this model. Code lives in scimba-plasma-dev.

## 2026-11-12, flux-aligned meshes to the wall: c0 / g1 convergence and MG history (extracted from session notes)

- Agent / task: mesh campaign 2026-11-05..11 (from the maintainer's notes, not a fresh run).
- Script: plasma `examples/meshes/flux_aligned_wall_poisson.py`, `flux_aligned_fem.py`; plasma 74634cf, 5749f93, 518e9cf, 7307334; scimba ac8c9a56a.
- Machine: not recorded, CPU.
- Set-up: JET / ITER / MAST-U, c0 = base 1x + gmsh fill (`fill_gmsh.py`), cells on map knots, no transition rings; g1 = gmsh nodes + HB per-edge frames, C^0 only at X-point and pole.
- Results: rates at theory for Lagrange Q1-Q3 and HB; Q2 MG its 6-11 (r4 7/7/8 after strips); g1 JET Q2 6/7/10/10 (earlier A2 mesh 9/9/21/22). The 2026-11-08 cell-list mesh grew MG its 1.6x per level because of knot-run grading (cap cells aspect 2649); merging breaks < 0.5 median span and decoupling `refine_corners` cut the max aspect 2600 -> 162-397 and its 21/32 -> 11/15. B-spline q3 (regularity 2 early, 1 after Franck dropped r=2), MAST-U Poisson L2 before -> after the Dirichlet collocation fix (scimba 18d40f50b): c0 9.99e-3 -> 4.51e-3, g1 2.34e-2 -> 5.88e-3; refine 2: g1 2.22e-3 < c0 2.71e-3.
- Conclusion: see choices.md, Decisions. Convergence first, alignment second.
- Doc fixes: none.

## 2026-11-11, real-equilibrium robustness of the mesh pipeline (extracted from session notes)

- Agent / task: `layer_mesh` on 9 realistic perturbed equilibria per machine.
- Script: plasma `tests/flux_aligned_mesh/test_real_equilibria.py`; plasma 7d0a2bf, 6fd5b30, 8aaba9d, b199f45, a5ce4ea.
- Machine: not recorded.
- Results: aligned 9/9, c0 9/9 on all machines, g1 9/9 after graded legs (MAST-U p' x1.15 and x0.7 needed `LEG_STOPS`). JET c0 p' x0.87: SOL surface 2.2 mm from the wall, FILL_ASPECT=20 flipped (1.003 / 1.005); resolved by a geometric margin. MAST-U strong g1 build 77.7 -> 40.1 s. Unstructured c0 fails on the MAST-U double null.
- Conclusion: accepted a rounding-level worsening of the gates (2026-11-11).
- Doc fixes: none.
