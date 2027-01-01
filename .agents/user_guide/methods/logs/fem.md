# fem: log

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

## 2026-11-30, shifted_laplacian_solver dense coarse LU cost (Helmholtz k=40)

- Script: /private/tmp/claude-502/-Users-franck-Desktop-projets-Gitlab-SciML/1da467ec-b6a1-4069-9f10-57bde0edc855/scratchpad/newcomer_b/helm.py; CPU, JAX cpu
- Q1, n_levels=2: fine N=120 -> set-up 2.9 s, 7 its; fine N=240 (coarse 120, ~29k complex dofs dense) -> set-up 133.7 s, peak RSS ~12 GB, 6 its, solve 6.5 s. Cost cliff is the coarse dense LU, grows ~N^6 in time and N^4 in memory.
- Trap: with kh_coarse ~ 1 at k=40 even coarse N=60 is enough; do not refine fine grid beyond what coarse LU affords.

The entries below were extracted from the maintainer's session notes of 2026-10-23 to 2026-11-30 (not from fresh runs). Machine is "not recorded" when the note does not say; commits are scimba commits unless prefixed "plasma". Numbers are as recorded then and may have moved with later perf passes.

## 2026-10-27, sum factorisation: measured gains and gates

- Tool: `src/scimba_jax/linear_approximation/galerkin/fem/sum_factorisation.py` (`POINTS_DENSE_RATIO`, `EXTENDED_ON_TORCH`).
- Script or test: commits 7d761dd55, 726ca08cc (logs of the session scratchpad, not kept).
- Machine: not recorded, JAX.
- Measured: HB tricubic 16^3 product 3.55 -> 0.29 ms, solve 0.70 -> 0.09 s. HB quintic 8^3 solve 90 s (5792 its) -> 0.044 s (9 its). B-spline cubic 16^3 product 3.48 -> 0.09 ms, cell-smoother set-up 26 -> 3.2 s. Q3 12^3 product 1.52 -> 0.36 ms. Mapped Q3 elasticity residual 3.3 -> 9.5 ms (slower; product and solve faster). Mapped cells, single-space vector fields, order-2 forms and container patches are factorised; multi-space systems (Stokes) and order 2 on block patches still fall back. `POINTS_DENSE_RATIO=5` keeps element matrices for low order and 2D.
- Order 2 (2026-10-30, commit b32f4907a): the factorised path for second-derivative forms linearises 4-5x faster but applies 3.5-5x slower than the stored path (2D: 0.36 vs 0.058 ms per apply); break-even at 35-65 products. Default unchanged; `POINTS_DENSE_RATIO=0` forces it, worth it only for Newton or time loops with few linear products per linearisation.
- Conclusion: leave `assembly="auto"`; force the order-2 factorised path only for few-product loops.
- Doc fixes: none.

## 2026-10-27, multigrid on high-degree splines: Chebyshev point smoothers fail, fast diagonalisation default

- Tool: `FastDiagonalisationSmoother`, `default_smoother` (`solvers/smoothers.py`).
- Script or test: commits e17dfdfd0, d8c61791a, 449c7ec8a.
- Machine: not recorded.
- Measured: before, quintic B-splines needed 36 MG-CG its (cubic 2) and Chebyshev point smoothers needed 583 to 1037. With the global fast-diagonalisation smoother: 2 its on boxes for p=2..5, 3-5 mapped. Containers (no global grid) first used a cell-closure fallback (HB n=2: 10 its); the per-patch version with strip closure (2026-10-30) gave annulus 4 its vs 12-13, 3D section x phi-spline 4 its / 112 ms vs 14 / 559 ms, but 9.8 GB RSS at 6336 DOFs (hierarchy memory), 4.8 GB after commit 449c7ec8a.
- Conclusion: default for C^1+ splines, HB and Lagrange p>=2 (decided by Franck 2026-10-27). Point smoothers are bad for 3D cubic splines (cell-closure Chebyshev gave 13/14 its). Containers with a polar pole default to Jacobi-Chebyshev (patchwise smoothers slower there; an r-weighted separable polar model is not done).
- Doc fixes: none (`default_smoother` row already says fast diagonalisation).

## 2026-10-24, Schwarz coarse spaces and ORAS: what was found

- Tool: `Schwarz`, `GDSWCoarse`, `GenEOCoarse`, `NicolaidesCoarse` (`solvers/schwarz/`).
- Script or test: commits b21c08c8b, b70336451, 74595fffb, 6c4a82dd0, ac6ddcbb2, 3254c22b6, 5a2f1703e; numbers in `src/scimba_jax/linear_approximation/solvers/schwarz/NOTES.md`.
- Machine: not recorded.
- Measured: GenEO on blocks with LAPACK subset eigensolves: 256^2 solve 0.98 -> 0.05 s. DG ORAS = RAS (the SIPG penalty is already Robin). On RT / Nedelec ORAS behaves as RAS and GenEO is worse. Solve speed-ups: owned rows -15 %, sweep from zero -5 %, FGMRES(20) with DGKS -34 % on ORAS k=160. A Helmholtz-targeted GenEO variant (`HGenEOCoarse` in the notes) gave k=20: 34 -> 27 its with 768 vectors only; a geometric wave-resolving coarse grid is better.
- Conclusion: for waves use a coarse space that resolves the wave; GenEO only for scalar diffusion-type problems.
- Doc fixes: none.

## 2026-10-31, Schwarz set-up memory: adaptive chunk budget

- Tool: `Schwarz(chunk=)`, `CHUNK_BYTES` in `solvers/schwarz/schwarz.py`.
- Script or test: commits 157e63237, 5935a5d4d, ddffb8e9c (Maxwell disk scattering).
- Machine: not recorded.
- Measured: chunked set-up cut the Maxwell disk peak 16.4 -> 6.1 GB (RSS 13.4 -> 7.9). A fixed 512 MB chunk gave one patch per chunk at full size and 8-subdomain set-ups of 33-39 s against 19-23 s; replaced on 2026-11-01 by an adaptive budget min(2 GB, 25 % of available RAM / 4), floor 512 MB, override by `chunk=` or environment.
- Conclusion: when memory-bound use more subdomains plus a coarse space rather than a bigger chunk (decided by Franck 2026-10-31, D4).
- Doc fixes: none.

## 2026-10-28, extraction operator E (C^k / G^k multipatch): measured set-up, rates, MG counts

- Tool: `ConformingBlockStructuredFEscheme(extraction=E)`, `block_continuity` (`basis/continuity.py`), `hermite_bezier_cell_mesh`.
- Script or test: commits 05a0001d5, 5164647fd (S4), 1aa61d88f (S6), cb2b04411 (S9); no script path recorded. Suites green at that date: JAX 4997 tests.
- Machine: not recorded.
- Measured: nested-dissection clusters made the E set-up of 64 patches 0.13 s vs 16.8 s with one dense SVD per interface strip. Jumps 1e-14, C^2 quintic Hessian 5e-15. Poisson L2/H1 rates: HB1 3.6/2.8 on curved patches, B-spline 4.7/3.2, biharmonic 3.98. MG-CG through weighted E on a C^1 annulus: 16-18 its (HB), 22-25 (B-spline); Schwarz 11/13/11. Polar disk with C^1 pole: L2 rate 3.9, MG 14/18/27 its for 2/3/4 levels (growth from the polar aspect ratio). Vertex DOFs: C^2 = 6 for any valence, pole C^1 = 3. Phase 1 (commit 9744a3859): HB sum-factorised JVP 2x slower than the fast engine at n=1-2 but 9x less memory at quintic; 3D MG for HB needs the cell-patch Schwarz smoother (matrix-free set-up by probing took 42 s).
- Conclusion: E is the single route for every solver on containers. Regularity that is reachable depends on the space: C^1 needs B-splines p>=2 or HB n>=1.
- Doc fixes: none.

## 2026-10-30, HB / G^k: program size must not grow with patches or DOFs

- Tool: HB Dirichlet lifting, traced G^1 weights (`basis/traced_continuity.py`), `ExtractionOperator`.
- Script or test: commits d8afb1bbe, 3b336b9ab, 160745704 range.
- Machine: not recorded.
- Measured: HB n=2 Dirichlet lifting compiled > 5 GB (killed) because of nested `jacfwd` chains; truncated Taylor arithmetic plus Dirichlet data computed once per residual: n=1 497k -> 43k equations (6.2 -> 1.2 s), n=2 107k equations 3.3 s 0.85 GB, DOF independent. One vmap per group for container Dirichlet data: n=2 4x4 patches 310k -> 8.9k equations. Patch groups for traced G^1 weights: 25 groups by default because cell AND knot counts differ; harmonised per family into 4 groups: residual 12k -> 2k equations, solve 28.5k -> 13.7k, set-up of E 65 -> 16 s, memory 3.6 -> 1.1 GB.
- Conclusion: group by shape family; never let the program grow with patches. Limits of traced G^1: no vector traces; a guard returns NaN on residual / matching / condition growth; gradients w.r.t. geometry (`ExtractionOperator.with_weights`, `with_geometry`) matched finite differences to 1e-9 on simple cases but FAILED on the JET X-point mesh (10 clusters cond ~1e10). C^2 refused at singular points; MG through the HB frame E works as n=1/2 only (18/20/22 its at n=2); the Hiptmair smoother, `patch_to_global` views and owner on frame E are refused with messages. C^2 work dropped by Franck 2026-10-30.
- Doc fixes: none.

## 2026-11-01, C^1 flux-aligned container set-up is compile-bound

- Tool: `FieldSpace.padded`, `GROUP_STABLE_PLANS` (`galerkin/fem/fast_assembly.py`), `enable_compilation_cache`.
- Script or test: commits 2c3f2cabf, e2035e688, 82f00a138; plasma 81c4f20, 598c54e, 5ba5d88.
- Machine: not recorded.
- Measured: JET C^1 spline set-up 70-125 s vs Q2 0.2 s. Cause: 3397 eager JAX compiles on variable-length batches (cut to 604); the extraction maths was not the cost. Batch padding (minimum length 256): spline r1 29.2 -> ~20 s, r2 47 -> 33.6 s. Grouped sum-factorisation plans (bit identical) -0.7 to -2.6 s. The plan cache was per patch (80 spline, 1929 HB) because the key holds mapping bytes; fix: one probe per patch group (union of zero patterns). Persistent cache (`scimba_jax.enable_compilation_cache(path, min_compile_time=0, max_size=1GB)` or `SCIMBA_COMPILATION_CACHE`, off by default): warm JET r1 10.5 s.
- 2026-11-02 / 11-05 follow-up: the root cause is one XLA program per patch shape (cell counts are static jit keys): JET flux container ~1100 programs, cold 458 s, second solve 0.8 s. Paid: cache eviction fix, lazy coloured-Jacobi colours, persisted admitted MG depth (second process 61 -> 30 s), fewer mesh compiles; JET C^1 cold 279 -> 105 s. A refused coarse MG level costs ~20-22 s. Franck: reducing the number of piece shapes = NO (degrades the mesh); padding with masked cells PARKED; for one parametric family use one vmap over cells with per-cell parameters, no `lax.switch` (a batched switch evaluates all branches).
- Conclusion: count compiled programs before optimising arithmetic. The compilation cache is not a speed-up in timings (Franck 2026-11-27).
- Doc fixes: none.

## 2026-11-04, containers with many patches: `GroupedSchemes` and HB memory

- Tool: `GroupedSchemes` (`galerkin/block_structured_scheme.py`, from 32 patches), `Schwarz(...).freeze(container)`.
- Script or test: commits 843da9bb7, 572e8dfda; full tests/test_jax 4745 passed.
- Machine: not recorded.
- Measured: HB Poisson on the JET fill at 4x48 (16.5k DOFs) used > 6 GB because the program grew with the number of patches (3096 one-cell schemes, 46k arguments, per-patch (144,256) GEMM tables 912 MB, dense Dirichlet partners 49280x255). After: plain CG peak 1.8 GB, frozen Schwarz 2.66 GB (487 its, L2 1.79e-4).
- Conclusion: un-frozen Schwarz still blows up on large containers: freeze it. HB CG+MG at refine >= 2 (57.8k DOFs) was not solved (fine Schwarz smoother set-up > 5.5 GB); auto-freeze and an HB coarse level via `refine_frame_mesh` parked by Franck for the optimisation phase.
- Doc fixes: none.

## 2026-11-02, SIPG / Nitsche face size: harmonic mean instead of max

- Tool: `SIPGFlux(sigma, h=None)`.
- Script or test: commits 117e8821c, e422fd641; guards `tests/test_jax/test_perf_regression.py`, `benchmarks/perf_tracking/track.py`.
- Machine: not recorded.
- Measured: a "library fix" (514ed669c) took the max penalty at faces: MG its on the multi-patch disk 31 -> 38, set-up 4.70 -> 8.0 s. Restored harmonic mean 2/(|F|/|Ka| + |F|/|Kb|): 31 its. Reference of 2026-09-21 (multi-patch disk, weak Nitsche): 105k DOFs MG-Jacobi 31 its, set-up 5.6 s + compile 1.1 + solve 0.35 = 7.1 s.
- Conclusion: keep the harmonic mean unless a correctness fix needs otherwise (Franck).
- Doc fixes: none.

## 2026-11-02, solver choice on flux meshes (Lagrange / B-spline / HB)

- Tool: CG + `MG` against `Schwarz-CG` on 12x128 JET-type meshes.
- Script or test: commits 49f3194c9, e422a6d03, 0c8926e02; plasma 9af1052, 81a5f10.
- Machine: not recorded.
- Measured: CG+MG 15-40 its vs 225-532 for Schwarz (nodal Lagrange with equispaced nodes gives more CG its than Bernstein r=0). JET q3 r1: Schwarz 6x64 2689 DOFs 190 its, CG+MG 15 its (L2 2.2e-3). MG set-up compile 78.7 -> 56.9 s, hierarchy 72.8 -> 41.6 s with `deferred_preparation` for Galerkin coarse levels. Space matrix at refine 1 (Schwarz-CG): Lagrange q1 OK on JET / ITER / MAST-U; B-spline q2 r1 JET killed > 6 GB, MAST-U fails |CE| 4.4e6; q3 r2 OK on all (since superseded: Franck 2026-11-05 dropped regularity 2 on wall meshes and uses r=1).
- Conclusion: Franck's rule "the base is always CG + MG"; Schwarz is the fallback. Missing: Lagrange hanging nodes, non-tensor local refinement.
- Doc fixes: none.

## 2026-11-08, Schwarz stars: why MG iterations grew with refinement on a C^1 pole

- Tool: `Schwarz(stars=True)`, `CellColumns(apart=True)`, `CellStrips`, `SweepGroups` (`solvers/schwarz/`).
- Script or test: commit 16dbc245f, `tests/test_jax/linear_approximation/test_schwarz_stars.py` (7 tests).
- Machine: not recorded.
- Measured: JET B-spline q3 MG its 13/18/22 with refinement (Lagrange Q2 17/24/33), rho(V) 0.47/0.79/0.87, cause the C^1 pole cap (pole cells aspect 41/83/124; stack Schwarz cut the polar ring into 18 stacks with overlap 1). Not the stopping criterion, the coarse correction, the X-point or the wall. Every DOF shared by more than 2^dim subdomains gets one dense or sparse-direct "star" subdomain (second solver group summed with the stacks): B-spline 13/13/13, Lagrange Q2 14/15/17, ITER g1 r3 21 -> 15, MAST-U g1 r2 19 -> 13; set-up +0.2-0.8 s, +0.25 GB. 2026-11-09: in a multiplicative sweep the pole DOF shared by 36 strips forced 40-73 colours; as its own singleton subdomain (`CellColumns(apart=True)`, default) 14 colours, halo 20 -> 6. 2026-11-10 (commits f03c577e9, 186cbfca2): thin-cell bands after dropping the transition rings made Q2 r4 its grow (JET 11, MAST-U 14); strips along the thin direction with overlap measured in LENGTH (0.05, capped at 4 cells), wrapped closed strips and width classes: JET 11 -> 7, ITER 10 -> 7, MAST-U 14 -> 8, warm -30 %.
- Conclusion: the star must NOT be multiplicity-scaled (the scaled version grows). Diagnose the slow mode, then pick the existing subdomain rule before inventing a smoother. Without coarser cells in Q1 use `GDSWCoarse(Subdomains(cells_per_part=25))` as coarse (plain CG 3800 its at JET r1).
- Doc fixes: none.

## 2026-11-09, Galerkin coarse levels are the default on cell-list MG

- Tool: `MG(..., coarse_blocks=...)`, `CellProjector`.
- Script or test: commit d7d4a621b (Galerkin default).
- Machine: not recorded.
- Measured: the earlier "Galerkin bug" (185 its vs 32 rediscretised, NaN) came from coarse levels keeping Dirichlet columns, making a non-symmetric level; fix: `column_scale` on Dirichlet columns in the cell projector. Rediscretised levels also need a coarse geometry and the discrete Q2 coarse geometry folded in 22 cells on the old mesh.
- Conclusion: Galerkin by default, no coarse geometry needed (decided by Franck 2026-11-09).
- Doc fixes: none.

## 2026-11-10, warm-solve speed and the refresh path on JET meshes

- Tool: `SweepGroups`, fused local residual, `utils/indexing.py` in-bounds gather, `MG.refresh_plan`, `use_stable_plan()`.
- Script or test: commits b078229e3, 5e913de0f (warm), 3aac5d208, 9c6926b98, a3b5205ac, e4841a420, 7d86a27dc (refresh); 25 refresh tests.
- Machine: not recorded.
- Measured: per-colour arrays with local residual rows and fused multiply-sum: Lagrange Q2 JET g1 r3 warm 6.0 -> 1.43 s (0.068 s/it), r4 chain 14.0 -> 2.9 s, HB r3 2.95 -> 1.04 s; fused local residual -20 % V-cycle; in-bounds gather/scatter V-cycle ops 10.9k -> 7.1k, compile 2.8 -> 2.0 s. With `local_residual` the sweep smooths the set-up operator (matters for Newton with a frozen cycle). Mixed precision (f32 preconditioner in f64 CG) -25 % but postponed (eager cast raised compiles 47 -> 187). Refresh (host pattern once, jitted numeric refresh of Galerkin products and local inverses, 0 compiles, equal to fresh to 1e-13): JET r2 warm 0.33-0.51 s vs relinearise 1.0-1.4 s; r3 0.80-0.87 vs 2-2.5 s; plan tables passed as device args (HLO 248 -> 0.57 MB); next-equilibrium re-solve on JET c0 1.35-1.40 s, 0 compiles (first refresh 8.7 s). r4 refresh still > 4 GB. Refused loudly: rediscretised and FAS. Open: Robin / transmission local problems, Kronecker patch solves, FrozenSchwarz + GDSW, Fourier hierarchies; a second MG set-up call still recompiled 6-7 small programs on 2026-11-12 (0.2-0.6 s Lagrange, ~2 s HB).
- Conclusion: use the refresh path for any sequence of operators on a fixed mesh (implicit MHD steps, inverse loops).
- Doc fixes: none.

## 2026-11-07, compile count independent of cells; cold-time levers that held

- Tool: cell family path (`meshes/cell_family.py`, `CELL_BATCHING="auto"|"group"`), banded Schwarz local solver, `NestedDegreeTransfer`.
- Script or test: commits a36f068f6 .. f6a7214c1, e5b556d63, bf35b2f84 (set-up program cap 75 in a test), 3ac197d73, 00e95839d, e881d2ab6.
- Machine: not recorded.
- Measured: MG compiles 382-573 -> 104-153, error computation 17-43 s -> ~1 s, JET g1 r2 cold 137 -> 99 s (pass 1) -> ~20 s after six perf passes (programs 209 -> 85; pass 4: JET 29.9 s, ITER 30.0, MAST-U 37.6; pass 6: 20.1/20.4/26.4). Paid: banded Schwarz local solver (JET factors 2.25 -> 0.3 GB, peak ~2.1 GB), separator-bisection dissection (coarsest 7.6 -> 0.7 s), transfer through weighted E (warm 20.5 -> 12.3 s), eager flatten of `ScimbaPytree` cached by identity (583k -> 264k calls), `NestedDegreeTransfer` (Q1 under Qq: JET Q2 set-up 93 -> 2 s), parallel host set-up (25.2 -> 20.1 s). Did not pay: pole-cluster sparse SVD rewrite (tried 3x), XLA `backend_optimization_level=0` (~10 %), `operator_source` opt-in (unsafe default), 2x base mesh.
- Conclusion: Franck's rule 2026-11-07: cold Poisson ~35 s is fine, compile must not grow with cells (may depend on patch families). Measure memory with `phys_footprint`, not RSS.
- Doc fixes: none.

## 2026-11-12, Schwarz-CG on ITER Q2 c0, and batched (vmap) MG solves

- Tool: `Schwarz`, `GDSWCoarse`, `RGDSW`, `krylov.preconditioner_for`; `solve_batch`.
- Script or test: commits 0bd76569b, 5ac2501df (Schwarz), c24917f1a (batch); runs not in repo.
- Machine: 12-core M3 Pro CPU, float64.
- Measured: one-level Schwarz-CG 54/165/no convergence before the symmetric multiplicative sweep fix; after: one level 29/64/85, GDSW 64 parts 15/30/33 (r3 4.3 GB), RGDSW 17/32/36, MG 6/6/7 (r1/r2/r3). Schwarz + Nicolaides on DG: 150-5000 its, Q2 r2 > 11 GB. Batch: vmap over members with their own operator gives 1.7-2.3x (sources only 2.6-3.2x, FWI 3.9x) against a fair jitted loop; "32x" figures came from eager loops; DG magneto with a shared operator 75-95x (one LU + 100 RHS). Reasons: vmapped CG waits for the slowest member, CPU kernels memory-bound, dense coarse LU 45 % of the cycle, ~120 MB per member from batched assembly point tensors.
- Conclusion: MG is the recommended solver on these meshes; compare a batch against a jitted loop (an eager loop inflates the gain).
- Doc fixes: none.

## 2026-11-16, spline de Rham on JET strips: H1 MG, ASP H(curl), vector MG flatness

- Tool: `CellStrips`, `PatchLines`, `spline_auxiliary_space` (`solvers/spline_auxiliary_space.py`), `SplineSupportStars`.
- Script or test: commits 6c384efba (P3), 726088acc, 509ba4f56, bbf5936a6, 31c620bf2, caa6e6657 .. 363ac0d6a, f04fd6820; plasma 922e206, a11e732.
- Machine: not recorded, CPU.
- Measured: vector MG requirement from Franck (essential for MHD): iterations flat in h for H(curl)/H(div), mono and multipatch, graded; mild growth in p accepted. Measured before ASP: H(curl) one patch graded p=5 23 -> 43, O-grid graded p=5 39 -> 92, T-junction 39 -> 75; one patch uniform p=5 17 -> 39; cause mainly the degree. Hiptmair on splines worse (23/26 at p3, 101/142 at p5 vs AFW stars 11/13, 23/43). JET H1 MG with cell closures not flat (28/46, aspect 30-110); `PatchLines` 10/12/15; `CellStrips` crossing segment interfaces flat: JET p=2 4/5/5, ITER 4/5/6 at n=2/4/8. ASP H(curl) JET 16/16 (closures 26/41); tau sweep flat from 1e-4 to 1e4 (7-8 its). Cold set-up JET p=2: H1 5.0/6.1/11.0 s at n=2/4/8 (was 38/42/60), 55/56/60 compiles; ASP 12.5/17.3 s at n=2/4 (was 45/64). n=8 stays under 6 GB with float32 strips (thin margin). Chebyshev degree 3 default, 6 optional. ASP apply 130 ms = ~36 matvecs. Field-weighted ASP for c^2(psi) contrast 100: 46-82 its vs 210-461 mean-weighted. A first "not flat" report was a benchmark CLI bug (smoother option not forwarded).
- Conclusion: use ASP for H(curl)/H(div) on splines, `CellStrips` for H1; always check the benchmark CLI forwards the smoother option.
- Doc fixes: none.

## 2026-11-08, mapped geometry: analysis cells must contain the map knots

- Tool: aligned flux meshes (`cell_knots` in plasma), spline maps.
- Script or test: plasma 7307334; session scratchpad `fillgeo` (not kept).
- Machine: not recorded.
- Measured: low rates on aligned meshes (Q2 r2 -> r3 L2 rate 1.2-2.3, B3 1.2-1.7, Q1 at theory) came from the best approximation (the solver was fine): spline map knots INSIDE analysis cells (0.4-8 per cell) make u o F non-polynomial in a cell. Excluded: solver tolerance, quadrature +2, pole/cap. JET c0 L2 r1 Q1 4.0e-2 -> 2.3e-2 after cells-on-knots.
- Conclusion: analysis breaks must contain the map knots (IGA rule); "refine" is a subdivision factor, so the rate r2 -> r3 is ln(e2/e3)/ln 1.5 (decided by Franck 2026-11-08, option 1).
- Doc fixes: none.

## 2026-11-08, generalised blocks for splines and continuity tolerance

- Tool: `MacroMesh.from_segments`, `SAME_CURVE_TOL` (`basis/continuity.py`).
- Script or test: commit b14bd96ac (tolerance); notes `notes/splines_generalized_blocks_plan.md`.
- Machine: not recorded.
- Measured: JET 14 patches became 337-1900 pieces (x2.6-3.6 slowdown, 20 -> 80 s) only because of block restrictions (uniform cells per block, whole-edge interfaces). With two break vectors per block and interfaces by segments: 869 pieces -> 14 blocks, DOFs 18650 -> ~6000. `continuity.py` raised "no preimage (distance 2.29e-10)" on MAST-U r3; fit noise is 4e-13..2.8e-10; fix: acceptance `SAME_CURVE_TOL` 1e-8 relative. JET c0 extraction is fragile at a rank gap (5.3e-8 kept vs 2.8e-9 dropped moved its 87 -> 88).
- Conclusion: Franck allowed relaxing the block API provided old cases pass (C^2 inside blocks, double-knot fallback at segment ends).
- Doc fixes: none.

## 2026-11-06, interpolation spaces (Lagrange, B-spline, HB) and the cell locator

- Tool: `BlockCellLocator`, `BSplineInterpolationSpace(coefficients="collocation")`.
- Script or test: commits 50502e24a, deba61113.
- Machine: not recorded.
- Measured: rates OK. `BlockCellLocator` picked the wrong patch for 488 of 1996 JET points (corner-plane polytope of curved patches covers neighbours); fixed with 4^d blocks per patch planes, candidates=2, batched rounds: disk 20k points 0.0215 -> 0.008 ms/pt, 134 -> 1 compile. Limits: clamped Newton fails on strongly sheared maps; unprepared location 0.35-0.6 ms/pt, prepare compile 45-110 s on JET before the fix. The quasi-interpolant is refused for semi-Lagrangian use (collocation with a periodic cubic spline instead).
- Conclusion: known bug (2026-11-06, open then): batched `evaluate` of the interpolation space has zero derivative w.r.t. the points (the fit uses `evaluate_pointwise`).
- Doc fixes: none.

## 2026-11-03, analysis-suitable G^1, analytic mapping inverses, Dirichlet trace on splines

- Tool: `make_analysis_suitable` (`mapping/analysis_suitable.py`), `BSplineDofMap.dirichlet_trace_solver`, `VariablesFE.dirichlet_trace_values`, `FunctionQuadMapping(inverse_function=)`.
- Script or test: commits 9f24982d6, e504a7893 (AS-G^1), aa8ae66b0..d49da160f, 4235f11c6 (inverses), 18d40f50b (containers), 51a9cbcb4 (mono-patch).
- Machine: not recorded.
- Measured: `make_analysis_suitable(macro, vertices, ring=1, ...) -> (MacroMesh, report)` on valence 3/5/6 stars: gluing defect <= 1e-13, geometry deviation 3e-4..4e-3, Poisson L2 rate ~4, plate H^2 rate 5; ring >= 1, non-convex, dense SVD ~5 s per 20 patches. On a real wall corner the exact-wall construction was near-singular (5 of 7 JET corners infeasible or folding): the wall is relaxed instead. Inverses: `Bilinear` exact; analytic inverse cost 85-100 ms -> 0.6 ms per 1e5 points; wide polar sectors (> 300 deg) need an `inverse_function`; a bilinear inverse seed `sqrt(max(disc,0))` produced NaN in reverse mode (H1 errors now at unit-cell quadrature points, `stop_gradient` on the Newton start; JET 6x64 H1 NaN -> 0.1952). Dirichlet on B-spline containers: Greville values are a 2nd-order trace amplified x5 by the gluing weights, Poisson rate stuck near 1.8 at p=3; fix: collocate the glued trace at all held rows (dense pinv per boundary curve), mono-patch p=3 rate 1.79 -> 4.56. Gaps: `pointwise.py`, `block_structured_fe_scheme.py`, vector elements, HB weighted rows. Also: `_check_redundant` raised on 8-cell plates because `continuity_extraction._snap` leaves ~1e-14 fill undone past the absolute floor 1e-12 (fix: ignore entries < 1e-9 x row max; a relative floor is the deeper fix, not done).
- Conclusion: Franck chose the generic AS-G^1 construction (option A) over C^0 at extraordinary vertices. Always check the Dirichlet trace order when a rate stalls below p+1.
- Doc fixes: none.

## 2026-11-26, sparse direct: ordering is the CPU lever; Schwarz sparse local solves

- Tool: `SparseDirect`, `CsrPlan`, `MG(coarse="auto")`, `Schwarz(local_solver="auto")` (`sparse_patch_plan`, `BANDED_MIN_WIDTH`).
- Script or test: commits 4a83f06ce .. 577128570, 2cb322e05, 304389168, c220435d5 (FFI); 9affbba02, b601ab656, 21c28a7a0 (Schwarz); spike `wip_ffi/` (not in repo).
- Machine: M3 Mac CPU.
- Measured: with the FFI SuperLU solver the per-application time equals the `pure_callback` path (< 1 ms difference); the lever is the column ordering. MMD on A^T+A vs SuperLU default COLAMD on the JET reduced MHD operator: COLAMD > 6.2 GB killed, MMD 2.6 GB (wall 77k unknowns 4.6 GB, solve 70 ms). MMD is automatic when >= 90 % of the pattern is symmetric. vmap over right-hand sides x1.35; batch of same-pattern matrices on the XLA thread pool 4 x 20k: 1.23 s vs 2.68 s one by one; factor 20k 0.67 s, 45k 9.9 s; gradient w.r.t. matrix values through `custom_linear_solve` agrees with dense / finite differences to 1e-12. Schwarz `local_solver='sparse'|'auto'|'inverse'`: `auto` takes sparse if 12 sum nnz(L+U) < 8 sum(r_i w), only for patches >= 512 wide (stars stay dense). JET S sep k=1 restricted, 32 subdomains: dense 0.93 GB / 9.1 ms vs sparse 0.40 GB / 4.3 ms, same 25 its; 16 subdomains: dense killed > 6.3 GB, sparse 0.47 GB / 5.1 ms (24 its).
- Conclusion: use `coarse="auto"` and `local_solver="auto"`. Traps: (1) the callback `SparseDirect` has no GPU, vmap over matrices, gradient or torch (reference path only), and `MG(coarse="sparse")` refresh in one jit works with the FFI on CPU only; (2) pytrees leaving jit carry the first call's owner of a factor slot (recreate the freed slot + `with_owners_of`); (3) Linux wheels: native build must pin jax/jaxlib 0.10.2 (FFI API 0.3) or registration fails against the CI runtime; (4) cuDSS factors in f64 under x64, an f32 rhs is cast to f64 and back.
- Doc fixes: `methods/fem.md` section 6 (ordering, `local_solver="auto"` rule).

## 2026-11-27, hexahedral meshes from a CAD / OBJ surface; large 3D Laplacian extra rows

- Tool: `gmsh_hex_from_surface`, `split_simplices` (liver example), `benchmarks/benchmarks_jax/geometries_3d/large_laplacian.py` (`--geometry box|disk`).
- Script or test: commits d09f2369e, e61dec17b, 3dbb7573c (hex); 75e846c96 (Laplacian).
- Machine: M3 Mac 36 GB, CPU, CG tol 1e-8, MG V(2,2) damped Jacobi, Galerkin, `coarse="sparse"`.
- Measured: gmsh refine of tets into hexes folded 45 hexes on the liver mesh (octet truss 63); the own affine split of tets into 4 hexes is robust, then quadratic tets plus `curve_split` for curved hexes. Q1 locks (28 % too stiff at nu 0.45; 4.92 vs 6.80 mm at 0.05 N), Q2 default. Laplacian: Q3 n=40 1.77M DOFs 4 levels (coarse 4096) set-up 3.0 s, solve 0.49 s, 6 its, peak 2.7 GB; Q3 n=48 3.05M DOFs 3 levels set-up 4.2 s, solve 1.10 s, 4 levels 3.2 / 0.98 s, peak 11 GB; Q1 n=128 2.15M: 4 levels set-up 8.8 s, solve 0.40 s, 4 its; 3 levels (coarse 35937) 5.4 / 0.34 s; Q1 n=144 4 levels 12.6 / 0.27 s, 3 its, peak 20.3 GB. A dense coarse LU at 3 levels on Q1 n=128 was killed at 17.5 GB.
- Conclusion: scimba has no tetrahedral cells (P1 appears only as an MG coarse Galerkin level); adding tets is ~1-2 weeks. Memory lever left above 3M DOFs: per-cell storage of Q3 fine-level blocks (matrix-free / sum factorisation).
- Doc fixes: none.

## 2026-11-30, eager vmap in set-up is the dominant hidden compile cost

- Tool: eager `vmap` in `_over_points` (`galerkin/fem/fast_assembly.py`, also `sum_factorisation.py`).
- Script or test: commit 5acb40328 (tests/compile-cuts), compile-count plugin in a scratchpad.
- Machine: not recorded.
- Measured: `_over_points`, reached through `_fast_blocks_and_rows` / linearise in a Newton solve, produced 50-75 eager programs per build or solve. Earlier: eager `assembly_scheme()` residual 393 programs (liver, 7.9 s -> one module-level jit 3.3 s), eager projections. A jitted network forward was measured slower and kept eager (2026-11-16).
- Conclusion: a fix (jit `_over_points` with the scheme as a pytree or value-keyed static) got the go on 2026-11-30; result not recorded. CI cache: empty cache 45 min vs 30 min with a warm cache (2026-11-17); CPU / GPU round-off differs, so tests need tolerances (see the test rules in `README.md`).
- Doc fixes: none.

## 2026-11-30, MG coarse solve chosen by size (dense vs sparse LU)

- Agent / task: Franck decision after a newcomer agent hit 134 s / 12 GB with a 29k-DOF dense coarse LU (Helmholtz CSL, N=240).
- Tool: `MG(coarse="auto")`, `multigrid.auto_coarse`, `DENSE_COARSE_BYTES` (32 MB), `DENSE_COARSE_LIMIT` (2 GB), `BorderedSparseLU`
- Script or test: tests/test_jax/linear_approximation/test_multigrid_coarse_auto.py (11 tests, ~7 s), branch fix/mg-coarse-auto commits fc0c8cde7, e4a5cdd0b
- Machine: Apple M-series CPU, float64, scimba-native built locally
- Measured (warm set-up / one apply, 2D Q1 Laplacian coarse level): n=1024 dense 0.018 s / 0.54 ms, sparse 0.011 s / 0.09 ms; n=2116 0.044 s / 1.7 ms vs 0.006 s / 0.10 ms; n=4096 0.45 s / 4.5 ms vs 0.015 s / 0.18 ms; n=8281 3.0 s / 12 ms (+1.6 GB peak) vs 0.022 s / 0.31 ms; n=20164 sparse 0.066 s / 1.0 ms (dense extrapolated ~45 s, ~10 GB).
- Conclusion: sparse wins from ~1k DOFs on CPU with native; dense kept below 2048 DOFs (no native dependency, any precision, cheap). Without native, guard at ~2 GB instead of silent allocation.
- Doc fixes: methods/fem.md pending section

