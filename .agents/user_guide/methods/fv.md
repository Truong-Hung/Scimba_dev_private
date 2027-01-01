# Finite volumes (FV), JAX backend

Read `../README.md` first. Code: `src/scimba_jax/linear_approximation/finite_volume/` (notes: `NOTES.md`, `hyperbolic/NOTES.md`; math: `doc_math/01..04_*.html`). Paths below are relative to `src/scimba_jax/` unless they start with `examples/`, `tests/`, `benchmarks/`.

## 1. What it is, when to use it

Cell-centred, one state per cell (`VariablesFV`): a DG space whose basis is the constant, with its own lighter code path (`finite_volume/NOTES.md`). First order in space by default, second order with `reconstruction=` (MUSCL). Explicit time only. Fluxes are written in the frame of the face normal, so one class serves 1D and nD, Cartesian, gmsh unstructured, block (O-grid) and surface meshes.

Use it for: robust shock capturing at low cost, steady transonic Euler by pseudo-time marching, transport on arbitrary meshes, two-point-flux diffusion on orthogonal meshes. Do not use it when high order smooth accuracy, implicit time stepping, well-balanced gravity or shallow water bathymetry, or multigrid are needed: use DG (`dg.md`). The FV package is thin on solvers: no multigrid, no implicit time scheme, one preconditioner (point Jacobi).

## 2. Key objects and files

| concept | class / function | file |
| --- | --- | --- |
| cell state | `VariablesFV(mesh, nb_variables=1, projection="average"\|"center")` | `linear_approximation/variables/variables_fv.py` |
| scheme | `FiniteVolumeScheme(model, variables, flux, *, assemble_first_order=True, assemble_second_order=True, assemble_reaction=True, assemble_source=True, boundary_scale=None, reconstruction=None\|"muscl"\|MUSCLReconstruction)` | `finite_volume/finite_volume_scheme.py` |
| elliptic alias | `EllipticFVScheme` (same class, TPFA flux, first-order and reaction off) | same |
| model | `AbstractPhysicalConservativeModel(pde)` or `.from_pde(pde, dirichlet=)`, then `add_boundary_condition(side, cond)` | `physical_models/abstract_physical_conservative_model.py` |
| PDE | `AbstractConservativePDE` (`construct_F`, `construct_A`, `construct_R`, `construct_rhs`), `ConservationLawPDE(flux_fn, dim=)` | `physical_models/abstract_conservative_pde.py` |
| time | `TimeDiscreteFVscheme(spatial_scheme, butcher_tableau, dt)`; `initialize(u0)`, `solve`, `solve_final(dofsl, t0=, nt=)` | `finite_volume/time_discrete_fv_scheme.py` |
| steady march | `march_to_steady_state(scheme, dofsl, wave_speed, cfl=0.8, n_steps=10000, report_every=500, tolerance=1e-8, verbose=True)`, `local_time_steps` | `finite_volume/steady.py` |
| patches | `BlockFiniteVolumeScheme(block_mesh, schemes, flux=None)` | `finite_volume/block_finite_volume_scheme.py` |
| preconditioner | `FVJacobiPreconditioner(eps=1e-14)` | `finite_volume/preconditioner.py` |

## 3. Spaces, reconstructions

Space: one cell average per cell, `projection="average"` (default, quadrature average of the initial function) or `"center"` (cheap, affine symmetric cells only). Initial state: `scheme.initialize(f)` with a pointwise function.

MUSCL (`finite_volume/reconstruction.py`, 2026-11-29): `MUSCLReconstruction(limiter=BarthJespersenLimiter(), variables=None, positivity=True, inverse_distance=True)`.

| limiter | scope | note |
| --- | --- | --- |
| `BarthJespersenLimiter()` | any mesh (default) | strict; used for 2D explosion and NACA(Venkat) |
| `VenkatakrishnanLimiter(k=0.3)` | any mesh | smooth, differentiable, for steady marches |
| `MinmodLimiter()`, `MCLimiter()`, `VanLeerLimiter()` | axis-aligned Cartesian only, refused elsewhere | MC is the sharpest of the three on Cartesian |

`variables="primitive"` reconstructs `(rho, v, p)` through the PDE's `to_primitive` (picked automatically when the PDE defines it), `"conserved"` otherwise. `positivity=True` falls back to cell averages on a cell with inadmissible face states (`pde.admissible`); the time step must keep the means admissible (CFL <= 1/2 with SSPRK). Gradients: weighted least squares over face neighbours and mirror ghost cells, exact on linear fields on any mesh. `BlockFiniteVolumeScheme` refuses MUSCL (`NotImplementedError`).

## 4. Meshes

| mesh | use |
| --- | --- |
| `cartesian_mesh([nx, ny], quad_order=, bounds=)` | shifted-slice fast path for faces (`face_layout.py`) |
| `UnstructuredMesh` from gmsh (quads) | NACA0012 (`euler_naca0012_2d.py`), disk transport |
| `BlockStructuredMesh` + `BlockFiniteVolumeScheme` | five-patch O-grid (`transport_rotating_gaussian_2d.py`) |
| `ManifoldMesh` | runs unchanged (cubed sphere); the shallow water FV application lives in the scimba-climate-dev repository |

Boundary sides are named (`"west"`, `"east"`, `"south"`, `"north"`, `"boundary"`, or labels added with `mesh.label_boundary`). Conditions: `Dirichlet(g)` (ghost state), `Wall()` (mirror, PDE `reflect`), `Transmissive()` (ghost = interior trace), all in `physical_models/weak_boundary_conditions.py`; `Neumann` for the TPFA diffusion flux.

## 5. Fluxes and models coded

First-order Riemann fluxes, `finite_volume/hyperbolic/` (exported from `finite_volume.hyperbolic`):

| flux | problem | notes |
| --- | --- | --- |
| `RusanovFlux(wave_speed)` | any scalar law or system | `wave_speed(model, state, context)` bound |
| `HLLFlux(wave_speeds)` | any | `(S_L, S_R)` callable |
| `UpwindFlux(normal_speed)` | linear transport | `b.n` callable |
| `BurgersGodunovFlux()` | Burgers | exact Godunov |
| `EulerRusanovFlux(gamma)`, `EulerHLLFlux(gamma)` | Euler nD | Davis bounds, scalar-optimised (primitives computed once per side) |
| `EulerHLLCFlux(gamma)` | Euler nD | restores the contact; the tangential velocity rides with the contact |
| `EulerRoeFlux(gamma, entropy_fix=0.1)` | Euler nD | Roe averages, Harten fix on the acoustic waves |
| `GodunovFlux(riemann_flux, boundary_state=None)` | wrapper for any Riemann callable | `finite_volume/flux.py` |
| `TPFADiffusionFlux()` | diffusion | consistent on orthogonal meshes (`A`-orthogonal for tensors) |

Helpers: `euler_wave_speed(gamma)`, `euler_hll_wave_speeds(gamma)`. The assembler hands each flux the face context (`FVFaceContext`: normal, centre distances, physical flux `F(u)` and, when the PDE overrides `normal_flux(w, n)` (`has_fast_normal_flux`), `F.n` in closed form).

Models (`physical_models/conservative_pde/`): `EulerPDE(dim, gamma=1.4, gravity=None)` (gravity as a reaction term `R = -S`, `S = (0, rho g, rho v.g)`), `RadialEulerPDE` (geometric source, 1D radial reference), `IsentropicEulerPDE`, `LinearizedEulerPDE`, `ShallowWaterPDE(dim, gravity, bathymetry, args)`, `ConservationLawPDE`. Shallow water through FV: the PDE exists and `normal_flux` is tested (`tests/test_jax/physical_models/test_normal_flux.py`), but no FV shallow water example, well-balanced reconstruction or bathymetry-aware flux exists in this repository. Gravity Euler is NOT well balanced (section 10).

A new law: subclass `AbstractConservativePDE` (see `Poisson2D` in `examples/examples_jax/vf/elliptic_2d.py`), write `construct_F` composed with the state (`(lambda w: ...) << u`, so the same object works for FV, `HyperbolicFluxDG` and PINN residuals), optionally `normal_flux`, `reflect`, `to_primitive` / `to_conserved`, `admissible`. For any scalar law, `ConservationLawPDE(flux_fn)` plus `RusanovFlux` / `HLLFlux` is enough (`vf/hyperbolic/burgers_1d.py`).

## 6. Time integration and solvers

- Explicit tableaux only (`TimeDiscreteFVscheme` raises `ValueError` otherwise, and rejects IMEX): `build_explicit_euler_tableau`, `build_rk2_tableau` (Heun, the SSPRK2 of the MUSCL examples), `build_ssprk3_tableau`, `build_rk4_tableau` (`time_discrete/butcher_tableau.py`). One `spatial_rhs` evaluation per stage (cached). `solve_final` keeps `O(n_dofs)` memory, `solve` returns the history.
- CFL: first-order Euler explicit `dt = 0.8 h / S` (Sod example, `S = 2`), MUSCL + SSPRK2 `CFL = 0.45` (means stay in range for CFL <= 1/2); 2D unsplit `dt = CFL / (S (1/dx + 1/dy))` (Rayleigh-Taylor, CFL 0.6). `S` must bound `|v| + c` over the WHOLE run, not just the initial data (Sod: star state 1.93, bound 2.0).
- Steady: `march_to_steady_state` (forward Euler, local step per cell `dt_K = cfl sqrt(|K|) / (dim S_K)`, module-level programs so a second march compiles nothing), then optionally `FiniteVolumeScheme.solve(scheme, ...)` Newton-Krylov (GMRES) as a finish.
- Elliptic FV: `EllipticFVScheme.solve(scheme, solver=LinearSolve(tol=1e-12))` (dense, autodiff Jacobian) or `LinearKrylov(tol=, preconditioner=FVJacobiPreconditioner(), max_iter_linear=)` (`examples/examples_jax/vf/elliptic_2d.py`).
- Batching: nothing FV-specific is written; parameters as `jnp` leaves follow the global rule. No implicit time stepping on purpose: an implicit stage needs a nonlinear solve (`NOTES.md`).

## 7. Preconditioners

Only `FVJacobiPreconditioner`: exact point Jacobi, one JVP per graph colour of the cell adjacency (components of a vector state get distinct colours), no dense matrix. For elliptic FV. No MG, Schwarz or block preconditioner is wired for FV in this repository.

## 8. Optimisers

None (no learned FV part; FV residuals are differentiable through the scheme, `solve` has implicit differentiation as any `Galerkin` subclass, and `BlockFiniteVolumeScheme` shares one model so natural-gradient Gram matrices are not singular).

## 9. Performance options

| option | effect |
| --- | --- |
| `face_layout.FVFaceLayout` (automatic) | on a Cartesian `Mesh` with a grid-consistent face table: two slices per axis and shifted adds instead of gathers; `FVFaceLayout(mesh, structured=False)` forces the indexed form (oracle). 40 000 cells: shifted adds 0.057 ms against 0.32 ms for the gather table (NOTES, 2026-11-29). |
| `assemble_first_order / second_order / reaction / source` | static flags: disabled terms vanish from the trace. Turn off what the model lacks (Sod example sets second order, reaction, source False). |
| `quad_order` of the mesh | number of face quadrature points; one point (`quad_order=1`, face midpoint) is enough for second order on straight faces and cut the RT step 22 -> 7 ms (NOTES). |
| `reconstruction=` | cost: MUSCL MC primitive 7.8 ms against 3.1 ms P0 per rhs on 100x400 (NOTES, before the perf pass). |
| `mesh.request_storage` (`STORAGE_NEEDS = "all"`) | face and volume geometry stored; pays for Newton, Jacobians and isolated residuals (22 -> 0.13 us per cell), nothing in a `scan` loop (the scan hoists geometry). On a degree-8 O-grid the storage loses at 5 120 and 20 480 cells and wins at 46 080. |
| compile count | independent of the mesh size (tested); a second march or identical rebuild compiles 0 programs except where the model holds a new `lambda` (use module-level functions for Dirichlet data). |
| Sod / explosion are float64 on CPU | `benchmarks/perf_tracking/fv_pipeline.py` is the instrument (one process per case, step ms, cold s, compiles, footprint). |

Measured after the 2026-11-29 perf pass (Apple M-series CPU, float64, loaded machine, +-10 %), step times in `finite_volume/NOTES.md`, section "After": Sod P0 HLLC 200 cells 0.0032 ms; explosion P0 HLLC 40 000 cells 2.13 ms, MUSCL Barth-Jespersen SSPRK2 14.2 ms; NACA P0 HLLC 12 542 cells 0.793 ms, MUSCL Venkatakrishnan march 2.10 ms; 65 054 cells 4.01 and 14.3 ms; cold 0.5 to 6.7 s, step compiles once.

- **Riemann solver arithmetic is the FV step cost (2026-11-29).** A closed-form `normal_flux(w, n)` alone gave no step gain with HLLC (XLA already drops unused work); rewriting the Euler solvers on scalar components (primitives once per side, one star state, one stack) gave 1.2x to 2.6x per step (HLLC explosion 1.71 -> 1.03 ms, RT 6.7 -> 4.07 ms; Roe 2.7 -> 1.2 ms). Use `EulerHLLCFlux` / `EulerRoeFlux` / `EulerHLLFlux` / `EulerRusanovFlux` for Euler, and write any new system flux the same way. Evidence: `methods/logs/fv.md`, FV NOTES.

## 10. Known traps

- The scheme needs `wave_speed` / CFL bounds valid over the whole run; a bound taken from the initial data blows up (Sod star state).
- Limiter of a cell must include the cell itself in its range: an extremum cell got a negative `phi` (reversed slope, anti-diffusion) in the first version; fixed by clipping, guarded by a one-cell spike test.
- Directional limiters (minmod, MC, van Leer) are refused on non Cartesian meshes; use Barth-Jespersen or Venkatakrishnan there.
- Without mirror ghost cells at walls the Rayleigh-Taylor bubble lagged along the wall (interface at 0.53 against 0.58); the ghosts are now built in, no option to turn off.
- Gravity Euler is not well balanced: a hydrostatic isothermal column (`p = rho = exp(-g y)`, g = 0.1, walls) drifts at first order, max `|v|` at t = 1 for h = 1/8, 1/16, 1/32, 1/64: P0 8.5e-3, 4.7e-3, 2.5e-3, 1.3e-3; MUSCL 5.4e-3, 2.7e-3, 1.3e-3, 6.6e-4 (NOTES). The imbalance sits in the wall cells (the mirror ghost carries the cell pressure).
- First order NACA0012 does not reach the reference lift and drag (see section 11); Newton on the first-order residual buys little (five steps reduce `|F|` by x0.41 from a rough state, x0.89 from a converged one): the local pseudo-time march is the solver.
- On the cubed sphere the two cells of an edge do not share a co-normal; the left one is used for both sides (conservative, mass to 1e-16); truncation error is O(1) on the cells along the cube edges, still first order convergent.
- `TimeDiscreteFVscheme` has no implicit tableau; a stiff source needs DG (`dg.md`, `TimeDiscreteDGscheme`) or a smaller step.
- A Dirichlet datum given as a fresh `lambda` per build recompiles the time loop (Sod and explosion: 1 extra compile per rebuild).
- `BlockFiniteVolumeScheme`: the interface flux must be a different object from the patches' own; the patches must assemble the same terms; second-order interface flux exists (it was silently missing once, 73 % discrepancy).

- Selecting a whole state vector with `where(scalar_condition, u_left, u_right)` inside the jitted FV step produced garbage energy (~1e17) while the same code was correct eager; select component by component (see `methods/logs/fv.md`, 2026-11-29).

## 11. Evidence-backed numbers

- Sod, N = 200, density L1 against the exact Riemann solution, first order (CFL 0.8) to MUSCL MC primitive + SSPRK2 (CFL 0.45): Rusanov 1.56e-2 to 3.5e-3, HLL 1.05e-2 to 2.7e-3, HLLC 9.6e-3 to 2.6e-3, Roe 9.3e-3 to 2.4e-3; script 2.9 s to 3.7 s (`examples/examples_jax/vf/hyperbolic/euler_sod_1d.py` docstring, README).
- Cylindrical explosion, 200 x 200, density L1 on the two rows next to the axis against the radial reference: first order to MUSCL Barth-Jespersen primitive SSPRK2: Rusanov 3.1e-2 to 4.9e-3, HLL 2.2e-2 to 3.6e-3, HLLC 1.9e-2 to 3.3e-3, Roe 1.8e-2 to 3.1e-3; time per flux 0.9-1.4 s to 8-12 s (finite_volume NOTES, vf README).
- NACA0012 M = 0.8, alpha = 1.25 deg, first order HLLC, graded gmsh mesh: 5 700 cells (h = 0.01c at the wall, 8 s) C_L 0.252 / C_D 0.049; 21 700 cells (h = 0.005c, 21 s) C_L 0.310 / C_D 0.034; reference Vassberg-Jameson 0.3541 / 0.0223 (`euler_naca0012_2d.py` docstring). The README row table contains an unfilled `NACA_ROWS` placeholder.
- Rayleigh-Taylor 100 x 400 to t = 8.5, MUSCL MC primitive HLLC, walls: CFL 0.4 gives 48 880 steps, 471 s; CFL 0.6 gives 32 580 steps, 314 s, same figure, mass to 1e-16; the first-order scheme shows no Kelvin-Helmholtz roll-up (NOTES).
- DG against FV on Sod, 64 cells (DG P2 HLLC SSPRK3 with artificial viscosity, `dg_hyperbolic` benchmark, run 2026-09-25): density L1 4.68e-3 (see `dg.md`); the FV numbers above use 200 cells, so they are not at equal DOFs.

## 12. Closest examples, benchmarks, tests

Examples (`examples/examples_jax/vf/`): `elliptic_1d.py`, `elliptic_2d.py` (TPFA, dense and Krylov + Jacobi, mesh convergence); `hyperbolic/burgers_1d.py` (Rusanov, HLL, exact Godunov, shock speed 0.375), `transport_rotating_gaussian_2d.py` (gmsh quads and five-patch O-grid, upwind), `euler_sod_1d.py` (`--muscl`), `euler_cylindrical_explosion_2d.py`, `euler_naca0012_2d.py` (steady, `march_to_steady_state` then Newton-Krylov), `euler_rayleigh_taylor_2d.py` (gravity, walls, MUSCL). Start from `euler_sod_1d.py` for a system and `euler_naca0012_2d.py` for a steady unstructured case.

Tests (`tests/test_jax/linear_approximation/`): `test_finite_volume.py`, `test_fv_muscl.py` (linear exactness, conservation on perturbed meshes, compile count independent of mesh), `test_fv_face_layout.py` (structured against indexed oracle), `test_time_discrete_fv.py`, `test_transport_fv_disk.py`, `test_euler_fv_fluxes.py`; `tests/test_jax/physical_models/test_normal_flux.py` (`normal_flux = flux @ n` for every PDE override).

Benchmarks: `benchmarks/perf_tracking/fv_pipeline.py` (perf instrument); the DG benchmark `benchmarks/benchmarks_jax/dg_hyperbolic` also exercises the FV Riemann fluxes through `HyperbolicFluxDG`.

## 13. Minimal skeleton (from `examples/examples_jax/vf/hyperbolic/euler_sod_1d.py`)

```python
mesh = cartesian_mesh([200], quad_order=2)
model = AbstractPhysicalConservativeModel(EulerPDE(dim=1, gamma=1.4))
model.add_boundary_condition("west", Dirichlet(lambda _x: W_LEFT))     # module-level in real code
model.add_boundary_condition("east", Dirichlet(lambda _x: W_RIGHT))
spatial = FiniteVolumeScheme(
    model, VariablesFV(mesh, nb_variables=3), EulerHLLCFlux(1.4),
    assemble_second_order=False, assemble_reaction=False, assemble_source=False,
    reconstruction=MUSCLReconstruction(MCLimiter()),               # None: first order
)
scheme = TimeDiscreteFVscheme(spatial, build_rk2_tableau(), dt=dt)  # explicit Euler tableau at first order
final = scheme.solve_final(scheme.initialize(initial_condition), t0=0.0, nt=nt)
```

Steady marching: `dofsl, history = march_to_steady_state(scheme, dofsl0, wave_speed, cfl=0.8, n_steps=..., tolerance=1e-5)`; the residual is the RMS of the density rate, checked every `report_every` steps.

## 14. Further reading

`finite_volume/NOTES.md` (MUSCL design, gradients, limiters, perf pass tables), `finite_volume/hyperbolic/NOTES.md` (HLLC and Roe formulas), `finite_volume/doc_math/*.html`, `examples/examples_jax/vf/hyperbolic/README.md`, `doc_dev/guide_pde_time_scheme.html`. DG with the same Riemann solvers: `dg.md`.

## 15. Decisions, lessons and open questions (dated)

Details and numbers in `methods/logs/fv.md`. Decisions are Franck's unless marked.

Lessons
- XLA:CPU in-place aliasing with one-point faces (`quad_order=1`): the generic `RusanovFlux` was wrong by ~1 % on wall cells and a `where(scalar, u_left, u_right)` state gave energy ~1e17 inside the jitted step (fine eager). The scheme now calls the point kernel directly for one-point faces (`FiniteVolumeScheme._quadrature_sum`); regression test `test_one_point_faces_compile_to_the_eager_residual`. Franck decides whether to report upstream. Details: `methods/logs/fv.md`, 2026-11-29.
- Pass 2 of the perf work (2026-11-29): MUSCL steps halved through `FVFaceLayout` (Cartesian shifts / gather per cell); first-order flux arithmetic is 80 % of the step and would need a model API change to go further (open). Removed API: `MUSCLReconstruction.face_states`, `ghost_slots`, `boundary_ghosts`.

Open questions
- ~45 eager programs remain at FV build (`VariablesFV.projector`).
- The compile-count test `test_fv_muscl` depends on test order (fails after `test_finite_volume` / face layout tests in one process, passes alone, also on the baseline).
