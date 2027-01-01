# Discontinuous Galerkin (DG), JAX backend

Read `../README.md` first. All paths are relative to the repository root, code under `src/scimba_jax/`. Design notes of the module: `linear_approximation/galerkin/dg/NOTES.md` and `dg/notes/*.md` (reasons, measurements, refuted leads). Math: `linear_approximation/galerkin/dg/doc_math/*.html`.

## 1. What it is, when to use it

A broken polynomial space: one polynomial per cell, no continuity, no DOF shared between cells. A weak form gives the volume terms, a numerical flux gives the face terms, Dirichlet data enter weakly through the flux as a ghost state (DG has no boundary DOF). Neumann and Robin are boundary weak forms (`Neumann`, `Robin`), the same for every flux.

Use it for: hyperbolic systems and conservation laws (Euler, shallow water, transport, Burgers), advection-dominated problems (upwind), coefficients that jump across interfaces (multi-material, no special treatment), Stokes / Navier-Stokes with inf-sup stable discontinuous pairs and no strong boundary conditions, curved or unstructured cells, surface meshes, learned parts (basis, flux, mapping) through a differentiable solve.

Do not use it when: a smooth elliptic problem on a meshable domain is the only goal and DOF count matters (DG has more DOFs than continuous FEM at equal degree; use `fem.md`), or a robust low-order shock capturer is enough (see `fv.md`, which is DG with a constant basis, cheaper per step).

## 2. Key objects and files

| concept | class / function | file |
| --- | --- | --- |
| space (DOFs `(n_cells, nb_basis, nb_variables)`) | `VariablesDG(basis=, nb_variables=, post_processing=, test_basis=, store_mass=False)` | `linear_approximation/variables/variables_dg.py` |
| one-space scheme (single-array API) | `EllipticDGscheme(pde, variables, flux, ...)` (returns `EllipticDGschemeMonoSpace` when given one space) | `linear_approximation/galerkin/dg/elliptic_dg_scheme.py`, `elliptic_dg_scheme_mono_space.py` |
| multi-space scheme (Stokes) | `EllipticDGscheme(pde=, variables_list=[...], flux_list=[...], equation_spaces=[...])` | same |
| time scheme, implicit or explicit | `TimeDiscreteDGscheme`, `ExplicitTimeDiscreteDGscheme` | `.../dg/time_discrete_dg_scheme.py` |
| periodic domain | `PeriodicEllipticDGscheme` (`scheme_cls=` in the time scheme) | `.../dg/periodic_dg_scheme.py` |
| DG over patches | `BlockStructuredDGscheme` | `.../dg/block_structured_dg_scheme.py` |
| fluxes | `SIPGFlux`, `NIPGFlux`, ... (section 5) | `.../dg/flux.py` |
| shock capturing | `ArtificialViscosity`, `PositivityLimiter` | `.../dg/artificial_viscosity.py`, `.../dg/limiters.py` |
| enriched basis (well-balanced) | `make_variables`, `well_balanced_enrichment.solve/make_prior_fn` | `.../dg/enriched_approach/` |
| learned DG (solve as a map) | `DGEllipticApproximationSpace`, `DGProjectionApproximationSpace` | `nonlinear_approximation/approximation_spaces/dg_approximation_spaces.py` |
| boundary conditions | `Dirichlet`, `Neumann`, `Robin`, `Wall`, `Transmissive` | `physical_models/weak_boundary_conditions.py` |
| Butcher tableaux | `build_explicit_euler_tableau`, `build_rk2_tableau`, `build_ssprk3_tableau`, `build_rk4_tableau`, `build_implicit_euler_tableau`, `build_crank_nicolson_tableau`, `build_pareschi_russo_tableau`, `build_dirk_4_5_tableau`... | `time_discrete/butcher_tableau.py` |

`solve(scheme, ...)` is the shared Galerkin Newton: `EllipticDGscheme.solve(scheme, dofsl_init=None, matrix_free=True, verbose=False, return_report=False, solver=None, **newton_kwargs)` (`linear_approximation/galerkin/galerkin.py`), and `EllipticDGscheme.solve_pure(scheme, solver=...)` returns `(dofsl, report)`. A linear problem takes one Newton step.

## 3. Bases (spaces)

All scalar DG bases are tensor-product `Q_p` (`nb_basis = (p+1)^dim`); no total-degree `P_p` basis and no Legendre / orthonormal modal basis exist in the code (the shifted Legendre in `analytic_bases.py` serves the RT / Nedelec moments).

| basis | constructor | notes |
| --- | --- | --- |
| Taylor (modal) | `AnalyticBasis(nb_basis=(p+1)**dim, out_dim=, mesh=, local_basis=lambda y,i,m: local_taylor_basis(y,i,m,order=p,out_dim=),  basis_type="scalar"\|"vec")` | `basis/analytic_bases.py`, `basis/general_bases.py`. Monomials of `(x - x_c)/h` over `p!`, scaled by the cell extent (CLAUDE.md: unscaled Taylor conditions badly). `T_0 = 1`: the cell mean is DOF 0, which the limiter and the artificial viscosity rely on. |
| Lagrange (nodal) | `lagrange_basis(mesh, order, out_dim=1, basis_type="scalar", by_logical=True, eval_form=None, value_equal=False)` | needed on `UnstructuredMesh` (isoparametric cells, `by_logical=True` default) and for multigrid transfers (tests use it). `basis_type="field"` for a vector field space (Stokes velocity). |
| enriched | `enriched_approach.enriched_basis.make_variables(mesh, order, out_dim, prior_fn, category, multiplicative_indices=(), base_basis="taylor"\|"lagrange")` | section 9 |
| learned | `CellwiseParametricBasis`, `PatchwiseParametricBasis` (`basis/general_bases.py`); basis = polynomial times a network | section 10 |

`basis_type`: `"scalar"` for one unknown, `"vec"` for a system state (Euler `dim+2`, shallow water), `"field"` for a vector field written as a `(dim,)` field. A system uses ONE `VariablesDG(nb_variables=out_dim)`; a saddle point uses one space per unknown with different degrees.

Vector elements (RT, Nedelec) exist in `basis/analytic_bases.py` (`local_rt_basis`, `local_nedelec_basis`) for patch-glued `BlockStructuredFEscheme` use, not for plain DG.

## 4. Meshes

| mesh | constructor | DG status |
| --- | --- | --- |
| Cartesian, identity or affine | `cartesian_mesh(n_cells, quad_order=2, bounds=None, is_identity_mapping=None, storage=None)` (`meshes/cartesian_mesh.py`) or `Mesh(dim, n_cells, ref_quad=UnitSquareTensorized(dim, order), mapping=Mapping(...))` (`meshes/mesh.py`) | all examples; fast engine; periodic |
| mapped Cartesian (learned mapping) | `Mesh(..., mapping=<trainable Mapping>)` | `examples/examples_jax/dg/learnable_approach/dgelliptic_mapping_{1d,2d}.py` |
| unstructured, curved | `UnstructuredMesh(nodes=, cells=, ref_quad=, order=)` with `mapping/macro_mesh.macro_mesh_ogrid_disk`; gmsh via `meshes/gmsh_io.py` | `time_dependent/2d_heat_equation_unstructured_disk.py`. Use Lagrange. `h=None` and `sigma >= 2 p (p+1)` mandatory. |
| patches | `BlockStructuredMesh` + `BlockStructuredDGscheme` | cutting a DG mesh into patches does not change the discrete problem (round-off agreement, `test_block_structured_dg` per NOTES) |
| surface | `ManifoldMesh` (cubed sphere) | works (NOTES `time_discrete_dg_scheme.py`, "DG on a surface"); the climate application lives in the scimba-climate-dev repository, not here |

Periodic: `PeriodicEllipticDGscheme` accepts only a Cartesian `Mesh` (it pairs boundary groups by index), raises `NotImplementedError` otherwise, and the model must have NO Dirichlet condition registered.

Boundary sides are named: `"west" "east" "south" "north" ...` per axis, `"boundary"` for all sides of a mesh that has it; keys of multi-space models are `"<space>/<side>"` (example `"0/boundary"`).

## 5. Fluxes

A flux is a pytree in the scheme's `aux_data`; equality is by value (`_FluxIdentity`), so build it once at module level. It returns its contribution WITH the test function included. Fields it reads from the weak form (`get_fields()`): `A` (SIPG, NIPG, NLSIPG, Stokes via `viscosity`), `D` (`DiagonalSIPGFlux`), `b` (`UpwindFlux`), and `h_face` (supplied by the DG assembly when `h=None`). A missing field raises a `KeyError` naming the field and the fields present.

| problem | flux | file / notes |
| --- | --- | --- |
| Laplace / diffusion `-div(A grad u)` | `SIPGFlux(sigma, h=None)` | symmetric, coercive; penalty scaled by `n^T <A> n`. `sigma = p (p+1)` on affine cells, `2 p (p+1)` or `10 p (p+1)` on curved (section 11). |
| same, non symmetric | `NIPGFlux(sigma, h=None)`, `BabuSkaZlamalFlux(mu)` | NIPG has the `n^T A n` scaling since 2026-11-13 |
| per-component diffusivity (Gray-Scott) | `DiagonalSIPGFlux(sigma, h)`, reads `fields["D"]` | `time_dependent/2d_gray_scott_reaction_diffusion.py` |
| nonlinear diffusion `A(x,u)` | `NLSIPGFlux` (alias of `SIPGFlux` kept for its name) | `general_elliptic/solve_1d_nonlinear_diffusion.py` |
| advection `b.grad u` (non conservative weak form) | `UpwindFlux(scale=1.0)`: coupling `-(b.n)[u]{v}` plus penalty `scale/2 |b.n| [u][v]`; `scale=0` is the centred coupling only | the penalty alone is not upwinding (section 12) |
| advection-diffusion | `SumFlux([SIPGFlux(sigma), UpwindFlux()])` | `general_elliptic/solve_1d_convection_diffusion.py` |
| conservative scalar law or system, local Lax-Friedrichs (Rusanov) | `LocalLaxFriedrichsFlux(flux_fn, dflux_fn)` (`dflux_fn` = wave-speed bound, isotropic) | `ApproximateRiemannFlux` base; ND: pass a two-argument `flux_fn(u, n)`. Equals exact upwind when `f'` keeps one sign. |
| global Lax-Friedrichs | `LaxFriedrichsFlux(flux_fn, alpha)` | |
| HLL, HLLC, Roe, Rusanov from the FV package | `HyperbolicFluxDG(fv_flux, physical_flux, model=None)`, e.g. `HyperbolicFluxDG(EulerHLLCFlux(gamma), EulerPDE(dim, gamma))`; `HLLFlux(euler_hll_wave_speeds(gamma))` for HLL; `EulerRoeFlux(gamma)` for Roe | adapter over `finite_volume.hyperbolic`; the DG-side HLL/HLLC classes were removed. Any dimension. |
| Stokes / Navier-Stokes | `StokesDGFlux(dim, viscosity, sigma, h=None, convection=False)` | velocity space 0, pressure space 1; symmetric `{p}[v.n]`, `{q}[u.n]`; `convection=True` adds the Lesaint-Raviart upwind. `viscosity` is a `jnp` leaf (no recompile per Reynolds number). |
| Helmholtz | `HelmholtzSIPGFlux` (complex symmetric, adjoint is a forward solve with `LinearKrylov(adjoint="complex_symmetric")`) | `tests/test_jax/linear_approximation/test_helmholtz_dg_pml.py` |
| magnetostatics | `MagnetoStaticSIPGFlux` | `multi_materials/` |
| one trace penalised (RT / Nedelec patches) | `HdivSIPGFlux`, `HcurlSIPGFlux`, `TangentialSIPGFlux` | for container gluing, not for plain DG |
| centred | `CenteredFlux` | for tests |
| composition | `SumFlux([...])`, `PerSpaceFlux([...])` (one flux per space; `flux_list=` is the old spelling) | |

Boundary conditions with a ghost state: `Dirichlet(g)`, `Wall()` (mirror, `reflect(w, n)` of the PDE), `Transmissive()` (ghost = interior trace). In a multi-space system, either every space has a Dirichlet datum or none (the pressure gets a datum the flux never reads).

## 6. Physical models and weak forms coded for DG

Volume weak forms in `physical_models/classical_weakform/`:

| model | class | notes |
| --- | --- | --- |
| Laplace / Poisson | `LaplacianWeakForm(dim, f=)` | |
| diffusion-advection-reaction | `EllipticWeakForm(dim, A=, b=, c=, f=)` | advection non conservative |
| nonlinear diffusion | `NLEllipticWeakForm` | |
| system diffusion-advection | `EllipticWeakForm` on a vector space or two spaces | `solve_2d_system_diffusion_advection*.py` |
| Stokes, Navier-Stokes | `StokesWeakForm`, `NavierStokesWeakForm`, `VectorLaplacianWeakForm` | with `StokesDGFlux` |
| magnetostatics, multi-material | `MagnetoStaticWeakForm` | |
| reaction-diffusion systems | `DiagonalReactionDiffusionWeakForm`, `GrayScottWeakForm` | |
| scalar conservation law 1D | `ConservationLawWeakForm1D(dim, flux_fn)`; flux builders `make_linear_advection_flux_fns(speed)` (`conservation_law_fluxes.py`) | transport, Burgers |
| advection-reaction | `AdvectionReactionWeakForm`, `make_advection_flux_fns(velocity)` | |
| Euler any dimension | `EulerWeakForm(dim, gamma=1.4)` (alias `EulerWeakForm1D`); `make_euler_flux_fns(gamma)` for LLF; helpers `euler_conserved`, `euler_primitives`, `euler_wave_speed_bound`, `EulerPressure`, `euler_positivity_limiter(gamma, eps=1e-13)`, `euler_exact_riemann` | state `(rho, rho v, E)` on a `"vec"` basis |
| shallow water | `ShallowWaterWeakForm1D(dim, gravity, bathymetry=None, args=())`, `ShallowWater2DWeakForm`, `make_shallow_water_flux_fns(g)`, `make_shallow_water_flux_fns_2d(g)` | bathymetry source `g h grad Z`; pass `args` as arrays, not closures |
| Helmholtz with PML | `HelmholtzWeakForm`, `PerfectlyMatchedLayer` | |

Conservative PDE objects (used by `HyperbolicFluxDG` and the FV package): `EulerPDE`, `RadialEulerPDE`, `IsentropicEulerPDE`, `LinearizedEulerPDE`, `ShallowWaterPDE`, `ConservationLawPDE` in `physical_models/conservative_pde/`.

Writing a new weak form: subclass `AbstractWeakForm` (or `ConservativeWeakForm` of a `ConservationLawPDE` for a hyperbolic law), expose coefficients through `get_fields()` with the names the chosen flux reads, write `bilinear_form` / `linear_form` as `ParamFunction`-based expressions, and pass any coefficient that must vary without recompiling as a `jnp` leaf. Guide: `doc_dev/guide_weak_form.html`, `doc_dev/guide_physical_model.html`.

## 7. Solvers

- Stationary: `EllipticDGscheme.solve(scheme, matrix_free=True)` default is `NewtonKrylov` with CG (`cg_solver="lax"`, SPD only). Non symmetric systems (advection, nonlinear diffusion, convection) need `cg_solver="gmres"` (or `"gmres:50"`, `"fgmres"`) or `"bicgstab"`, or `matrix_free=False` (dense Jacobian, fine to a few hundred DOFs, prohibitive well before 1e4).
- Explicit solver objects (`linear_approximation/solvers/newton.py`): `LinearKrylov(tol, cg_solver, preconditioner, max_iter_linear, rtol, adjoint="transpose"|"complex_symmetric")` (one linear solve, for linear problems), `NewtonKrylov(max_iter=20, tol, rtol, cg_solver, preconditioner, max_iter_linear, line_search, forcing, chord_steps, ...)`, `NewtonSolver` (assembled), `LinearSolve`. Pass with `solver=`.
- Time: `TimeDiscreteDGscheme(spatial_weak_form_factory, variables, flux, butcher_tableau, dt, dirichlet=None, dirichlet_factory=None, scheme_cls=EllipticDGschemeMonoSpace, artificial_viscosity=None, stage_transforms=None, solver=None, limiter=None, boundary_conditions=None)`. A stage is a combination of whole DG operators (volume, flux, boundary), `R(U_i) = M(U_i) - M(u_n) + a_ii dt A_h(U_i) + dt sum_j a_ij A_h(U_j)`, solved by `NewtonKrylov(tol=1e-13)` matrix-free by default. The synthetic-weak-form route of FEM (`mass + dt a`) would scale the volume term but not the face flux, hence the separate composition. `scheme.initialize(u0)` projects, `scheme.solve(dofsl0, t0=0.0, nt=N, observe=fn, no_tqdm=True)` runs the `lax.scan` loop and returns `(dofsl, observed)`. `scimba.grad` goes through the loop (adjoint included, `test_time_discrete_inverse.py`).
- Explicit tableau: `ExplicitTimeDiscreteDGscheme(..., mass_weight=None, limiter=None, boundary_conditions=None)` stores the cell-mass inverse once (`factorise_mass("auto")`: inverse when well conditioned, Cholesky factors otherwise); a stage is one residual and one product per cell. Mandatory for explicit RK on big meshes (the base class would solve a Newton-CG on the mass operator per stage, each CG iteration a JVP through the whole assembly).
- Time step: explicit CFL `dt <= CFL h / (dim (2p+1) S)` with `S` the wave-speed bound (all examples). With artificial viscosity also `dt <= h^2 / (2 dim sigma nu_max)` (parabolic). With the positivity limiter also `dt (S/h) dim <= w_1` (`w_1 = 1/2` at Q1, `1/6` at Q2).
- Batching: `jax.vmap` over a parameter leaf of the weak form (example: 2000 diffusivities in one program, `time_dependent/1d_heat_equation_parametric.py`); `Galerkin.solve_pure_batch`, `solve_batch_with_implicit_diff` for batched Newton. Parameters must be `jnp` leaves, never Python floats.

## 8. Preconditioners and smoothers

Implemented in `linear_approximation/solvers/` (the file `galerkin/dg/preconditioner.py` is only a shim). A DG Jacobian is assembled as cell blocks plus face couplings (`linearization="blocks"`, default); every preconditioner below reads those blocks and does not trace the weak form again.

| problem | preconditioner | evidence |
| --- | --- | --- |
| SIPG Laplacian, SPD, Cartesian or nested meshes | `MG(hierarchy, Schwarz())` as `LinearKrylov(cg_solver=..., preconditioner=mg)`. Hierarchy: `build_hierarchy_structured(lambda counts: scheme(counts[0]), (n, n), n_levels)` (`transfer/hierarchy.py`); nested gmsh: `build_hierarchy_nested`. Coarse levels Galerkin by default (`DGPairProjector`, `P^T A P`). | Poisson SIPG Q1, V(2,2): smoother rate / CG+MG iterations: block Jacobi 0.524 / 24, block Gauss-Seidel 0.354 / 18, Schwarz face patches 0.116 / 10, Schwarz cell patches 0.027 / 7 (`solvers/notes/krylov_and_preconditioners.md`, section Schwarz block rules; `tests/test_jax/linear_approximation/test_multigrid_dg.py`). Rate flat in h (0.524 to 0.530, 256 to 1024 DOFs). |
| cheapest smoother | `BlockJacobiSmoother(linear_pde=True)` (one block per cell), needs damping (`omega=1` gives 0.60 and worsens with h, 0.8 gives 0.52) | same notes |
| non symmetric advection-diffusion, time stages | `BlockJacobiPreconditioner()` with `cg_solver="bicgstab"` or `"gmres"` | Gray-Scott example uses `NewtonKrylov(cg_solver="bicgstab", preconditioner=BlockJacobiPreconditioner())` (`time_dependent/2d_gray_scott_reaction_diffusion.py`). Default `uniform_mesh=True` replicates one interior block, exact only for uniform coefficients on a uniform Cartesian mesh; it is ignored (one block per cell) when the scheme assembles blocks. |
| Stokes, Navier-Stokes | `BlockSchurPreconditioner(sweep=[U, P], inverses={U: MultigridInverse.frozen_component(MG(...), scheme, zeros, U), P: ScaledInverse(CellBlockInverse.mass_of(pressure_space), nu)}, mode="jacobi"\|default)` with `cg_solver="minres"` (diagonal) or `"fgmres"` (triangular) | pressure mass is block diagonal per cell in DG, so `M_p^{-1}` is exact and local. Sign of `ScaledInverse` flips between MINRES (`+nu`) and triangular (`-nu`). `examples/.../stokes/solve_stokes_dg_block_preconditioners_2d.py`. Navier-Stokes: LSC Schur approximation, see its README. |
| components of one DG space (shallow water state) | `DGComponentLayout` / `CellBlockJacobiInverse` in a block sweep (`solvers/schur.py`) | cubed-sphere shallow water, DG Q2, Crank-Nicolson dt = 1 h (scimba-climate-dev, NOTES `time_discrete_dg_scheme.py`): BiCGSTAB iterations per solve 109 (C12) and 174 (C24) without, 25 and 58 with the sweep `[q_x, q_y, q_z, h]` |
| high-frequency Helmholtz, anisotropic PML | `Schwarz` with line patches, ORAS, GenEO coarse (`solvers/schwarz/`) | `solvers/schwarz/NOTES.md`; line smoother: 12 iterations DG Q2 against no convergence in 600 for point Jacobi (krylov notes) |
| batches of solves with varying coefficients | `per_solve(MG(..., setup=False))` or per-member blocks | krylov notes, batch compliance |

Chebyshev (`ChebyshevSmoother`), `BlockGaussSeidelSmoother` (colour sweeps, advection needs a flow-following order, colouring is orderless), `DampedJacobiSmoother` also exist. The V-cycle is symmetric (post-smoothing in reverse order) since 2026-10-31, so it is a valid CG preconditioner. For advection-dominated problems a colouring smoother loses robustness; prefer GMRES / BiCGSTAB with block Jacobi.

## 9. Enriched and well-balanced DG

Reference: Franck, Michel-Dansac, Navoret, arXiv:2310.14754. The per-cell basis `T_0..T_N` is modified by a prior `g` (a PINN steady state or an exact steady state):

- `"with_prior_additive"`: last mode `T_N` replaced by `g`. Never `T_0`: a prior near zero would make the local mass singular. A constant prior component keeps `T_N` (`constant_prior_components`), else the mass is rank deficient.
- `"with_prior_multiplicative"`: every `T_k` times `g`. Only for a component whose prior never crosses zero over the whole parameter range (shallow water `h`, not the discharge).
- `"with_prior_mixed"` with `multiplicative_indices=(...)`: multiplicative on listed components, additive elsewhere (2D shallow water: multiplicative on `h`).
- `"no_prior"`: plain polynomial basis.

API (`.../dg/enriched_approach/`): `make_variables(mesh, order, out_dim, prior_fn, category, *, multiplicative_indices=(), base_basis="taylor")` returns a `VariablesDG`; `well_balanced_enrichment.py` has `relative_l2_errors_traced`, `relative_l2_errors`, `solve`, `make_prior_fn(pinn, ...)`. The prior is trained once with a `Projector` over a parameter box (examples: PINN, ENG with Armijo) and frozen at one parameter value per DG solve; no basis derivative is written by hand (`jax.jacobian` of `local_basis`). Scheme: `TimeDiscreteDGscheme` with `ShallowWaterWeakForm1D` / `ShallowWater2DWeakForm` and `LocalLaxFriedrichsFlux(*make_shallow_water_flux_fns(g))`, RK4. Examples: `examples/examples_jax/dg/enriched_approach/{1d_linear_advection,1d_shallow_water,2d_shallow_water}.py`; benchmark `benchmarks/benchmarks_jax/dg_enriched_well_balanced/` (datasets `linear_advection`, `shallow_water_1d`, `shallow_water_2d` on square or disk; solver axes `category`, `prior_fit` pinn / exact, `basis`, `integrator`, `order`). `prior_fit="exact"` is the oracle: exactly well balanced.

## 10. Learned DG (differentiable solve)

`DGEllipticApproximationSpace(dims={"x": DIM, "dofsl": 1}, list_assemblers=[scheme], model_type="x_dofsl", newton_kwargs={"max_iter": 1, "tol": 1e-12}, matrix_free=False, warm_start=False)` returns the root of the DG residual as a function of the parameters; the optimiser never moves the DOFs. Implicit differentiation through `solve_with_implicit_diff` (one adjoint solve at the root). Train through `Projector(model, space, sampler)`, `project(key, space, n_epochs, n_colloc)` (default optimiser ENG; CLAUDE.md: ENG converges on learned DG problems where Adam fails). Only fields declared `trainable(True)` move (`n_theta` must equal the declared parameters).

Examples (`examples/examples_jax/dg/learnable_approach/`, README has the numbers):

| file | learned | 
| --- | --- |
| `dgelliptic_learned_basis.py` | basis `phi_k = T_k (2 + 0.1 N(x))` |
| `dgelliptic_learnable_flux_1d.py` | SIPG penalty `sigma(theta)`, bounded by a sigmoid; subclass `SIPGFlux`, override `_penalty`, field `theta = trainable(True)`, read `fields["h_face"]` |
| `dgelliptic_learnable_post_processing_1d.py` | operator `Op(u) = u + N(u)` (`post_processing`) |
| `dgelliptic_mapping_1d.py`, `dgelliptic_mapping_2d.py` | mesh mapping |
| `dgelliptic_inverse_reaction_coeff.py` | reaction coefficient `c(x)` from data |
| `dg_fem_pinn_decomposition_disk_2d.py` | enrichment of 4 outer patches (Adam then ENG) |

Rules that cost sessions: a bare scalar parameter moves badly (bound it by a sigmoid); a linear operator is invisible to a projection loss; the error of a learned basis must be measured with the same solve the loss sees (assembled Jacobian, direct solve), because a matrix-free CG stalls on the trained basis (README: reports 9.4e-4 instead of 9.3e-10); Dirichlet is imposed on `Op(u_h)` in DG (give `g`) but on the expansion in FEM. A geometry learned inside a time scheme is supported (`learned_geometry`), tested against finite differences.

## 11. Performance options

| option | where | effect, when |
| --- | --- | --- |
| `linearization="blocks"` (default) or `"jvp"` | `EllipticDGscheme(...)` | blocks: assemble once per linearisation the cell blocks and face couplings, products are block products, preconditioners read them. `"jvp"` redoes every quadrature at every product. Same solution to machine precision (NOTES). Keep `"blocks"` unless memory binds. |
| `assembly="auto"` or `"general"` | same | `auto`: fast engine for volume terms and interior faces read by jets (`_faces_fast_eligible`: one scalar basis per space, one component, no post-processing); boundary faces always general. `"general"` for debugging. |
| mesh storage | `cartesian_mesh(..., storage=)`, `Mesh(storage=)` | the scheme requests `STORAGE_NEEDS = "all"` (face and volume tables); a mesh with `storage=False` is never relit; a trainable mapping refuses storage. |
| `BLOCK_COLUMNS = 600_000`, `BLOCK_BYTES = 256 << 20`, `BLOCK_CHUNK` | class attributes of `EllipticDGscheme` | cap of the block-assembly batch (Jacobian columns, working memory). Lower `BLOCK_BYTES` when a wide DG (P3, vector) exceeds memory: 26 kB per column measured on a P3 two-component face; the 48^2 FWI survey solve took over 12 GB before the byte cap (NOTES, 2026-11-27). |
| `ExplicitTimeDiscreteDGscheme` | time scheme | stored mass inverse, one residual per stage; assemble each `A_h(U_j)` once per step. |
| `VariablesDG(store_mass=True or "auto")`, `factorise_mass` | space | stores the mass factorisation (off by default, memory). |
| `ArtificialViscosity` object built ONCE | module level | a new instance per run recompiled the whole time loop (benchmark: Sod 11.7 s per repetition against 0.27 s). |
| module-level functions for data | everywhere | a lambda or closure in a flux, a Dirichlet datum or a weak form lands in `aux_data` and recompiles at each new object (NS README: pressure datum in a Re loop). |
| float64 | `jax.config.update("jax_enable_x64", True)` | the tests and examples run in double; Krylov tolerances of 1e-10 need it. |
| `boundary_scale` | `EllipticDGscheme(..., boundary_scale=)` | per-side 0/1 factor without changing the traced signature (used by containers). |

Measured timings (CPU unless noted, sources in section 13): Euler 2D Q1 160x160 (409 600 DOFs) SSPRK3, HLLC + artificial viscosity, 480 steps: 68 s time loop compile included, mass and energy conserved to 6e-14 and 7e-14; with positivity limiter 72 s; Q2 + limiter no viscosity 172 s; Euler 2D Riemann Q1 128x128, 864 steps, 262 144 DOFs: 102 s (`time_dependent/README.md`).

## 12. Known traps

- Local `h`: `SIPGFlux(sigma, h=None)` reads `fields["h_face"]`. A global `h` is wrong on mapped, block-structured or unstructured meshes (factor 39 measured under a mapping) and gives a one-cell-thick penalty on stretched cells. For two different cells `h_face` is the mean of the two inverse heights (since 2026-11-02), not the min.
- Penalty on curved cells: `sigma = p (p+1)` is coercive on affine cells only. On the O-grid disk it leaves negative eigenvalues (down to -1.9 at p = 1) while `2 p (p+1)` was clean; a stationary solve looks fine and a time loop amplifies it (6 implicit Euler steps of the heat equation grew by about 4e6). Stokes/NS examples use `4 p (p+1)`, 3D magnetostatics `10 p (p+1)`.
- Advection: a penalty alone is not upwinding. Boundary layer `u' - u''/Pe = r`, Pe = 500, Q1, 16 cells, relative L2 / overshoot: SIPG alone 4.7e-2 / 1.4e-3, SIPG + penalty only (old `UpwindFlux`) 4.1e-1 / 1.20, SIPG + full upwind 1.1e-2 / 1e-17 (`UpwindFlux` docstring and the `dg_convection_diffusion` benchmark). The centred coupling alone oscillates as badly (`SIPG + centred` 4.8e-1 / 1.01).
- Default Krylov is CG (SPD only): advection, nonlinear diffusion and convection need `gmres` / `bicgstab`, or the dense Jacobian. The nonlinear-diffusion example still uses CG on a non symmetric Jacobian (its README flags it).
- Artificial viscosity with an explicit tableau: `dt` must also meet `h^2 / (2 dim sigma nu_max)`; a CFL-only `dt` can blow up once the flag activates, for any `nu0 > 0` (observed p = 3). Re-flagged once per step from the previous state. Below `nu0 ~ 0.05` HLL (and LLF at p = 1) grows a stationary spike on a cell interface hit by a strong shock; HLLC and Roe do not.
- Positivity limiter: needs the Zhang-Shu `dt` condition. Euler 2D Riemann (configuration 3) at Q2 is NOT usable: a shock meeting a transmissive side makes the boundary cell gain mass from t ~ 0.26 and the run goes non finite at CFL 0.8 (48^2, 96^2); CFL 0.4 gives two density blobs of about 12; Dirichlet sides finish. Viscosity does not help at Q2 (moves cell means out of the admissible set). A TVB slope limiter is missing. Taylor modal DOF 0 is the cell mean, so the limiter works with Taylor or Lagrange alike.
- Initial state of a shock problem: the cell average of the data (higher modes zero), not the L2 projection of a sharp disc on Q1 (negative densities at quadrature points of cut cells).
- Multi-space (Stokes): every space needs a Dirichlet datum (key `"<space>/<side>"`), the pressure is defined up to a constant (measure errors on the mean-free pressure), spaces must share one mesh (`check_same_refinement`), and a boundary condition must sit on a space with exactly one equation.
- Periodic: Cartesian `Mesh` only; register no Dirichlet condition; never force `is_identity_mapping=True` on an affine non-unit box (about 9 % error against 3e-4, `test_periodic_dg.py`); the periodic subclass must be passed as `scheme_cls=` in time.
- Taylor basis with an exponent under `vmap`: no `x ** p`, repeated products (NaN gradient of `0 ** 0`); already handled in the library, keep it in user bases.
- `StokesDGFlux(h=None)`, `viscosity` leaf: never a Python float in the scheme's `aux_data` if it varies.
- Enriched basis: multiplicative on a component that crosses zero makes the local mass singular. `with_prior_additive` replaces `T_N` (degree p) so the representable polynomial space is reduced by one mode.
- ArtificialViscosity compares `wave_speed` by identity: pass the same function object.
- Dirichlet datum asymmetry with `post_processing` in DG: give `g`, not `Op^{-1}(g)`.
- Hyperbolic implicit steps (Burgers implicit Euler): the default CG turned P1 non finite at step 4; GMRES runs clean (benchmark note 2026-09-25).

## 13. Closest examples, benchmarks, tests

Examples (`examples/examples_jax/dg/`, each folder has a README with the formulas):

- `classical_approach/laplacian/`: SIPG Poisson, Dirichlet / Neumann / Robin (`solve_2d_laplacian_boundary_conditions.py`, best skeleton for the elliptic API).
- `classical_approach/general_elliptic/`: advection-diffusion upwind, nonlinear diffusion, Monge-Ampere Picard, periodic, systems on one or two spaces.
- `classical_approach/multi_materials/`: jumping coefficients, batch of 100 magnetisations under `jit(vmap)`.
- `classical_approach/stokes/`, `navier_stokes/`: DG Q2/Q1 with MG + Schur preconditioner.
- `time_dependent/`: transport, Sod, 2D Euler (explosion, Riemann), heat (batched, unstructured disk), Gray-Scott; `1d_sod_shock_tube.py` and `2d_euler_riemann.py` are the skeletons for hyperbolic systems.
- `enriched_approach/`, `learnable_approach/`: sections 9 and 10.

Benchmarks (benchopt, `benchmarks/benchmarks_jax/`): `dg_convergence` (Laplacian, Lagrange against Taylor, SIPG / NIPG / Babuska-Zlamal, rates), `dg_convection_diffusion` (flux and regime comparison, `fgmres` unpreconditioned), `dg_hyperbolic` (transport 1D/2D, Burgers, Sod with `llf`, `hll`, `hllc`, `roe`; degrees 0-2; artificial viscosity), `dg_enriched_well_balanced`, `dg_learned_basis` (five former examples, classical error at equal DOFs, gain).

Tests (`tests/test_jax/linear_approximation/`): `test_solve_laplacian_dg_SIPG.py`, `test_time_discrete_dg.py` (explicit scheme matches Newton stages to 1e-10), `test_periodic_dg.py`, `test_dg_limiters.py`, `test_artificial_viscosity.py`, `test_multigrid_dg.py`, `test_schwarz_dg.py`, `test_dg_block_linearization.py`, `test_fast_assembly_dg.py`, `test_fast_assembly_dg_multi_space.py`, `test_dg_multi_space_boundary_terms.py`, `test_nipg_flux_penalty.py`, `test_interface_flux.py`, `test_enriched_dg_basis.py`, `test_helmholtz_dg_pml.py`, `test_block_schur_dg_components.py`, `test_euler_fv_fluxes.py`.

## 14. Minimal skeletons (adapted from the examples)

Elliptic, from `examples/examples_jax/dg/classical_approach/general_elliptic/solve_1d_convection_diffusion.py`:

```python
pde = EllipticWeakForm(dim=1, A=diffusion_tensor, b=advection_field, c=reaction, f=source)
mesh = Mesh(dim=1, n_cells=[32], ref_quad=UnitSquareTensorized(dim=1, order=2 * p + 1),
            mapping=Mapping(mappings=[InvertibleFunction(identity, identity)]))
basis = lagrange_basis(mesh, p, out_dim=1, by_logical=False)
scheme = EllipticDGscheme(
    AbstractPhysicalWeakModel.from_weak_form(pde, dirichlet=dirichlet_bc),
    VariablesDG(basis=basis, nb_variables=1),
    SumFlux([SIPGFlux(sigma=p * (p + 1)), UpwindFlux()]),
)
solved = EllipticDGscheme.solve(scheme, matrix_free=False)   # non symmetric
```

Hyperbolic system in time, from `examples/examples_jax/dg/time_dependent/2d_euler_riemann.py`:

```python
mesh = cartesian_mesh([n, n], quad_order=order + 2)
basis = AnalyticBasis(nb_basis=(order + 1) ** 2, out_dim=4, mesh=mesh, basis_type="vec",
    local_basis=lambda y, i, m: local_taylor_basis(y, i, m, order=order, out_dim=4))
scheme = ExplicitTimeDiscreteDGscheme(
    spatial_weak_form_factory=EulerWeakForm(dim=2, gamma=1.4),
    variables=VariablesDG(basis=basis, nb_variables=4),
    flux=HyperbolicFluxDG(EulerHLLCFlux(1.4), EulerPDE(dim=2, gamma=1.4)),
    butcher_tableau=build_ssprk3_tableau(), dt=dt,
    boundary_conditions={"boundary": Transmissive()},
    limiter=euler_positivity_limiter(1.4),            # or artificial_viscosity=ArtificialViscosity(...)
)
dofsl, observed = scheme.solve(scheme.initialize(initial_condition), t0=0.0, nt=nt, no_tqdm=True)
```

Stokes with MG + block Schur: `examples/examples_jax/dg/classical_approach/stokes/solve_stokes_dg_block_preconditioners_2d.py` (build `velocity_multigrid`, `BlockSchurPreconditioner`, `LinearKrylov(cg_solver="fgmres")`, `EllipticDGscheme.solve_pure(scheme, solver=solver)`).

## 15. Further reading

- `linear_approximation/galerkin/dg/notes/fluxes_and_elliptic_scheme.md`, `notes/other_dg_schemes.md`, `enriched_approach/NOTES.md`.
- `linear_approximation/galerkin/NOTES.md` and `notes/schemes_and_modules.md` (shared Galerkin machinery), `linear_approximation/solvers/notes/krylov_and_preconditioners.md` (smoother measurements), `solvers/schwarz/NOTES.md`.
- `doc_dev/guide_galerkin_method.html`, `doc_dev/guide_fem_dg_basis.html`, `doc_dev/guide_preconditioner.html`, `doc_dev/guide_smoother.html`, `doc_dev/decision_trees.html`.
- doc_math: `dg/doc_math/01_dg_residual.html`, `02_fluxes.html`, `03_extensions.html`, `04_limiters.html`.
- Finite-volume twin: `fv.md`.

## 16. Decisions, lessons and open questions (dated)

Details and numbers in `methods/logs/dg.md`. Decisions are Franck's unless marked.

Decisions
- 2026-10-26: DG stored mass by factorisation by default, automatic by condition number afterwards; non-finite residual returns NaN DOFs at the solve entry points; GMRES measures `||b - Ax||`.
- 2026-10-25: no constant additive prior in enriched bases (`constant_prior_components`, `linear_approximation/galerkin/dg/enriched_approach/enriched_basis.py`; low relevance).
- DG ORAS equals RAS (the SIPG penalty is already a Robin condition); on RT / Nedelec ORAS behaves as RAS and GenEO is worse.

Lessons and traps
- A jitted vmapped solve followed by an eager one can leak a tracer into mesh / quadrature caches (`UnexpectedTracerError`, mechanism in `linear_approximation/quad/NOTES.md`); fixed for quadrature tables (85abff9a8). The shallow-water 1D case was open on 2026-10-29, status not verified.
- Block smoothers on DG containers (`mg-block`, `mg-blockgs`) crashed before a7879965f.
- The XLA:CPU one-point-face aliasing bug found in FV (`methods/logs/fv.md`, 2026-11-29) was NOT checked on DG one-point face loops.
- Schwarz + Nicolaides on DG Q2 r2 on a tokamak mesh needs > 11 GB and 150-5000 its; SIPG MG has a dense coarse level (`models/poisson/choices.md`).

## Pending library changes (branch fix/silent-bugs, 2026-11-30, not yet on develop)

- Schemes with an `UpwindFlux` (or a `SumFlux` containing one) default to GMRES instead of CG (non-symmetric Jacobian); see methods/fem.md, same section.
