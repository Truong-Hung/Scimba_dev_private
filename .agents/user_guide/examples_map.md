# Examples and benchmarks map (JAX)

Organised by model, then method. Format: `path | method | what it shows`. Paths are relative to
`examples/examples_jax/` unless they start with `benchmarks/` or `tests/`.
`(reference)` marks a script whose head was read and that uses the current user API
(schemes, `Projector`, MG or Schwarz when a linear system is solved, no private helpers). Other scripts are
usable but were not vetted for style; some have `plt.show()` calls, so run them with `MPLBACKEND=Agg`.
Every folder with a `README.md` states the problem and the discretisation in the same words as the scripts.

Cross-cutting folders:

| Folder | Content |
| --- | --- |
| `fem/solve/classical_approach/` | stationary CG-FEM by model (READMEs per subfolder) |
| `fem/solve/time_dependent/` | time-dependent CG-FEM (`TimeDiscreteFEscheme`) |
| `fem/learnable_approach/` | FEM with learned closures, bases, coefficients through the solve |
| `dg/classical_approach/`, `dg/time_dependent/` | DG solves, time-dependent DG |
| `dg/learnable_approach/`, `dg/enriched_approach/` | DG with learned basis, mapping, flux; PINN-enriched bases |
| `vf/` | finite volume (`vf/hyperbolic/` for Euler and Burgers) |
| `kernel/` | kernel / RBF collocation (`kernel/time_dependent/`) |
| `pinns/`, `fbpinns/`, `flows/`, `projection/` | neural methods |
| `neural_operators/`, `no_hybride/` | operator learning; hybrid operators with a classical solver as propagator |
| `ode/`, `time_discrete_neural_methods/` | ODE flows, discrete PINNs |
| `rom/` (`rom/validation/`) | reduced models and their validation scripts |
| `mesh/` | meshes, mappings, hierarchies, point location |
| `phi_fem/`, `fine_tuning/` | phi-FEM; adapters |
| `../comparative_studies_jax/`, `../devel_jax/`, `../how_to_jax/` | studies, scratch scripts (devel: not maintained), PINN how-tos |

## Poisson / Laplacian

### FEM, Lagrange
- `fem/solve/classical_approach/laplacian/solve_1d_laplacian.py` | P1/P2, Newton + CG | 1D convergence curves
- `fem/solve/classical_approach/laplacian/solve_2d_laplacian.py` | Q1 matrix-free CG vs assembled | `EllipticFEscheme.solve` minimal call, errors (no MG: small mesh teaching case)
- `.../laplacian/solve_2d_mixed_dirichlet_neumann.py`, `solve_2d_robin.py` | per-side `Dirichlet` / `Neumann` / `Robin` | exact affine solutions, boundary handling
- `.../laplacian/solve_laplacian_unstructured_2d.py`, `solve_laplacian_gmsh_quad_hex.py` | Gmsh quad/hex meshes, curved disk | unstructured meshes, CG and DG
- `.../laplacian/solve_2d_reduced_mhd_flux_function.py` | Q2 flux space read as `B = curl psi` | post-processing operator (`FeatureOp`)
- `fem/solve/classical_approach/general_elliptic/solve_2d_cubic_reaction_global_closure.py` | Newton-Krylov + MG | closure of a nonlinear solve
- `fem/solve/classical_approach/multi_materials/solve_2d_magneto_static{,_3mat,_nmat}.py` | named regions, magnets and poles | multi-material coefficient fields
- `fem/solve/classical_approach/free_boundary/magnets_and_poles.py` | Q2, CG + MG | seven magnets and eight poles in the plane
- `phi_fem/solve_dirichlet_circle_galerkin.py`, `phi_fem/solve_dirichlet_circle.py`, `phi_fem/batch_of_geometries.py` | phi-FEM on a level set | Krylov, gradient in the level set, batches of geometries
- `mesh/space_time_heat_1d.py` | tensorised space-time mesh | heat solved as one elliptic problem

### FEM, B-splines (multipatch de Rham)
- `fem/solve/classical_approach/laplacian/solve_2d_splines_nitsche_robin_mg.py` | splines, Nitsche + Robin, CG + geometric V-cycle | order p+1 and CG iterations flat in h (reference)
- `fem/solve/classical_approach/laplacian/solve_2d_bspline_dirichlet_neumann_robin_nitsche.py` | splines, four boundary impositions | which impositions keep order p+1 (direct solve)
- `fem/solve/classical_approach/general_elliptic/solve_2d_cubic_reaction_splines.py` | C^2 cubic splines, Newton-Krylov + V-cycle | nonlinear Poisson, flat Krylov count (reference)

### Batch, uncertainty, gradients
- `fem/solve/classical_approach/general_elliptic/thermal_block_splines_batch_and_gradient.py` | `solve_pure_batch`, per-member MG, `scimba.grad` through the solve | batch equals loop, 0 compilations for new values (reference)
- `fem/solve/classical_approach/general_elliptic/uq_batched_transport_1d.py` | batched dense LU | 8 PDEs at once, uncertainty read off the batch
- `fem/solve/classical_approach/general_elliptic/uq_batched_transport_1d_mg.py` | batched bicgstab + stacked MG | same batch with MG; why construction stays outside `vmap` (reference)

### DG
- `dg/classical_approach/laplacian/solve_2d_laplacian_boundary_conditions.py` | SIPG, `--bc` option | Dirichlet/Neumann/Robin per side (reference)
- `dg/classical_approach/laplacian/solve_1d_laplacian_polynomial_solution_SIPG.py` | SIPG 1D | Newton-Raphson on DG
- `dg/classical_approach/general_elliptic/solve_2d_periodic_reaction_diffusion.py` | `PeriodicEllipticDGscheme` | periodic steady reaction-diffusion
- `dg/classical_approach/space_time/solve_1d_laplacian_time.py` | space-time DG | heat as a Laplacian in (x, t)
- `dg/learnable_approach/dgelliptic_learned_basis.py`, `dgelliptic_mapping_1d.py`, `dgelliptic_mapping_2d.py`, `dgelliptic_learnable_flux_1d.py`, `dgelliptic_learnable_post_processing_1d.py` | DG with learned basis, mapping, SIPG constant, post-processing | learning through the solve with a `Projector`
- `dg/learnable_approach/dg_fem_pinn_decomposition_disk_2d.py` | polynomial centre, enriched outside | domain decomposition by basis type

### Kernel / RBF collocation
- `kernel/laplacian_2d_square.py` | Gaussian kernels, least squares | collocation baseline
- `kernel/laplacian_2d_flower.py`, `laplacian_2d_batman.py` | same on non-convex shapes | geometry by signed distance
- `kernel/laplacian_2d_flower_learnable.py`, `laplacian_2d_square_learn_variance.py`, `laplacian_2d_square_learn_variance_centers.py` | learned kernel width / centres with `Projector` | fixed vs learnable RBF
- `comparative_studies_jax/kernel/*.py` | convergence studies | kernel collocation orders

### PINN
- `pinns/stationary_pdes/elliptic_pdes/laplacian_2d_square.py` | MLP, ENG vs Adam vs SS-BFGS, strong vs weak BC | `Projector` basics (reference)
- `pinns/stationary_pdes/elliptic_pdes/laplacian_4d_hypercube.py` | 4D, ENG | dimension 4 without a mesh
- `pinns/stationary_pdes/elliptic_pdes/laplacian_2d_fish.py` | PINN vs CG-FEM | complex domain
- `pinns/stationary_pdes/elliptic_pdes/laplacian_2d_{square,disk}_parametric_dirichlet_neumann.py` | parametric `mu` in the data | `model_type="x_mu"`
- `pinns/stationary_pdes/elliptic_pdes/poisson_2d_cylindrical.py`, `poisson_3d_axisymmetric.py` | curvilinear coordinates | operators in (r, theta) and (r, z)
- `pinns/stationary_pdes/elliptic_pdes/bi_material_electrostatic_2d.py`, `magnetostatic_2d*.py` | interface conditions, hard BC by RBF correction | multi-material PINNs
- `fbpinns/laplacian_{1d,2d}_fbpinn.py`, `laplacian_2d_fbpinn_disk{,_decompositions}.py`, `laplacian_3d_fbpinn_ball.py`, `laplacian_2d_fuse_pinn.py` | FBPINN decompositions | PINN vs FBPINN
- `projection/projection_with_features.py` | periodic and Fourier embeddings, `FunctionApproximator` | fitting a known function with `Projector`
- `comparative_studies_jax/pinns/*.py` | line-search and regularisation comparisons | optimiser studies

### Operator learning on Poisson
- `neural_operators/discrete_no/fno_source_to_solution.py` | FNO, `FNOModulated`, `DiscreteBatchedProjector` | f -> u with exact data, train and test errors (reference)
- `neural_operators/discrete_no/unet_source_to_solution.py` | U-Net, same data | architecture comparison
- `neural_operators/discrete_no/phifem_fno_variable_geometry.py`, `gino_lopsided_laplacian.py` | phi-FEM data, GINO | variable geometry
- `neural_operators/physic_no/laplacian_2d_strong_residual_fno.py`, `laplacian_2d_deep_ritz_unet.py`, `laplacian_2d_disk_geofno.py`, `laplacian_2d_disk_patch_attention.py`, `fno_physics_eng_pretraining.py` | physics-informed operators (`ContinuousBatchedProjector`) | strong residual, Deep Ritz, Geo-FNO
- `neural_operators/graph_based/*.py` | graph networks, GNO U-Net | lopsided domain
- `no_hybride/advection_diffusion_1d_learned_basis{,_mg}.py` and friends | solver as propagator, learned basis | hybrid operators

### Large problems
- `benchmarks/benchmarks_jax/geometries_2d`, `geometries_3d` (including `large_laplacian.py`) | preconditioner cost across geometries | what a geometry costs
- `benchmarks/benchmarks_jax/sparse_direct/*.py` | FFI sparse direct, Schwarz subdomain solves | coarse-solve benchmarks
- `benchmarks/benchmarks_jax/fem`, `fem_convergence`, `dg_convergence` | Lagrange / spline / Nedelec / RT, DG Lagrange vs Taylor | rates and costs

## Helmholtz

- `fem/solve/classical_approach/helmholtz/solve_helmholtz_schwarz_oras_vs_shifted_laplacian.py` | BiCGStab + CSL-MG, RAS, ORAS (additive, multiplicative), k = 20 to 160 | iteration counts and set-up / solve times in the docstring (reference)
- `fem/solve/classical_approach/helmholtz/solve_helmholtz_shifted_laplacian_precond_heterogeneous_hard.py` | `shifted_laplacian_solver`, k = 100 / 150 | heterogeneous medium, 169 362 DOFs (reference)
- `fem/solve/classical_approach/helmholtz/solve_helmholtz_scattering_annulus_schwarz.py` | FGMRES + CSL-MG / ORAS / GDSW and geometric coarse spaces | scattering by a sound-soft disk, Bessel reference
- `fem/solve/classical_approach/helmholtz/solve_2d_helmholtz_robin_unstructured_disk.py`, `..._batched_sources.py` | dense LU, `vmap` over 64 sources | complex Helmholtz on a Gmsh disk (direct)
- `fem/solve/classical_approach/helmholtz/solve_2d_helmholtz_pml_fem_dg.py` | FEM and DG with a PML | exact-field comparison
- `kernel/helmholtz_2d_square.py` | kernel collocation | Helmholtz without a mesh
- `pinns/stationary_pdes/elliptic_pdes/helmholtz_2d_square_with_features.py` | parametric PINN, periodic embedding | PINN Helmholtz
- `pinns/inverse_problems/helmholtz_inverse_nu.py` | PINN, `ScalarParam`, `CollocDataResidual` | identify nu from data (reference)
- `benchmarks/benchmarks_jax/helmholtz_shifted_laplacian` | BiCGStab vs CSL-MG, k = 100 homogeneous and inclusion | benchmark of the same solvers

## Heat, diffusion, advection-diffusion, reaction-diffusion

### Heat, CG-FEM and DG
- `fem/solve/time_dependent/2d_heat_equation_unstructured_disk.py` | `TimeDiscreteFEscheme`, implicit Euler, O-grid disk | minimal time-dependent FEM (reference)
- `fem/solve/time_dependent/2d_heat_moving_dirichlet_splines.py` | splines, `dirichlet_factory`, fast-diagonalisation stage solver | moving boundary datum
- `fem/solve/time_dependent/1d_heat_equation_parametric.py` | `vmap` over 2000 diffusivities | batched time solves
- `fem/solve/time_dependent/1d_heat_inverse_variable_coefficient.py`, `dg/time_dependent/1d_heat_inverse_constant_coefficient.py` | differentiable time solve | recover k(x) or a constant k
- `fem/solve/time_dependent/advanced_examples/2d_anisotropic_diffusion_disk.py` | rotational anisotropy | CG-FEM, SDIRK
- `dg/time_dependent/1d_heat_equation_parametric.py`, `2d_heat_equation_unstructured_disk.py` | SIPG, implicit Euler | DG heat
- `kernel/time_dependent/heat_1d_segment.py`, `heat_1d_segment_parametric_rbf.py`, `2d_heat_equation_deep_basis.py` | `TimeDiscreteCollocationScheme` | kernel time solves, deep basis
- `pinns/time_dependent_pdes/parabolic_pdes/heat_1d.py`, `heat_1d_strong_bc_strong_ic.py`, `heat_1d_variable_diffusion.py`, `heat_nd.py`, `heat_2d_cylindrical.py`, `heat_3d_axisymmetric.py` | PINN | heat in several settings
- `time_discrete_neural_methods/discrete_pinns/1d_heat_variable_diffusion.py`, `nd_heat.py` | `DiscretePINN` | time-marching networks
- `benchmarks/benchmarks_jax/heat_time_convergence`, `anisotropic_diffusion` | Runge-Kutta orders, anisotropic disk and 3D field | time-convergence benchmarks

### Advection, advection-diffusion, reaction
- `dg/classical_approach/general_elliptic/solve_1d_convection_diffusion.py` | SIPG + upwind | boundary layer
- `dg/time_dependent/1d_transport_equation.py` | `TimeDiscreteDGscheme`, upwind, artificial viscosity, periodic | Shu-Osher profile, one period returns u0 (reference)
- `dg/time_dependent/2d_gray_scott_reaction_diffusion.py`, `fem/solve/time_dependent/2d_gray_scott_reaction_diffusion.py` | Pareschi-Russo | stiff reaction-diffusion, gap to FD reference
- `dg/classical_approach/general_elliptic/solve_2d_system_diffusion_advection{,_multi_space}.py` | coupled DG systems | multi-space DG
- `fem/learnable_approach/advection_3D_fem_patchwise.py`, `supg_learned_tau_closure.py` | 3D FEM with learned basis, learned SUPG tau | learnable FEM closures
- `kernel/advection_reaction_diffusion_{1d_segment,2d_square_*}.py` | kernel collocation, three regimes | ADR with anisotropic and convection-dominated cases
- `vf/hyperbolic/transport_rotating_gaussian_2d.py` | P0 upwind FV | rotation
- `pinns/time_dependent_pdes/hyperbolic_pdes/transport_2d.py`, `flows/lagrangian_pinn_*.py` | PINN, Lagrangian PINN flows | transport and Vlasov in a given field
- `benchmarks/benchmarks_jax/dg_convection_diffusion`, `dg_hyperbolic`, `time_discrete_neural_methods` | rates, fluxes, limiters | benchmarks

## Wave

- `fem/solve/time_dependent/2d_wave_sphere.py` | linearised Euler on S^2, Newton-Krylov | waves on a manifold mesh
- `kernel/time_dependent/wave_2d_square.py` | first-order system, `TimeDiscreteCollocationScheme` | kernel wave
- `pinns/time_dependent_pdes/hyperbolic_systems/wave_nd.py`, `linearized_euler_1d.py` | PINN | wave and acoustics
- `projection/linearized_euler_exact_sol*.py` | `Projector` fit | exact solution fit, from data
- `rom/wave_symplectic.py` | Hamiltonian ROM with a symplectic basis | nonlinear wave ROM

## Elasticity, hyperelasticity, contact

- `fem/solve/classical_approach/elasticity/solve_2d_linear_elasticity_cantilever.py` | Q-elements, exact Timoshenko-Goodier | linear elasticity baseline
- `.../elasticity/solve_2d_linear_elasticity_cantilever_splines.py` | vector B-splines, MG | spline elasticity with MG
- `.../elasticity/solve_2d_hyperelasticity_neo_hookean.py` | Q2, `NewtonKrylov` + `per_solve` MG on unstructured nested levels | FEniCS cork tunnel (reference)
- `.../elasticity/solve_2d_tire_contact.py` | hyperelasticity + contact, Newton-Krylov + MG | `Contact` boundary form
- `.../elasticity/solve_3d_hyperelasticity_liver.py` | 3D hexahedra, MG | large nonlinear 3D (CLI)
- `.../elasticity/solve_3d_homogenisation_octet_truss.py` | periodic homogenisation, MG, batch of six strains | C_hom against EasyFEA (reference)
- `kernel/linear_elasticity_cantilever_{kernel,random_features,random_features_global,learned_bases}.py` | kernel / random features / learned bases | cantilever by collocation
- `rom/elasticity.py` | reduced model with a shared basis | ROM of plane elasticity
- `benchmarks/benchmarks_jax/hyperelasticity`, `homogenisation` | four discretisations, octet truss | benchmark of the above

## Stokes, Navier-Stokes

- `fem/solve/classical_approach/stokes/solve_stokes_block_preconditioners_2d.py` | Taylor-Hood, `BlockSchurPreconditioner` (diag, triangular, LU), MG velocity | iterations flat in h, unpreconditioned counts in the docstring (reference)
- `.../stokes/solve_stokes_saddle_2d.py` | `EllipticSaddleScheme` | what inf-sup does
- `.../stokes/solve_stokes_splines_2d.py`, `solve_stokes_splines_block_schur_2d.py` | spline pairs, block Schur | stable pairs and MG
- `dg/classical_approach/stokes/solve_stokes_dg_block_preconditioners_2d.py` | DG Q2/Q1, MG + Schwarz | block preconditioners for DG
- `fem/solve/classical_approach/navier_stokes/solve_lid_driven_cavity_navier_stokes_2d.py` | Newton-Krylov, FGMRES, block-triangular, Schwarz-smoothed V-cycle, LSC or PCD, continuation in Re | Ghia comparison, timings in the docstring (reference)
- `.../navier_stokes/solve_lid_driven_cavity_fas_2d.py` | nonlinear multigrid `FASSolver` | FAS vs Newton-Krylov
- `.../navier_stokes/solve_cylinder_schaefer_turek_2d.py`, `solve_cylinder_schaefer_turek_unsteady_2d.py`, `compare_cylinder_unsteady_solvers.py`, `replay_cylinder_unsteady_2d.py` | Schafer-Turek 2D-1 and 2D-2 | cylinder wake, stage solvers
- `.../navier_stokes/solve_aneurysm_3d.py`, `aneurysm.py` | 3D FEM reference | aneurysm flow for PINN comparison
- `dg/classical_approach/navier_stokes/solve_lid_driven_cavity_navier_stokes_dg_2d.py` | DG cavity, MG + Schwarz | DG NS
- `pinns/stationary_pdes/elliptic_systems/navier_stokes_2d_{lid_driven,cylinder,square,NS2d-C}.py`, `navier_stokes_3d_aneurysm*.py`, `aneurysm_pinn.py` | PINN NS, WS-PINN, transfer with adapters | PINN flows
- `pinns/time_dependent_pdes/parabolic_systems/navier_stokes_2d.py`, `navier_stokes_3d_beltrami.py` | unsteady PINN NS | Ethier-Steinman
- `fbpinns/navier_stokes_2d_lid_driven_fbpinn.py` | PINN and FBPINN vs FEM | cavity
- `rom/stokes_supremizers.py` | supremizers | Stokes ROM
- `benchmarks/benchmarks_jax/navier_stokes_preconditioners` | block Schur family, cavity and cylinder | benchmark of the above

## Euler, shallow water, Burgers (hyperbolic)

- `vf/hyperbolic/euler_sod_1d.py` | Rusanov, HLL, HLLC, Roe | flux dissipation on Sod (reference for FV)
- `vf/hyperbolic/burgers_1d.py`, `euler_cylindrical_explosion_2d.py`, `euler_rayleigh_taylor_2d.py`, `euler_naca0012_2d.py` | FV, MUSCL, Gmsh airfoil | 2D FV cases
- `dg/time_dependent/1d_sod_shock_tube.py` | DG P2 + HLLC + artificial viscosity, SSPRK3 | exact Riemann comparison
- `dg/time_dependent/2d_euler_cylindrical_explosion.py`, `2d_euler_riemann.py` | DG Q1/Q2, HLLC, limiter or positivity limiter | 2D Euler (CLI)
- `dg/enriched_approach/1d_shallow_water.py`, `2d_shallow_water.py`, `1d_linear_advection.py` | DG with PINN-enriched basis | approximately well-balanced
- `pinns/time_dependent_pdes/hyperbolic_pdes/burgers_*`, `concave_flux_shock_rarefaction_1d.py`, `hyperbolic_systems/shallow_water_dam_break_1d.py` | shock-fitting PINNs | shocks with a fitted discontinuity
- `time_discrete_neural_methods/discrete_pinns/1d_euler.py`, `2d_multiscale_euler.py`, `advanced_examples/euler_2d_double_shear_layer*.py` | discrete PINNs | Euler with time-marching networks
- `benchmarks/benchmarks_jax/dg_hyperbolic`, `dg_enriched_well_balanced` | degree, flux, limiter | benchmarks

## Maxwell, magnetostatics, curl-curl

- `fem/solve/classical_approach/maxwell/scattering_pec_disk_mg.py` | Nedelec_1/2, FGMRES + shifted-operator MG, Hiptmair smoother | PEC disk at k0 = 10 pi, iterations and errors in the docstring (reference)
- `.../maxwell/scattering_l_shape_mg.py`, `scattering_schwarz_vs_mg.py`, `scattering_pec_disk_mie.py` | L-shape; ORAS vs MG; Mie reference | Maxwell scattering variants
- `.../divdiv_curlcurl/solve_curlcurl_splines_hiptmair_2d.py`, `solve_hdiv_hcurl_unstructured_disk_2d.py` | spline H(curl) with Hiptmair-Xu; RT and Nedelec on a curved disk | de Rham spaces
- `fem/solve/classical_approach/multi_materials/*.py`, `dg/classical_approach/multi_materials/*.py`, `pinns/stationary_pdes/elliptic_pdes/magnetostatic_2d*.py` | magnetostatics, FEM, DG, PINN | multi-material
- `benchmarks/benchmarks_jax/spline_derham_preconditioners` | ASP, Hodge, mass inverse on O-grid, T-junction | spline Hodge-Laplacian preconditioners
- MHD and tokamak equilibria: no script in this repository, they live in `scimba-plasma-dev`.

## Vlasov, kinetic

- `flows/lagrangian_pinn_linear_vlasov{,_2d2v}.py` | Lagrangian PINN | 1D1V and 2D2V Vlasov in a given field
- `mesh/phase_space_sphere.py` | domain times velocity sphere | phase-space mesh

## ODE and flows

- `ode/pendulum_batch_integration.py`, `sir_batch_integration.py`, `implicit_vs_explicit_euler.py` | `Rk4Flow`, `ImplicitEulerFlow`, batches | flows over batches of initial states
- `ode/pendulum_flow.py`, `pendulum_flow_rollout.py`, `pendulum_continuous_flow_fit.py` | learned flows with `Projector` | learning flow maps; data plus physics
- `ode/nonseparable_hamiltonian_symplectic.py`, `lotka_volterra_noncanonical.py`, `degenerate_variational_integrator*.py`, `adams_bashforth_multistep.py` | symplectic, non-canonical, DVI, AB | integrator validation
- `ode/gradient_flow_learning.py`, `sir_beta_identification.py` | learning a gradient flow, identifying beta | see inverse
- `pinns/odes/malthus_equation.py` | PINN ODE | minimal ODE PINN
- `benchmarks/benchmarks_jax/time_operators`, `time_unification`; `tests/test_jax/ode_approx/test_rollout_perf_guard.py` | composition of steps, compile counts | perf guards

## Inverse problems

- `fem/learnable_approach/inverse_reaction_disk_fem_2d.py` | differentiable FEM solve + `Projector` | reaction field recovery
- `dg/learnable_approach/dgelliptic_inverse_reaction_coeff.py` | differentiable DG solve | learn c(x)
- `fem/solve/time_dependent/1d_heat_inverse_variable_coefficient.py`, `dg/time_dependent/1d_heat_inverse_constant_coefficient.py` | time-dependent inverse | recover k
- `pinns/inverse_problems/helmholtz_inverse_nu.py` | PINN with a trainable scalar | (reference)
- `ode/sir_beta_identification.py` | ODE identification | SIR contact rate
- `fem/learnable_approach/cubic_reaction_trained_closure.py`, `supg_learned_tau_closure.py` | closures trained through a solve | learned closures
- `benchmarks/benchmarks_jax/inverse_reaction` | four discretisations of one inverse problem | benchmark

## Reduced-order models

- `rom/thermal_block.py` | Galerkin ROM, Q2 20 x 20, 9 conductivities | minimal workflow (reference)
- `rom/heat_time_pod.py`, `burgers_reduced_time_scheme.py`, `allen_cahn_gradient_flow.py` | time ROMs | POD in time, LSPG, gradient flows
- `rom/dg_advection_diffusion.py`, `elasticity.py`, `stokes_supremizers.py`, `nonaffine_reaction_eim.py`, `nonlinear_diffusion.py` | LSPG, shared basis, supremizers, EIM, hyper-reduction | ROM per model class
- `rom/burgers_cnn_autoencoder_rom.py`, `burgers_trained_autoencoder.py`, `burgers_learned_closure.py`, `tp_closure_preconditioned_residual.py` | autoencoders and closures | nonlinear manifolds
- `rom/validation/*.py` | error vs rank, energy optimality, greedy | validation of each case above
- `benchmarks/benchmarks_jax/rom_convergence` | accuracy against rank and hyper-reduction | benchmark; tests in `benchmarks/slow_tests/test_jax/rom/`

## Mesh, geometry, hierarchy

- `mesh/mesh_1d.py`, `mesh_2d.py`, `mesh_mapping.py`, `meshes.py` | `Mesh` with simple and learnable mappings | mesh API
- `mesh/meshes_gmesh/example_macro_mesh_{flower,from_curve,hole,lshape,step}.py` | macro meshes from curves and Gmsh | geometries to `MacroMesh`
- `mesh/meshes_gmesh/example_mesh_hierarchy.py` | nested hierarchy from a curved boundary | input of MG on unstructured meshes
- `mesh/point_location.py`, `irregular_domains.py`, `earth_crust_mesh.py` | point location, shared domains, cubed sphere x radial segment | tools
- `benchmarks/slow_tests/test_jax/mapping/mesh_hierarchy.py` | hierarchy checks | heavy tests

## Fine-tuning

- `fine_tuning/api_tour_pinn.py`, `parametric_pinn_specialisation.py`, `boundary_layer_specialisation.py`, `fno_pretrain_then_physics.py`, `ode_flow_regime_shift.py` | adapters (PiSSA, LoRA...) on trained networks | specialise a pre-trained model

## Benchmarks and slow tests

- `benchmarks/benchmarks_jax/<family>/` are benchopt families (`objective.py`, `datasets/`, `solvers/`, `Makefile`); run
  `make -C benchmarks/benchmarks_jax run_test FAMILIES="pinns fem"` from the repository root (`benchmarks/README.md`).
  Families: `anisotropic_diffusion`, `dg_convection_diffusion`, `dg_convergence`, `dg_enriched_well_balanced`, `dg_hyperbolic`,
  `dg_learned_basis`, `fem`, `fem_convergence`, `geometries_2d`, `geometries_3d`, `heat_time_convergence`,
  `helmholtz_shifted_laplacian`, `homogenisation`, `hyperelasticity`, `inverse_reaction`, `kernel`, `kernel_learned_basis`,
  `navier_stokes_preconditioners`, `neural_operator`, `nonlinear_solvers`, `pinns`,
  `rom_convergence`, `spline_derham_preconditioners`, `time_discrete_neural_methods`.
  Other: `sparse_direct/`, `time_operators/` (README and `results/reference_tables.md`), `vmap_bricks_experiment/` (batched assembly experiments).
- `benchmarks/nonregression/` archives and compares results per commit; `benchmarks/perf_tracking/` keeps dated perf records
  (`track.py`, `records.jsonl`); `benchmarks/slurm/` submits to a cluster.
- `benchmarks/slow_tests/test_jax/**` holds the slow solver tests moved out of the pipeline (convergence rates, MG levels, high degrees):
  `pytest benchmarks/slow_tests -o python_files="*.py" -o python_functions="bench_*"` (`benchmarks/slow_tests/README.md`).
  Useful as usage references: `linear_approximation/schwarz*.py`, `multigrid_*.py`, `spline_derham_*.py`, `time_discrete_fe.py`,
  `dev_guides/guide_weak_form.py`, `guide_physical_model.py`, `guide_galerkin_method.py`.
- `benchmarks/benchmarks_jax_old/`: older copies, kept for history.

## scimba_torch examples (short)

`examples/examples_torch/` (deep Ritz, domain, flows, geometry, pinns, plots, projection, time_discrete) and
`benchmarks/benchmarks_torch/` use the torch backend, which has the neural stack only. Do not copy their imports into JAX scripts.

## Sibling repositories named in the code

`scimba-plasma-dev` (tokamak, MHD, equilibrium code), `scimba-climate-dev` and `scimba-waves-dev` (waves, FWI) consume scimba as a library.
They are not explored here; look there for plasma, climate and waves applications.

## Pending library changes (branch fix/examples-docs, 2026-11-30, not yet on develop)

- Public helpers that replace former private imports: `scimba_jax.plots.plots_galerkin.flow_fields` (was `_flow_fields`); `ContinuousBatchedProjector` / `DiscreteBatchedProjector` replace `PhysicNOProjector` / `NOProjector` in examples and benchmarks.
- Known gap: no public batched FEM solve. `uq_batched_transport_1d*.py` and `neural_operators/physic_no/laplacian_2d_disk_geofno.py` still use `EllipticFEscheme.factorise` plus private `_make_back_solve_fn` (backlog item "solve_batch unstructured").
- Benchmarks: each folder gets a README.md with a dated results table (date, machine, backend/precision, commit, command, numbers); append rows, never edit old ones. Done for geometries_3d, helmholtz_shifted_laplacian, navier_stokes_preconditioners.
- In examples, fit a network to samples by writing the `Projector` + `CollocDataResidual` explicitly; `sample_fits.project_values` is library-internal (Franck 2026-11-30).
