# Scimba (JAX) overview for an agent that writes scripts

Scope: `src/scimba_jax` (the JAX backend; `scimba_torch` is out of scope here).
Paths are relative to the repository root. Rules and reading order are in
`README.md`. Detailed tools per method are in `methods/*.md`.

Central idea: the **approximation space** (a network, a FE/DG variable set, a
kernel expansion) is interchangeable under the same
**residuals / weak forms written as `ParamFunction`s**. Classical solves
(FEM, DG, FV, collocation) and learning (PINN, operators, fits) share the
vocabulary.

## 1. Package layout (`src/scimba_jax/`)

| Subpackage | What it holds |
| --- | --- |
| `domains/` | meshless domains for samplers and PINNs: `meshless_domains/domains_1d.py` (`Segment1D`), `domains_2d.py` (`Square2D`, `Disk2D`, `Polygon2D`, `Circle2D`...), `domains_3d.py` (tube, `FusiformAneurysm3D`), `domains_nd.py` (`HypercubeND`, `BallND`, `CartesianProduct`); `sdf.py` signed distances; `domain_mapping.py` |
| `mapping/` | geometry maps: `mapping.py` (`Mapping`, `InvertibleFunction`), `macro_mesh.py` (`MacroMesh`, `macro_mesh_ogrid_disk`, `macro_mesh_from_loops`, `macro_mesh_rectangle`...), `mesh_hierarchy.py` (`unstructured_mesh_hierarchy`, `mesh_hierarchy*`), B-splines (`bsplines.py`, `bspline_fitting.py`, `bspline_gluing.py`), `displacement_map.py`, `field_mapping.py`, `analysis_suitable.py` (G^1/C^1 multipatch), `hex_macro_mesh.py` |
| `linear_approximation/` | the classical numerics stack (below) |
| `linear_approximation/meshes/` | `Mesh` (structured, optionally mapped), `cartesian_mesh`, `rectilinear_mesh`, `UnstructuredMesh` (cell list, curved cells), `BlockStructuredMesh` (multipatch from a `MacroMesh`), `tensor_mesh` (products, space-time), `gmsh_io.py`, `gmsh_shapes.py`, `spline_patch_mesh.py`, `moved_mesh.py`, `manifold_mesh.py`, level-set masks (phi-FEM), `cell_family.py` |
| `linear_approximation/quad/` | reference quadrature (`UnitSquareTensorized`, `gauss_quad.py`) |
| `linear_approximation/basis/` | local bases and spaces: `analytic_bases.py` (`lagrange_space`, Taylor, B-spline, Nedelec/RT), `spline_multipatch.py` (`spline_derham_space`, `SplineDeRham`), `hermite_bezier*.py`, `kernel_basis.py`, `fourier_basis.py`, `general_bases.py` (`AnalyticBasis`), `random_network_basis.py`, dof maps, continuity/extraction |
| `linear_approximation/variables/` | `VariablesFE`, `VariablesDG`, `VariablesFV`, `VariablesVectorElement`, collocation variables: DOFs + basis + mesh, `evaluate`, `projector`, `sample_projector` |
| `linear_approximation/galerkin/fem/` | `EllipticFEscheme` (and multi-space / block-structured / conforming variants), `TimeDiscreteFEscheme` |
| `linear_approximation/galerkin/dg/` | `EllipticDGscheme`, fluxes (`flux.py`), `TimeDiscreteDGscheme`, `ExplicitTimeDiscreteDGscheme`, `PeriodicEllipticDGscheme`, limiters, artificial viscosity, enriched DG |
| `linear_approximation/finite_volume/` | `EllipticFVScheme`, `FiniteVolumeScheme`, `TimeDiscreteFVscheme`, FV fluxes, steady marching (`steady.py`), hyperbolic reconstruction |
| `linear_approximation/collocation/` | `EllipticCollocationScheme`, `EllipticMFSScheme`, `TimeDiscreteCollocationScheme` (kernel / RBF collocation) |
| `linear_approximation/phi_fem/` | `phifem_scheme.py`, `masked_poisson.py` (phi-FEM on a level set) |
| `linear_approximation/solvers/` | `newton.py` (`LinearKrylov`, `NewtonKrylov`, `NewtonSolver`, `LinearSolve`), `krylov.py` (`linear_solve`, cg/bicgstab/minres/fgmres lax), `multigrid.py` (`MG`, `FASSolver`), `smoothers.py`, `preconditioners.py` (`per_solve`, block Jacobi/Gauss-Seidel, coloured Jacobi), `schwarz/` (`Schwarz`, `Subdomains`, coarse spaces), `schur.py` (block Schur for saddle points), `helmholtz.py` (`shifted_laplacian_solver`), `shifted.py`, `sparse_direct.py` (FFI SuperLU / cuDSS), spline auxiliary-space and Hodge solvers |
| `linear_approximation/transfer/` | grid transfer and hierarchies: `hierarchy.py` (`build_hierarchy_structured`, `build_hierarchy_nested`), nested, spline, Hermite-Bezier, vector-element transfers |
| `linear_approximation/error_analysis.py` | `l2_error`, `h1_seminorm_error`, `linf_error`, `directional_error`, `plot_convergence` |
| `nonlinear_approximation/approximation_spaces/` | `ApproximationSpace` (networks), `FlowsApproximationSpace` (ODE flows), `DGEllipticApproximationSpace`, `CollocationEllipticApproximationSpace`, `PhysicNOApproximationSpace`, `LagrangeInterpolationSpace`, `BSplineInterpolationSpace`, `FiniteBasisApproximationSpace`, shock fitting, density flows |
| `nonlinear_approximation/networks/` | `MLP`, `ScimbaModule`, `ScalarParam`, ResNet, PirateNet, ICNN, embeddings, `structure_preserving_nets/` |
| `nonlinear_approximation/model_class/` | `ParamFunction` family (`funcparam*.py`) |
| `nonlinear_approximation/integration/` | samplers: `DomainSampler`, `TensorizedSampler`, `UniformTimeSampler`, `UniformParametricSampler`, `DataSampler`, `BoxSampler` |
| `nonlinear_approximation/numerical_solvers/` | `Projector` (the training object), batched / ensemble / multi-time projectors, `DiscretePINN`, `sample_fits.py` (internal fit helper) |
| `nonlinear_approximation/optimizers/` | `optimizers.py` (ENG, MFENG, DSGNAR, ANaGRAM, RATATAM), `native_optimizers.py` (Adam, L-BFGS, SS-BFGS...), losses, schedules, line search |
| `nonlinear_approximation/fine_tuning/` | adapters (LoRA, PiSSA, DoRA...), `api.py` |
| `physical_models/` | residuals (`abstract_residuals.py`, `boundary_residuals.py`, `initial_residuals.py`, `data_residuals.py`), weak forms (`classical_weakform/`), weak boundary conditions (`weak_boundary_conditions.py`), ready PINN models (`elliptic_pde/`, `temporal_pde/`, `conservative_pde/`, `ode/`), `function_approximator/` |
| `time_discrete/` | `butcher_tableau.py` (`build_*_tableau`), abstract time-discrete solvers, adjoints, `SchurCrankNicolson` |
| `ode_approx/` | ODE flows (`Rk4Flow`, `ImplicitEulerFlow`, symplectic flows), vector-field spaces (Hamiltonian, gradient flow...) |
| `neural_operator/` | `discrete_no/` (FNO, U-Net, graph, attention), `physic_no/` (DeepONet, physics-informed), `data_for_no/` (`GridData`, mesh/point-cloud data), `layers/` |
| `rom/` | reduced models: `ReducedBasis`, `POD`, `StrongGreedy`, `WeakGreedy`, `LinearROM`, `NonlinearROM`, hyper-reduction, manifolds (autoencoders), time ROMs |
| `splines/` | 1D spline kernels (`bernstein.py`, `knots.py`, `evaluation.py`, `insertion.py`, `projections.py`) |
| `utils/` | `scimba_pytree.py` (`ScimbaPytree`), `batched_bricks.py`, `functional_fields.py`, `padded_batch.py`, `host_workers.py`, `memory.py`, `model_type.py`, `conjugate_gradient.py` |
| `plots/` | `plots_galerkin.py` (`sample_solution`, `plot_solution_2d`), `plots_nd.py` (`plot_abstract_approx_space(s)`) |
| `regression_testing/` | convergence references used by tests |

Related top-level: `src/scimba/` is the backend layer (`import scimba`),
`src/scimba_common/` shared helpers, `src/scimba_torch/` the torch twin.
Sibling repositories named in the code (not covered here): `scimba-plasma-dev`
(tokamak and MHD code), `scimba-climate-dev`, `scimba-waves-dev`.
Design notes live next to the code (`NOTES.md`, `notes/`, `CLAUDE.md` per
subpackage); math docs in `*/doc_math/*.html`; human developer maps in
`doc_dev/*.html` (`decision_trees.html`, `map_*.html`).

## 2. Base tools

### Backend layer, dtype, keys (`src/scimba/__init__.py`, `src/scimba/_backends/_jax.py`)
- Every script does `import scimba` and writes `scimba.xp.sin`, `scimba.vmap`,
  `scimba.jit`, `scimba.grad`, `scimba.random.key(0)`, `scimba.at(x)[i].add(v)`,
  `scimba.block_until_ready`, `scimba.count_compilations(fn)`, `scimba.log_compiles`.
  `scimba.xp` is the `jax.numpy` API (or torch). Backend: `scimba.set_backend("jax")`
  or env `SCIMBA_BACKEND` (default `jax`), before importing the modules that use it.
- Float64 is the default: `scimba_jax/__init__.py` enables `jax_enable_x64`.
  `scimba_jax.get_default_dtype()` / `set_default_dtype(scimba.xp.float32)` switch it.
  `scimba_jax.enable_compilation_cache()` (or env `SCIMBA_COMPILATION_CACHE`) keeps
  compiled programs on disk (off by default).
- PRNG keys: `key = scimba.random.key(0)`, `key, sub = scimba.random.split(key)`.
  Never `PRNGKey`. Keys are pytree leaves; `Projector.project(key, ...)` returns the new key.

### `ScimbaPytree` (`src/scimba_jax/utils/scimba_pytree.py`)
Base class of nearly every object (schemes, spaces, weak forms, networks). Registers
subclasses as JAX pytrees automatically; do not write `tree_flatten`.
- Placement by writing: a field holding a `scimba.xp` array goes to `children`
  (traced, batchable, differentiable), anything else (Python scalar, string,
  callable, `numpy` array) goes to `aux_data` (compile-time constant, must hash by value).
- `dynamic()` forces `children` for a value that holds no array but must vary at run time
  (a Python float varied by a batch). `static()` forces `aux_data` for an array that must stay
  a constant (last resort, silent cost in HLO).
- Question to ask on a field: can two members of one batch carry different values? Yes: `jnp`
  array (children). No: leave it a Python value.
- Floats in `aux_data` are compile constants: three distinct values mean three compilations and
  `create_batch` silently keeps the first. Integer tables (topology) belong in `aux_data`.
- `obj.save(...)` / `Class.load(...)` serialise a pytree.
- Traps: a hand-written module-level function as data keeps a stable compile key; a fresh
  `lambda` per call defeats executable reuse (root `CLAUDE.md`, "Compilation").

### `trainable` (same file, plus `nonlinear_approximation/numerical_solvers/partition_parameters.py`)
- A leaf is trainable only if the field that holds it declares it: class form
  `weight = trainable(True)`. Default is frozen. `trainable(obj, False)` is a barrier: the whole
  subtree is frozen and traversal stops. `trainable(obj, True)` selects nothing.
- Networks (`MLP`, `Linear`) declare their own weights. Model data (coefficients, sources, mesh,
  geometry) stay frozen; an inverse problem declares a field in its own user class
  (example: `ScalarParam` in `examples/examples_jax/pinns/inverse_problems/helmholtz_inverse_nu.py`).
- `auto_partition` / `auto_combine` split active from frozen leaves; `Projector` uses them.
  A shared active leaf under two owners is refused with an explicit message.

### `ParamFunction` (`nonlinear_approximation/model_class/funcparam*.py`)
The language of physics. A `ParamFunction` wraps a callable plus its named arguments (`f_type`)
and supports algebra and differential operators, so weak forms and residuals are written as
expressions, never as loops.
- `f_type` / `model_type` strings list the arguments joined by `_`: `"x"`, `"x_mu"`, `"t_x"`,
  `"t_x_mu"`, `"x_n_mu"` (a boundary residual gets the normal `n`), `"u_mu"` (ODE state),
  `"dofsl"` (current discrete state in weak forms). Reserved symbols: `t, n, h, mu, dofsl, alpha, beta`
  (`utils/model_type.py`). `mu` is the parameter vector; other letters are free variables.
- Variants: `ParamScalarFunction`, `ParamVecFunction`, `ParamFieldFunction` (vector field),
  `ParamMatrixFunction` (`funcparam_scalar.py`, `funcparam_matrix.py`, ...). The base class is
  `ParamFunction` in `funcparam.py`.
- Operators: `u.gradient("x")`, `u.divergence("x")`, `u.laplacian("x")`, `u.curl("x")`,
  `u.hessian("x")`, `u.jacobian("x")`, `.dot(other)`, `.trace()`, `ParamVecFunction.cat(...)`,
  `arg(pf, "x")`, `@` for matrix-field products, `+ - * /` between functions and scalars.
- Example (weak form, `physical_models/classical_weakform/laplacian_weak_form.py`):
  `u.gradient("x").dot(v.gradient("x"))`. Example (PINN residual,
  `examples/examples_jax/pinns/inverse_problems/helmholtz_inverse_nu.py`):
  `-u.laplacian("x") + nu * u`.

### Approximation spaces
- Neural: `ApproximationSpace({"x": 2}, [(net, "scalar", None)], model_type="x")`
  (`nonlinear_approximation/approximation_spaces/approximation_spaces.py`). Entries are
  `(network, "scalar"|"vec", size)`; several entries make several variables (a coefficient as
  `ScalarParam`, a second field...). Other spaces: flows, DG/collocation wrappers, PhysicNO,
  interpolation spaces (see the subpackage table).
- Classical: a `VariablesFE` / `VariablesDG` / `VariablesFV` (basis + mesh + `dofsl`). Built by
  `lagrange_space(mesh, order, ...)`, `spline_derham_space(mesh, "h1"|"hcurl"|"hdiv"|"l2", degree)`
  or `VariablesDG(basis=AnalyticBasis(...), nb_variables=1)`. Methods: `evaluate(x)`,
  `projector(f)` (L2 projection of a function), `sample_projector(points, values, ...)`
  (projection of scattered samples), `scheme.initialize(u0)` (time-discrete schemes).
- Point evaluation of a FEM / DG solution (`VariablesFE.evaluate`, `linear_approximation/variables/cell_expansion.py`):
  `sol.variables.evaluate(points)` with `points` an `(N, dim)` array returns `(N, nb_variables)`: `(N, 1)` for a
  scalar field, `(N, 2)` for a two-component `(Re, Im)` field (Helmholtz, recipe h). Checked on the heat disk of
  recipe g (3 points, `(3, 1)`, values within 1e-4 of the exact mode). `local_evaluate(point)` takes one point.
  Never call `mesh._unit_hypercube_to_cell` (private) to sample a solution.
- Kernels / RBF: `linear_approximation/basis/kernel_basis.py`, `collocation/`.
- Reading a quantity that is already a space goes through `evaluate`, `projector` and
  `sample_projector`.

### Domains, mappings, meshes
- PINN side: a meshless `Square2D([(-1, 1), (-1, 1)], is_main_domain=True)` plus samplers.
  Residual and weight keys are labels: `domain.get_label()` for the interior (`"interior"` in
  `examples/examples_jax/pinns/stationary_pdes/elliptic_pdes/laplacian_2d_square.py`), the boundary
  labels of `model.boundaries` (`"boundary"` for a whole boundary) and the labels given to data residuals.
- Mesh side: `cartesian_mesh((nx, ny), quad_order=...)` (structured, identity or affine map);
  `Mesh(dim, n_cells, ref_quad=UnitSquareTensorized(...), mapping=Mapping([...]))` for curvilinear
  maps; `UnstructuredMesh(nodes, cells, ref_quad, order)` for cell lists (Gmsh via
  `meshes/gmsh_io.py`, O-grid / macro meshes via `mapping/macro_mesh.py`); `BlockStructuredMesh` for
  multipatch. Boundary sides are named `west/east` (axis 0), `south/north` (axis 1),
  `bottom/top` (axis 2) and `"boundary"` for all (`physical_models/NOTES.md`).
- Hierarchies for MG: `build_hierarchy_structured(scheme_factory, (nx, ny), levels, coarse_blocks="galerkin")`
  (`transfer/hierarchy.py`) for structured / spline meshes; `unstructured_mesh_hierarchy(mesh, n_levels)`
  (`mapping/mesh_hierarchy.py`) for unstructured ones.

### Schemes
- `EllipticFEscheme(model, variables)` (`galerkin/fem/elliptic_fe_scheme.py`): stationary FEM, linear or
  nonlinear (the solve is a Newton, a linear problem converges in one step).
- `EllipticDGscheme(model, variables, flux)` (`galerkin/dg/elliptic_dg_scheme.py`) with a flux from
  `galerkin/dg/flux.py` (`SIPGFlux`, `LocalLaxFriedrichsFlux`, `UpwindFlux`, `ApproximateRiemannFlux`...).
- `EllipticFVScheme` + `TPFADiffusionFlux` / `GodunovFlux`, `EllipticCollocationScheme`, `EllipticMFSScheme`.
- Time: `TimeDiscreteFEscheme`, `TimeDiscreteDGscheme`, `ExplicitTimeDiscreteDGscheme`,
  `TimeDiscreteFVscheme`, `TimeDiscreteCollocationScheme`, all with `butcher_tableau=build_*_tableau()`,
  `dt`, `.initialize(u0)`, `.solve(dofs0, t0=..., nt=...)`.
- Weak model: `AbstractPhysicalWeakModel(dim)` then `.add_weak_form("main", form)` and
  `.add_boundary_condition(side, condition)`, or `AbstractPhysicalWeakModel.from_weak_form(form, dirichlet=g)`
  (`physical_models/abstract_physical_weak_model.py`). Conditions: `Dirichlet`, `Neumann`, `Robin(beta, g)`,
  `Nitsche(g, sigma=)`, `ComplexRobin`, `Sommerfeld(k)` (`weak_boundary_conditions.py`). Dirichlet in FEM is a
  lifting (the DOFs take the datum), in DG it goes through the flux with the datum `g` on `Op(u_h)`.
- Weak forms already coded (`physical_models/classical_weakform/`): `LaplacianWeakForm`, `EllipticWeakForm`
  (A, b, c, f), `NLEllipticWeakForm`, `HelmholtzWeakForm`, `MaxwellWeakForm`, `LinearElasticityWeakForm`,
  `HyperelasticWeakForm` (`NeoHookean`...), `EnergyWeakForm`, `StokesWeakForm`, `NavierStokesWeakForm`,
  `ConservationLawWeakForm1D`, `EulerWeakForm`, `ShallowWaterWeakForm1D/2D`, `GrayScottWeakForm`,
  `MagnetoStaticWeakForm`, `SUPGEllipticWeakForm`, `HcurlWeakForm`, `HdivWeakForm`, `MassWeakForm`.
  A new one subclasses `AbstractWeakForm` and writes `bilinear_form(u, v)` / linear term as `ParamFunction`s.

### Solvers entry points (`linear_approximation/solvers/`)
- `EllipticFEscheme.solve(scheme, matrix_free=..., solver=..., max_iter=...)` (stores the result in
  `scheme.variables.dofsl`), `EllipticFEscheme.solve_pure(scheme, solver=solver)` returns `(dofs, report)`
  and is what `jit`, `vmap` and `grad` take, `solve_pure_batch(build, shared, items, solver=...)` for a batch.
  All inherited from `Galerkin` (`galerkin/galerkin.py`), so DG uses the same names.
- Solver objects: `LinearKrylov(tol=, preconditioner=)`, `NewtonKrylov(tol=, max_iter=, cg_solver=, preconditioner=)`.
  `report.n_linear` counts Krylov iterations, `report.n_iter` Newton steps.
- Preconditioners: `MG(hierarchy, smoother, nu_pre=, nu_post=)` with `ChebyshevSmoother`,
  `DampedJacobiSmoother`, `HiptmairSmoother`, ...; `Schwarz(Subdomains(...), ...)`;
  `BlockSchurPreconditioner` for saddle points; `shifted_laplacian_solver` for Helmholtz;
  `per_solve(MG(hierarchy, setup=False))` rebuilds the coarse operators inside each solve (batched or Newton
  Jacobians). A plain unpreconditioned CG is not the default in examples (`README.md`, rule 6).

### `Projector` and learning objects (`nonlinear_approximation/numerical_solvers/`)
- `Projector(model, space, sampler, optimizer="ENG", weights=..., **kwargs)` in `projectors.py`. Optimisers:
  "ENG" (default, natural gradient), "MFENG", "DSGNAR", "ANaGRAM", "RATATAM", "RATATAM-LM", "Adam",
  "AdamW", "Muon", "L-BFGS", "SS-BFGS", "SS-Broyden", ... Default residual weights: 1 for interior and
  data, 10 for boundary and initial.
  `key, proj = proj.project(key, space, n_epochs, n_colloc, n_bc_colloc=..., n_ic_colloc=..., n_dl_colloc=...)`
  returns a new projector with the trained `proj.space`, `proj.best_loss`, `proj.losses`.
- Batched variants (`batched_projectors.py`, `continuous_batched_projectors.py`,
  `discrete_batched_projectors.py`): `ContinuousBatchedProjector` (ex `PhysicNOProjector`, physics-informed
  operators over a batch of models), `DiscreteBatchedProjector` (ex `NOProjector`, input/output arrays),
  `EnsemblePINNProjector`, `MultiTimeProjector`. The old names are aliases in `physic_no_projectors.py` and
  `no_projectors.py`.
- Residual classes: `InteriorResidual` (`construct_residual(*vars)` returns a `ParamFunction`),
  `BoundaryResidual` family (`DirichletResidual`, `NeumannResidual`, `RobinResidual`,
  `PeriodicDirichletResidual`), `ProjectionResidual` / `InitialResidual`, data: `CollocDataResidual`,
  `CollocComponentsDataResidual` (`physical_models/data_residuals.py`). A model is an
  `AbstractPhysicalModel(main_domain=..., time_domain=...)` holding `physical_residuals[label]` and
  `data_residuals[label]` (`add_data_residual`). Ready models: `LaplacianDirichletND`, `HeatND`,
  `physical_models/function_approximator/FunctionApproximator` (fit `u = f`).
- Samplers: `TensorizedSampler([DomainSampler(domain), UniformTimeSampler(...), UniformParametricSampler(...)],
  model_type=..., bc=True, ic=..., data_samplers={...})`.
- Fitting data: add a `CollocDataResidual(size, model_type, data=(args..., values))` and a `DataSampler(data)`;
  do not write an optax / L-BFGS loop (`nonlinear_approximation/numerical_solvers/sample_fits.py` is an
  internal helper behind the projector).
- Fine-tuning: `nonlinear_approximation/fine_tuning/api.py`.

### Errors, plots
- `l2_error(scheme, u_exact, relative=True)`, `h1_seminorm_error`, `linf_error` (`linear_approximation/error_analysis.py`).
  `u_exact(x)` takes one point and returns shape `(out_dim,)`.
- `sample_solution(scheme, n_side=4)` returns `(points, triangles, values)` for a `tricontourf`;
  `plot_solution_2d`, `plot_abstract_approx_space(s)`. Use `MPLBACKEND=Agg` and save figures.

## 3. Flow of a typical script

### A. Classical FEM / DG solve (`examples/examples_jax/fem/solve/...`, `dg/classical_approach/...`)
1. Data as module-level functions of `x` (source `f`, exact solution, Dirichlet datum): stable compile key.
2. Mesh: `cartesian_mesh(...)`, `UnstructuredMesh(...)` from `macro_mesh_*` / Gmsh.
3. Space: `lagrange_space(mesh, order, by_logical=False)` or `spline_derham_space(mesh, "h1", p)`;
   DG: `VariablesDG(basis=AnalyticBasis(..., local_basis=taylor), nb_variables=1)`.
4. Model: `AbstractPhysicalWeakModel`, a weak form from `classical_weakform/`, boundary conditions per side.
5. Scheme: `EllipticFEscheme(model, variables)` or `EllipticDGscheme(model, variables, SIPGFlux(...))`.
6. Solver: `build_hierarchy_structured(...)` then `LinearKrylov` / `NewtonKrylov` with `MG(...)` (Schwarz when MG does
   not fit); `EllipticFEscheme.solve_pure(scheme, solver=solver)`; store `scheme.variables.dofsl = dofs`.
7. Check: `l2_error`, `h1_seminorm_error`; read `report.n_linear`; plot with `sample_solution`.
8. Time-dependent: `TimeDiscreteFEscheme(spatial_weak_form_factory=..., variables=..., butcher_tableau=..., dt=..., dirichlet=...)`,
   `dofs0 = scheme.initialize(u0)`, `scheme.solve(dofs0, t0=0.0, nt=...)`.
9. Parameters / batches: `solve_pure_batch` inside `scimba.jit`; gradients through the solve by `scimba.grad`
   (implicit adjoint).

### B. PINN training (`examples/examples_jax/pinns/...`)
1. `key = scimba.random.key(0)`; domain `Square2D(...)`, `Segment1D(...)`, time `(t0, t1)`.
2. Sampler: `TensorizedSampler([DomainSampler(domain)], bc=True)` (add `UniformTimeSampler`, `UniformParametricSampler`).
3. Network: `MLP(in_size, out_size, hidden_sizes, key=...)`; space `ApproximationSpace({"x": d}, [(net, "scalar", None)], model_type="x")`.
4. Model: a ready one (`LaplacianDirichletND(domain, f_rhs, bc="weak"|"strong", model_type="x")`, `HeatND`...) or an
   `AbstractPhysicalModel` with `InteriorResidual` / `BoundaryResidual` subclasses and `add_data_residual`.
5. `Projector(model, space, sampler, optimizer="ENG", weights={"interior": [1.0], "boundary": [40.0]})`.
6. `key, pinn = pinn.project(key, space, n_epochs, n_colloc, n_bc_colloc=...)`; read `pinn.best_loss`, `pinn.space`.
7. Evaluate / compare: `plot_abstract_approx_space(...)`, or against an FEM reference.

### C. Neural operator / data fit (`examples/examples_jax/neural_operators/...`, `projection/...`)
1. Data as arrays (`(n_samples, grid..., channels)`) or a `GridData`/mesh data object (`neural_operator/data_for_no/`).
2. Operator: `FNO(grid, in_ch, out_ch, key, n_modes=, hidden_channels=, n_blocks=)`, `UNet...`, DeepONet (`physic_no/`),
   graph operators.
3. Training object: `DiscreteBatchedProjector` (`NOProjector`) for input/output arrays, `ContinuousBatchedProjector`
   (`PhysicNOProjector`) for physics-informed operators; `projector.project(key, operator, n_epochs, batch_size=...)`.
4. Predict: `projector.evaluate(inputs)`; report train and test relative errors.
5. Plain function fit: `Projector` with `CollocDataResidual` (`recipes.md`, d).

## 4. Where details live

| Topic | Page |
| --- | --- |
| Lagrange / spline / Hermite-Bezier FEM, MG, Schwarz, saddle points | `methods/fem.md` |
| DG fluxes, limiters, enriched DG | `methods/dg.md` |
| Finite volume | `methods/fv.md` |
| Kernel and RBF collocation | `methods/collocation_kernels.md` |
| PINNs, optimisers, FBPINN, discrete PINNs | `methods/pinns.md` |
| FNO, U-Net, DeepONet, graph operators | `methods/neural_operators.md` |
| Reduced-order models | `methods/rom.md` |
| Time schemes, ODE flows | `methods/time_integration.md` |
| Inverse problems | `methods/inverse.md` |
| Numerical choices per PDE | `models/<model>/choices.md` |
| Where to start from an example | `examples_map.md` |
| Minimal skeletons | `recipes.md` |

## 5. Frequent traps (full list: root `CLAUDE.md`)
- Compile cost grows with refinement or parameter values when set-up runs inside traced code or loops over
  cells/patches. Build mesh, hierarchy and `MG` outside `vmap`, `vmap` only the computation
  (`examples/examples_jax/fem/solve/classical_approach/general_elliptic/uq_batched_transport_1d_mg.py`).
- `x ** p` with a vmapped exponent gives NaN derivatives: use repeated products.
- Non-symmetric operators (advection) need `bicgstab` or FGMRES (CG stalls on them).
- DG penalty `h` is local (`SIPGFlux(sigma, h=None)` reads the face `h`); an explicit global `h` is only valid on a uniform mesh.
- ENG is the default optimiser; compare two cases with the same optimiser.
- Source data of a model are frozen unless a user class declares `trainable(True)` on them.

## 6. Special functions

`scimba.xp` (the array namespace of both backends) has no Bessel functions (no `j0`, `jv`). Inside a traced function (initial datum, source, exact solution passed to `l2_error`) write the function as a series in `xp`, for example `J0(z) = sum_k (-z^2/4)^k / (k!)^2`, 25 terms, exact to rounding for `z <= 3` (recipe g). `scipy.special` may be used on the host for post-processing only (a printed reference value, a plot), never inside functions given to schemes, projectors or `l2_error`.
