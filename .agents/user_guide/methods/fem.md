# Continuous Galerkin FEM (`src/scimba_jax/linear_approximation`)

Read `../README.md` first (rules). This page lists what the CG-FEM method offers, the option names, which
combinations work, what the library measured, and the traps. Paths are relative to `src/scimba_jax/` unless
they start with `examples/`, `benchmarks/`, `tests/` or `doc_dev/`. The code and its tests stay the
reference; session learnings (timings, memory, options that pay or not) go to `methods/logs/fem.md`.

## 1. What it is, when to use it

CG-FEM is the default method for linear and nonlinear elliptic problems on a meshable geometry, for saddle
points (Stokes, Navier-Stokes) with inf-sup stable pairs, for H(curl) / H(div) problems (Maxwell, grad-div),
for elasticity and hyperelasticity, and for implicit time stages of those. Its strengths are error per
second at degree 2-3, a compile time that does not grow with refinement, a multigrid family for nearly every
space, and a differentiable solve (`solve_pure`, batches under `vmap`, implicit-function gradients).

Use another method when the unknown is discontinuous (shocks, upwinding: DG, `methods/dg.md` if present, or
FV), when there is no mesh (PINN, kernel collocation), or when only the level set of the domain is known
(phi-FEM, `linear_approximation/phi_fem`). Quad and hexahedral cells only: no triangles or tetrahedra as
cells (a tetrahedral gmsh mesh can be split into hexahedra, see `gmsh_hex_from_surface` in the liver example).

Everything is written in the user API of the four-question rule: the weak form is a `ParamFunction`
expression (or a class of `physical_models`), the scheme assembles, the solver and preconditioner come from
`linear_approximation/solvers`. No quadrature loop, no Dirichlet elimination, no Krylov loop in a script.

## 2. Key objects and files

| Concept | Class / function | File |
| --- | --- | --- |
| Cartesian mesh (any dim, affine map) | `cartesian_mesh(n_cells, quad_order, bounds, storage)`, `rectilinear_mesh` | `linear_approximation/meshes/cartesian_mesh.py` |
| Mapped structured mesh | `Mesh(dim, n_cells, ref_quad, mapping=Mapping(...))` | `linear_approximation/meshes/mesh.py` |
| Unstructured quad/hex mesh | `UnstructuredMesh` (`from_gmsh`, `from_macro_mesh`, `unstructured_from_cells`) | `meshes/unstructured_mesh.py`, `meshes/cell_maps.py` |
| Patches | `MacroMesh`, `BlockStructuredMesh(macro, n_cells, ref_quad)` | `mapping/macro_mesh.py`, `meshes/block_structured_mesh.py` |
| Product mesh | `tensor_mesh`, `ProductBlockMesh` | `meshes/tensor_mesh.py` |
| Lagrange space | `lagrange_space(mesh, order, out_dim, basis_type)` | `linear_approximation/basis/analytic_bases.py` |
| Spline de Rham space | `spline_derham_space(mesh, kind, degree)`, `SplineDeRham` | `basis/spline_multipatch.py` |
| Hermite-Bezier | `hermite_bezier_basis`, `HermiteBezierDofMap`, `hermite_bezier_tensor_space`, `hermite_bezier_cell_mesh` | `basis/hermite_bezier.py`, `basis/hermite_bezier_cells.py` |
| Vector elements | `local_rt_basis`, `local_nedelec_basis`, `VariablesVectorElement` | `basis/analytic_bases.py`, `variables/variables_vector_element.py` |
| Fourier product | `periodic_angle_mesh`, `fourier_basis`, `TensorBasis`, `glued_tensor_dof_map` | `basis/fourier_basis.py`, `basis/tensor_basis.py`, `basis/tensor_dof_map.py` |
| Scheme, one mesh | `EllipticFEscheme(pde, variables, linearization=, assembly=)` | `galerkin/fem/elliptic_fe_scheme.py` |
| Saddle scheme | `EllipticSaddleScheme(model, [velocity, pressure])` | `galerkin/fem/elliptic_saddle_scheme.py` |
| Patches, C0 shared DOFs | `ConformingBlockStructuredFEscheme(block, schemes, order=, extraction=)` | `galerkin/fem/conforming_block_fe_scheme.py` |
| Patches, Nitsche gluing | `BlockStructuredFEscheme(block, schemes, flux=SIPGFlux(...))` | `galerkin/fem/block_structured_fe_scheme.py` |
| Multi-space patches | `ConformingMultiSpaceFEscheme`, `taylor_hood_container` | `galerkin/fem/conforming_multi_space_scheme.py` |
| Time stages | `TimeDiscreteFEscheme` (+ `MultiSpace`, `Container`) | `galerkin/fem/time_discrete_fe_scheme.py` |
| Model with boundary conditions | `AbstractPhysicalWeakModel` (`add_weak_form`, `add_boundary_condition`, `from_weak_form`) | `physical_models/abstract_physical_weak_model.py` |
| Solvers | `LinearKrylov`, `NewtonKrylov`, `NewtonSolver`, `LinearSolve`, `GaugedNewtonSolver`, `FASSolver` | `linear_approximation/solvers/newton.py`, `solvers/multigrid.py` |
| Continuation | `natural_continuation` | `solvers/continuation.py` |
| Multigrid | `MG`, `build_hierarchy_structured`, `build_hierarchy_nested`, `build_hierarchy_levels` | `solvers/multigrid.py`, `transfer/hierarchy.py` |
| Smoothers | `default_smoother`, `ChebyshevSmoother`, `DampedJacobiSmoother`, `HiptmairSmoother`, `FastDiagonalisationSmoother`, `BlockJacobiSmoother` | `solvers/smoothers.py` |
| Schwarz | `Schwarz`, `Subdomains`, `GeometricCoarse`, `NicolaidesCoarse`, `GenEOCoarse`, `GDSWCoarse`, `complex_robin` | `solvers/schwarz/` |
| Shifted operators | `shifted_laplacian_solver`, `csl_multigrid`, `solve_shifted`, `pencil`, `spline_asp_factory`, `WithShift` | `solvers/helmholtz.py`, `solvers/shifted.py` |
| Block / Schur | `BlockSchurPreconditioner` and the `*Inverse` classes | `solvers/schur.py` |
| Sparse direct (FFI) | `SparseLU`, `SparsePattern`, `SparseDirect`, `MG(coarse="sparse")` | `solvers/sparse_direct.py`, `solvers/mode_solvers.py`, `native/scimba-native` |
| Errors | `l2_error`, `h1_seminorm_error`, `linf_error` | `linear_approximation/error_analysis.py` |

Typical imports are the module paths of the table, each with its full prefix `scimba_jax.`; see the example
files cited below for exact import blocks.

## 3. Spaces, bases, elements

`VariablesFE` (nodal, spline, Hermite-Bezier) and `VariablesVectorElement` (RT, Nedelec, spline H(curl) and
H(div)) wrap a basis plus a DOF map that glues cells. The DOF map must match the mesh.

| Space | Constructor | DOF map | Continuity | Notes |
| --- | --- | --- | --- | --- |
| Lagrange Q_k | `lagrange_space(mesh, k, out_dim, basis_type="scalar" / "vec" / "field", by_logical=False)` | `LagrangeDofMap` (structured, default), `UnstructuredLagrangeDofMap` or `UnstructuredNodalDofMap` (unstructured, any degree and dim), `PeriodicLagrangeDofMap` / `periodic_lagrange_dof_map(axes)` (periodic axis), `BlockStructuredNodalDofMap` (container) | C0 | `out_dim > 1` with `basis_type="field"` for a vector unknown (velocity, displacement). Degree 2 and above on structured meshes get the factorised smoother. |
| B-splines | `spline_derham_space(mesh, "h1", p, regularity=None, out_dim=1)` | `BSplineDofMap` | C^(p-1) in a patch | Needs a structured patch mesh. Vector H1 field: `out_dim=dim`. |
| Spline H(curl), H(div), L2 | `spline_derham_space(mesh, "hcurl" / "hdiv" / "l2", p)`; multipatch: `SplineDeRham(block_mesh, p).container(kind, weak_form, ...)` | `BSplineDerhamDofMap` | de Rham sequence, exact `D D = 0` | 2D multipatch (`SplineDeRham` refuses 3D); 3D toroidal: `ToroidalSplineDeRham`. Doc: `linear_approximation/basis/notes/splines_de_rham.md`. |
| Hermite-Bezier C^n | `hermite_bezier_basis(mesh, n, out_dim, frame)` with `VariablesFE(..., dof_map=HermiteBezierDofMap)` | `HermiteBezierDofMap`, `BlockStructuredHermiteDofMap` (container), `HermiteBezierCellDofMap` (cell list) | C^n, G^1 across patches except at points of valence above 4 | `n=1` is bicubic, `n=2` quintic. Cell-list version: `hermite_bezier_cell_mesh`, `hermite_cells_hierarchy`. |
| Raviart-Thomas, Nedelec | `local_rt_basis`, `local_nedelec_basis` inside `AnalyticBasis`, with `VariablesVectorElement` | `FaceDofMap`, `EdgeDofMap` (structured), `UnstructuredFaceDofMap`, `UnstructuredEdgeDofMap`, `BlockStructuredVectorDofMap` | H(div), H(curl) | Piola maps are applied; test them on a curved mesh (`examples/.../divdiv_curlcurl/solve_hdiv_hcurl_unstructured_disk_2d.py`). `nedelec_dof_layout`, `rt_dof_layout` give the layout. |
| Mixed spaces | `EllipticFEscheme(model, [space_a, space_b], equation_spaces=[...])`, `EllipticSaddleScheme` | one DOF map per space | | The spaces must share one refinement of the mesh (`check_same_refinement`). |
| Section x Fourier | `TensorBasis(section_basis, fourier_basis(angle_mesh, modes))`, `glued_tensor_dof_map`, mesh `tensor_mesh(section, periodic_angle_mesh(M))` | `TensorDofMap`, `GluedTensorDofMap` | | 3D toroidal. Element matrices are `(nb_a nb_b)^2` per cell: use `linearization="jvp"` when they do not fit. Doc: `basis/notes/fourier_and_products.md`. |

Mixed pairs that satisfy inf-sup and are exercised: Taylor-Hood Q2/Q1 (`examples/.../stokes/solve_stokes_saddle_2d.py`,
`taylor_hood_container` for patches), spline pairs (`saddle_container` in `basis/spline_multipatch.py`,
`examples/.../stokes/solve_stokes_splines_2d.py`), H(div) velocity times L2 pressure
(`tests/test_jax/linear_approximation/test_divergence_conforming_stokes.py`).

Degree and element choice: Q2 or Q3 for a smooth elliptic solution; splines when the exact solution is smooth and
isogeometric accuracy per DOF matters (cubic C^2 splines contain a cubic solution exactly, cantilever example);
Hermite-Bezier for C^1 or G^1 fields on flux-aligned meshes; Nedelec_k / RT_k give L2 order k+1
(measured 1.9 for k=1 on a curved unstructured disk, `solve_hdiv_hcurl_unstructured_disk_2d.py` docstring).

## 4. Meshes and what works with what

| Mesh | Build | Elements that run on it | Multigrid hierarchy | Remarks |
| --- | --- | --- | --- | --- |
| Cartesian / affine box | `cartesian_mesh(n_cells, quad_order=, bounds=)` | everything | `build_hierarchy_structured(scheme_factory, n_cells_finest, n_levels, refine=2, coarse_blocks="auto")` | most fast paths: sum factorisation, fast diagonalisation, stencil storage. |
| Mapped structured | `Mesh(..., mapping=Mapping([InvertibleFunction(f, f_inv)]))` | Lagrange, splines, HB (parametric frame) | same builder | `is_identity_mapping` must be true for periodic DG only. |
| Rectilinear | `rectilinear_mesh` | Lagrange, splines | same | non-uniform grid per axis. |
| Patches (macro-mesh) | `BlockStructuredMesh(macro, n_cells, quad, storage=)` with `macro_mesh_ogrid_disk`, `macro_mesh_from_loops`, `macro_mesh_rectangle`, ... | Lagrange, splines, HB, RT, Nedelec, Taylor-Hood | `build_hierarchy_structured` (container of Cartesian patches) | 2D quads, 3D hexes. Cost grows with the number of patch shapes unless the bases form one family (`meshes/cell_family.py`, `CELL_BATCHING="auto"`). |
| Unstructured (gmsh) | `UnstructuredMesh.from_gmsh(path, ref_quad)` (4.1 and 2.2 ASCII quads/hexes), `from_macro_mesh(macro, ref_quad, storage=)` | Lagrange (`UnstructuredNodalDofMap`), RT, Nedelec | `unstructured_mesh_hierarchy(mesh, n_levels)`, `mapping/mesh_hierarchy.mesh_hierarchy(macro, n_levels)`, then `build_hierarchy_nested(scheme_factory, meshes)` | physical groups become named sides; cells of degree `order` are isoparametric. Needs the `mesh` extra (gmsh). |
| Cell list | `unstructured_from_cells(...)` with `PatchCells`, `CoonsCells`, `SplineSurfaceCells`, `BezierCells` | Lagrange, HB cells | `cells_hierarchy` | one cell type and one vmap over all cells: prefer it to `BlockStructuredMesh` when the patch count would multiply compiled programs. A collapsed edge (polar cap) is refused. |
| Product | `tensor_mesh(mesh_a, mesh_b, periodic_directions=, names=)` | `TensorBasis` | `FrequencyMG` for Fourier | periodicity on a structured product raises `NotImplementedError`. |
| 3D | any of the above with `dim=3` | Lagrange, RT, Nedelec, splines (patch), HB tensor | structured and nested | 3D gmsh hexes: `examples/.../laplacian/solve_laplacian_gmsh_quad_hex.py`. |

Gluing patches: `ConformingBlockStructuredFEscheme` shares interface DOFs (C0, no penalty, fewer DOFs, better
conditioned); `BlockStructuredFEscheme` glues weakly by Nitsche with `flux=SIPGFlux(sigma=10*k*(k+1), h=None)`
(`h=None` reads the local face size). Size the penalty on the highest degree present. Measured on the 5-patch
disk, Q2: unpreconditioned CG 507 / 1071 iterations (Nitsche, 2205 / 8405 DOFs) against 253 / 534 (shared DOFs);
MG-Jacobi 27 / 27 against 17 / 18 (`benchmarks/benchmarks_jax/geometries_2d/benchmark_utils/geometries.py`
docstring, CPU M3, 2026-08-24).

## 5. Weak forms, residuals, boundary conditions

A user writes the weak form as a `ParamFunction` expression; the classes below are cases already coded. All
live in `physical_models/classical_weakform/` unless stated.

| Problem | Class (constructor) |
| --- | --- |
| Poisson | `LaplacianWeakForm(dim, f)` |
| Diffusion-advection-reaction | `EllipticWeakForm(dim, A, b, c, f)`; nonlinear `NLEllipticWeakForm`; SUPG `SUPGEllipticWeakForm` |
| Magnetostatics | `MagnetoStaticWeakForm` (multi-material examples under `.../multi_materials/`) |
| Helmholtz | `HelmholtzWeakForm(dim, kappa, f, kappa_im=0.0, pml=None)` with `PerfectlyMatchedLayer` |
| Maxwell time-harmonic | `MaxwellWeakForm(k0, eps_r, mu_r, shift)`, `MaxwellImpedance`, `PlaneWave` |
| curl-curl, grad-div | `HcurlWeakForm(dim, f)`, `HdivWeakForm(dim, f, gamma)`, `HodgeWeakForm` |
| Linear elasticity | `LinearElasticityWeakForm(dim, f, mu, lam, macro_strain)` |
| Hyperelasticity | `HyperelasticWeakForm(dim, material, body_force)` with `NeoHookean`, `SaintVenantKirchhoff`; energy route `EnergyWeakForm`, `EnergyBoundaryWeakForm`; `Contact` |
| Stokes, Navier-Stokes | `StokesWeakForm(dim, f, viscosity, vector_element)`, `VectorLaplacianWeakForm`, `NavierStokesWeakForm`, `PressureConvectionDiffusionWeakForm` |
| Reaction-diffusion | `DiagonalReactionDiffusionWeakForm`, `GrayScottWeakForm` |
| Mass | `MassWeakForm(dim)` |

Boundary conditions are registered by side name on the model (`physical_models/weak_boundary_conditions.py`):

| Condition | Class | Note |
| --- | --- | --- |
| Dirichlet | `Dirichlet(g)`, or `AbstractPhysicalWeakModel.from_weak_form(wf, dirichlet=g)` | imposed by lifting (symmetry kept); sides `"west"`, `"east"`, `"south"`, `"north"` on Cartesian meshes, group names on gmsh, `"0/boundary"` for space 0 of a multi-space scheme. |
| Neumann | `Neumann(g)` | natural condition, flux `g`. |
| Robin | `Robin(beta, g, alpha)` | `grad u . n + beta u = g`. |
| Nitsche | `Nitsche(g, sigma=10.0)`, `TangentialNitsche` | Dirichlet imposed weakly, no held DOF: use `sigma = 10 k (k+1)` as the spline example does. |
| Impedance, absorbing | `ComplexRobin(beta_re, beta_im)`, `Sommerfeld(k)` | Helmholtz and Maxwell outer boundary. |
| Far field | `NonlocalBoundaryWeakForm`, `LaplaceCircleFarField` | nonlocal boundary term. |

Rule on Dirichlet data under a post-processing operator: FEM imposes it on the DOFs, so with `Op(u)` it needs
`Op^{-1}(g)` (CLAUDE.md "Post-processing"). With the identity operator `g` is the datum.

Snippet (Poisson, Nitsche on two sides, Robin on two, splines): adapted from
`examples/examples_jax/fem/solve/classical_approach/laplacian/solve_2d_splines_nitsche_robin_mg.py`.

```python
model = AbstractPhysicalWeakModel(dim=2)
model.add_weak_form("main", LaplacianWeakForm(dim=2, f=source))
for side in ("west", "south"):
    model.add_boundary_condition(side, Nitsche(u_exact, sigma=10.0 * p * (p + 1)))
for side in ("east", "north"):
    model.add_boundary_condition(side, Robin(BETA, robin_data(side)))
mesh = cartesian_mesh((n, n), quad_order=p + 2)
scheme = EllipticFEscheme(model, spline_derham_space(mesh, "h1", p))
```

Parameters that must vary across a batch or a continuation (a load, a viscosity, a coefficient) go in the model
as `ParametricField(func, params)` (`utils/functional_fields.py`) or as plain array leaves of the weak form
(`viscosity` is a leaf: a continuation in Re compiles once). A traced value captured in a closure makes the
gradient fail with a `TypeError` that names `ParametricField`.

## 6. Solvers

Entry points on a scheme: `EllipticFEscheme.solve(scheme, matrix_free=True, solver=None, max_iter=, tol=)`
(stores the result in `scheme.variables.dofsl`), `solve_pure(scheme, dofsl_init, solver=)` returns
`(dofs, report)` and is what `vmap` and `grad` take, `solve_pure_batch(build, shared, items, solver=)` is a
vmap with one pullback (call it inside `scimba.jit`). `EllipticSaddleScheme.solve` defaults to MINRES.

| Solver | Use | Main options |
| --- | --- | --- |
| `LinearKrylov` | linear problem, one matrix-free solve | `tol=1e-14`, `rtol=0.0`, `cg_solver="lax"`, `preconditioner=`, `max_iter_linear=`, `adjoint="transpose"` or `"complex_symmetric"` |
| `NewtonKrylov` | nonlinear, Newton with matrix-free Krylov | `max_iter=20`, `tol=1e-14`, `rtol=0.0`, `cg_solver`, `preconditioner`, `line_search` (`"none"`, `"armijo"`, `"logarithmic_grid"`), `forcing` (`"none"`, `"eisenstat_walker"`, `"constant"`), `chord_steps=1`, `rebuild_preconditioner=False` |
| `NewtonSolver` | dense Jacobian, direct, small systems and references | `matrix_free=False` in `solve` |
| `LinearSolve`, `GaugedNewtonSolver` | dense linear solve; residual defined up to a constant | small systems only |
| `FASSolver(preconditioner=MG(..., fas=True, setup=False))` | nonlinear multigrid | `tol=1e-10`, `max_cycles=100`, `nested`, `freeze` |
| `natural_continuation` | load or Reynolds steps | closure `solve_at(mu, dofsl_init) -> (dofsl, report)`; halves the step on a refused solve |

Krylov methods, set by `cg_solver` (`solvers/krylov.py`, all report an iteration count except jax's GMRES, which
returns 0):

| Name | Operator | Preconditioner requirement |
| --- | --- | --- |
| `"lax"` (CG) | SPD: diffusion, mass, elasticity, curl-curl + mass | SPD, fixed |
| `"minres"` | symmetric indefinite: saddle points, shifted real Maxwell | SPD (block-diagonal `diag(A, M_p/nu)`) |
| `"fcg"`, `"fcg:2"` | SPD with a varying preconditioner (float32 MG, inner iteration) | any SPD-like |
| `"gmres"`, `"gmres:50"` | non-symmetric | restart too small stalls |
| `"bicgstab"` | non-symmetric or complex (Helmholtz, advection) | constant memory |
| `"fgmres"`, `"fgmres:60"` | block-triangular or non-symmetric preconditioner (Navier-Stokes, Schwarz sweeps) | may vary |
| `"cgls"` | rectangular least squares | none |

Direct and sparse direct: dense `NewtonSolver` or `LinearSolve` for references. Sparse LU through SuperLU (CPU)
and cuDSS (GPU) is an XLA FFI call in `native/scimba-native`, installed with the `scimba[native]` extra; without
it the same classes fall back to a host callback (JAX only inside a trace, no batch, no gradient, no refresh).
`SCIMBA_SPARSE_DIRECT=ffi|callback` forces a backend. It serves as multigrid coarse solve
(`MG(coarse="sparse")` or `"auto"`), Schwarz local solves (`Schwarz(local_solver="sparse")`) and mode solvers.
The CPU lever is the column ordering (the call mechanism costs the same): MMD on A^T+A (automatic when >= 90 % of the pattern is
symmetric) instead of SuperLU's COLAMD took a JET operator from > 6.2 GB (killed) to 2.6 GB
(`methods/logs/fem.md`, 2026-11-26). `Schwarz(local_solver="auto")` takes sparse local factors when
`12 sum nnz(L+U) < 8 sum(r_i w)`, only for patches at least `BANDED_MIN_WIDTH` (512) wide; small star patches stay dense.
cuDSS was written and compiled but its first GPU runs are recent (`solvers/notes/ffi_sparse_direct_plan.md`
sections 11 and 15): check before relying on it.

Batches: any solve `vmap`s over parameters; a preconditioner is rebuilt per member with
`per_solve(MG(..., setup=False))`. Under `vmap` a Krylov loop runs until every member converges.
`solve_batch_with_implicit_diff` and `solve_pure_batch` give gradients through the batch.

## 7. Preconditioners and smoothers

### Smoothers (inside `MG`, `solvers/smoothers.py`)

| Smoother | For | Note |
| --- | --- | --- |
| `default_smoother(scheme)` | what `MG(hierarchy)` picks when `smoother=None` | smooth tensor spaces (splines, HB) and factorised Lagrange degree 2 and above: Chebyshev-accelerated fast diagonalisation; else Jacobi-Chebyshev. |
| `ChebyshevSmoother(lower_fraction=0.3, inner=)` | general; `inner=` a Schwarz makes Chebyshev over additive Schwarz | polynomial degree is the number of sweeps. |
| `DampedJacobiSmoother(omega=2/3, l1=False)` | Q1, cheap | weak on anisotropy. `omega=0.5` for Q2; `l1=True` for convection-dominated blocks. |
| `FastDiagonalisationSmoother` | scalar tensor spaces | Kronecker model, patchwise on containers. |
| `BlockJacobiSmoother`, `BlockGaussSeidelSmoother` | DG blocks | not for CG-FEM. |
| `HiptmairSmoother(potential_factory, omega, omega_aux)` | H(curl), H(div) on Lagrange-type vector elements | point relaxation plus relaxation in the potential space (Q_{k+1} for Nedelec_k). |
| `Schwarz(patches=, combine=, ...)` | strong coupling, thin layers, singular points, saddle blocks | patch rules `face_patches`, `cell_patches`, `cell_closure_patches`, `line_patches`, `Subdomains`, `VertexStars`, `SplineSupportStars`, `CellStrips`; `stars=True` for singular points; `scaling="multiplicity"`. |

### Multigrid (`MG`, `solvers/multigrid.py`)

`MG(hierarchy, smoother=None, nu_pre=2, nu_post=2, cycle="V", fas=False, precision=None, coarse="lu",
nu_coarse=4, coarse_kernel=None, own_operator=False, setup=True)`. It is a preconditioner (hand it to
`LinearKrylov`) and a solver (`MG.solve`). Hierarchies are ordered coarse to finest; coarse operators are
Galerkin `P^T A P` by default (`coarse_blocks="auto"`), rediscretised for FAS. Every level of a vector
(H(div)) hierarchy must be Galerkin (a rediscretised level amplified the cycle by 31). `coarse="smoother"`
drops the coarse factor when it is too large (`FrequencyMG`, mass-dominated stages only).
`coarse_kernel="constants"` for pure Neumann or periodic problems.

Snippet (Lagrange Poisson, CG + V-cycle), adapted from `solve_2d_splines_nitsche_robin_mg.py`
(replace `spline_derham_space(mesh, "h1", p)` by `lagrange_space(mesh, p)`):

```python
hierarchy = build_hierarchy_structured(
    lambda m: scheme_on(m, p), (n, n), n_levels, coarse_blocks="galerkin"
)
solver = LinearKrylov(tol=1e-10, preconditioner=MG(hierarchy, ChebyshevSmoother()))
dofs, report = EllipticFEscheme.solve_pure(hierarchy.finest.scheme, solver=solver)
```

Refresh: structure (hierarchy, transfers, smoother rule, coarse pattern) is built once on the host, the values
are refreshed in one jit (`MG.refresh_plan`, `MG.refreshed`, `MG.relinearise`, `per_solve`,
`NewtonKrylov(rebuild_preconditioner=True)`). A refresh compiles 0 programs for new values
(`tests/test_jax/linear_approximation/test_multigrid_refresh.py`). Do not build a fresh `MG` per Newton step in
a Python loop when the plan can be refreshed.

### Domain decomposition (Schwarz, `solvers/schwarz/`)

`Schwarz(patches=Subdomains(parts=..., overlap=1), combine="additive" | "restricted" | "multiplicative",
local_solver="auto" | "inverse" | "lu" | "complex_inverse" | "kronecker" | "sparse", transmission=,
coarse=, coarse_mode="additive" | "hybrid", omega=, precision=, chunk=, scaling=, stars=, trace=, model=)`.
`restricted` is RAS; `transmission=p` makes it ORAS (Robin), `complex_robin(0, -k)` is the impedance condition
of Helmholtz and `complex_robin(0, +k0)` with `trace="tangential"` the Maxwell one. Coarse spaces:
`GeometricCoarse`, `NicolaidesCoarse`, `GenEOCoarse(nev=, tau=)`, `GDSWCoarse`. A multiplicative sweep is not
symmetric: CG and MINRES take its symmetrised form automatically, otherwise use `fgmres`.
`SCIMBA_SCHWARZ_CHUNK_MB` bounds the set-up memory.

### Shifted operators (Helmholtz, Maxwell with real frequency)

- Lagrange Helmholtz: `shifted_laplacian_solver(scheme_factory, n_cells, shift=2*k)` (BiCGSTAB by default,
  `krylov="gmres"` available). The factory is `scheme_factory(n_cells, shift)`, with `HelmholtzWeakForm(...,
  kappa_im=shift)` and `Sommerfeld(k)`. Additive shift `2k`, two levels, damped Jacobi `omega=0.5`.
- General `A + sigma M`: `solve_shifted(problem, shift, preconditioner, eps=, krylov=)` with factories
  `csl_multigrid`, `multigrid_factory`, `positive_part`, `spline_asp_factory`; `pencil(K, M, lifting)` for
  real spline spaces. Inversion loops: `RelinearisedShiftedLaplacian`, `RefreshedShiftedLaplacian`.
- Nedelec Maxwell: MG on the shifted operator `k0^2 -> k0^2 (1 + 0.5 i)` with `HiptmairSmoother`, Galerkin levels,
  FGMRES(50) (`scattering_pec_disk_mg.py`).

### H(curl) and H(div) on splines

`solvers/spline_auxiliary_space.py`: `spline_auxiliary_space(layout, degree, kind, n_fine, levels, container,
alpha, tau, ...)` is the Hiptmair-Xu auxiliary space preconditioner (multiplicative, mass base smoother, two H1
cycles); `spline_hodge.py` has the weighted and axisymmetric masses. The alternative is multigrid with the AFW
stars `SplineSupportStars` or `CellStrips`.

### Saddle points (`solvers/schur.py`)

`BlockSchurPreconditioner(sweep=, inverses={component: AbstractBlockInverse}, mode="jacobi" | "gauss_seidel")`.
`sweep=[u, p]` with `mode="jacobi"` is the SPD `diag(A, S)` for MINRES; `sweep=[p, u]` the block-triangular
one for FGMRES; `sweep=[u, p, u]` the block LU. Inverses: `MultigridInverse` (velocity V-cycle, built with
`MultigridInverse.frozen_component(mg, scheme, zeros, U)`), `ChebyshevInverse` (pressure mass, degree 8),
`ScaledInverse(inner, factor)`, `PCDInverse`, `LSCInverse`, `CahouetChabatInverse` (time stages),
`DenseInverse`, `DiagonalInverse`, `CellBlockInverse`, `ComposedInverse`. `ContainerSpaceLayout` extends it to
patch containers.

### Fourier modes

`FrequencyMG` (one section multigrid per toroidal frequency, structure shared, values refreshed) and
`ModeBlocks` / `ModeJacobi` / `mode_jacobi` (mode-block Schwarz, mode-probed diagonal) precondition section x
Fourier operators (`solvers/schwarz/frequencies.py`, `solvers/schwarz/modes.py`, `solvers/mode_solvers.py`).

### Decision table

| Problem | Recommended | Evidence |
| --- | --- | --- |
| Scalar elliptic, Q1-Q3, structured or unstructured | CG + `MG` (Galerkin, Chebyshev or Jacobi smoother), `coarse="auto"` or `"sparse"` when the coarse level is large | 3D Q1 V(2,2) Jacobi, Galerkin: PCG 4 iterations at 8^3 and 16^3, Q2 6-7 (`solvers/notes/multigrid_cycle_and_setup.md`, section "Multigrid cycle"). 5-patch disk Q2: 17-27 iterations flat in h (geometries_2d docstring). |
| Scalar elliptic on splines | CG + `MG(hierarchy, ChebyshevSmoother())` on the knot-insertion hierarchy | CG iterations flat in h (`solve_2d_splines_nitsche_robin_mg.py`, `solve_2d_linear_elasticity_cantilever_splines.py` docstrings, no count printed in the docstring). |
| Poisson on a flux-aligned multipatch spline mesh | `CellStrips` multiplicative smoother | H1 MG V(2,2): 4 / 5 / 5 at n = 2 / 4 / 8 on JET p=2, against 34 / 50 / 70 for cell closures (`solvers/notes/spline_auxiliary_space.md`, strips table). |
| High-contrast diffusion | `Schwarz` + `GenEOCoarse` | CG 18-20 iterations from contrast 1 to 1e6; geometric coarse 16 to 28; one level 22 to 48; none 60 to 1728 (`solve_high_contrast_schwarz_coarse_spaces.py` docstring). |
| Elasticity (linear), 3D periodic | CG + two-level MG, P1-on-tetrahedra coarse level | about 24 iterations per strain against 2500-3700 for Jacobi-CG (`solve_3d_homogenisation_octet_truss.py` docstring). |
| Elasticity on splines, 2D | CG + V-cycle on the vector spline hierarchy | iterations flat in h (`solve_2d_linear_elasticity_cantilever_splines.py`). |
| Hyperelasticity | `NewtonKrylov` + FGMRES + MG set up per Jacobian (`per_solve`, `rebuild_preconditioner`), `natural_continuation` for loads | 2D Q2 1568 cells: 29 steps, 119 s, one compiled solve (`solve_2d_hyperelasticity_neo_hookean.py` docstring). |
| Helmholtz, k up to about 100, Lagrange | `shifted_laplacian_solver(..., shift=2*k)` (BiCGSTAB + 2-level CSL MG) | k=100, 160^2 Q1 (51 842 DOFs): 35-37 iterations, about 6 s; heterogeneous k=20/40 64^2: 10 iterations; k_bg=100 with a k=150 inclusion at 169 362 DOFs: 16 iterations (`helmholtz_shifted_laplacian/benchmark_utils/helmholtz.py`, `solve_helmholtz_shifted_laplacian_precond_heterogeneous_hard.py`). |
| Helmholtz, high frequency, wave-resolving coarse level too large | `Schwarz(Subdomains(...), combine="multiplicative", transmission=complex_robin(0, -k), local_solver="complex_inverse")` | k=80 (51 842 DOFs): CSL-MG 13 iterations, 2.36 s solve, 9.77 s set-up; ORAS mult 8x8 24 iterations, 0.42 s, 0.71 s set-up. k=160 (206 082 DOFs): CSL-MG unconverged after 200 (36.8 s), ORAS mult 16x16 54 iterations, 3.34 s. Dirichlet local problems (RAS) stall (`solve_helmholtz_schwarz_oras_vs_shifted_laplacian.py` docstring). |
| Maxwell Nedelec, high-frequency scattering | ORAS multiplicative, `trace="tangential"`, `complex_robin(0, +k0)`; else MG with `HiptmairSmoother` on the shifted operator | disk k0=10 pi, 45 960 DOFs: MG 558 iterations, 9.1 s solve; ORAS mult 8 subdomains 15 iterations, 2.2 s. L-shape 69 696 DOFs: MG 568, 18.9 s; ORAS mult 16 37 iterations, 5.2 s. One level: counts grow with the number of subdomains; spectral coarse spaces do not apply to curl-curl (`scattering_schwarz_vs_mg.py` docstring). |
| Spline H(curl), H(div) Hodge-type + mass | PCG + `spline_auxiliary_space` | H(curl) p=2 curved patch 7 / 8 / 8 at n = 8 / 16 / 32, flat from tau 1e-4 to 1e4; p=5 8-10 (`solvers/notes/spline_auxiliary_space.md`). |
| Stokes Q2/Q1 | MINRES + `BlockSchurPreconditioner(sweep=[u, p], mode="jacobi")`: velocity `MultigridInverse`, pressure mass `ChebyshevInverse` | unpreconditioned BiCGStab 85 / 580 / 1336 iterations at 187 / 659 / 2467 DOFs; preconditioned count flat in h (`solve_stokes_block_preconditioners_2d.py` docstring). ROM channel 20x10: MINRES 2204 unpreconditioned, 93 block-diagonal (`solvers/notes/krylov_and_preconditioners.md`, Schur section). |
| H(div) Stokes, patches | MINRES + `diag(velocity V-cycle, M_p^-1)` with `face_patches` Schwarz smoother | 43 / 40 iterations at 4 / 8 cells per patch (`krylov_and_preconditioners.md`, "H(div) Stokes"). Use a relative tolerance: absolute `tol=1e-8` grew the count 78 to 115. |
| Navier-Stokes stationary (cavity, cylinder) | `NewtonKrylov` + FGMRES + `BlockSchurPreconditioner` with `LSCInverse` | cavity Re 100 -> 400, 32^2: LSC 9 Newton, 393 FGMRES, 16.1 s; PCD 1079; mass 2744. Cylinder 20 282 DOFs: LSC 88 FGMRES, PCD no convergence (singular on outflow), mass 2062 (`navier_stokes_preconditioners/benchmark_utils/navier_stokes.py`). Re 100 cavity 32^2 LSC: 4 Newton, 89 FGMRES, 6.8 s (`navier_stokes/README.md`). |
| Navier-Stokes 3D | same, velocity V-cycle with multiplicative Schwarz on `cell_closure_patches` | 51 764 DOFs: Re 50 / 100 in 193 / 156 FGMRES, 85 s, 4.5 GB. `face_patches` used more memory (6.3 GB at 27 124 DOFs) (`navier_stokes/README.md` section 5, `solvers/NOTES.md`). |
| Navier-Stokes high Re | `FASSolver` (Vanka-type Schwarz smoother) | cavity: 17 / 16 / 31 / 50 / 147 cycles at Re 100 / 400 / 600 / 800 / 1000 (`navier_stokes/README.md` section 2). |
| Unsteady Navier-Stokes stage | `NewtonKrylov(chord_steps=)` + Cahouet-Chabat, or FAS | 24 092 DOFs, dt 1/120: 71.5 ms per step Newton, 141 ms FAS (`navier_stokes/README.md` section 4). |
| Section x Fourier (3D toroidal) | `FrequencyMG` or `ModeBlocks` | `tests/test_jax/linear_approximation/test_frequency_mg.py`, `test_schwarz_modes.py`; Q2 8x8 section, reaction 100: 8 iterations with the LU coarse level (`multigrid_cycle_and_setup.md`, `coarse="smoother"`). |
| Reduced MHD style coupled components, stiff Jacobian | `BlockSchurPreconditioner` with the Philip-Chacon-Pernice sweep | 14 842 BiCGSTAB iterations without, 3 with (`krylov_and_preconditioners.md`, Schur section). |
| C^1 pole or thin-cell band on an aligned mesh (JET-type, Lagrange / B-spline / HB cell list) | `Schwarz` smoother with `stars=True`, `CellColumns(apart=True)`, `CellStrips` with length-based overlap | B-spline MG 13/13/13 instead of 13/18/22 with refinement; Q2 r4 JET 11 -> 7 its (`methods/logs/fem.md`, 2026-11-08, 2026-11-10; plasma meshes, not run here) |
| H(curl) / H(div) on multipatch splines (MHD de Rham) | ASP (`spline_auxiliary_space`) over an H1 MG with `CellStrips` | JET p=2: H1 4/5/5, ASP H(curl) 16/16 its; AFW stars 26/41 (`methods/logs/fem.md`, 2026-11-16) |
| Poisson on flux meshes | CG + `MG` first, `Schwarz` only as fallback | 15-40 its vs 225-532 for Schwarz (12x128 JET-type meshes, Franck's rule 2026-11-02) |
| Small reference, debugging | `NewtonSolver` (`matrix_free=False`) | exact dense solve. |

## 8. Optimisers

Not used by the FEM solve. A learned part (learned basis, closure network, inverse problem) goes through the
`Projector` with `ENG` as the default optimiser (see `methods/` page of the learned approach and
`examples/examples_jax/fem/learnable_approach/`). The scheme itself stays a differentiable solve: gradients
flow through `solve_pure` by the implicit-function theorem, with the adjoint solved by the same Krylov and
preconditioner family (`adjoint="transpose"` or `"complex_symmetric"` for Helmholtz).

## 9. Performance options

| Switch | What it does | When |
| --- | --- | --- |
| `assembly="auto"` (default), `"general"` | `auto` takes the first applicable route: sum factorisation (`galerkin/fem/sum_factorisation.py`: one space, one equation, outer-product basis, structured grid, tensor Gauss rule, jets of order at most 2), tensor assembly (`tensor_assembly.py`, section x Fourier), cell family (`meshes/cell_family.py`), fast engine (`fast_assembly.py`, multi-space forms). `general` is the cell-by-cell oracle. | Keep `auto`. Use `general` to debug a suspicious result or for forms the fast routes refuse (a third derivative falls to the next route). Under `jit` a `JetOrderError` does not fall back by itself. |
| `linearization="blocks"` (default), `"jvp"` | `blocks` stores the linearisation once (element matrices, or factorised operators on a tensor space) and shares it among Krylov, preconditioner and the MG fine level. `jvp` recomputes the quadrature at every product. | `blocks` unless memory forbids (Q2 x 401 Fourier modes: 13 million entries per cell block). Never `jvp` for speed. |
| `block_format="stencil"`, `"dense"`, None | storage of the element matrices; the stencil is the default on a scalar tensor space. | leave None. |
| Class constants `BLOCK_CHUNK` (FE 512 cells, DG no cap), `BLOCK_COLUMNS` (FE 4608, DG 600 000), `BLOCK_BYTES` (DG 256 MB) | bound the peak memory of `element_matrices` batches. | set on a subclass or the instance when a wide cell (DG P3 vector) peaks. |
| `storage` of the mesh (`False`, `"faces"`, `"volumes"`, `True`/`"all"`) | which geometry tables are kept; a scheme requests what it reads (`STORAGE_NEEDS`). | pass `storage=False` only to save memory on an element-only run. Storage is part of the treedef and compile key. |
| `matrix_free=True` (default) | Krylov sees Jacobian-vector products only. | `False` only for references. |
| `MG(coarse=)`: `"lu"` (default of the constructor), `"sparse"`, `"auto"`, `"smoother"` | coarse solve. `sparse` avoids the `n_c^2` dense factor and is refreshable in a jit with scimba-native on CPU. `auto` takes `sparse` where that holds, else `lu`. | `sparse` or `auto` when the coarse level exceeds a few thousand DOFs. 3D Q1 at 128 cells (2 146 689 DOFs): three levels leave 35 937 coarse DOFs, a dense LU would need 10 GB (`geometries_3d/large_laplacian.py`). |
| `coarse_blocks="auto"`, `"galerkin"`, `"rediscretised"` | coarse operators. | Galerkin (needed for vectors and for fine-level operator reuse); rediscretised for FAS. |
| `MG(precision="float32")` under a float64 Krylov | single-precision cycle, half the memory; the Krylov must tolerate a varying operator, take `fcg` or `fgmres`. | memory-bound cycles. Measured no gain at 10 MB blocks on NS stages (109 against 102 ms). |
| `nu_pre`, `nu_post` | smoothing sweeps. | V(1,1) with two coarse sweeps gave the V(2,2) FGMRES counts on the NS velocity block (`krylov_and_preconditioners.md`). |
| `per_solve(preconditioner)`, `rebuild_preconditioner=True`, `MG.refreshed` | the preconditioner is set up on the solved scheme (batch members each get one) with the structure shared. | any batch, Newton with a changing Jacobian, inverse loops. |
| `NewtonKrylov(chord_steps=k)` | up to k steps on one linearisation and one preconditioner. | implicit time stages (130 to 71.5 ms per NS step, `krylov_and_preconditioners.md`). |
| `NewtonKrylov(forcing="eisenstat_walker")`, `rtol` | looser early linear solves; relative tolerance read from `||F(u0)||` inside the trace. | `eisenstat_walker` for plain Newton-Krylov; `forcing="none"` when the preconditioner needs the steps solved (LSC). `rtol` for batches of different scales. |
| `LinearKrylov(rtol=)`, MINRES relative tolerance | stop on `||r|| <= rtol ||b||`. | H(div) problems where `||F(0)||` grows with refinement. `report.converged` compares to the absolute `tol`. |
| `SCIMBA_HOST_WORKERS` (default `min(3, cores-1)`), `SCIMBA_SETUP_THREADS=0` | worker processes and threads for host set-up (continuity extraction, MG levels). | 0 to debug or to keep memory low. |
| `SCIMBA_COMPILATION_CACHE=1` or a path, `enable_compilation_cache()` | persistent XLA cache, pruned to 1 GB once. | repeated set-up heavy runs (flux-aligned meshes). |
| `SCIMBA_SCHWARZ_CHUNK_MB`, `Schwarz(chunk=)` | patches set up per chunk. | memory short: more subdomains with a coarse space rather than a bigger chunk. |
| `Schwarz(local_solver="auto")`, `precision="float32"`, `cell_closure_patches` | local factors by dense, banded, sparse or Kronecker. | 3D NS aneurysm: `cell_closure_patches` 1.45 GB against 3.1 GB for `face_patches` at 13 708 DOFs, twice as fast (`solvers/NOTES.md`). |
| float32 (`scimba_jax.set_default_dtype(scimba.xp.float32)`) | double by default (`jax_enable_x64`). | Only after checking that the Krylov tolerance and the factorisations tolerate it; mixed precision through `MG(precision=)` is the tested route. |
| GPU | the same code runs; sparse direct on GPU is cuDSS. | large 3D; set up on the host. |
| `scimba.vmap` over parameters, `solve_pure_batch` | one compiled program for N problems; batched right-hand sides read the coarse factor once (four Helmholtz sources 6.7 s against 5.9 s for one). | UQ, sources, parameter studies. |

Compile-count rule: no recompilation per refinement level beyond new shapes, none per parameter value. Parameters
are pytree leaves. A new mesh size is a new array shape, hence a new compile, so convergence studies pay one
compile per size (`solve_hdiv_hcurl_unstructured_disk_2d.py`: 52 s for the table, mostly compilation). Tests
bound programs with same-run invariants (`tests/test_jax/test_perf_regression.py`); do not assert recorded counts.
Time with `scimba.block_until_ready` around each call and a second solve (the first one compiles); the
geometries_2d benchmark explains why a solve without a jitted runner retraces.

## 10. Known traps

- Dirichlet by overwriting rows breaks symmetry and makes matrix-free CG wrong when `g != 0`: scimba lifts. Do
  not eliminate by hand.
- A global `h` in a SIPG/Nitsche penalty is wrong on non-uniform or mapped meshes: `SIPGFlux(sigma, h=None)`
  reads the face's `h`. Size `sigma` on the highest degree present (a lower one is not coercive and returns
  something wrong silently).
- Nitsche gluing of patches raises the condition number (CG iterations about double those of shared DOFs);
  prefer `ConformingBlockStructuredFEscheme` when the spaces are nodal or vector elements.
- Each interface of a vector element carries moments with signs: use the dedicated DOF maps, never a nodal map.
- Unstructured meshes need `UnstructuredNodalDofMap` or `UnstructuredLagrangeDofMap`; a transfer between two
  levels needs the tensor Lagrange nodal basis, otherwise `transfer_between_spaces` raises (it used to
  interpolate silently).
- `PCD` Schur approximation is singular on outflow problems (pressure has no free constant); use LSC
  (`navier_stokes_preconditioners` docstring).
- `forcing="eisenstat_walker"` or loose linear tolerances break LSC: use `forcing="none"`.
- Block LU sweep `[u, p, u]` doubles the velocity cycle and was not better than block-triangular at Re 400.
- Damped Jacobi is no smoother for convection at high Re: use Schwarz.
- MINRES and CG need a symmetric positive preconditioner. A multiplicative Schwarz or Gauss-Seidel sweep is not
  symmetric: the Krylov dispatch takes its symmetrised form, else `fgmres`. A Stokes form written `+(div u, q)`
  is not symmetric (use `StokesWeakForm`'s sign).
- Absolute Krylov tolerances on H(div) problems: the right-hand side grows like `h^-1.5`, so a fixed `tol` asks
  for a growing relative accuracy and makes the count look like it grows. Use `rtol`.
- Helmholtz shift: additive and O(k) (`eps = 2k`). The multiplicative `beta k^2` of the literature stalls at
  k=100. Three or more levels diverge at k=100 on 160^2 Q1 (the coarsest level no longer resolves the wave).
  The sign of `eps` does not matter to `csl_multigrid`, which takes `|Im sigma|`.
- RAS with Dirichlet local problems stalls for Helmholtz; the impedance transmission is what works. For
  Maxwell the wrong sign of `complex_robin` makes the local problems non-absorbing and nothing converges.
- Additive ORAS barely reduces the residual beyond 8 subdomains for Maxwell; use the multiplicative sweep.
  GenEO does not apply to curl-curl (`Schwarz/NOTES.md`).
- Dense coarse LU of 13 122 DOFs took 9.1 s and 1.4 GB at set-up and is asynchronous: time with
  `block_until_ready`. At 51 842 coarse DOFs it is 21.5 GB: use `coarse="sparse"`.
- Pure Neumann or periodic problems: set `MG(coarse_kernel="constants")` and expect a singular system (CG
  converges when the right-hand side is consistent); elasticity with periodic conditions keeps rigid translations
  in the kernel.
- `LinearKrylov(rtol=)` still reports `converged` against the absolute `tol` (open item in the notes).
- jax's GMRES returns no iteration count (0): use `fgmres` or `bicgstab` when the count matters.
- Hermite-Bezier: G^1 holds everywhere except at singular points of valence above 4 (X-points), as in JOREK;
  physical frame needs axis-aligned cells, `frame="parametric"` otherwise.
- Quadrature order: spline and Lagrange examples use `quad_order = p + 2` or higher; Stokes example uses 6.
- Section x Fourier and DG element matrices can be very large: check `linearization="jvp"` and the `BLOCK_*`
  constants before a big run.
- A value that must differ across a batch has to be a pytree leaf (`jnp` array, `ParametricField`, `dynamic()`).
  A Python float on an `aux_data` field compiles once per value and silently keeps member 0's value in a batch.
- Do not iterate over Reynolds numbers or loads with new schemes in Python: a leaf-based parameter reuses the
  compiled solve (18 compilations at the first Re, 0 at Re 150 and 200, `solvers/NOTES.md`).
- Dirichlet data on spline containers (C^1 gluing): Greville / Schoenberg values are only a 2nd-order trace and the gluing
  weights amplify them x5; symptom: Poisson rate stuck near 1.8 at p=3. The library collocates the glued trace at the held
  rows (`BSplineDofMap.dirichlet_trace_solver`, p=3 rate 1.79 -> 4.56). Gaps: `pointwise.py`, `block_structured_fe_scheme.py`,
  vector elements, HB weighted rows.
- Mapped meshes with spline maps: analysis cells must contain the map knots, otherwise u o F is not polynomial in a cell and
  the rate stalls (Q2 L2 rate 1.2-2.3 instead of 3). "refine" is a subdivision factor: rate r2 -> r3 is `ln(e2/e3)/ln 1.5`.
- Traced G^1 / C^k extraction (`basis/traced_continuity.py`): no vector traces; guard returns NaN on residual or condition
  growth; gradients w.r.t. geometry matched finite differences on simple cases but failed on the JET X-point mesh (cond ~1e10).
  C^2 is refused at singular points; MG through the HB frame E works for n=1/2 only.
- Un-frozen Schwarz blows up on large containers (many patches): use `Schwarz(...).freeze(container)`; `GroupedSchemes` is
  used from 32 patches. A program that grows with patches or DOFs is a bug (group by shape family).
- Multiplicative smoothers: the post-smoothing colour order must be the reverse of the pre-smoothing one, or the V-cycle is
  not symmetric (fixed 2026-10-31). MG-CG stalled on section x periodic phi spline when the periodic masters were badly chosen
  (fixed by pivoted QR priority in the extraction).
- Galerkin coarse levels must not keep Dirichlet columns (non-symmetric level, 185 its vs 32, then NaN): the cell projector
  scales them (`column_scale`); rediscretised coarse levels are refused by the refresh path.
- Maximal-smoothness Taylor-Hood spline pair is not inf-sup stable: use `(S^{p+1,r})^2 x S^{p,r}`. Nothing in the API prevents the
  unstable pair (open gap, `notes/spline_derham_aligned_plan.md`).
- A quadrature point in the wrong cell (point locator, 2026-11 fixes in scimba 7134d7923, dc29b0640) gives garbage fields on
  curved JET cells: check the count of lost or relocated points the builders print on any new geometry.
- `x % 1` on an axis of length one under `jit` + `vmap` was miscompiled by XLA (jax 0.11.2, CPU); `TensorBasis._split_cell`
  (`basis/tensor_basis.py`) carries the workaround. Suspect it when a jitted result differs from the eager one.
- Vmapped solves give 1.7-2.3x against a fair jitted loop; the 30x figures came from eager loops, so compare with a jitted baseline.
- Compare timings only without the persistent compilation cache (Franck 2026-11-27).
- Torch is not covered here: this page is for the JAX backend.

## 11. Closest examples, benchmarks, tests

Examples (all under `examples/examples_jax/fem/solve/classical_approach/` unless stated):

| Path | Shows |
| --- | --- |
| `laplacian/solve_2d_laplacian.py` | smallest Q1 Poisson, matrix-free versus assembled |
| `laplacian/solve_2d_mixed_dirichlet_neumann.py`, `solve_2d_robin.py` | boundary conditions |
| `laplacian/solve_2d_bspline_dirichlet_neumann_robin_nitsche.py`, `solve_2d_splines_nitsche_robin_mg.py` | splines, Nitsche, Robin, MG |
| `laplacian/solve_laplacian_unstructured_2d.py`, `solve_laplacian_gmsh_quad_hex.py` | unstructured and gmsh 2D / 3D |
| `general_elliptic/` | cubic reaction (nonlinear), UQ batched transport (`uq_batched_transport_1d_mg.py`), batched thermal block with gradient |
| `elasticity/` | cantilever Q and splines, 2D / 3D hyperelasticity, tire contact, 3D homogenisation |
| `stokes/` | saddle scheme, block preconditioners, splines, splines Schur |
| `navier_stokes/` | cavity Newton and FAS, cylinder, unsteady cylinder, 3D aneurysm; README with tables |
| `helmholtz/` | PML, Robin on a disk, batched sources, Schwarz ORAS versus CSL, heterogeneous hard case |
| `maxwell/` | PEC disk and L-shape scattering, Schwarz versus MG |
| `divdiv_curlcurl/` | curl-curl on splines with Hiptmair-Xu, RT and Nedelec on a curved disk |
| `domain_decomposition/solve_high_contrast_schwarz_coarse_spaces.py` | Schwarz with coarse spaces |
| `multi_materials/`, `free_boundary/` | magnetostatics, magnets and poles |
| `time_dependent/` (one level up) | heat, Gray-Scott, wave on a sphere, moving Dirichlet on splines |
| `examples/examples_jax/fem/learnable_approach/` | learned closures, learned basis, inverse reaction |

Benchmarks (`benchmarks/benchmarks_jax/`, benchopt, results are not stored in the folders: run `make run_test`):
`fem`, `fem_convergence` (rates, all elements), `geometries_2d` (seven geometries, six preconditioners),
`geometries_3d` (`large_laplacian.py`, millions of DOFs, `--coarse lu|sparse|smoother`),
`helmholtz_shifted_laplacian`, `navier_stokes_preconditioners`, `spline_derham_preconditioners`,
`sparse_direct` (`bench_sparse_direct.py`, `bench_refactor.py`, `bench_schwarz_subdomains.py`),
`hyperelasticity`, `nonlinear_solvers`, `anisotropic_diffusion`, `homogenisation`. Perf guards:
`benchmarks/perf_tracking/` (`track.py`, `records.jsonl`).

Tests (`tests/test_jax/linear_approximation/`): `test_solve_laplacian_fem.py`, `test_multigrid*.py`,
`test_multigrid_refresh.py`, `test_multigrid_maxwell.py`, `test_multigrid_vector_element.py`,
`test_schwarz*.py`, `test_helmholtz_csl.py`, `test_shifted_operators.py`, `test_krylov_solvers.py`,
`test_solve_stokes_saddle.py`, `test_block_schur_spaces.py`, `test_navier_stokes_preconditioners.py`,
`test_sparse_direct.py`, `test_spline_derham_*.py`, `test_spline_auxiliary_space.py`,
`test_hermite_bezier*.py`, `test_conforming_block_fe_scheme.py`, `test_fourier_toroidal_fem.py`,
`test_frequency_mg.py`, `test_sum_factorisation.py`, `test_fast_assembly.py`,
`test_newton_krylov_rtol.py`, `test_continuation.py`, `tests/test_jax/test_perf_regression.py`.

## 12. Deeper reading

- `.agents/architecture/linear_approximation.md`, `.agents/architecture/weak_forms.md`: invariants.
- `src/scimba_jax/linear_approximation/solvers/NOTES.md` and its `notes/` (Krylov, Schur, preconditioners,
  multigrid cycle and set-up, smoothers on special spaces, shifted operators, spline ASP, mode solvers, FFI
  sparse direct plan).
- `linear_approximation/galerkin/NOTES.md` and `galerkin/fem/NOTES.md`; `basis/NOTES.md` (Hermite-Bezier,
  splines, Fourier); `meshes/NOTES.md`; `transfer/NOTES.md`; `variables/NOTES.md`.
- `solvers/schwarz/NOTES.md`; `notes/schwarz_dd_plan.md`, `notes/shifted_operator_api_plan.md`,
  `notes/multigrid_plan.md`, `notes/tensor_galerkin_plan.md`.
- `doc_dev/decision_trees.html` (meshes, spaces, schemes, assembly, solvers, time stepping),
  `doc_dev/guide_preconditioner.html`, `guide_smoother.html`, `guide_fem_dg_basis.html`,
  `guide_weak_form.html`, `guide_galerkin_method.html`, `map_linear_approximation.html`.
- `doc_math` pages under `linear_approximation/*/doc_math/` and `solvers/doc_math/` (bilingual).

## 13. Decisions, lessons and open questions (dated)

Details and numbers: `methods/logs/fem.md`. Decisions are Franck's unless marked.

Decisions
- 2026-10-23, Fourier toroidal: Fourier stays a Galerkin basis, phi integrals are pseudo-spectral (DFT synthesis, pointwise
  integrand, weighted analysis); collocation was rejected; the local solver per mode is an option (LU or MG). An FFT replacement of the
  dense DFT matrix gave no gain.
- 2026-10-26, linearisation: `linearization="blocks"` everywhere, `"jvp"` only as an explicit memory fallback, no automatic
  selector. Recomputing the weak form per Krylov product does not pay.
- 2026-10-26, multipatch C^k / G^k: one sparse extraction operator E (local = E global) built from interface and vertex
  constraints; every solver goes through E. Non-linear gluing data is refused (exact C^1 only as diagnostic `gluing="exact"`);
  C^0 at X-points and the axis; C^2 work dropped 2026-10-30.
- 2026-10-27, high-degree MG: global fast-diagonalisation smoother (Chebyshev point smoothers need 583-1037 its at p=5).
- 2026-11-02, solver: Poisson on flux meshes is CG + MG, Schwarz is the fallback.
- 2026-11-03, singular vertices: generic analysis-suitable G^1 (`make_analysis_suitable`, `mapping/analysis_suitable.py`)
  rather than C^0 or interior penalty; on walls the boundary is relaxed instead.
- 2026-11-07, compile count: cold Poisson ~35 s is acceptable; compile must not grow with the number of cells (may depend on
  patch families). Three paths: unstructured cell list, one-family block splines, per-group vmap; no `lax.switch` over mappings.
- 2026-11-09, coarse levels: Galerkin by default on cell-list MG.
- 2026-11-13, spline de Rham on aligned meshes: C^0 across patches, C^(p-1) inside, few big tensor patches, degrees 2, 3, 5,
  CONGA Hodge by default (conforming Galerkin as oracle), matching knots on every interface segment; for potential formulations
  that need C^1 / G^1 use HB (splines are C^(p-1) only inside patches; `spline_derham_space`, `SplineDeRham`).
- 2026-11-14, vector MG: iterations must be flat in h for H(curl) / H(div), mono and multipatch, graded; ASP accepted as the path.
- 2026-11-16, shifted operators: one API for H1 / H(curl) / H(div) independent of the discretisation (problem + shift + a
  preconditioner factory; splines default to ASP on `A + |sigma| M`).
- 2026-11-26, JET coarse level: keep production meshes, p-step coarse level, `MG(coarse="auto")` (dense LU in jit when small,
  else sparse host LU / FFI). A true h-hierarchy exists for only one halving on the separatrix.
- 2026-11-27, FWI-type loops: keep the iterative solver, sparse LU only for the MG coarse level.
- Performance rule (2026-11-07, 2026-11-27): only gains generic to the method or mesh type; machine-specific settings stay in
  that machine's layer; no per-case tuning, warm caches in a "cold" run, skipped work or cost moved to untimed stages. A
  speed-up that keeps every case working is on by default on both backends, even at rounding level; ask if it drops a case.

Lessons (1-3 lines each, logged in `methods/logs/fem.md`)
- Compile time dominates cold set-up more than arithmetic does: count compiled programs first (2026-11-01); one program per patch shape
  is the root cause on containers (JET ~1100 programs, cold 458 s then 105 s after fixes).
- MG iteration growth with refinement on a C^1 pole is a local slow mode: a "star" subdomain for every DOF shared by more than
  2^dim subdomains restored flatness (13/13/13); the star is not multiplicity-scaled (2026-11-08).
- Warm Schwarz-MG solves: per-colour arrays with fused local residual (`SweepGroups`) cut JET Q2 g1 r3 warm 6.0 -> 1.43 s.
- Refresh path: values refreshed in one jit, 0 compiles, equal to a fresh set-up to 1e-13 (JET r2 0.33-0.51 s vs 1.0-1.4 s).
- Batched MG solves gain 1.7-2.3x, memory ~120 MB per member from batched assembly point tensors (sequential packets of 16 members on block assembly were used).
- Learned basis against FEM, 3D advection-diffusion with a corner layer (`examples/examples_jax/fem/learnable_approach/advection_3D_fem_patchwise.py`, one seed): learned 1.3e-4 in 16 s
  vs FEM 32^3 6.8e-4 in 18 s; in 2D the classical solver wins (MG 128^2 9e-5 in 3.5 s vs learned 8^2 2e-4 in 15 s). Franck kept
  the conclusion "the learned basis pays in 3D or for many solves".
- Heavy-run hygiene: heavy scimba runs peaked at 9-21 GB RSS (HB quintic hierarchies); one heavy job at a time, measure
  `phys_footprint`, `pytest -n 0` for memory measurements (xdist workers add up).

Open questions / unverified
- Proposal only: coupling API for solvers across interfaces (`notes/coupling_plan.md` in the main scimba checkout, uncommitted, phases P0-P9),
  accepted by Franck, not started.
- Proposal only: learned coarse spaces (POD of previous solutions as deflation, GenEO-like, neural coarse correction) for implicit
  MHD preconditioners; reuse of the ROM infrastructure.
- Backlog "after the main program" (2026-11-14, may be partly fixed by the refresh work): second MG set-up call recompiles small
  programs; `ParametricProblem.solve_batch` on unstructured meshes (fixed c24917f1a, `nonlocal_face_data` still numpy); adjoint
  iteration count not exposed; MG frozen at the initial coefficient preconditions worse in inverse loops (not verified).
- Not done: mixed precision (f32 preconditioner in f64 CG, -25 % measured, eager cast raised compiles); r-weighted polar
  smoother model; relative floor in `continuity_extraction._snap`; HB MG on fine containers via `refine_frame_mesh`; auto-freeze
  of Schwarz on containers.

## Pending library changes (branch fix/silent-bugs, 2026-11-30, not yet on develop)

- `LinearKrylov(rtol=r)` reports `converged` and `report.tol` against max(tol, r*||b||), as `NewtonKrylov` does (before: against the absolute `tol`).
- Default CG needs a symmetric Jacobian. Weak forms and fluxes declare `jacobian_symmetric = False` (`NLEllipticWeakForm`, `AdvectionReactionWeakForm`, `ConservativeWeakForm`, `UpwindFlux`, `SumFlux` containing one); `Galerkin.solve` / `solve_pure` / `solve_batch` then default to GMRES, and an explicit `NewtonKrylov(cg_solver="lax")` warns. A new non-symmetric weak form or flux sets `jacobian_symmetric = False`. NS, Euler and Riemann fluxes are not declared yet: pass a non-symmetric Krylov explicitly.
- `BlockJacobiPreconditioner(uniform_mesh=None)` (new default) is decided from the scheme; `True` warns when it is overridden (functional field, batch, container); `False` forces per-cell blocks. Same for `BlockGaussSeidelPreconditioner`.

## Pending library changes (branch fix/mg-coarse-auto, 2026-11-30, not yet on develop)

- **Multigrid coarse solve (decided by Franck 2026-11-30):** `MG(coarse="auto")` is the default, also for `shifted_laplacian_preconditioner`. Dense LU up to 2048 coarse DOFs (32 MB rule); above, the sparse LU when scimba-native runs on the CPU (batched, differentiable, refreshed in a jit; set up on the host, structure handed to `per_solve` / `relinearise` cycles); on GPU or without native: dense up to ~2 GB (n ~ 9460), then a `ValueError` giving the DOFs, GB and fixes (more levels, `pip install scimba[native]`, `coarse="smoother"`, or `coarse="lu"` to force dense). FAS coarse Newton follows the same rule (`NewtonSolver` without line search, `GaugedNewtonSolver`, `"chord"`); `coarse_kernel="constants"` works with the sparse LU (bordered).
- Measured (2D Q1 Laplacian coarse level, M-series CPU, warm set-up / one apply): n=2116 dense 0.044 s / 1.7 ms, sparse 0.006 s / 0.10 ms; n=8281 dense 3.0 s / 12 ms (+1.6 GB), sparse 0.022 s / 0.31 ms; n=20164 sparse 0.066 s / 1.0 ms. Details: methods/logs/fem.md.
- Fixed on the way: sparse coarse LU set up inside a trace (`per_solve` under `vmap`) crashed with "unknown analysis"; explicit `coarse="sparse"` built from scratch inside a trace keeps that risk, `"auto"` avoids it. float32 + sparse coarse untested.

