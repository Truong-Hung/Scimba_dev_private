# Kernel and RBF collocation, random-feature and learned bases

Method page for `src/scimba_jax/linear_approximation/collocation/` and the bases in `src/scimba_jax/linear_approximation/basis/` (`kernel_basis.py`, `kernel_function.py`, `random_network_basis.py`). Read `../README.md` first. Paths are relative to the repository root.

## 1. What it is, when to use it

The solution is `u(x) = sum_j alpha_j phi_j(x)` with a basis of translated kernels (Gaussian, Matern, ...), random features or the outputs of a network. The PDE and the boundary conditions are imposed in strong form at collocation points, which gives a rectangular least-squares system in `alpha` (more equations than coefficients). No mesh, no quadrature, no training for the linear coefficients. An outer optimisation (a `Projector`) can learn the basis parameters through the solve (implicit adjoint).

Use it when:
- the solution is smooth, the geometry is simple or only described by a level set and a boundary parametrisation, and a mesh-free code is wanted (examples: flower and Batman domains);
- a basis with few functions must be fitted to a family of problems (learned centres, widths, features);
- a PINN is too slow for a linear problem: the coefficients come from one linear solve (`examples/examples_jax/kernel/linear_elasticity_cantilever_random_features_global.py`: 3 s for 1000 features, error 4.9e-10, table in `examples/examples_jax/kernel/README.md`).

Do not use it for non-smooth solutions, boundary layers or large 3D problems: the system is dense (`O(N^3)` QR, see section 9). Use FEM + multigrid.

## 2. Key objects and files

| concept | class / function | file |
| --- | --- | --- |
| kernel functions | `GaussianKernel(sigma, learnable_sigma=False)`, `GaussianKernelLocal(sigma, n_centers)` (one trainable width per centre), `ExponentialKernel`, `Matern32Kernel`, `Matern52Kernel`, `FundamentalSolutionKernel(dim, eps)`, `DeepFeatureGaussianKernel(dim, feature_dim, sigma, hidden_sizes, key)` | `src/scimba_jax/linear_approximation/basis/kernel_function.py` |
| kernel basis | `KernelBasis(dim, output_dim, kernel_function, centers, learnable_center_bool=False, learnable_kernel_bool=False, mapping=None, basis_type="vec")` | `basis/kernel_basis.py` |
| random-feature bases | `RandomFeaturesBasis(dim, output_dim, centers, scale, activation="tanh", learnable_center_bool, learnable_features_bool, key, ...)`, `RandomFeaturePOUBasis(dim, output_dim, centers, radii, n_features_per_patch, activation, weight_scale, ...)` (Random Feature Method, Chen, Chi, E, Yang, arXiv:2207.13380), `DeepBasis(dim, output_dim, n_basis, hidden_sizes, activation, key)` | `basis/random_network_basis.py` |
| variables | `CollocationVariables(basis, nb_variables=1, post_processing=None, poly_degree=None)` (`poly_degree` appends monomials with moment conditions) | `src/scimba_jax/linear_approximation/variables/collocation_variables.py` |
| elliptic scheme | `EllipticCollocationScheme(pde, variables, collocation_points, bc_collocation_points, bc_normals=None, weights=None, matrix_regularization=0.0)`, `.assembly_scheme()`, `EllipticCollocationScheme.solve(scheme, ...)` | `.../collocation/collocation_elliptic.py` |
| method of fundamental solutions | `EllipticMFSScheme(pde, variables, bc_collocation_points)` (basis = Green's function, only boundary equations) | `.../collocation/kernel_mfs.py` |
| solvers | `LinearLeastSquares`, `GaussNewton`, `newton_solve`, `newton_solve_matrix_free` | `.../collocation/collocation_solve.py` |
| time stepping | `TimeDiscreteCollocationScheme(spatial_residual_factory, variables, collocation_points, bc_collocation_points, main_domain, butcher_tableau, dt, dirichlet_factory, ...)` | `.../collocation/time_discrete_collocation_scheme.py` |
| learned basis as an approximation space | `CollocationEllipticApproximationSpace(dims, list_assemblers, model_type="x_dofsl", matrix_free=False, gauss_newton_adjoint=True, danskin=False, newton_kwargs={})`, `TimeDiscreteCollocationApproximationSpace` | `src/scimba_jax/nonlinear_approximation/approximation_spaces/collocation_approximation_spaces.py`, `time_discrete_collocation_approximation_spaces.py` |
| training the basis | `Projector(model, space, sampler)` with the PDE written for `model_type="x_dofsl"` (e.g. `LaplacianDirichletDG`, `LinearElasticityND(model_type="x_dofsl")`) | `numerical_solvers/projectors.py` |

## 3. Bases available

- `KernelBasis` with a `KernelFunction`: one function per centre. Centres are `scimba.xp` arrays; `learnable_center_bool` declares them trainable, `learnable_kernel_bool=False` freezes the whole kernel (barrier) even if `learnable_sigma=True` (`basis/notes/interface_and_analytic_bases.md`, "Kernels").
- `GaussianKernel(sigma)`: `exp(-|x-y|^2 / (2 sigma^2))`. `sigma` is an array leaf, so two widths do not compile twice.
- `Matern32Kernel`, `Matern52Kernel`: written with `custom_jvp` so gradients and Laplacians are finite at `x = y` (a collocation point equal to a centre). 3/2 is twice differentiable only (its Laplacian is continuous, not smooth); errors decrease as `h^2` for 3/2 and `h^2.7` for 5/2 (same notes).
- `ExponentialKernel`: `exp(-|x-y|/sigma)` (Matern 1/2).
- `FundamentalSolutionKernel` with `EllipticMFSScheme` for the Laplace equation (interior PDE satisfied by the basis; only the boundary is collocated).
- `DeepFeatureGaussianKernel`: `exp(-sum_j w_j (phi(x)_j - phi(y)_j)^2)`, `phi(x) = x + MLP(x)`, `w = exp(log_weights)`; weights and MLP trainable.
- `RandomFeaturesBasis`: centred features `sigma(W_j (x - x_j) / s + b_j)`, `(W, b)` drawn once and frozen (extreme learning machine).
- `RandomFeaturePOUBasis`: partition of unity of patches times random features; flat index `n * J + j`.
- `DeepBasis`: all functions are the outputs of one MLP; trainable through the solve.
- Vector problems: `output_dim` and `basis_type="vec"` (one coefficient set per component); `"scalar"` for a scalar unknown; `"field"` exists.

## 4. Domains and geometries

Meshless domains (`src/scimba_jax/domains/meshless_domains/`): `Square2D`, `HypercubeND`, `Disk2D`, `Segment1D`... Any `VolumetricDomain` with a level set (`is_inside`) and boundary sampling works: the flower and Batman examples (`laplacian_2d_flower.py`, `laplacian_2d_batman.py`) define the domain in the file.

Points: `TensorizedSampler([DomainSampler(dx)], bc=True)`, `sampler.sample(key, n, n_bc)` gives `sample_dict["interior"][0]` and `sample_dict["boundary"][0]`; centres are usually the interior points. Several boundary labels: `bc_collocation_points={label: points}` and `bc_normals={label: normals}` (mixed Dirichlet and traction, the cantilever). Collocation points are frozen numpy arrays (not trainable, by design, `collocation/NOTES.md`).

Mappings: `KernelBasis(mapping=...)` applies a coordinate map before the kernel.

## 5. Physical models and residuals

The scheme takes a library physical model and strong-form residuals: `LaplacianDirichletND`, `GeneralElliptic` (diffusion `d`, advection `b`, reaction `c`, divergence form; `advection_reaction_diffusion_*.py`), `HelmholtzND`/`HelmholtzInteriorResidual`, `LinearElasticityND` (with `TractionResidual`, `bc_normals`), nonlinear reaction-diffusion (time dependent). New problems: write an `InteriorResidual` with `construct_residual` and a boundary residual, as for a PINN (see `pinns.md` section 5). A boundary residual that reads the normal (`NeumannResidual`, `RobinResidual`) needs `bc_normals` as a real array; `None` raises even when the term has weight 0.

`weights` uses the keys and per-component lists of `Projector(weights=...)` (e.g. `{"interior": [1.0], "boundary": [100.0]}`) and scales each block by `sqrt(w)`. The same dict can go to the scheme and to the outer `Projector` so both agree. The cantilever example weights the interior and traction rows by `1/mu^2`.

## 6. Solvers

```python
basis = KernelBasis(dim=2, output_dim=1, kernel_function=GaussianKernel(sigma=0.5),
                    centers=x_centers, learnable_center_bool=False, basis_type="scalar")
variables = CollocationVariables(basis=basis, nb_variables=1)
scheme = EllipticCollocationScheme(pde=pde, variables=variables,
                                   collocation_points=x_centers, bc_collocation_points=x_centers_bc)
scheme = EllipticCollocationScheme.solve(scheme)                       # or solver=LinearLeastSquares()
u = scimba.vmap(lambda x: scheme.variables.evaluate(x))(xy_eval)
```
(from `examples/examples_jax/kernel/laplacian_2d_square.py`; the imports are `scimba_jax.linear_approximation.basis.kernel_basis`, `.kernel_function`, `.collocation.collocation_elliptic`, `.variables.collocation_variables`).

`EllipticCollocationScheme.solve(scheme, dofsl_init=None, matrix_free=False, gauss_newton_adjoint=True, danskin=False, **newton_kwargs)`:
- `solver=LinearLeastSquares()` for an affine residual (every linear PDE): one SVD, factors reused by the adjoint. Measured on a 400-centre `GaussianKernelLocal` (2400 residuals, float64), solve plus gradient 89 ms with `GaussNewton`, 49 ms with `LinearLeastSquares` (`collocation/NOTES.md`). `LinearLeastSquares` is imported from `scimba_jax.linear_approximation.collocation.collocation_solve` (see the cantilever examples).
- default `GaussNewton(max_iter, tol, square_solver="lu")`; the linear problems of the kernel examples converge in one or two iterations. Passing both `solver=` and `max_iter`/`tol` raises.
- rectangular systems are solved by least squares; a square system (points = centres, pure interpolation) by `square_solver` (`"lu"`, `"qr"`, `"cholesky"`); with `LinearLeastSquares` a square system also goes through the SVD (often near singular).
- `matrix_regularization` (Tikhonov on the coefficients, augmented QR, `0.0` default): for near-singular bases (random features or neural bases without separated centres). The benchmark `learned_basis.py` uses `1e-7`.
- `matrix_free=True`: `newton_solve_matrix_free(residual_fn, jvp_fn, dofsl_init, max_iter=2, tol=1e-14, cg_solver="lax", max_iter_linear=None)`. The default `cg_solver="lax"` is plain CG and needs a symmetric square Jacobian (kernel Gram matrix with points = centres, no derivative term). A rectangular system needs `cg_solver="cgls"` (passed through `**newton_kwargs`, as `benchmarks/benchmarks_jax/kernel/solvers/kernel_collocation.py` does: `max_iter=1, matrix_free=True, cg_solver="cgls", tol=1e-10`); `"gmres"` or `"bicgstab"` for square non-symmetric ones.
- Differentiation: reverse mode through the implicit function theorem. `gauss_newton_adjoint=True` (default) drops the curvature term (exact when the fit is exact; stable for ill-conditioned bases, where the exact term has conditioning `cond(J)^2`); `False` gives the exact gradient for a compact well-conditioned basis with a first-order optimiser. `danskin=True` skips the adjoint, valid only when the outer loss is exactly the collocation objective at the same points, weights and ridge (not checked; a mismatch returns a silently wrong gradient, e.g. 45 % off with `matrix_regularization=1e-7`).

Time dependent: `TimeDiscreteCollocationScheme` solves each Runge-Kutta stage as a collocation solve on the same basis (explicit or diagonally implicit tableau; IMEX rejected). `initialize(...)` collocates `u0`; `solve` runs a `lax.scan`. Examples: `examples/examples_jax/kernel/time_dependent/` (README: Pareschi-Russo, implicit Euler, Crank-Nicolson; 2000 values of the diffusivity in one `vmap`).

## 7. Preconditioners

Not applicable to the dense direct solves. The matrix-free CGLS path has none. Conditioning is controlled by the kernel width relative to the point spacing and by `matrix_regularization`.

## 8. Optimisers (learned bases)

Learning centres, widths or features goes through `CollocationEllipticApproximationSpace` and a `Projector`:

```python
space = CollocationEllipticApproximationSpace(dims={"x": 2, "dofsl": 1}, list_assemblers=[assembler_learn],
                                              model_type="x_dofsl", newton_kwargs=newton_kwargs)
model = LaplacianDirichletDG(main_domain=dx, f_rhs=f_rhs, bc="weak")
pinn = Projector(model, space, sampler)          # ENG default
key, pinn = pinn.project(key, space, N_EPOCHS, N_COLLOC)
```
(`examples/examples_jax/kernel/laplacian_2d_square_learn_variance.py`). The coefficients `dofsl` are the output of the solve at each step; the loss is the PINN residual of `u_h(theta, alpha(theta))` at fresh points.

Which optimiser was used where (no head-to-head table exists in the repository):
- ENG (default `Projector`): learned widths and centres, 80 to 100 epochs (`examples/examples_jax/kernel/README.md`, sections 4, 5, cantilever).
- SS-Broyden: learned bases of the time-dependent examples (`kernel/time_dependent/README.md`) and the benchmark `benchmarks/benchmarks_jax/kernel_learned_basis/` (`DeepBasis`, `RandomFeatures`, `RandomFeaturePOU`; fixed against trained).
- `matrix_regularization=1e-7` and weight 100 on the boundary in the benchmark (`benchmark_utils/learned_basis.py`).

Learned versus fixed (`examples/examples_jax/kernel/README.md`, cantilever, 100 functions, 100 ENG epochs on a `Projector`, relative error before then after): Gaussian kernels with learned centres and widths 1.0 then 6.7e-4 (24 s); global random features, learned centres, `w`, `b` 7.5e-5 then 6.3e-5 (24 s); random features POU, 2 patches x 50, learned `w`, `b` 9.1e-2 then 2.0e-4 (27 s); `DeepBasis` MLP 2-32-100 1.0 then 1.9e-3 (22 s).

## 9. Performance options and costs

- **Dense solve cost.** `O(N^3)` QR/SVD and an `N x M` Jacobian. The benchmark Makefile notes: dense at 8000 points takes about a minute per repetition (0.5 GB Jacobian) (`benchmarks/benchmarks_jax/kernel/Makefile`); sizes 2000, 4000, 8000 with `matrix_free` False and True. Pick the number of centres so that rows x columns fits memory (RSS under about 6 GB on a laptop).
- **Jacobian assembly.** Built row by row with `lax.map` in chunks of `JACOBIAN_CHUNK = 256` points for `EllipticCollocationScheme`; measured on a 3D `RandomFeaturePOUBasis` (400 functions, 1500 rows) 1.6 s then 0.66 s, 1350 functions and 5000 rows killed for memory before, 0.76 s and 0.6 GB after (`collocation/NOTES.md`).
- **Compile.** The forward-mode Jacobian of the base class uses `linearize` plus `vmap`: about 5x faster to compile on a 1000-centre 2D kernel basis (49 s then 9 s). `all_values` is the batched fast path for `DeepBasis` and the POU basis (one network evaluation instead of `nb_centers`).
- **Batching.** Parameters (diffusivity, source) that are `jnp` leaves vmap: 2000 heat problems in one program (`kernel/time_dependent/heat_1d_segment_parametric_rbf.py`).
- **float64** is required in practice: `cond(J)` reaches 1.9e18 in `laplacian_2d_square_learn_variance` (coefficients about 1e6), where only the SVD truncation holds.
- **Kernel width.** For diffusion tie `sigma` to the point spacing with a factor of about 2 to 3 (`time_dependent/README.md`: `SIGMA_FACTOR`; narrower kernels give badly conditioned systems). The benchmark `kernel_collocation.py` uses `sigma = 1.0 * spacing` in 1D "for flat conditioning". The cantilever example: narrow kernels (`sigma <= 0.25`) return `u` near 0, `sigma = 0.8` suits the cubic solution.

## 10. Known traps

- `bc_normals=None` with a normal-reading boundary residual raises (section 5).
- Frozen collocation arrays: before 2026-10-04 they were swept into the ENG active set (600 spurious dimensions on a 200+100-point example); keep them numpy.
- Unregularised exact adjoint on a heavily overlapping RBF basis: ENG diverges (`cond(J) ~ 5e10`); keep `gauss_newton_adjoint=True` (default).
- Random-feature POU windows sum to one only where every point has its neighbours: patch centres at cell centres leave `psi = 1/2` on the domain faces. 3D advection-diffusion (`examples/examples_jax/fem/learnable_approach/advection_3D_fem_patchwise.py`): relative L2 error near 1 with cell-centre patches, 2.6e-3 with grid nodes (boundary included) as centres. In the cantilever example 5 patches centred on `x = 0, 2, ..., 8`, radii `(1, 0.5)`, flat part `|t| <= 0.75`. At 100 functions the POU needs few rich patches: 3 of 33 or 5 of 20 give error 1.0 with the fixed basis.
- `RandomFeaturesBasis` bandwidth: at 1000 features `s = 0.5` gave 1.3e-7, `s = 1` 7.5e-9, `s = 2` 2.5e-10, `s = 4` 8.8e-10 (cantilever README).
- `weight_scale` in the POU basis: with unit weights on local coordinates in `[-1.25, 1.25]` a `tanh` feature is nearly linear, so the frozen features span a low-degree space; raise it for sharper layers (`basis/notes/...`).
- Time-dependent collocation: a `0.0` boundary weight leaves that component unconstrained; IMEX tableaux are rejected.
- `kernel_function` must stay a bound method of a pytree; a closure freezes the network weights and makes gradients structurally zero (basis notes).
- A basis whose coefficients are huge (`1e6`) signals that the kernel is too narrow for the point set: widen `sigma` or add `matrix_regularization`.
- Elasticity: interior and traction rows have different scales; weight them (the example uses `1/mu^2`).

## 11. Closest examples, benchmarks, tests

- `examples/examples_jax/kernel/README.md`: table of all cases (Poisson on square, flower, Batman; Helmholtz; advection-reaction-diffusion 1D and 2D; learned variance and centres; cantilever with kernels, random features, global random features, learned bases).
- Starter: `laplacian_2d_square.py` (fixed kernel). Learned: `laplacian_2d_square_learn_variance.py`, `laplacian_2d_square_learn_variance_centers.py`, `laplacian_2d_flower_learnable.py`.
- Time dependent: `examples/examples_jax/kernel/time_dependent/` (`heat_1d_segment.py`, `wave_2d_square.py`, `2d_heat_equation_deep_basis.py`, `nonlinear_reaction_diffusion_1d_segment.py`).
- Benchmarks (benchopt, no recorded outputs in the repository): `benchmarks/benchmarks_jax/kernel/` (solver `KernelCollocation`, `n_points` 2000 to 8000, `matrix_free` False/True; datasets `reaction_1d`, `heat_1d`, `advection_reaction_diffusion_2d`), `benchmarks/benchmarks_jax/kernel_learned_basis/` (dataset `laplacian_2d_square`; studies `deep_basis` 50 functions and `families` 150 functions, 100 epochs, SS-Broyden).
- Tests: `tests/test_jax/linear_approximation/` (search `collocation`, `test_collocation_exact_adjoint.py`).

## 12. Deeper reading

- `src/scimba_jax/linear_approximation/collocation/NOTES.md` (adjoint, `LinearLeastSquares`, `danskin`, matrix-free), `collocation/doc_math/01` to `03` (collocation problem, least squares, time-discrete).
- `src/scimba_jax/linear_approximation/basis/notes/interface_and_analytic_bases.md` ("Kernels", "Random-network bases").
- `nonlinear_approximation/approximation_spaces/notes/galerkin_and_collocation_spaces.md` (`d dofs / d theta` of a collocation space).
- `doc_dev/decision_trees.html`: row "the DOFs come from a kernel collocation solve".

## 13. Decisions, lessons and open questions (dated)

Details and numbers in `methods/logs/collocation_kernels.md`. Decisions are Franck's unless marked.

Lessons
- Random-feature POU collocation (`RandomFeaturePOUBasis`, 2^3 patches x 400 features) gave 2.6e-3 in 19 s on a 3D corner-layer advection-diffusion, worse than the learned basis (1.3e-4 in 16 s) and FEM 32^3 (6.8e-4 in 18 s); Franck chose pure random features as the classical meshless family in that comparison (2026-10-30).

## Pending library changes (branch fix/silent-bugs, 2026-11-30, not yet on develop)

- `newton_solve_matrix_free` with a rectangular system and a `cg_solver` other than "cgls" raises a `ValueError` (before: silently wrong). Pass `cg_solver="cgls"` (it squares the condition number).
