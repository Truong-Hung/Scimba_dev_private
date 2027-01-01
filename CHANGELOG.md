# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## Unreleased

### Added

- the release schedule, the support policy for previous releases and the maintenance-hotfix flow, in `CONTRIBUTING.md`

### Changed

- the licence is declared as an SPDX expression in the package metadata (PEP 639, `License-Expression: MIT`), and the project is REUSE-compliant: `REUSE.toml` and `LICENSES/` carry the copyright and licence of every file, checked by `reuse lint` in the pre-commit hooks
- `codemeta.json` names the project `Scimba`, the capitalisation the NumPEx catalog displays
- a working branch has no pipeline of its own, only its merge request's: the duplicate that a push used to create could leave an MR blocked on a cancelled head pipeline, and a merge request whose branch carries no commit of its own now runs nothing, its commit being already tested where the branch was cut from
- a merge request runs the GPU suite only when it touches code: a change to the documentation, the licence or the metadata runs `lint` and the CPU tests of `test_common` instead, since a licence hotfix once cost 126 min of jobs for code it did not change (#517)
- the JAX suite runs with `-n 12` instead of `-n 6` (-43 % on the V100 runner), the tag pipelines no longer re-run the suite of the commit they tag, and a superseded job is cancelled (#517)
- `:uv-latest` is built by `develop` and `main` only, so a working branch can no longer overwrite the image that every job installs; `deps-retag` is gone, and `native` and `native-gpu` run only when `native/`, the lock or the sparse-direct tests change, `native-gpu` being manual again after it inherited `rules` that ignored its `when: manual` (#517)
- the gitlab.com mirror only runs `main` and tags: `develop` is private and has no business there, and the other branches only duplicated gitlab.inria.fr on slower shared runners (#517)
- the JAX compilation cache of `test` falls back to the cache of the previous pipeline when `uv.lock` changes without changing a dependency: a licence or an author in `pyproject.toml` rewrote the lock, changed the cache key, and cost 64 min of recompilation for a merge request that touched no code (#517)

## [1.5.0] - 2026-11-30

### Highlights

- **Double backend.** `scimba_jax` is written once on the `scimba` backend layer (`scimba.xp`, `scimba.jit`, `scimba.vmap`, `scimba.lax`...) and runs on JAX (default) or PyTorch, chosen with `scimba.set_backend` or `SCIMBA_BACKEND`.
- **Hermite-Bezier finite elements.** Hermite-Bezier cells with C^n continuity, and G^k continuity across patches and at singular points (vertex-frame extraction).
- **Spline de Rham sequences.** Multipatch C^0 and C^1 B-spline spaces for H1, H(curl), H(div) and L2 (`SplineDeRham`), products with a periodic or Fourier factor for 3D toroidal geometries (`ProductDeRham`), with auxiliary-space and Hodge preconditioners.
- **FEM acceleration.** Assembly and multigrid set-up whose compile count does not grow with refinement, sum factorisation, stored per-cell blocks shared by the solver and its preconditioner, multigrid refresh without recompilation, and a coarse solve chosen by size (`MG(coarse="auto")`).
- **Sparse LU.** Optional `scimba[native]` extra: SuperLU as XLA FFI calls on CPU (batched, differentiable, refactored inside a jit), cuDSS on NVIDIA GPUs (experimental), used by `SparseDirect` and as the multigrid coarse solve.
- **Schwarz preconditioners.** One `Schwarz` class for smoother, preconditioner and solver: patch rules (cells, faces, stars, strips), additive and multiplicative sweeps, optimised Schwarz (ORAS) with Robin and impedance transmission, GenEO and GDSW coarse spaces.
- **DG limiters.** Positivity limiter with a closed-form crossing for quadratic constraints (Euler pressure), artificial viscosity, Euler Riemann solvers (HLLC, Roe, HLL, Rusanov).
- **Second-order finite volumes.** MUSCL reconstruction with slope limiters, boundary face states, gravity source, Euler examples (Sod, explosion, Rayleigh-Taylor, NACA0012).
- **Learnable closures for FEM.** `FEMClosureOperator`: a learned term inside a finite-element solve (example: SUPG stabilisation with a learned `tau(u, grad u)`, fitted offline then fine-tuned through the FEM solve), learned basis multipliers for nonlinear problems.
- **Reduced-order models with a learnable API** (`scimba_jax.rom`): linear and nonlinear ROMs (Galerkin, LSPG, supremizers), hyper-reduction (ECSW, DEIM, EIM), and learned components (`LearnedClosure`, `LearnedQuadrature`, `LearnedCoefficients`, `LearnedReducedModel`, `LearnedROMSpace`), trained through the neural-operator API.
- **Time-dependent inverse problems.** Gradients through a time loop by a discrete adjoint (`DiscreteTimeAdjoint`) or by automatic differentiation, with heat-equation examples (constant and space-dependent conductivity).
- **Transformer neural operators.** `TransformerNeuralOperator`, `PatchTransformerNeuralOperator` and `Transolver` on point clouds (`CloudAttention`, `PatchAttention`, `PhysicsAttention`).
- **Fine-tuning.** Adapters (LoRA, PiSSA, DoRA and other variants) on every `Linear` layer of a model, so PINNs, neural operators and transformers (attention projections) alike, plus spectral adapters for FNO layers, with second-order (ENG) training and gauge diagnostics.

### Behaviour changes to check when upgrading

- `MG(coarse=...)` and `shifted_laplacian_preconditioner` default to `"auto"`; without `scimba[native]`, a coarse level whose dense LU would exceed about 2 GB raises a `ValueError` naming the fixes (`coarse="lu"` restores the old behaviour).
- Galerkin solves of weak forms and fluxes declared non-symmetric (`jacobian_symmetric = False`: nonlinear elliptic, advection-reaction, conservative forms, upwind fluxes) default to GMRES instead of CG.
- `LinearKrylov(rtol=...)` reports convergence against the effective tolerance `max(tol, rtol * ||b||)`.
- `newton_solve_matrix_free` raises on a rectangular system unless `cg_solver="cgls"`.
- `BlockJacobiPreconditioner(uniform_mesh=None)` is the new default (decided from the scheme).
- Removed classes (see "Removed"): `SchwarzSmoother` (use `Schwarz`), `HGenEOCoarse` (use `GenEOCoarse`), and others folded into existing ones.

### Added

- Backend layer `scimba` (`scimba.xp`, `scimba.vmap`, `scimba.jit`, `scimba.lax`...): `scimba_jax` is written once and runs on JAX (default) or on PyTorch, chosen by `scimba.set_backend` or `SCIMBA_BACKEND` before importing the modules; `SCIMBA_TORCH_DEVICE` selects the torch device. A function a backend does not provide yet raises `NotImplementedError` naming it.
- Compiled sparse direct solver: the optional `native` extra (`pip install "scimba[native]"`) installs `scimba-native` (`native/scimba-native`, a C++ library loaded with `ctypes`, SuperLU as XLA FFI calls, optional cuDSS backend on NVIDIA GPUs). `SparseDirect` and `MG(coarse="sparse")` use it when it is installed (`SCIMBA_SPARSE_DIRECT=ffi|callback` forces a backend, `sparse_direct.backend_of()` reports it), otherwise scipy's factor through a host callback. `CsrPlan` and `RowMatvec` assemble sparse operators with a precomputed pattern. CI jobs `native` and `native-gpu`.
- Multigrid: `MG(coarse="lu" | "sparse" | "smoother")`, `coarse_kernel="constants"`, refresh of every smoother and of the cycle without recompiling (`RefreshPlan`), `NestedDegreeTransfer` (p-step on the same cells), global fast-diagonalisation smoother (`FastDiagonalisationSmoother`), `HiptmairSmoother`, `default_smoother`, mode multigrid and `FrequencyMG` (one section problem per toroidal frequency), `SchurCrankNicolson` (Crank-Nicolson reduced to one unknown by a Schur complement).
- Schwarz framework `solvers/schwarz` (`Schwarz`, `FrozenSchwarz`): one class for smoother, preconditioner and solver, with patch rules (cells, faces, stars, strips), additive and multiplicative (coloured) sweeps, ORAS with local Neumann or Robin problems, GenEO coarse spaces, and an adaptive memory budget. It replaces `SchwarzSmoother`.
- Splines and de Rham sequences: B-spline curves and surfaces (knot insertion, least-squares fitting), multipatch C0 and C1 spline spaces, `SplineDeRham` with its auxiliary-space and Hodge preconditioners, `ProductDeRham` (a section times a periodic or Fourier factor, 3D toroidal), polar O-grid cores.
- Hermite-Bezier cells with G^k continuity across patches and at singular points, vertex-frame extraction, block-structured meshes with non-conforming interfaces and a conforming time loop on containers, cell maps (`CoonsCells`), moved meshes.
- Time-discrete schemes: Butcher tableaux for PDE time stepping, `TimeDiscreteFEschemeMultiSpace`, time-dependent Dirichlet data, incompressible Navier-Stokes in time, hyperelasticity (energy weak forms), periodic homogenisation of linear elasticity.
- Reduced-order models `scimba_jax.rom`: `LinearROM`, `NonlinearROM` (Galerkin, LSPG, supremizers), hyper-reduction (ECSW, DEIM, learned), masked bases, manifolds with networks (`FeatureManifold`), structured time models (gradient flows, symplectic) and learned reduced dynamics.
- Fine-tuning `scimba_jax.nonlinear_approximation.fine_tuning`: adapters (LoRA, PiSSA, DoRA and other variants), a functional API, second-order helpers and gauge diagnostics, with examples in `examples/examples_jax/fine_tuning`.
- `ParametricField`: a parametric family of functions whose parameters are data; Robin conditions use one naming, `alpha (A grad u).n + beta u = g`.
- Bilingual (EN/FR) mathematical documentation `doc_math` of most `scimba_jax` modules, developer guides and concept maps in `doc_dev/`, and `NOTES.md` files per module.
- `Contact`: frictionless contact with a rigid obstacle (penalty or Nitsche) as a boundary weak form, and the tire example `solve_2d_tire_contact.py`.
- Incompressible flow in time on `TimeDiscreteFEschemeMultiSpace`: Dirichlet data per side and in time (`{side: datum}`), `build_tr_bdf2_tableau`, `TimeDiscreteFEscheme.reaction` (forces by the unsteady residual), `solve(observe=)` and `StepRecord`, the time step as a leaf (another `dt` does not recompile).
- `CahouetChabatInverse`, `PCDInverse(fields_of=)`, `FASSolver(freeze=)`, `DampedJacobiSmoother(l1=True)`, `NewtonKrylov(chord_steps=)`, `ExtrapolatedGuess`, `Schwarz(linear_updates=)`, nested transfers of several spaces on unstructured meshes, `plot_flow_snapshots_2d`.
- Unsteady cylinder example (Schäfer-Turek 2D-2 and 2D-3), with a replay and a solver comparison script.
- `BlockStructuredVariables.evaluate_on_pieces` and `cell_sample_points`: a container field at reference points of every patch, with no point location, batched per patch group.
- `chunk` argument of `BlockStructuredVariables.evaluate` and `BlockCellLocator.locate`: the points are processed in chunks, with an automatic size that fits a memory budget.
- New `matrix_regularization` options for Natural Gradient optimization.
- automated `release_to_spack` CI job and `scripts/update_spack_recipe.py` to open a Pull Request on `spack/spack-packages` updating `py-scimba` on each tagged release
- `codemeta.json`, describing authors (with ORCID), licence, keywords and funding, for software catalogs and Software Heritage
- `AUTHORS`, listing authors and maintainers

### Changed

- copyright holder in `LICENSE` is INRIA; maintainer contact in `pyproject.toml` uses the CNRS address
- the release bump updates `codemeta.json` alongside `src/scimba_common/version.py`, and `tests/test_common/test_codemeta.py` checks that they agree

### Removed

- `scimba_jax` solver classes folded into others: `SchwarzSmoother` (use `Schwarz`), `HGenEOCoarse` (use `GenEOCoarse`), `ColouredGaussSeidel`, `DiagonalSmoother`, `ChebyshevPreconditioner`, `RandomizedNystromPreconditioner`, `AndersonNewton`, `LevenbergMarquardt`, `use_scan_quad` and `use_scan_cells` (the DG volume quadrature is a `vmap`)
- the deprecated `scimba_common.version._get_version_from_init` helper and its commented-out call sites

### Fixed

- `insert_knot` (and the surface insertion) was wrong for a knot within round-off of an existing one (error of order 1 for `nextafter(1/6, 0)` next to 1/6): such a knot is now the existing knot, whose multiplicity is raised.
- `make -C docs/ clean` now deletes the example indexes the documentation generates, plus the stale `docs/_examples_index.md` that broke the doc build
- torch backend: a method dispatching on `is_concrete` to a `concrete_jit` function (`BlockMatvec`, `UnstructuredMesh.locate`, mesh weights, variable evaluators) called itself without end, since `scimba.jit` returns the function itself on torch; every multigrid matvec on torch descended to the recursion limit. `is_concrete` is now False inside a `concrete_jit` body, as under `jit` on JAX.
- torch backend: `scimba.lax.optimization_barrier` and `scimba.lax.dynamic_slice_in_dim` were missing (every FE solve and the product spaces raised `NotImplementedError`); `.size` read as an attribute of backend arrays in the fine-tuning adapters and the discrete batched projector.

## [1.4.2] - 2026-11-18

### Added

- migration from old random.PRNGKey to random.key + check that keys are always in pytree leaves and never in flatten parameters

### Changed

- `torch`, `jax`, `orbax` and `jax-tqdm` are no longer hard dependencies: the
  deep-learning backends are now optional extras (`pip install "scimba[torch]"`,
  `"scimba[jax]"` or `"scimba[torch,jax]"`), so a bare `pip install scimba` only
  installs `numpy`/`scipy`/`matplotlib`/`tqdm`. The `jax-cuda12`/`jax-cuda13`
  extras now include the `jax` extra. Importing a backend without its
  dependency now raises an explicit error telling which extra to install, and
  `scimba_common.plots` works with a single backend installed.
- renamed the `cuda12`/`cuda13` extras to `jax-cuda12`/`jax-cuda13`, and the
  `cuda12-volta` dependency group to `volta` (split into the `torch-volta` and
  `jax-volta` groups)

### Fixed

- MFENG (matrix free ENG) was bypassed silently. Not anymore.
- A bare `pytest` (without arguments) now collects only `tests/`, via
  `testpaths` in `pyproject.toml`: it used to also collect dev scripts in
  `examples/devel_jax` and `src/scimba_torch/experimental`, as well as the
  website build in `public/`, which opened matplotlib windows on machines
  with a display and caused collection errors.
- Fix `TimeDiscreteDGScheme.solve()`'s jitted scan

## [1.4.1] - 2026-10-19

### Added

### Fixed

- temporary patch for volta GPUs with group cuda12-volta with cap on pytorch version
- group dev-cpu to force cpu version of jax for dev
- version display for `scimba_jax`; `__version__` moved in `scimba_common.version`
- floor 3.11 on python version because some conflicts with orbax

## [1.4.0] - 2026-10-09

### Added

- New website
- Classical solvers (DG, fem)
- Hybrid methods
- Neural operators
- Add the wave equations in `d` dimensions in the `jax` version, with an associated example in two dimensions.
- Add new options to `EnergyNaturalGradientPreconditioner` in the `torch` version: for the linear solver, `"cholesky"`, default; `"lu"`; `"lstsq"`; for the Gram matrix assembly, `"gemm"`, default; `"vmap"`.
- Add `adaptive_matrix_regularization` (Levenberg-Marquardt-style adaptive damping of the Gram matrix) to `ENGOptimizer` in the `jax` version, with an associated reaction-diffusion PINN example comparing fixed and adaptive regularization.
- Add a `jax` version of the `NeuralSemiLagrangian` class, with associated examples.
- Add a bump-on-tail example for the Vlasov-Poisson equation in the `jax` version, with the Neural SL paradigm for the distribution, and a FFT, a PINN or a FE solver for the Poisson equation.
- Add an abstract class `AbstractTimeDiscreteSolver` for time-dependent solvers in the `jax` version.
- Add time-dependent FE and DG schemes in the `jax` version, in the `AbstractTimeDiscreteSolver` paradigm, with associated examples.
- Validate the time-dependent kernel collocation scheme in the `jax` version, with an associated 1D heat equation example.

### Fixed

- move torch examples to `examples_torch`

## [1.3.4] - 2026-06-10

### Added

- Preconditioning for x, v, mu in `preconditioner_solvers.py`
- Accelerate significantly the CI pipeline by:
  - Baking the `uv` environment directly into the Docker image to avoid slow cache uploads.
  - Caching JIT compilations for JAX.
  - Splitting `pre-commit` and `pytest` into parallel jobs.
  - Building the Docker image only when `Dockerfile` or `uv.lock` change.
  - Using `pytest-xdist` for parallel testing.
- Add CI pipeline running rules to avoid duplicate pipelines on Merge Requests.
- Add feature enrichement (Fourier, periodic, ...) in the `jax` version.
- Add two benchmarks in the `torch` version, comparing multiple optimizers on a 1D Laplacian problem and on a projection problem.
- Add support for ODEs in the `torch` version.
- Add a way to automatically update the `matrix_regularization` parameter of natural gradient preconditioners during training, in the `torch` version.
- Add a flag for using `torch.linalg.solve` instead of `torch.linalg.lstsq` in the natural gradient preconditioning, in the `torch` version.
- Add the intermediate abstract class `GenericFirstOrderTemporalPDE` for temporal PDEs extending a stationary PDE; changed accordingly heat models, some examples and tutorials.
- Add discrete PINNs for time-dependent problems in the `jax` version, with associated examples.
- Add a `project_scan` method for projectors in the `jax` version, which uses `jax.lax.scan` to enable efficient loops over time steps in time-discrete problems.
- Add a few activation functions in the `torch` version.

### Fixed

- bug when plotting scalar func of 1d approximation spaces
- bug for holes and subdomains in `DomainSampler`, `jax` version
- bug for adaptive activation functions in the `torch` version

## [1.3.3] - 2026-03-25

### Added

### Fixed

- some `__init__.py` files missing
- some typos in `examples/examples_jax/
- error in `tests/test_torch/domain/test_sdf.py::test_sdf_arc_circle()
- check lengths of weights arrays when custom weights is provided

## [1.3.2] - 2026-03-23

### Added

### Fixed

- bug `No module named 'jax'
- removed `n=502` in `test_conjugate_gradient.py`

## [1.3.1] - 2026-03-23

### Added

### Fixed

- bug `No module named 'scimba_common.plots'

## [1.3.0] - 2026-03-20

### Added

- changed the test covering computation in `.gitlab-ci.yml` to concern only `scimba_torch`.
- `scimba_jax` module with beta version of `scimba` based on `jax` library; it comes with no warranty concerning future backward compatibility
- `scimba_common` directory containing `torch`-independent plot utilities
- an example of a stationary 2D Navier Stokes equation
- an example of a time-dependent 2D reaction-diffusion equation with Neumann boundary conditions
- an example of a time-dependent 2D Fisher-KPP equation with Neumann boundary conditions

### Fixed

- apply a temporary patch to fix weak boundary conditions in discrete PINNs

## [1.2.0] - 2026-02-18

### Added

- all natural gradient preconditioners available through `NaturalGradientPinnsElliptic` and `NaturalGradientTemporalPinns`
- ENG and ANaGRAM projector preconditioners available through `NaturalGradientProjector`
- simplified choice of optimizers in projectors; do not need to instantiate `OptimizerData` anymore
- time dependent 2D Navier Stokes with PINN example
- plot functions of network, for instance vorticity for Navier Stokes simulations
- data loss for PINNs and TemporalPINNs
- SSBroyden and SSBFGS optimizers
- tutorials on projectors, mixed boundary condition, optimizers and losses
- plots with subdomain assembly now available for systems; assemble_labels is now deprecated in favor of components
- sampling using Sobol sequences in Monte Carlo integration
- double private/public repo instructions for development setup doc (#295)
- a fixture to set the matplotlib backend to "Agg" during tests to avoid opening windows
- a reference to the ScimBa course on PINNs in the documentation
- Periodic G Symplectic network
- n-dimensional ball domain, and associated example
- a way to update the parameter bounds of a PINN

### Fixed

- pre/post processing input/output size in `NNxtSpaces` and `NNxvtSpaces`
- added get_list_of_labels to RectangleMethod
- update best loss and best approx in linear steps of `solve` for projectors
- added default values for right-hand sides of linearOrder2 models
- automatic labeling of losses in PINNs and TemporalPINNs
- removed all `__main__` blocks from library files
- bug in plots with subdomains

## [1.1.2] - 2025-12-17

### Added

- tqdm progression bars in the training loop of `solve_nnstep` in `abstract_projector.py` and in the time loop of `solve` in `time_discrete.py`

### Fixed

- improved error messages for functional operators
- example default rhs in example `homogeneous_helmnoltz_2d.py`
- changed keyword T in final_time in time discrete tutorial

## [1.1.1] - 2025-12-09

### Fixed

- fixed installation instructions in docs/index.md
- added URLs for pypi

## [1.1.0] - 2025-12-08

### Added

- add module `geometry` for learning regularized signed distance functions of shapes
- add an Allen-Cahn 1D parametric example in `examples/time_discrete/allen_cahn_1d_parametric.py`
- add some activation functions (ReLU and its powers, softplus, ...)
- add possibility to balance loss between equations of systems and labels, see bi-material electrostatic example
- add links to the public repo `gitlab.com` and to the webpage `scimba.org` in the `README.md`
- add a Vlasov-Poisson simulation with the Neural Semi-Lagrangian method (in `src/applications/experimental/scimba_plasma/vlasov_poisson/neural_sl`)
- add support for Dirichlet boundary conditions in the Neural Semi-Lagrangian method
- add default values for right-hand sides of the PDE and BC in many equations (e.g. `Poisson`, `Heat`, `Transport`, etc.)

### Fixed

- passing a non-existent activation function name to a space now raises a `ValueError` with a proper message
- removed the spurious `load_from_best_approx()` from all examples
- in example `pinns/stationary_pdes/elliptic_pdes/laplacian_2d_square.py` the weight for boundary conditions was wrongly defined for Natural Gradient Preconditioner
- parameters domains can have integers endpoints
- in example `pinns/stationary_pdes/elliptic_systems/navier_stokes_2d_square.py` (and the corresponding jupyter notebook in documentation), changes `linear` argument to `False`
- the computation of the Grammian matrix in Energy Natural Gradient (`EnergyNaturalGradientPreconditioner` in `src/scimba_torch/numerical_solvers`) is no longer dependent of the linearity of the operator
- plotting a model with differentiation with respect to parameters
- link to `Basic configuration` page and packages moved under `API documentation` in the ToC of the webpage
- Compatibility of dependencies with python 3.14
- example `pinns/stationary_pdes/elliptic_pdes/laplacian_2d_disk_parametric.py` had the wrong right-hand side

## [1.0.0] - 2025-10-15

This release centers on collocation methods and introduces a major refactoring of the library,
significantly improving usability while breaking backward compatibility.

Most notably, natural gradient preconditioning is now available,
alongside new numerical schemes, approximation spaces, and neural network architectures.

Extensive work has been done to enhance the documentation, including a tutorials gallery
and a comprehensive index of documented examples.

### Added

**Numerical Methods**

- explicit and implicit discrete PINNs
- neural semi-Lagrangian method

**Optimization & Training**

- natural gradient and line search
- alternating linear and nonlinear training
- ability to train the last layer separately from the previous layers

**Approximation Spaces**

- kernel approximation spaces
- Fourier approximation spaces
- low-rank approximation spaces

**Other Features**

- domain mapping classes
- projection classes
- ScimbaModule class
- ability to learn the flow of an ODE
- new architectures (SympNets, ResNet, ...)
- versatile plotting tools

**Code Quality & Project Management**

- pre-commit rules for formatting, linting, testing, and building the documentation
- support for project management with uv
- enforcement of naming conventions and docstring styles
- docstrings added to all public packages, modules, classes, and functions

**Documentation**

- tutorials gallery in the documentation
- index of documented examples
- developer documentation

### Changed

- Major refactoring of the domain, sampler, PINNs, and PDE model classes.
- Refactored the FourierMLP architecture.
- Standardized all docstrings to the Google style guide for uniformity.
- Renamed files, classes, and functions throughout the codebase to ensure consistency
  with established naming conventions.
- Updated the contributing guidelines to clarify code style, documentation, and
  testing requirements for contributors.
- Enabled parallel execution of tests to speed up the testing process (using pytest-xdist).
- The CI pipeline now integrates pre-commit hooks for formatting, linting, and testing,
  and uses uv for dependency management and builds.

### Removed

- `scimba_plasma` application moved to an `experimental` directory (not ready for public
  use)
- some library modules moved to `experimental` directory (not ready for public use)

### Fixed

- All examples are now functional and documented.

## [0.5.2] - 2025-03-13

### Fixed

- fix the doc badge in README and sphinx home page

### Removed

- useless old README file
- installation instructions in README file

### Changed

- Some formulations in README file

## [0.5.1] - 2024-10-28

### Fixed

- fix the twine upload issue on public scimba project (#96)

### Removed

- Remove scikit-learn from the examples dependencies (#87)

### Changed

- Skip some tests if scikit-learn is not installed (#87)
- Reorganize test directories (#91)
- Use tmp_path fixture in tests (#92)
- Move to pytorch 2.3.1 (#89)

## [0.5] - 2024-10-24

### Changed

- refactored the SympNet and HenonNet classes
- refactored the MLP and RBFnet classes
- refactored the classes related to Neural Galerkin

### Fixed

- several inconsistencies in the Vlasov-Poisson application
- several files were not properly formatted with black
- some relative imports, rather than abolute

### Added

- application for shape optimization
- application for hybrid Newton's method
- various tests and examples to increase coverage
- supervised loss
- automatic creation of SpaceTensor from space coordinates
- loss functions for generative nets
- activation functions: hat, regularized hat, swish
- abstract, generic loss function
- abstract, generic trainer
- Gaussian mix generator with the keops library (optional dependency)
- Fourier features on the parameters and the velocity variable
- third derivatives with respect to space and parameters
- possibility of including third derivatives in the loss function
- contour plots for two-dimensional time-independent problems

### Removed

- the notebooks folder
- the numericalmethods folder (for now, with refactoring pending)

## [0.4.2] - 2024-04-30

### Changed

- Sphinx doc can now support myst-markdown
- Update the homepage URL

### Fixed

- Various inconsistencies in the documentation

### Added

- Edit link in the documentation
- Badges for CI, coverage, and release in the documentation

### Removed

- pylint from the CI pipeline that slowed down the build

## [0.4.1] - 2024-04-15

### Changed

- Release description comes from tag message
- New releases are now uploaded to PYPi instead of the gitlab registry

## [0.4.0] - 2024-04-15

### Added

- Overhaul of domains with labels and normals: support for
  - boundaries or manifolds given by a class
  - holes
  - subdomains
  - multiple boundary conditions
- Overhaul of samplings and interfaces for neural operators
- Addition of loss and optimizer classes, with very simple loss balancing
- Addition of multiscale and SIREN networks
- Separation of the general kinetic classes (e.g. pinn_txv) from the Vlasov application
- Domain learning through a level set function
- Concatenation of several examples and tests in single files
- Further improvements to the documentation, type hints, and test coverage

## [0.3.0] - 2023-12-18

### Added

- PINNs system modification for greater network flexibility
- Fourier network for PINNs
- greater test converage
- possibility of using a pointNet (permutation and invariant point) as a DeepOnet encoder
- ODE learning by the differentiable physics method
- polygonal domains via a level set function
- support for nonlinear terms in derivatives in PINNs
- discontinuous MLP
- Neural Galerkin: initialization learning
- Neural Galerkin: the xv case

## [0.2.2] - 2023-10-17

### Added

- docstrings for various modules (#28)

### Fixed

- Missing module members in the documentation (#28)
- typos in README.md
- Pin torch version to 2.0.1 to avoid the stateless API change in 2.1.0 (#32)

## [0.2.1] - 2023-09-28

### Changed

- build doc in tests (#13)
- Use `autosummary` for doc generation (#28)
- simplify imports syntax

## [0.2.0] - 2023-09-27

### Added

- Version number is now dynamically generated
- a GitLab-CI pipeline is used for testing (#6)
- Documentation is deployed with GitLab Pages (#13)
- Code coverage is produced and deployed with GitLab Pages (#19)

### Changed

- Packaging is now done with `pyproject.toml` (#17)
- Use an `src/` layout (#18)
- `torch.set_default_device` and `torch.set_default_dtype` are now global (#27)

### Fixed

- `.gitignore` was not general enough
