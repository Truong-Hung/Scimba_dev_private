# linear_approximation/collocation: design notes

Docstrings say what the code does; this file says why (decisions, traps,
measurements).

## Elliptic kernel collocation (`collocation_elliptic.py`)

### Pytree layout
- `EllipticCollocationScheme` is a `ScimbaPytree` with no manual
  `tree_flatten`: `variables` / `pde` are children (auto-classified), sizes
  are `aux_data`. (A class-level comment also stated that the physical model
  is structural, its residuals carrying integer/callable metadata and no
  dynamic parameters, hence static `aux_data` rather than a differentiable
  child.)
- The collocation point arrays (and `bc_normals`) are frozen (numpy, static
  `aux_data`, mirroring `KernelBasis.centers`): fixed sampling locations,
  never a target of differentiation. Auto-classified, they were silently
  swept into ENG's active-parameter set: 600 spurious dimensions on a
  200+100-point example, ~27 % of its Gram matrix.
- The Newton solve supports reverse mode through the implicit function
  theorem (shared with the DG solve, see `Galerkin.solve`).

### Arguments
- `bc_normals=None` calls the boundary residual with `n=None`: fine for a
  normal-independent condition (`DirichletResidual`), but a residual that
  reads its normal (`NeumannResidual`, `RobinResidual`) needs a real array.
  JAX builds the whole residual expression regardless of a zero weight on the
  normal-dependent term, so `n=None` reaches the lookup and raises even when
  that term is meant to vanish.
- `weights` uses the same keys and per-component lists as `Projector`'s
  `weights` (e.g. `{"interior": [1.0], "boundary": [10.0]}`): the same dict
  can be passed to both, so the inner collocation solve and the outer
  training loss agree on how much to emphasise the boundary. `None` is
  unweighted, matching the previous behaviour exactly. Implemented by scaling
  each block by `sqrt(weight)`, so the plain sum of squares minimises
  `sum_i w_i r_i^2`.
- `matrix_regularization` (Tikhonov on `dofsl`) is a property of this
  collocation problem, like `weights`, hence a constructor argument; the Newton
  mechanics (`max_iter`, `tol`, `square_solver`) stay kwargs of `.solve()`,
  where `matrix_regularization` can still be overridden.
- `gauss_newton_adjoint` and `danskin` are explicit arguments of `solve`
  (not folded into `**newton_kwargs`) because they select which adjoint is
  used, unlike the forward solver knobs. Both are ignored with
  `matrix_free=True`. See `newton_solve` for the semantics.
- The matrix-free JVP is flattened because `newton_solve_matrix_free`'s CG
  loop carries a flat vector (the raw JVP has the residual's
  `(n_res, nb_var)` shape).

### Dense Jacobian (`_jacobian_scheme`)
- Collocation is overdetermined (more points than basis functions), so
  forward mode (one tangent per DOF) needs fewer sweeps than reverse mode
  (one per residual).
- Built with `linearize` + `vmap` rather than `jax.jacfwd`: identical
  (verified bit-for-bit), but `linearize` traces the expensive primal pass
  (nested autodiff: the residual already differentiates each basis function
  w.r.t. `x` for `.gradient`/`.laplacian`) once and reuses it, instead of
  retracing it in every one of the `n_dofsl` vmapped tangents. About 5x
  faster to compile on a 1000-center 2D kernel basis (49 s -> 9 s), the gap
  growing with basis size.
- `EllipticCollocationScheme._jacobian_scheme` (2026-10-30) builds the rows
  instead, one reverse pass per collocation point (`lax.map`, chunks of
  `JACOBIAN_CHUNK`), the way `parameter_jacobian` already did for `theta`;
  the forward-mode one above stays the base-class default (MFS, and any
  subclass that assembles its own residual). Why: a row costs about one
  evaluation of the expansion at its point, so the Jacobian is
  `O(n_points * n_dofs)`, while pushing `n_dofs` tangents through a basis
  evaluated by one shared network (`all_values`: the random-feature and deep
  bases) keeps `(n_tangents, n_points, n_dofs)` intermediates. Measured on a
  3D `RandomFeaturePOUBasis` (advection-diffusion, Laplacian rows): 400
  functions and 1500 rows 1.6 s -> 0.66 s, equal to 1.4e-14; 1350 functions
  and 5000 rows killed for memory before, 0.76 s and 0.6 GB after. Tested
  against the forward-mode Jacobian with weights and moment rows, under
  `jit` and `vmap`.

## Method of fundamental solutions (`kernel_mfs.py`)
- `EllipticMFSScheme` differs from `EllipticCollocationScheme` in that the
  Green's-function basis satisfies the interior PDE automatically, so only
  the boundary collocation equations are assembled (no interior or derivative
  assembly).
- Both schemes derive from `CollocationScheme` (2026-10-04): evaluation,
  moment conditions, Jacobian, JVP and `solve` were written twice. MFS thereby
  gained the `linearize` Jacobian (it used `jax.jacobian`, reverse mode),
  `solver=`, the adjoint modes and numpy boundary points (it kept them as
  `jnp`, unlike the elliptic scheme, see above). `solve` hands
  `newton_solve` the class's static functions, not closures rebuilt at every
  call (a fresh closure is a new `custom_vjp` nondiff argument).
- `solve_least_squares` is now `solve(solver=LinearLeastSquares(),
  matrix_regularization=reg)`. It used to build the boundary matrix from the
  kernel directly and filter its SVD; same minimiser (tested against that
  oracle), and identical errors on `examples/devel_jax/kernel/test_MFS.py`
  (3.4e-9 at radius 1.5). 14 ms per solve instead of 5 (eager, the residual
  machinery instead of a bare kernel matrix).
- The right-hand side is reshaped to the left-hand side's shape: a datum
  returning `(1, nb_var)` per point (as in `test_MFS.py`) broadcast the
  residual to `(n, n, nb_var)`. The old `solve_least_squares` hid it by
  flattening; the Newton path of both schemes was wrong on such data.

## Newton solver (`collocation_solve.py`)

### Square, rectangular and regularized steps
- Unlike the DG Newton solve (`Galerkin.solve`), collocation schemes (kernel,
  RBF, MFS) typically produce a rectangular residual system (more collocation
  equations than coefficients). Each step is solved in the least-squares sense
  when the system is not square, and the converged solution is differentiated
  w.r.t. the scheme parameters through the implicit function theorem (the
  adjoint also uses least squares).
- A square system (as many basis functions as collocation points, e.g. plain
  RBF interpolation) is solved exactly by `square_solver`: `"lu"` (default,
  `jnp.linalg.solve`), `"qr"` or `"cholesky"` (if the Jacobian is SPD, e.g. a
  symmetric kernel interpolation matrix). It is the same registry as ENG's
  `gram_solver` (`GRAM_SOLVERS` in `nonlinear_approximation/optimizers`),
  reused rather than duplicated. Ignored for rectangular steps and whenever
  `matrix_regularization > 0`.
- `matrix_regularization` (Tikhonov): the step minimises
  `||J delta + f_k||^2 + reg ||dofsl_k + delta||^2`, by appending
  `sqrt(reg) I` rows to the Jacobian (and the matching rows to the RHS), the
  standard augmented-system trick, preferable to forming the normal
  equations. Useful when the basis is near ill-conditioned (random-feature or
  neural bases, `basis/random_network_basis`, without well-separated centers).
  `0.0` (default) is exactly the previous behaviour. Applied in the adjoint
  too, so forward and backward stay consistent.
- The augmented system is solved by a reduced QR: it keeps the conditioning
  `kappa` (the normal equations' `kappa^2` visibly degraded ill-conditioned
  random-feature bases) and is substantially cheaper than the SVD that
  `jnp.linalg.lstsq` uses.

### Two strategies: `LinearLeastSquares` and `GaussNewton` (2026-10-04)
- Chosen by `solver=` as in `Galerkin.solve` (`LinearSolve` vs
  `NewtonSolver`); the physical model does not declare its linearity, the
  user does. Default stays `GaussNewton` (the old `max_iter`/`tol`/
  `square_solver` kwargs build it). Passing both `solver` and those kwargs
  raises, as in Galerkin.
- Why: measured on a 400-center `GaussianKernelLocal` (2400 residuals,
  float64), solve + gradient = 89 ms, of which the Jacobian is only 5 ms;
  `max_iter` 1, 2 or 3 cost the same because XLA hoists J and its SVD out of
  the `while_loop` (the residual is affine). The real cost was the SVD done
  twice: `lstsq(J)` forward and `lstsq(J^T)` backward on the same matrix.
  `LinearLeastSquares` factorises once and stashes the factors in the
  `custom_vjp` residuals: 89 -> 49 ms.
- Unregularized: truncated SVD with exactly `jnp.linalg.lstsq`'s cut
  (`eps * max(m, n)`), so it equals one Gauss-Newton step to rounding
  (tested). Also used for a square system, where `GaussNewton` uses LU: a
  square kernel system is often near singular, the SVD is the safe default.
- Regularized: the same augmented QR as Gauss-Newton, solved once, `(J, R)`
  kept for the adjoint; bit-identical to one Gauss-Newton step. The SVD with
  filter factors was tried first: 49 ms vs 41 ms for the QR.
- QR for the unregularized rectangular case was not taken: 14 ms vs 39 ms,
  but `cond(J)` reaches 1.9e18 in `laplacian_2d_square_learn_variance`
  (coefficients ~1e6, Newton never converges) and only the SVD truncation
  holds that system.

### Stopping test
- The test is on the Newton step, not on `||F||` as in the Galerkin solver:
  `u*` minimises `||F||` rather than annihilating it, so for a rectangular or
  ridge-regularized system the residual never reaches `tol`. The step
  vanishing says the least-squares problem has settled, in the square case
  too. The report's `residual` field is therefore the norm of the last step.
- `_newton_solve_raw` is undecorated: it is shared by the `custom_vjp`
  primitive (exact or Gauss-Newton adjoint) and the `danskin` path, which
  calls it directly with no `custom_vjp` registration at all.

### Adjoint (`_newton_solve_bwd`)
- `u*(theta)` minimises `||F(theta, u)||^2` with `F` affine in `u` (a
  collocation residual is linear in the coefficients for fixed basis
  parameters). Unlike a root problem, `F(theta, u*) != 0` in general, so the
  classic `du*/dtheta = -(dF/du)^-1 dF/dtheta` is only the Gauss-Newton
  approximation, missing a curvature term proportional to `r* = -F(theta, u*)`.
- Differentiating the normal equation `J^T F = 0` instead gives, with
  `A = J^T J (+ reg I)` and `mu = A^-1 g`:
  `Term1 = VJP[theta -> F(theta, u*)](-J mu)` (Gauss-Newton) and
  `Term2 = VJP[theta -> J(theta, u*) mu](r*)` (the missing term; until
  2026-10-31 the code took `VJP[theta -> F(theta, mu)](r*)`, which for an
  affine `F` is Term2 plus `(d_theta F(theta, 0))^T r*`: right only when the
  data `f`, `g` do not depend on `theta`. `J(theta, u*) mu` is now a JVP of
  `u -> F(theta, u)` along `mu`; test `test_collocation_exact_adjoint.py`,
  against finite differences with a theta-dependent right-hand side, where
  the former term was off by 1 %). Term2 vanishes
  exactly when the fit is exact (`r* = 0`), which is why Gauss-Newton alone was
  fine for well-fit bases but silently wrong (gradients off by an
  unpredictable factor, not just noisy) for underparametrized ones, verified
  against finite differences.
- `r* = 0` only for an unregularized square solve. Ridge regularization
  trades a nonzero residual for smaller coefficients even when the system is
  nominally square, so Term2 is generally nonzero when
  `matrix_regularization > 0`. This used to be missed (Term2 skipped for any
  square step), and forward/backward disagreeing on the ridge weight also
  corrupted Term1.
- Regularized: `J^T J + reg I` is well-conditioned by construction, so `mu` is
  computed directly from the QR of `[J; sqrt(reg) I]` (never forming
  `J^T J + reg I`) and reused for both terms.
- Unregularized: Term1 needs only `J mu = J (J^T J)^-1 g`, the min-norm
  solution of `J^T x = -g`, solved by `lstsq` (cost `~cond(J)`) for a
  rectangular step or by `square_solver` for a square one. It must not go
  through `mu = (J^T J)^-1 g` (`~cond(J)^2`): on a trained RBF basis with
  `cond(J) ~ 5e10`, that blew past float64 (`cond(J^T J) ~ 3e17`) and
  reintroduced the ENG divergence a sign/Term-2 fix alone did not have.
- Unregularized rectangular Term2: `mu` is inherently `cond(J)^2`
  ill-conditioned, so it uses a truncated-SVD pseudoinverse
  (`(J^T J)^-1 = V S^-2 V^T`, only `V` and `S` needed), zeroing singular
  directions below `sqrt(eps)` relative to the largest. `jnp.linalg.lstsq`'s
  default `eps * max(m, n)` targets the singly-inverted case and is far too
  permissive here: on the same RBF basis it truncated nothing, the smallest
  singular values being `~1/cond(J) >> eps max(m, n)`.

### `gauss_newton_adjoint` (default True)
- Drops Term2: the cheaper Gauss-Newton gradient, identical to the exact one
  when the fit is exact, a good direction for first-order optimizers
  otherwise. Default because the exact term needs `mu = (J^T J)^-1 g`, which
  for a strongly ill-conditioned basis (RBF centers with heavy overlap,
  verified `cond(J) ~ 5e10`) is ill-conditioned as `cond(J)^2` whatever the
  algorithm; even the truncated-SVD `mu` was not gentle enough to keep ENG
  stable on such a basis, while Gauss-Newton alone reproduces it exactly.
- Set `False` for the exact gradient, e.g. a compact well-conditioned basis
  (a small MLP) with a first-order optimizer (Adam, SS-Broyden), where the
  curvature term is accurate and affordable (verified against finite
  differences). The exact term can make ENG's Gram inversion ill-behaved on
  strongly underparametrized bases.

### `danskin=True`
- Skips the implicit adjoint (`gauss_newton_adjoint` ignored) and returns
  `stop_gradient(dofsl_sol)`: no linear solve in the backward pass. Valid by
  the Danskin/envelope theorem only when the downstream loss is exactly the
  objective this call minimises, `||assembly_fn(theta, dofsl)||^2`, with the
  same weights and the same collocation points (this solve's fixed points, not
  a resampled set), at the converged `dofsl`. Then the `d(dofsl*)/dtheta` term
  vanishes because the normal equation `J^T F = 0` is exactly the stationarity
  condition, whether or not the fit is exact.
- With `matrix_regularization > 0` the converged `dofsl` satisfies
  `J^T F + reg dofsl* = 0`, so the downstream loss must include the same ridge
  term; a bare `||assembly_fn||^2` is then wrong (verified: ~45 % off on a
  small case with `matrix_regularization=1e-7`, against machine-precision
  agreement with the exact adjoint and finite differences at `0`). A mismatch
  returns a silently wrong gradient; there is no runtime check.

### Matrix-free Newton (`newton_solve_matrix_free`)
- Handles the square case (exact RBF/kernel interpolation, an MFS system with
  matched counts) and the rectangular one most collocation problems are.
- The linear solve is delegated to `solvers.krylov.linear_solve`, the same
  dispatcher the Galerkin matrix-free solve uses (no second
  CG/GMRES/BiCGStab/CGLS implementation). `"lax"`, `"jax"`, `"gmres"`,
  `"bicgstab"` need a square step; a rectangular one needs `"cgls"`. Plain CG
  (`"lax"`) needs a symmetric Jacobian (a symmetric kernel Gram matrix with
  points == centers and no derivative term); a Laplacian collocation
  Jacobian is generally not symmetric, so `"gmres"` or `"bicgstab"`.
- A rectangular system with any other solver than `"cgls"` raises a
  `ValueError` at trace time (shapes are static; 2026-11-30): CG used to
  return a wrong result silently. Raise rather than auto-switch: `"cgls"`
  squares the condition number, the caller decides.
- `jax.vjp` gives `f_k` and the pullback in one trace; the pullback costs
  only when called (`"cgls"`), so square solvers waste nothing.

## Time-discrete collocation (`time_discrete_collocation_scheme.py`)

### Design
- Turns a spatial interior residual `A(u)` (the one handed to
  `EllipticCollocationScheme` for a stationary problem, e.g.
  `LaplacianResidual`) into a solve of `du/dt + A(u) = f(t)` with any explicit
  or diagonally implicit `ButcherTableau`. IMEX tableaux are rejected, as in
  `TimeDiscreteFEscheme`: mixing an explicit and an implicit part is a
  different scheme.
- Shares the RK stage bookkeeping, the `lax.scan` outer loop and the "known
  field" trick for referencing an already-solved stage with the Galerkin
  schemes, through `AbstractTimeDiscreteLinearSolver` (`step`/`solve`). It
  shares nothing about how a stage is solved: collocation is strong-form and
  test-function-free, so a stage residual is written directly
  (`u_i + a_ii dt A(u_i)`) instead of being composed from
  `bilinear_form`/`linear_form`. That difference is the `_stage_data` /
  `_solve_stage` hooks.
- An orchestrator, not a new collocation scheme: every stage is a stationary
  collocation problem, solved by handing a synthesized `AbstractPhysicalModel`
  to the unmodified `EllipticCollocationScheme` and its Newton solver. No new
  assembly, Jacobian or JVP code. The caller's basis and collocation points
  are reused for every stage and step; only the coefficients change.
- `_CollocationModel`: the elliptic PDE classes (`LaplacianDirichletND`, ...)
  each hardcode one operator; an RK stage and the initial-condition fit need
  only their shape (one interior residual, one Dirichlet residual per boundary
  group sharing a single value function), so it is built generically,
  mirroring `LaplacianDirichletND` (normals added automatically). The
  Dirichlet datum is required whenever the scheme has boundary points,
  because `EllipticCollocationScheme` unconditionally reads
  `physical_residuals["boundary"]`.
- `initialize`: there is no `CollocationVariables.project` (unlike
  `VariablesFE.project`); fitting `u0` onto kernel coefficients is itself a
  linear, one-Newton-step collocation solve of `u - u0 = 0` at interior and
  boundary points (`_IdentityInteriorResidual`, same role as the `IdResidual`
  in `abstract_physical_model`'s doctest).
- `_as_collocation_param_function` mirrors
  `EllipticCollocationScheme.local_variables` (same `dims`/`f_type`), so a
  known field wraps the same way as the scheme's own trial variable.
- `weights` is forwarded to every stage and to `initialize`. A `0.0` boundary
  entry drops that component from the boundary block (no residual, no
  Jacobian there): the way to impose Dirichlet on some components of a
  coupled state, e.g. `{"interior": [1.0, 1.0, 1.0], "boundary": [1.0, 0.0,
  0.0]}`. The interior residual is evaluated at every collocation point,
  boundary included, and determines the other components there.

### The stage equation (`_RKStageResidual`)
- Each stage is the stationary strong-form problem
  `U_i + a_ii dt A(U_i) = u_n + a_ii dt f(t_i) - dt sum_j w_j (A(U_j) - f(t_j))`,
  the sum over known stage values (`U_0 = u_n` included). It is
  `_RKStageWeakForm`'s recurrence (FEM) minus the test function: no
  `mass(u, v)`, the mass term is `U_i`, and `A(U_j)` needs no bilinear/linear
  split since `construct_residual` on the fixed `U_j` gives the whole term.
- Only `U_i` is unknown; every `U_j` is an already-solved coefficient array,
  entering as a known field (`_known_field`, wrapping
  `CollocationVariables._classical_evaluate_vmap_pure`).
- The split is unusual: `construct_residual` carries `U_i`, `u_n` and every
  `A(U_j)` (everything depending on a trainable coefficient array), `f_rhs`
  only the static sources `f(t_i)`, `f(t_j)`. `f_rhs` goes through
  `AbstractFunctionalField`'s `lax.switch` dispatch, whose branch registry is
  a plain Python list outside any pytree: a bound method closing over a
  per-instance `jnp.ndarray` registered there is captured by reference, not
  re-read from the current `scheme_pytree`. Everything in `construct_residual`
  reads `self` fresh through the explicit `scheme_pytree` argument, which lets
  a caller (e.g. a `Projector`) differentiate a trajectory of `solve` calls
  w.r.t. the basis network. Otherwise `jax.grad` raises
  `CustomVJPException` ("differentiation of a custom_vjp function with
  respect to a closed-over value") the first time a stage's `f_rhs` is traced
  under an outer `jax.grad`.

### Validation and the boundary-cache bug
- Validated on the 1D heat equation against the exact solution
  (`examples/examples_jax/kernel/1d_heat_equation.py`): explicit/implicit
  Euler and Pareschi-Russo reproduce their temporal orders (~1, ~1, ~2), and
  refining the collocation points shrinks the spatial error.
- This surfaced a bug: `_CollocationModel` rebuilds a fresh physical model at
  every RK stage, so a domain with no boundary registered answered
  `main_domain.get_all_boundaries()` through `VolumetricDomain.full_bc_domain`
  every time, including inside `solve`'s `lax.scan` trace, where
  `Segment1D.full_bc_domain`'s `.item()` on a slice of `domain.bounds` raised
  `ConcretizationTypeError` (any JAX op run while a trace is active is lifted
  into it, even on a concrete closed-over array; confirmed by a two-line
  repro: a bare `lax.scan` calling `domain.get_all_boundaries()`).
- Fixed at the source in `VolumetricDomain._get_all_bc_domains`, which now
  caches `full_bc_domain()` into `list_bc_domains` on the first call (what
  `add_bc_domain` by hand achieves, and what `set_mapping`/`del_mapping`
  already assumed). The first call is triggered eagerly from `__init__`
  (always outside a trace; `initialize()` would prime it too, but `solve()`
  does not require it), so every later call inside `lax.scan` takes the
  cached branch.
- `collocation_points` / `bc_collocation_points` are stored as numpy, like
  `EllipticCollocationScheme` does. Necessary since this scheme is itself a
  pytree: as `jnp.ndarray` they would auto-classify as dynamic children
  (`ScimbaPytree._is_dynamic_value`), and the `EllipticCollocationScheme`
  built inside `_solve_stage`/`initialize` would receive a traced array where
  its `np.asarray(...)` needs a concrete one (`TracerArrayConversionError`).

## Reasons moved from docstrings (2026-11-18)

### collocation_elliptic.py: EllipticCollocationScheme.parameter_jacobian
- Each row of `_residual` is the equation at one point, so its
  theta-gradient is a reverse pass at that point alone, mapped over the
  points (`chunk` at a time). This replaces a pass over every point per
  parameter or per DOF. The moment rows are few, so they are differentiated
  whole.

### collocation_elliptic.py: EllipticCollocationScheme._jacobian_scheme
- Cost, in the docstring's terms: the per-point Jacobian is
  `O(n_points * n_dofs)`; the generic forward-mode one pushes `n_dofs`
  tangents through every point, intermediates (a basis evaluated once per
  tangent) of `O(n_points * n_dofs^2)` in time and memory. Measurements in
  "Dense Jacobian" above.

## Reasons moved from private docstrings (2026-11-18)

Moved when the docstrings of private functions became one line (architecture
audit, batch 4); the code did not change.

### collocation_elliptic.py: `EllipticCollocationScheme._jacobian_scheme`
- A subclass assembling its own residual keeps the forward-mode Jacobian
  of :class:`CollocationScheme`.

### collocation_solve.py: `_curvature_term`
- ``r* = -F(theta, u*)``. ``J(theta, u*) mu`` is the JVP of ``u -> F(theta,
  u)`` at ``u*`` along ``mu``, differentiated in ``theta`` only through the
  operator.

### collocation_solve.py: `_linear_solve_raw`
- ``factors`` is ``(u, s_inv, vt)`` (truncated SVD, as ``lstsq``) or, with a
  ridge term, ``(j, r)`` (QR of ``[J; sqrt(reg) I]``).

## One boundary point set per label (2026-11-21)
- `EllipticCollocationScheme` took one residual `"boundary"` and one array of
  points: a mixed problem (a clamped side, loaded sides, free sides) could
  not be posed. `bc_collocation_points` / `bc_normals` may now be
  `{label: array}`, one set per boundary residual of the model; an array is
  still the residual `"boundary"`, bit for bit (test
  `test_linear_elasticity_strong_form.py`). The labels are the domain's
  boundary groups (`set_boundaries_dict`), the weights are keyed by them.
  `_residual` and the per-point Jacobian walk the same `_boundary_sets`, so
  the row order agrees. Dicts of numpy arrays go to the `aux_data`, compared
  by value like the single array.
- All the blocks are concatenated along the points: every residual must
  have the same number of components (`nb_var`).

## Linear elasticity collocation: kernel width and RFM patch covering (2026-11-21)
- `GaussNewton` and `LinearLeastSquares` give the same result on the
  cantilever (1.76e-2, same dofs): on a non-square system the Gauss-Newton
  step is `lstsq` (SVD), not the normal equations. A first version of this
  note blamed the normal equations; a direct comparison refuted it.
- What returned `u ~ 0` was the kernel width: with 1600 Gaussian kernels
  `sigma <= 0.2` gives an error of 1.0, `0.4` 5 %, `0.8` 2 %, `1.2` 1.4 %.
- Random-feature POU basis: its windows sum to one only where patches
  overlap; a domain face in the transition zone (`0.75 < |t| < 1.25`) of a
  patch without neighbour sees `psi = 1/2` and a C1 kink. Patches centred in
  their cell fit a constant to 2e-3 and the cantilever collocation returns
  zero; centres on `0, h, ..., L` (`r = h/2`) and, across, `r = (D/2)/0.75`
  fit a constant to 1e-12 and the cantilever to 8e-8 (example
  `kernel/linear_elasticity_cantilever_random_features.py`).
- Global random features (`RandomFeaturesBasis`, no POU) do better on the
  same beam: 1000 features, bandwidth `s = 2`, 4.9e-10 (the POU 7.9e-8).
  Nothing to lay out on the geometry, the centres are interior points:
  the route for domains where a partition of unity is hard to build
  (`kernel/linear_elasticity_cantilever_random_features_global.py`).
