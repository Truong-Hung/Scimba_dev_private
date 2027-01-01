# ROM API in scimba: plan (for review, no code yet)

Status: proposal of 2026-10-28, validated; phase A done, B1 and B2 done 2026-10-29, LinearROM examples done 2026-10-29, hyper-reduction as an input of the method (None / OperatorEIM / EmpiricalQuadrature) and online/offline performance done 2026-10-29 (section 4); B3 (NonlinearROM with ECSW and residual DEIM, learned H1/H2, tol + r_max) done 2026-11-01 on branch feat/nonlinear-rom; PAUSE 2 (user review of the reduced-model classes).
Sources: the working note "Construction automatique de modeles reduits a partir
d'une forme faible JAX et d'un solveur FEM/DG" (2026-10-27, written without
scimba in mind) and the user's nine requirements (section 1). The note's
contents are kept (cases 1 to 5, EIM/DEIM, ECSW, learned hyper-reduction,
closure, consistency tests); the API is re-designed on scimba's existing
machinery.

Placement: `src/scimba_jax/rom/` (generic, double backend through the scimba
hat). Nothing tokamak-specific. The current `rom/pod.py` and `rom/prom.py`
(POD with a diagonal W, a dense full-Jacobian reduced solve) are superseded;
see question Q5.

## 1. The user's requirements

1. A general reduced-basis construction class with sub-cases (POD, greedy, ...):
   given snapshots (and optionally FOM residuals for a greedy estimator) it
   builds the basis. It is a pytree: new snapshot VALUES of the same size do
   not recompile. Basis construction is vmappable (several reductions at once,
   local ROMs).
2. Reduced solutions can be reconstructed anywhere: the reduced DOFs are put
   back in the FE/DG space the snapshots came from.
3. Classes that build the hyper-reduced ROM and solve it, of the same kind as
   the DG/FEM schemes (approximation classes).
4. Automatic detection: does mu enter the source or the operator, is the PDE
   linear or not; the treatment follows.
5. Learned hyper-reduction, the note's two cases (H1 learned EIM coefficients,
   H2 learned reduced quadrature), the learned object being a network or a
   trainable model.
6. No recompilation when hyper-reduction quadrature weights (or other values)
   change.
7. Offline operator precomputation and online inference vectorisable (vmap over
   parameters), as for parametric weak forms in PINN/FEM.
8. Projection options: Galerkin and least-squares Petrov-Galerkin (LSPG).
9. The closure case in its own class; likewise a network that predicts the
   reduced quantities (see Q4).
Pauses requested: after the reduced-basis classes (phase A), and after the
reduced-model classes (phase B).

## 2. What scimba already provides (survey of 2026-10-28)

- Parametric problems: a parameter is a leaf of the weak form (a `jnp` leaf, or
  `dynamic()`, so that a batch does not recompile; repo CLAUDE.md batch rule).
  Batched FOM solves: `Galerkin.solve_pure_batch(build, shared, items, ...)`
  (galerkin.py, one pullback through `shared`) and the vmappable `solve_pure`.
  `GalerkinSolverOperator` (neural_operator/physic_no/solver_based) is the
  existing encoder / propagator / decoder template.
- Pointwise structure B^T D B: FEM fast assembly computes the flux N and its
  tangent D at every quadrature point (`_point_flux`, `_point_tangents`,
  `_over_points`), and contracts a GIVEN D into element blocks (`_pair_blocks`,
  private) ; sum factorisation stores D at points (`SumFactorisedOperator`,
  constructible from given tangents). DG: cell and face residual paths,
  `element_matrices_and_residual` with face couplings. This is the note's
  `assemble_matrix(K_field)`: in scimba the "coefficient field at quadrature
  points" is D.
- Element matrices, block operators, COO export, `factorise`, `parameter_jacobian`
  (dF/dtheta at fixed DOFs), mass tools (`variables/mass.py`).
- Nonlinear solves with implicit differentiation: `solve_with_implicit_diff`
  with `NewtonSolver`, `LinearSolve`, `LevenbergMarquardt`...; `GalerkinStage`
  (time-discrete) is a ready template of a small pytree scheme with
  assembly / jacobian / solve.
- Probes: `_perturbed` (perturb model leaves), zero patterns, `_probe_form`,
  `_structurally_constant`, `record_known_fields`.
- Missing: a public "assemble from a given D field" entry (FEM and DG, cells and
  faces); an affine decomposition in the parameter; a linear-in-u detector; a
  mu-enters-operator-or-source detector; restriction of a scheme to a subset of
  cells/faces (sampled mesh).

## 3. Architecture

### 3.1 Reduced bases (phase A, requirement 1, 2)
`rom/basis.py`
- `ReducedBasis(ScimbaPytree)`: `modes` (N x r, child), `singular_values`,
  `inner_product` (see below), `space` (the FE/DG variables the DOFs belong to,
  static ref); methods `coefficients(u)` (M-orthogonal projection Phi^T M u),
  `reconstruct(a)` (Phi a), `projection_error(u)`, `truncate(r)`.
- `InnerProduct`: identity, diagonal, or an operator (matvec + solve) built from
  the space: consistent mass (L2, default), lumped mass, an energy/H1 operator
  from a scheme's element matrices (`variables/mass.py`, block operators); it
  replaces the 1D-only `lumped_mass_1d`.
- `AbstractBasisBuilder(ScimbaPytree)` with `build(snapshots, *, residuals=None,
  estimator=None) -> ReducedBasis`; the target size `r` (or `r_max`) is static
  (shapes), everything else (snapshots, weights, tolerances) is a child: same
  sizes, new values, no recompilation; `build` is pure, so `vmap(builder.build)`
  over a batch of snapshot sets gives local ROMs at once.
  Sub-classes:
  - `POD`: SVD of M^{1/2} S, or the method of snapshots (eigen-decomposition of
    the Gram matrix S^T M S, N >> Ns) chosen by size; weighted snapshots;
    truncation helpers by energy (eager, returns an int r).
  - `StrongGreedy`: greedy over the snapshot set by projection error.
  - `WeakGreedy`: greedy driven by an estimator: FOM residuals given, or a
    callable residual-norm estimator (dual norm with the inner product); the
    candidate set is fixed-size.
  - `PODGreedy` (unsteady, later).
  - `CollateralBasis` (EIM/DEIM): POD of coefficient snapshots plus greedy magic
    indices P and B = Xi[P, :] (with its LU), used by phase B; same base class.
- Reconstruction anywhere (requirement 2): `ReducedField(basis, a)` puts Phi a
  into the snapshot space (VariablesFE / VariablesDG, vector fields included)
  and evaluates it at any points, gradients included, vectorised over a and
  over points (the variables' own evaluate paths).
- Snapshot generation helper: `snapshots(problem, mus)` through
  `solve_pure_batch` (vmapped FOM solves), plus the FOM residuals when asked.
Tests: POD of an exactly rank-k set recovers it; M-orthonormality; strong/weak
greedy pick the expected snapshots on a synthetic set; vmap over 3 snapshot sets
equals 3 separate builds; changing snapshot values does not recompile (compile
count); reconstruction equals the FOM field for r = N (V = I limit).
PAUSE 1.

### 3.2 Parametric problem and structure detection (phase B, requirement 4)
`rom/problem.py`, `rom/detect.py`
- `ParametricProblem`: `build(mu) -> scheme` (FEM or DG, any `Galerkin`), the
  parameter as a pytree leaf; `solve(mu)`, `solve_batch(mus)` (vmapped FOM);
  `pointwise(mu)` returning the tangent D and flux N(0) at all quadrature points
  (cells, interior faces, boundary faces), vmappable in mu.
- `detect(problem, mus)`: by probes on random jets, states and parameters,
  with exact follow-up checks:
  - linear in u: D does not depend on the jets (u, grad u, traces), on draws;
  - mu enters the operator: D depends on mu; the source: N(0) depends on mu;
    constant entries of D split into a non-parametric A_0;
  - polynomial degree in u (2, 3) for the tensor option (case 3a);
  - sparsity of D (kept entries, as `_probe_form`).
  Every decision is then verified (note's tests 1-3: U^T K V = g, assembled
  operator from D equals the scheme's operator, affine reconstruction to
  machine precision when the EIM spectrum drops); a wrong guess is loud.
- Public assembly from a given field (the note's key API):
  `assemble_from_tangents(scheme, D)` and `assemble_from_flux(scheme, N)` for FEM
  and DG, cells and faces, built on `_pair_blocks` / `_rows` /
  `SumFactorisedOperator` and the DG face paths; they return block operators
  (matvec on many vectors at once).

### 3.3 Reduced models (phase B, requirements 3, 5, 6, 7, 8)
`rom/offline.py`, `rom/hyper.py`, `rom/scheme.py`, `rom/learned.py`
- Offline, all vmapped:
  - Case 1/2 (linear, affine or not): kappa(mu) = D at points over the training
    mus (no FOM solve), collateral basis (Xi, P, B) per entity kind (cells,
    interior faces, boundary), A_q^r = Phi^T A(xi_q) Phi and b_q^r likewise,
    computed by applying the block operator of xi_q to the r columns of Phi
    (vmap over q); exact affine detected by the spectrum.
  - Case 3b (nonlinear general): element hyper-reduction (ECSW / EQP): a sampled
    mesh E (cells, plus faces for DG) with weights w_e; NNLS weights when no
    learned hyper-reduction is given.
  - Case 3a (polynomial degree <= 3): reduced tensors, later as an optimisation.
- `SampledScheme`: restriction of a FEM/DG scheme to a fixed-size subset of
  cells/faces (gathered connectivity, geometry, quadrature, DOF closure, DG face
  neighbours); the residual restricted to E, weighted by w_e. Generic, lives
  next to the schemes (new, small).
- `ReducedScheme` (the ROM, a ScimbaPytree, same family as the schemes): fields
  basis, offline data, hyper-reduction (E static, weights children), projection;
  API parallel to a Galerkin scheme: `solve(mu, a0=None)`, `solve_pure`,
  `solve_batch(mus)` (vmap), `variables` (a ReducedField), `evaluate(x)`,
  `residual(a, mu)`, `jacobian(a, mu)`. Solved by `solve_with_implicit_diff`
  (LinearSolve for linear, NewtonSolver / LevenbergMarquardt otherwise):
  differentiable in mu and in every child (basis, weights, networks), online
  cost independent of N.
  Sub-classes by treatment, chosen by `build_rom(problem, basis, ...)` from
  `detect`: `LinearROM` (case 1/2), `HyperReducedROM` (case 3b/4), later
  `TensorROM` (3a).
- Projection (requirement 8): `projection="galerkin"` (test space Phi) or
  `"lspg"` (minimise ||R(Phi a)||_M^-1 or ||.||_2: Gauss-Newton, reduced normal
  equations J^T R; with hyper-reduction, on the sampled residual).
- Learned hyper-reduction (requirement 5), interfaces taking any scimba trainable
  model (`trainable(True)` leaves; a network, a kernel model, a field):
  - H1 `LearnedCoefficients`: theta(mu) replaces B^-1 kappa(mu)[P]; the A_q^r are
    given or computed by case 1.
  - H2 `LearnedQuadrature`: fixed E, weights w_e(mu) or w_e(a, mu) >= 0 (softplus);
    the sampled scheme and Phi_e as above.
  Training is out of scope, but the ROM is a pytree whose trainable leaves are
  exactly the declared ones, so scimba's optimisers can train it later.
- No recompilation (requirement 6): E, P, r are static (shapes); weights,
  coefficients, bases, networks are children: changing their values, or the
  parameter, reuses the compiled program (tested by compile counts).
Tests (note's section 10): extraction and assembly from D; affine exact; r = N
reproduces the FOM; hyper-reduction residual error on test (a, mu); jacfwd vs
finite differences; ROM vs FOM error curve in (r, Q, |E|) on FEM and DG
problems: a parametric diffusion-reaction (case 1/2), a DG advection-diffusion
with parametric velocity (faces, case 1 with separate face EIM), a nonlinear
reaction or a p-Laplacian (case 3b), learned H1/H2 with a given (untrained,
then fitted) small network; vmap over mus equals a loop; no recompilation.
PAUSE 2.

### 3.4 Closure and network ROMs (phase C, requirement 9)
`rom/closure.py`, `rom/network.py`
- `ClosureROM`: u = Phi a + W g_theta(a, mu) (W: the next POD modes, from the
  same builder), projection on V or on the tangent space (the note's 7.2),
  exact offline blocks A^{XY}_q, b^X_q in the linear affine case, sampled
  Phi_e, W_e in the nonlinear case; residual-correction variant
  (kind="residual"). Newton with implicit differentiation as above.
- Network ROM (Q4): a trainable model predicting the reduced coefficients a(mu)
  (non-intrusive), optionally also the closure coefficients, decoded through
  the same ReducedField; usable alone or as the initial guess of a ReducedScheme.
Tests: closure with g = 0 gives back case 1/3; projection error of Phi(a*) vs
V V^T u; Galerkin vs tangent projection; network ROM decodes like the basis.

## 4. Order and pauses
- [x] A1 InnerProduct, ReducedBasis, POD, ReducedField, snapshot helper.
- [x] A2 StrongGreedy, WeakGreedy (residual estimator), CollateralBasis (DEIM).
  Done 2026-10-28 (stationary problems, JAX only): `src/scimba_jax/rom/`
  (`inner_product.py`, `basis.py`, `field.py`, `snapshots.py`,
  `reduced_solve.py`), design in `rom/NOTES.md`, tests in
  `tests/test_jax/rom/test_reduced_basis.py`. `PODGreedy` (unsteady) deferred.
- [x] A3 Structure-following bases (user rule, 2026-10-28): the reduced basis
  mirrors the full space (`rom/structure.py`). Scalar space: one `Phi`.
  "vec" space (k variables on one scalar basis): ONE scalar basis shared by
  the components, `u_c = Phi a_c`, built from all components pooled.
  Vector-element space (RT/Nedelec): vector-valued modes on the field DOFs in
  the space's vector mass. Multi-space: `Phi = diag(Phi_1, Phi_2, ...)`
  (`StructuredReducedBasis`), each block of its space's kind with its own r
  (or tol) and inner product. Overrides: `structure="monolithic"` (vec space
  or all spaces), per-block r / tol / inner product. Builders per block; the
  greedy selection stays global (all blocks grow on the same picks).
  `snapshots()` accepts multi-space and vector-element schemes (lifting per
  space). Realistic cases (thermal block, elasticity shared vs monolithic,
  Nedelec, Stokes two spaces, DG advection-diffusion) in
  `tests/test_jax/rom/test_structured_basis.py`; numbers in `rom/NOTES.md`.
  Phase B needs from it: per-block offline operators `Phi_i^T A_ij Phi_j`
  (the block operators of the multi-space schemes), supremizer enrichment of
  the velocity block for saddle problems (inf-sup of the reduced pair), and a
  per-block hyper-reduction.
- PAUSE 1 (user review of the basis classes).
- [x] B1 ParametricProblem, pointwise D/N extraction, assemble_from_tangents (FEM,
  then DG faces), detect + verifications.
  Done 2026-10-29: `rom/problem.py`, `rom/detect.py`, the generic
  `linear_approximation/galerkin/pointwise.py` (cells, FEM boundary faces,
  DG interior and boundary faces; boundary-face jet programs added; vector
  elements, post-processed spaces, non-scalar DG faces, nonlocal terms and
  other scheme subclasses refused).
- [x] B2 LinearROM (cases 1/2), Galerkin and LSPG, vmapped offline/online.
  Done 2026-10-29: `rom/linear.py` (`LinearROM`), operator interpolation per
  entity kind in `rom/hyperreduction/operator_eim.py`, supremizers and the
  reduced inf-sup constant in `rom/supremizer.py`; tests in
  `tests/test_jax/rom/test_reduced_models.py`; maths in
  `rom/doc_math/04_reduced_models.html`; numbers in `rom/NOTES.md`.
- [x] B2' Validation examples of `LinearROM` (renamed from `AffineROM`,
  user decision 2026-10-29; `rom/linear.py`): `examples/examples_jax/rom/`
  (thermal block, elasticity, Stokes with supremizers, DG Galerkin/LSPG,
  operator EIM, 1D devel example moved), numbers in `rom/NOTES.md`. They
  found three bugs, fixed with tests (boundary-condition key order in the
  pointwise groups, zero modes, held-out detection).
- [~] B3 SampledScheme, HyperReducedROM with given E and weights (case 3b / H2),
  NNLS weights, learned H1/H2 interfaces.
  Done 2026-10-29 for the linear model (user decision: the hyper-reduction
  is an INPUT of the method): `LinearROM.build(..., hyper_reduction=None |
  OperatorEIM(m, tol) | EmpiricalQuadrature(n_entities, tol))`, one
  interface (`rom/hyperreduction/base.py`: `fit(TrainingData)` offline,
  `galerkin(problem, mu, a)` online) for the future NonlinearROM; ECSW with
  a traceable NNLS (`utils/nnls.py`); the sampled lifting (the closure of
  the sampled entities, `pointwise.SamplePlan`) in place of a SampledScheme:
  the online program holds no array of size N; learned H1/H2 as override
  points (`OperatorEIM.coefficients`, `EmpiricalQuadrature.entity_weights`),
  no training. Remaining: NonlinearROM (fits on state-dependent data, read
  at the closure state), DEIM in the residual.
- [x] B3' NonlinearROM (2026-11-01, branch feat/nonlinear-rom): `rom/
  nonlinear.py` (`NonlinearROM.build(problem, basis, mus, snapshots=,
  hyper_reduction=EmpiricalQuadrature(...) | ResidualDEIM(m, method=
  "deim" | "qdeim"), projection="galerkin" | "lspg", norm=, n_iterates=,
  solver=)`), Newton on the sampled entities only (closure state, no
  array of size N online), training states = projected snapshots + the
  unreduced Newton iterates, LSPG by Gauss-Newton with the exact adjoint
  (`ReducedGaussNewton`); learned H1 (`LearnedCoefficients`) and H2
  (`LearnedQuadrature`) with `natural_gradient_fit` (Gauss-Newton / ENG on
  the declared trainable leaves; since 2026-11-20 the `Projector`, SS-BFGS,
  `natural_gradient_fit` removed); `tol` + `r_max` on the basis builders
  (traced rank, masked modes, identity on the masked unknowns). Tests
  `tests/test_jax/rom/test_nonlinear_rom.py`, `test_learned_hyper_
  reduction.py`, `test_masked_basis.py`; example `nonlinear_diffusion.py`
  and `validation/nonlinear_diffusion.py`; maths `rom/doc_math/
  05_nonlinear_models.html`; numbers in `rom/NOTES.md`.
- PAUSE 2 (user review of the reduced-model classes).
- C1 ClosureROM (linear, then nonlinear), C2 network ROM, C3 TensorROM (3a),
  serialisation (npz + exported functions + pytrees).
Out of scope for now: training the learned parts; unsteady problems (same chain
with a reduced mass and the time-discrete schemes' stages); a posteriori error
estimators beyond the greedy residual estimator.

## 5. Open questions for the user
- Q1. Basis size: r static per build (shapes), with eager helpers to choose r
  from an energy tolerance; inside a vmap all bases have the same r. OK?
- Q2. Default inner product: consistent L2 mass of the space (proposed), lumped
  mass, energy norm of the problem, or Euclidean?
- Q3. Dirichlet: reduce the homogeneous part (snapshots minus a lifting of the
  boundary data, the lifting carried by the ROM, parametric when the data are)?
- Q4. "Un reseau qui predit tous les 2 reduits": a network predicting the reduced
  coefficients a(mu) (non-intrusive ROM), or a network predicting both the
  resolved and the unresolved (closure) coefficients? The plan covers both as
  options of one class; which one first?
- Q5. Replace `rom/pod.py` / `rom/prom.py` (and update the devel example) by the
  new API, or keep them as is?
- Q6. LSPG norm: M^-1 (dual norm, proposed) or Euclidean?
- Q7. Hyper-reduction default when nothing learned is given: ECSW/NNLS
  (Galerkin structure preserved, proposed) or DEIM on the residual (gappy POD)
  as an option only?

## 6. Decisions (user, 2026-10-28)
- Q1: both: the user gives either r or an energy tolerance; the tolerance is
  turned into r eagerly (shapes stay static inside jit/vmap; in a vmap of
  builds, r = the max over the batch or given).
- Q2: L2 (consistent mass of the space) as the default inner product.
- Q3: Dirichlet by lifting (reduce the homogeneous part; the lifting is carried
  by the ROM, parametric when the boundary data are).
- Q4: the last class is a network that predicts the reduced coefficients
  (the whole reduced state) from mu: no projection, inference only
  (non-intrusive ROM), decoded through the reduced basis.
- Q5: replace rom/pod.py and rom/prom.py (and update the devel example).
- Q6: LSPG norm M^-1 (dual L2 norm; lumped/sampled mass under hyper-reduction)
  by default, and any other weighting can be passed (Euclidean, energy A^-1,
  a user operator): the norm is an argument of the projection.
- Q7: the user chooses between ECSW and DEIM (both implemented, an option).
- Backend (user, 2026-10-28): the ROM work is done and tested on JAX only;
  torch is not a concern for now. Code still goes through the scimba hat.
- Scope (user, 2026-10-28): elliptic (stationary) problems only for now;
  time-dependent ROMs later (PODGreedy and the time-discrete chain deferred).
- Local ROMs (user, 2026-10-28): later. The vmappable builder stays (it
  costs nothing), but parameter-space partitioning, local basis selection
  and switching between local ROMs are deferred.
