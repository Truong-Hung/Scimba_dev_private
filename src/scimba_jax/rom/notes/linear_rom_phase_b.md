# rom: Linear ROM, detection, hyper-reduction inputs, performance

Themed part of the design notes of this folder (index: `../NOTES.md`). Sections are verbatim, in chronological order.

## Examples (`examples/examples_jax/rom/`, 2026-10-29)
Two sets (user, 2026-10-29). The quick examples (`thermal_block.py`,
`elasticity.py`, `stokes_supremizers.py`, `dg_advection_diffusion.py`,
`nonaffine_reaction_eim.py`) show the workflow alone: PDE as `build(space,
mu)`, space, snapshots from one batched FOM solve, one basis, one
`LinearROM`, one batched reduced solve compared with a batched FOM solve.
The validation scripts (`validation/`, PASS/FAIL lines, exit 1 on a failure)
measure; they are read in `README.md` / `index.html`
(`docs/scripts/build_examples_pages.py rom`). One scheme constructor per
script: the space is the `shared` of the problem (or a module constant), FOM
solutions come from `ParametricProblem.solve_batch` / `snapshots`, errors
from `InnerProduct` norms of DOF differences; an error against an exact
function is `l2_error` on `build(with_dofs(space, dofs), mu)` (scimba has no
L2 error that takes variables alone: `error_analysis.l2_error` reads
`scheme.variables`).
Meshes 20x20 (20x10 for Stokes, user decision), FOM solved matrix-free
(`LinearKrylov`, preconditioned per equation since 2026-10-29: CG with a
multigrid set up on each parameter's scheme for the thermal block and
elasticity, BiCGStab with a DG multigrid for the advection-diffusion, MINRES
with a block-diagonal Schur preconditioner of each viscosity for Stokes; the
non-affine reaction keeps the Jacobi of one scheme): a dense `LinearSolve`
at N = 1681 is 22 MB per parameter and an unfair baseline. Measured, CPU two threads; errors are max relative L2 over the
test parameters:
- `thermal_block.py` (3x3 blocks, Q2 20x20, 1681 DOFs, mu in [0.1, 10]^9,
  60/20): 9 exact operator terms; Galerkin r=1/4/8/16/24: 7.9e-1, 5.6e-1,
  2.2e-1, 7.8e-2, 3.7e-2 (projection 4.7e-1, 2.0e-1, 7.1e-2, 1.7e-2,
  6.9e-3); energy ratio <= 0.964, L2 ratio <= 5.4; full basis 5.8e-12;
  online r=16: 0.26 ms per solve (FOM CG 7.2 ms), batch of 20 0.22 ms
  against 230 ms; weak greedy r=16: 1.3e-1 against POD 7.8e-2.
- `elasticity.py` (Q1 20x20, E, nu, 20/10): 2 exact terms; shared
  n=2/4/6/12: 7.3e-1, 2.2e-1, 3.5e-2, 1.5e-4; monolithic n=2/4/6: 2.5e-3,
  1.3e-5, 9.3e-7 (numerical rank 7); energy ratio <= 0.999, L2 ratio <= 6.2.
- `stokes_supremizers.py` (Taylor-Hood 20x10, 24/8; 18-dimensional bump
  right-hand side, 19 exact terms): beta_r plain 2.4e-4 (2,4), 1.8e-1
  (4,4), 1.0e-2 (6,6), 5.7e-4 (8,8); with supremizers 0.30 for every pair;
  velocity/pressure errors with supremizers 6.2e-3/6.5e-3 (2,4) to
  8.5e-4/6.9e-5 (8,8), within 1.24 of the projection; plain pressure errors
  up to 8.7e3.
- `dg_advection_diffusion.py` (DG P1 20x20, 32/10): Galerkin r=1/8/24:
  8.6e-1, 5.2e-2, 2.1e-3, LSPG 7.7e-1, 9.4e-2, 4.6e-3; LSPG residual below
  Galerkin's for all 70 (r, mu) pairs; full basis 9.2e-11 (threshold 1e-10:
  small margin against the GMRES FOM; 7.4e-13 at 8x8 with a dense solve).
- `nonaffine_reaction_eim.py` (`1 / |x - mu|`, Q1 20x20, 40/10):
  interpolation error m=1/4/8/16/32: 1.7e-2, 7.0e-4, 9.8e-5, 1.7e-7, 9.8e-10
  for every r; ROM error = max(basis, interpolation), e.g. r=12: 4.8e-8
  from m=24.
- `validation/1d_diffusion_advection_prom.py`: the former devel example
  (`examples/devel_jax/rom/`), constants unchanged (mesh included). Its
  second scheme constructor (`make_scheme`, `hf_solve`, a per-mu
  `EllipticFEscheme.solve` loop and `dofsl` written in place) was replaced by
  the problem's batched solves and `with_dofs`; same numbers. Its FOM
  solves for mu = 0.01 and 0.05 did not converge with the default
  matrix-free Newton-Krylov (relative L2 errors 9.7e+32 and 2.0e+05,
  `converged=False` silently); now `matrix_free=False`, every solve checked
  (residuals <= 1e-14, errors 7.9e-3 at mu = 0.01 to 8.8e-5). `LinearROM`
  equals `reduced_galerkin_solve` to 1.9e-15; ROM / projection up to 9.8 at
  mu = 0.03 (Galerkin constant ~ 1/mu).
- Bugs they found, fixed with tests: boundary conditions out of key order
  (pointwise section), zero modes (LinearROM section), held-out detection
  (Detection section).

## Pointwise tangents (`linear_approximation/galerkin/pointwise.py`, B1, 2026-10-29)
- Generic, next to the schemes (not in `rom/`): "the coefficient field at the
  quadrature points" of the ROM note is the tangent `D` of the fast engine,
  and its assembly from a given field is a scheme operation. It reuses the
  engine's pieces: `_point_tangents` (cells, FEM and DG), `_pair_blocks`
  with a `"point"` plan and live tables (the contraction), `_rows`; the DG
  face jets were split out of `_fast_face_rows_and_blocks`
  (`_face_point_program`, `_face_blocks`, `_face_rows`, `jet_side_values`,
  `_interior_face_tables`, `_side_tables`) so that the scheme and the
  pointwise reading run the same lines; the FEM tables of one cell are
  `fast_assembly._cell_tables` (`_space_tables` maps it). Existing tests of
  the fast FEM and DG paths pass unchanged.
- Missing pieces added: the boundary faces had no jet path (FEM flux
  conditions and every DG boundary condition went through the general
  path). `_fem_boundary_values` and `_dg_boundary_values` probe the boundary
  weak form (Neumann, Robin) or the numerical flux against the ghost state
  (DG Dirichlet) with value/gradient jets, as the cells do; tables of the
  cell behind the face at the face points. Tested against the scheme's
  Jacobian and residual (FEM Robin + Neumann, DG Dirichlet + Robin, Stokes
  with a velocity Neumann side): 3e-16 to 6e-16 relative.
- One program per entity (`entity_values`, entity index may be traced);
  `pointwise` is its `vmap` over every entity of each group. The online EIM
  evaluates only the entities that hold magic indices with the same program.
  A plain `vmap` over all entities: fine for ROM sizes, memory grows with
  the mesh (no chunking yet).
- The assembly goes to the scheme's OWN block format and block product
  (`_block_apply.core` of the multi-space class, which the one-space classes
  call themselves): Dirichlet slopes on the FEM columns, identity
  constrained rows, DG couplings, boundary scales. So `A(D)` is exactly the
  scheme's Jacobian, constrained rows included, and `r(N)` its residual.
- Refused (NotImplementedError): any class but `EllipticFEscheme`,
  `EllipticFEschemeMonoSpace`, `EllipticSaddleScheme`, `EllipticDGscheme`,
  `EllipticDGschemeMonoSpace` (exact classes: `PeriodicEllipticDGscheme` has
  wrap faces, `PhiFEMscheme` its own terms, neither read here); vector
  elements (RT, Nedelec) and post-processed spaces (not the nodal layout);
  DG spaces that are not one scalar basis per space (the face jet path);
  nonlocal conditions and model pre-computations (no pointwise tangent);
  forms needing a second derivative (order-2 jets are not read here).
- Boundary groups are indexed by POSITION (`group.batch`) in the scheme's
  flux conditions (FEM) or boundary batches (DG), and a pytree round trip
  rebuilds `pde.boundary_conditions` in SORTED key order (JAX sorts dict
  keys). Tangents read in one order (a scheme built inside the trace, or
  eagerly) and assembled in another (the scheme a jit argument) put the
  boundary data on the wrong sides. Found by the thermal-block example
  (2026-10-29): north/south/east/west inserted in that order, the south
  Neumann flux landed on the east side, 1.6 relative error on the residual
  in FEM and DG, and `LinearROM` was wrong for every basis (a full basis
  gave 0.79 instead of 1e-13). Fixed at the source:
  `EllipticFEscheme._flux_conditions` and `boundary_batches` iterate the
  conditions sorted by key, so eager and traced schemes agree (and agree to
  the bit with each other); test `test_boundary_conditions_out_of_key_order`.
  The former tests inserted the conditions in sorted order, or eagerly only.
- The first scheme must be built eagerly: its construction fills the mesh's
  stored geometry (`request_storage`), and inside a `jit` that stores
  tracers (UnexpectedTracerError). `ParametricProblem.prepare(mu)` does it;
  `detect`, `LinearROM.build` and `supremizers` call it.

## Detection (`detect.py`, B1)
- Probes: the pointwise data over the given parameters (one jitted vmap) and
  at two random states. Decisions verified exactly, a contradiction raises
  `DetectionError`: `A(D(u)) v = J(u) v` and `r(N(u)) = R(u)` (always);
  linear: `R(u) = r(N_0) + A(D_0) u` on the free DOFs; affine: the spectrum
  of the moving entries over all parameters but the last drops below
  `1e-10 s_0`, then the last one is interpolated to `1e-8`.
- "mu in the right-hand side" is "`N_0` moves": with a lifting, `N_0`
  contains the operator acting on the data, so a parametric operator makes
  the right-hand side parametric even with a fixed source (measured: 4 terms
  for `N` on the diffusion-reaction, the source and the diffusion and
  reaction acting on the west lifting).
- Constant part: entry by entry (`ptp` below `1e-12` of the max). The
  entries that move keep their constant part inside the moving part
  (diffusion `1 + mu x`: rank 3 with the reaction, not 2); centring was not
  needed for exactness.
- The held-out parameter DECIDES affinity: a spectrum at round-off with a
  missed held-out parameter means a non-affine coefficient on a small
  training set, and the kind is reported not affine (it raised a
  `DetectionError` before 2026-10-29; found by the EIM example: `1 / |x -
  mu|` over 39 parameters, rank 34 at 1e-10, held-out 7e-7). The operator
  interpolation still chooses its own `m` from its spectrum (34 terms there
  with `m=None`, flagged `exact`); give `m` for such a coefficient.
- Measured: diffusion-reaction FEM checks 1e-16 to 4e-16, held-out 1e-14;
  `exp(mu (x + y))` reaction: s_i/s_0 = 1, 1.2e-1, 8.2e-3, 3.1e-4, 1.2e-5,
  2.7e-7, 3.2e-9 (not affine); `u^3` reaction: D moves with u by 0.53
  (flagged; `LinearROM.build` refuses it).

## Operator interpolation (`hyperreduction/operator_eim.py`, B2)
- One collateral basis per entity kind and part (`D`, `N`): cells,
  interior faces and boundary faces have different sizes and scales, and a
  problem may be affine on one kind and not on another (Stokes: `D` affine,
  the viscosity alone; `N` not, the moving bump). Euclidean POD of the
  moving entries, DEIM indices, `m` given per `(kind, part)` or exact when
  the spectrum drops (`EXACT_RTOL = 1e-10`), else from an energy tolerance.
- Online sampling: a flat index belongs to a segment (group, leaf); for
  every segment the entity of every index is evaluated alone and the entry
  picked, then selected by segment (`where`): static shapes, the indices
  stay children (they are data, as in `CollateralBasis`). Cost: `m` entity
  programs per segment. The jets read the lifting at the cells of the magic
  entities only (the sample plan, pointwise section; done 2026-10-29): the
  online program has no array of size N left (checked on the HLO, below).
  The plan is derived eagerly from the concrete indices at fit time
  (topology, static); an entity of another segment, evaluated and then
  discarded by the `where`, reads the plan's first cell (finite values).
- `OperatorInterpolation` keeps the groups (static), not a template of the
  data: the template (shapes) is needed offline only (`term_tangents`).

## LinearROM (`linear.py`, B2)
- Since 2026-10-29 the hyper-reduction is an input (section "Hyper-reduction
  as an input" below): the model holds `problem`, `basis`,
  `hyper_reduction` (fitted), `projection`, `lifting_vector`; the terms
  and Gram tensors below are the `OperatorEIM` fit's (`rom.interpolation`
  and `rom.coefficients` still answer for it).
- Named `AffineROM` (in `affine.py`) until 2026-10-29, renamed by the user:
  it is the ROM of the problems linear in `u`; "affine" describes its
  internal offline/online decomposition (exact when the problem is affine in
  `mu`, interpolated otherwise). No alias kept.
- Offline: `A_j Phi` for the constant part and every mode, by applying the
  `TangentOperator` of each term to the `n` columns of `Phi` (one jitted
  `vmap` over the terms), masked to the free rows; `Phi^T` of it. No FOM
  solve beyond the snapshots of the basis.
- Online: `theta`, `eta` (the constant parts' 1 first), `K = sum theta_j
  A_j^r`, `f = sum eta_l b_l^r`. Measured on the diffusion-reaction (n = 4):
  0.31 ms per solve for N = 25, 289 and 1089 (FOM solves 55 to 70 ms).
- LSPG: normal equations from the Gram tensors `G (J, J, n, n)`, `H (J, L,
  n)`, `C (L, L)` of the operator and right-hand-side terms in `X^{-1}`
  (default L2 mass of the spaces, `l2_product`; any `InnerProduct`), so the
  residual norm is exact online too. The constrained rows are masked out of
  the terms first: with a non-diagonal `X^{-1}` they would leak into the
  free rows. Checked: the LSPG residual norm is never above Galerkin's.
- Solve: `solve_with_implicit_diff(LinearSolve(), ...)` on `(rom, mu)`,
  module-level jitted (`_solve_pure`, `_solve_batch`): one compilation per
  sizes, new parameters or new term values reuse it (compile-count test).
  Gradient in `mu` against central differences: 1e-10 absolute.
- Lifting: stored when it does not move over the training parameters, the
  problem's otherwise (output only; the reduced system has it in `N_0`).
- Zero modes refused (`ValueError` in `build`): POD and the greedy set the
  modes beyond the numerical rank of the snapshots to zero, and a zero
  column makes `K` singular: NaN reduced solutions, silently. Found by the
  elasticity example (monolithic POD of 12 modes, numerical rank 7).
- Measured (max relative L2 error over the test parameters, r = 1/2/4/8):
  FEM Q1 4x4 diffusion-reaction (3 + 4 exact terms) 8.0e-2, 3.6e-2, 2.6e-3,
  9.5e-5 (projection 7.2e-2, 3.4e-2, 2.6e-3, 9.4e-5); DG P1 4x4
  advection-diffusion with upwind faces (D terms 2 cells + 3 interior + 3
  boundary, all exact) Galerkin 8.0e-1, 4.5e-1, 1.9e-1, 2.6e-2, LSPG 6.8e-1,
  2.6e-1, 1.7e-1, 2.9e-2 (projection 4.2e-1, 1.9e-1, 1.1e-1, 1.8e-2); a full
  basis reproduces the FOM to 2e-15 (Galerkin) and 6e-15 (LSPG).

## Supremizers (`supremizer.py`, B2)
- `B^T psi` is the velocity part of `A(mu) [0; psi]` with `A` assembled from
  the tangents: no new assembly code, and any coupling a saddle scheme has.
- A shared velocity block (one scalar basis for the components) receives the
  COMPONENTS of the supremizers as scalar modes: then the vector fields lie
  in the span of `Phi (x) I_k`, and the block stays shared (2 extra modes
  per pressure mode in 2D). The orthogonal part is compressed by a POD and
  its numerical rank (`RANK_RTOL = 1e-8`) caps the added modes, so no zero
  mode enters the basis.
- The inf-sup constant is measured with the velocity product given (the
  energy product of the velocity block, `InnerProduct.energy(scheme,
  space=0)`, for the classical constant; the default L2 product of the
  basis says nothing about stability: 1.57 for an unstable pair).
- Measured on the Stokes channel (Taylor-Hood Q2/Q1 4x2, viscosity, inflow,
  bump; 12 EIM terms for the non-affine `N`): (2, 4) modes: beta 1.1e-4,
  error 3.3e4 without, beta 0.30 and error 5.0e-3 with (10 velocity modes);
  (4, 4): beta 9.4e-2, error 8.6e-2 without, beta 0.30, error 4.0e-3 with.

## Hyper-reduction as an input (`hyperreduction/base.py`, user decision 2026-10-29)
- `LinearROM.build(problem, basis, mus, hyper_reduction=...)`: `None` (the
  exact affine decomposition: `OperatorEIM(exact=True)`, refused with a
  `ValueError` when `detect` does not find the problem affine), an unfitted
  `OperatorEIM(m, tol)` or `EmpiricalQuadrature(n_entities, tol)`, or
  `"auto"` (the default: exact when affine, `OperatorEIM()` otherwise, i.e.
  the former behaviour). The former `m=` and `tol=` arguments of `build`
  moved into `OperatorEIM` (no alias, as for `AffineROM`).
- One interface for the linear model and the future nonlinear one:
  `fit(TrainingData)` returns a fitted copy (eager); online
  `galerkin(problem, mu, a) -> (r(a), J(a))`, which a nonlinear model calls
  per Newton iterate; `linear_system(problem, mu) -> (K, f)` for a linear
  one (`galerkin` is then `(K a + f, K)`). `TrainingData.linear` says which
  data were fitted; both objects refuse `linear=False` (B3 adds the fits on
  state-dependent data, read at the closure state `Phi_e a + lifting_e`,
  which `pointwise.sampled_state(..., dofs=...)` already takes).
- Bit for bit: the `OperatorEIM` fit is the former build code moved, the
  online coefficients read the sampled lifting. Checked on the singular
  reaction (m given), the affine diffusion-reaction with Dirichlet data
  (exact, Galerkin and LSPG): `a_terms`, `b_terms`, one solve and a batch
  identical to the former build (`np.array_equal`); test
  `test_operator_eim_is_the_former_build_bit_for_bit` reproduces the former
  steps and compares the online coefficients with the full-lifting ones.
- Learned H1 / H2 (interface, no training): a subclass of `OperatorEIM`
  overriding `coefficients(problem, mu)` (H1), of `EmpiricalQuadrature`
  overriding `entity_weights(mu)` (H2, a softplus for `w >= 0`); the model
  is a field of the subclass, its trainable leaves those its fields declare.
- `online()`: the compiled solves take `_OnlineModel(problem,
  hyper.online(), projection)`, built once per model (cached under a
  `_scimba_` attribute, eager only). `OperatorEIM.online()` drops the
  interpolation (the collateral modes, `(L, m)`, offline data): the online
  methods read `sampled_parts` (segments, static) and `samplers` (indices,
  LU, children) instead.

## Empirical quadrature (`hyperreduction/quadrature.py`, 2026-10-29)
- `K = sum_e K_e`, `f = sum_e f_e` over every entity of every group (cells,
  interior faces, boundary faces), free rows only; `K_e = <G_e, D_e>`,
  `f_e = <H_e, N_e>`. `G`, `H`: the pullbacks (`scimba.vjp`) of
  `Phi^T free A(D) Phi` and `Phi^T free r(N)`, one cotangent per entry (`n^2`
  and `n`), chunked (`CHUNK_FLOATS = 4e6` floats per chunk). Chosen over a
  per-family contraction (the reduced jets of the modes at the points):
  the scheme's own assembly is the only code path (Dirichlet slopes, DG
  couplings, boundary scales, several spaces come with it). The identity
  rows of the FEM constrained DOFs do not depend on `D` and vanish with
  `free`.
- Training rows: every entry of `K_e(mu_j)` and `f_e(mu_j)`, each parameter's
  `K` and `f` scaled to norm 1 (else the large conductivities of a thermal
  block dominate the fit); the target is `C 1` (all weights 1). More rows
  than entities: thin QR, NNLS on `(R, Q^T b)` (the same residual: `b` is in
  the range of `C`). Rows = `Ns (n^2 + n)`: at 40 parameters, n = 8, 400
  cells: 2880 x 400.
- The selection is the NNLS support (at most `n_entities`); the entities
  are static numpy per group (topology: a new selection is a new program,
  like a new mesh), the weights and maps children (new weights: no
  recompilation, tested). `full=True`: every entity, weight 1 (the
  unreduced ROM entity by entity; tested to 6e-16 against
  `reduced_galerkin_solve`).
- Refused: LSPG and the residual norm (they involve `X^{-1}`, not a sum over
  entities: `NotImplementedError` naming `OperatorEIM`); a nonlinear problem
  (B3).
- NNLS (`utils/nnls.py`): Lawson-Hanson, support in `m` static slots, the
  least squares on the slots by `lstsq` of `(rows, m)`; two traps found on
  the ECSW system of the non-affine example (singular values 1 to 3e-12):
  a gradient floor relative to `||A^T b||` (1e-13) stopped the fit at 2e-7
  with 79 cells while the residual could go to 2e-9 (fast decaying
  spectrum: small gradients long before a small residual); now the test is
  `g_j <= 0`. And a column dropped by the very solve that added it (nearly
  dependent columns) was picked again forever: it is banned. Matches
  `scipy.optimize.nnls` to 1e-12 (test).
- Measured (`validation/nonaffine_reaction_eim.py`, Q1 20x20, r = 8, 40
  training, distance to the exact-operator ROM): ECSW with at most
  16/32/64/128/256 cells: 5.8e-1, 2.1e-2, 2.3e-6, 3.2e-9, 3.5e-9 (the fit
  stops at about 120 cells, relative residual 2e-9); EIM with m = 16/32
  magic points: 1.7e-7, 9.5e-10. The EIM wins at equal entity programs here
  (one field of rank ~30 against the 72 entries of K and f); the quadrature
  needs no interpolable mu-dependence, which a nonlinear problem requires.
  Test thermal block 2x2 (Q1 6x6, 54 entities, r = 6): ECSW 4/8/16/32:
  8e15 (4 cells cannot make K invertible), 4.3, 1.2, 3.9e-4; the exact
  decomposition 1e-14 with 4 entity programs. Offline (eim bench): build
  0.87 s with 64 cells, 2.5 s with 128 (tol 1e-12); online 0.20 / 0.26 ms
  per solve against 0.13 ms for the EIM with 16 terms.

## Sampled state (`linear_approximation/galerkin/pointwise.py`, 2026-10-29)
- The point programs read the DOFs through `state.theta(scheme, t, cell)`
  (`(k, o)`, lifted in FEM); `_State` (full vectors, as before) and
  `_SampledState` implement it. `SamplePlan` (eager, numpy, value equality
  by bytes, cached key): the cells (`entity_cells`: the cell, the cell
  behind a FEM boundary face, the DG face neighbours or the boundary cell),
  the closure nodes per space, and per Dirichlet condition the closure
  positions it writes with their rows in `_bnd_nodes[space][key]`. Online
  the data are evaluated at those rows only, the conditions iterated in the
  scheme's order (as `_lift_dirichlet`: a corner on two Dirichlet sides gets
  the same value); DG: zero DOFs, nothing to lift.
- Bit for bit with the full state (test on cells and Robin faces next to
  two Dirichlet sides): the same elementwise operations on a subset.

## Performance (2026-10-29, measured first)
Laptop CPU, every run `nice -n 19`, 2 threads (`OMP/OPENBLAS/MKL=2`,
`intra_op_parallelism_threads=2`); times are relative: before and after on
the same settings, the "before" from a worktree of the previous commit.
Bench: thermal block (Q2 20x20, N = 1681, r = 16, 60 training) and the
non-affine reaction (Q1 20x20, N = 441, r = 8, 40 training, EIM m = 16).
Instrument: `JAX_LOG_COMPILES` with the source line of each compilation,
`cProfile`, the compiled program's HLO (array sizes), `memory_analysis`.

| step | thermal before | after | non-affine before | after |
|---|---|---|---|---|
| `solve_pure`, one parameter (median) | 0.237 ms | 0.138 ms | 0.208 ms | 0.133 ms |
| `solve_batch`, 20 parameters | 0.207 ms | 0.134 ms | 0.139 ms | 0.086 ms |
| pytree flatten per call | 106 us | 37 us | 86 us | 34 us |
| arrays of size N in the online HLO | 6 | 0 | 6 | 0 |
| POD (compilations) | 1.35 s (104) | 0.58 s (32) | 1.29 s (105) | 0.58 s (32) |
| `detect` (compilations) | 3.10 s (96) | 2.35 s (38) | 5.09 s (236) | 1.92 s (28) |
| `LinearROM.build` (structure given) | 1.75 s | 1.36 s | 1.10 s | 1.05 s |

- Online: the compute of one solve is about 60 us; the rest was the flatten
  of the model (basis, collateral modes, inner product: Python objects, not
  sizes) at every call. Fixed by the light `_OnlineModel` and
  `OperatorEIM.online()`; the zero initial state is made inside the
  program (no eager dispatch per call). No recompilation (counted).
- POD: the products of `InnerProduct` and the local masses
  (`VariablesFE._local_mass_and_rhs`, DG, vector elements) ran eagerly,
  one compilation per operation: now module-level programs (`_apply`,
  `_solve`, `_inner`, `_norm`, `_dual_norm`, `_fe_masses`...).
- `detect` and EIM fits: the DEIM greedy (`CollateralBasis._make_basis`)
  ran eagerly with new sizes at every step (8 compilations per step): now
  one program (`_deim_indices`); picks and LU unchanged (bit for bit).
  `detect` and `LinearROM.build` share one jitted `pointwise_batch`
  (`rom/problem.py`) and the build reuses its batch for `detect`; the
  template is the batch's first entry (its values are not read).
- Not changed, measured: the pointwise extraction over all entities without
  chunking: 65 MB of temporaries for 59 MB of output (the training data
  themselves) at 60 parameters on the thermal block, 0.01 s: chunking would
  save the temporaries only. The remaining build time is the compilation
  of `_operator_columns` (traced twice per boundary group) and the host
  SVD of the training vectors.
- FOM under `vmap` (`ParametricProblem.snapshots` / `solve_batch`):
  - thermal block: the Jacobi diagonal of one scheme (`mu = 1`) against
    conductivities in [0.1, 10]: 669 CG iterations on average (max 948);
    the diagonal of each parameter's scheme (`coloured_jacobi(...,
    per_solve=True)`, `SolveColouredJacobi`): 239 (max 257); batch of 20
    0.22 s to 0.07 s; 60 snapshots warm 0.81 s to 0.61 s (a vmapped CG runs
    until its slowest member converges). The diagonal is read off the
    solver's block operator when it carries blocks (`BlockMatvec`, the
    FEM schemes), else probed (one matvec per colour in a `scan`). The
    first call compiles 1.2 s more (128 more small compilations, not
    traced to their source); the validation script is 63 s to 57 s.
    Elasticity and the non-affine reaction: no change in iterations (the
    parameter scales the diagonal uniformly), kept as they were.
  - DG advection-diffusion: GMRES reports no iteration count; FGMRES: 324
    iterations without preconditioner, 306 with the uniform block Jacobi,
    329 per cell, 384 with 3 block Jacobi sweeps, 182 with the coloured
    Gauss-Seidel (but 2 n_colours matvecs each, 2.5 s for 10 solves);
    BiCGStab: 121, 116 (block Jacobi), 66 (coloured Gauss-Seidel, 1.6 s).
    The cheapest is BiCGStab with the block Jacobi: 0.04 s for 10 solves
    against 0.13 s with GMRES; the examples use it (same errors, full basis
    9.3e-11 against 9.2e-11).
  - Stokes: MINRES without preconditioner 2204 iterations (max 2544); the
    block-diagonal `diag((nu K)^-1, nu M_p^-1)` (velocity V-cycle at nu = 1,
    Chebyshev pressure mass) 93 with the factors of nu = 1, 92 with each
    parameter's (`ScaledInverse(inner, factor=function of the scheme)`, new):
    batch of 8 0.56 s to 0.10 s. The mu-awareness gains little here (nu in
    [0.5, 2]); the preconditioner itself is the gain. Used in the Stokes
    validation; the quick script keeps the unpreconditioned MINRES (the
    multigrid setup is 30 lines).
- A preconditioner per equation (`per_solve`, solvers NOTES, 2026-10-29):
  every member of the batched FOM sets its preconditioner up on its own
  scheme inside the batch. Measured with `bench`-style runs of the quick
  examples' problems (same settings before/after, warm batch, compile
  excluded; iterations mean (max)):

  | case (batch) | none | reference PC | per-mu PC (before) | per-mu MG / Schur (now) | warm before -> now |
  |---|---|---|---|---|---|
  | thermal block, Q2 (20) | 737 (990) | Jacobi of mu=1: 673; MG of mu=1: no convergence (5000) | Jacobi 241 (255) | MG 11.8 (14) | 84 -> 40 ms |
  | elasticity, Q1 vector (10) | 237 (346) | Jacobi of (5, 0.25): 222 (335); MG: no convergence (882 its) | - | MG 15.7 (27) | 47 -> 32 ms |
  | DG advection-diffusion, P1 (10) | 126 (143) | block Jacobi 118 (132); MG of one mu 15.6 (27) | - | DG MG 10.3 (11) | 47 -> 31 ms |
  | Stokes, Taylor-Hood (8) | 2368 (2656) | diag at nu=1 rescaled: 92 | - | block Schur 91.9 (94) | 607 -> 177 ms |

  The multigrid of a reference parameter is not a preconditioner of the
  others here: its Chebyshev bounds are those of another operator (thermal
  block: contrast 100; elasticity: nu up to 0.45). The first batched call
  compiles 0.2 to 0.8 s more (the setup traced in the program); one
  compilation, none for new parameters. Stokes: the per-mu Schur equals the
  rescaled reference in iterations (the velocity block is exactly nu K) and
  costs more per batch than it (177 against 103 ms, the Galerkin coarse
  level and its LU per member); it is used because it needs no knowledge of
  how nu enters the block, and in the quick script it replaces the 2368
  unpreconditioned iterations.
- The 128 small compilations of the per-solve Jacobi (above) were the FEM
  fast-assembly plan prepared inside the batched programs: no scheme had
  been prepared eagerly (solvers NOTES, `solve_batch_with_implicit_diff`).
  `ParametricProblem.prepare` and a concrete `solve_pure_batch` prepare one
  now.
- `ParametricProblem.solve_batch` / `snapshots` were not compiled
  (`solve_pure_batch` is "call it inside a jit"): the Krylov loop is one
  `while_loop`, but a preconditioner set up in each solve ran its setup op
  by op under `vmap`, 12 s per batch for the DG multigrid of the quick
  example (cProfile: `PerSolve.build` 24 s of the script's 46 s). Now one
  module-level program `_solve_batch(problem, mus)`, the problem an
  argument; the solver's pytree preconditioner is a child of the problem
  (`solver_template` + `preconditioner`, `solver` a property), so a
  multigrid's arrays are arguments and not constants of that program. The
  first scheme is built and prepared eagerly before the program (a jitted
  first construction stored tracers in the mesh: UnexpectedTracerError in
  `test_hyper_reduction`).
