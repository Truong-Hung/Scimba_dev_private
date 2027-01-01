# Trial manifolds, phase M1 (2026-11-19)

Plan: `notes/rom_time_and_manifold_plan.md` ("M1 status"). Files: `manifold/base.py`,
`manifold/linear.py`, `manifold/closure.py`, `manifold/elliptic.py`, the manifold
branches of `nonlinear.py`, `linear.py`, `dynamics.py`, and `ReducedSolvePhysicNO`
in `physic_no.py`. Tests (`-n 2`): `test_manifold_rom.py` (14 tests, 24 s),
`test_manifold_physic_no.py` (8, 5 s). Cases:
`tests/test_jax/helpers/rom_manifold_cases.py` (moving pulse 1D). Math page
`doc_math/08`.

## Everything is a feature manifold: `decode(z) = B phi(z)`

- The reduced Galerkin residual on a manifold is `J^T R` with `J = B T(z)`,
  `T = d phi / dz`. So `J^T R = T^T (B^T R)`: the Galerkin residual of the *linear*
  model on the feature basis `B`, evaluated at the feature vector `c = phi(z)`,
  contracted with `T`. The existing hyper-reductions (ECSW, residual DEIM) are
  fitted on `B` as on a basis (`manifold.feature_basis()`, a `ReducedBasis` whose
  columns are not orthonormal: they only read `full_modes`, `spaces`, the
  product) and give `rho = B^T R` and `K = d rho / d c`. Nothing of the entity
  maps is z-dependent, which is why no hyper-reduction was rewritten.
- Exact Jacobian in `z`: `T^T K T + sum_s rho_s d2 phi_s / dz2`; the second term
  is `jacfwd(lambda x: T(x)^T rho)` with `rho` frozen (only the feature map is
  differentiated twice, never the entity programs). LSPG: the hyper-reduction's
  Gauss-Newton system `(g_c, H_c)` gives `T^T g_c`, `T^T H_c T`.
- Quadratic closure `B = [Phi, Phibar W]`, `phi = [x; x_i x_j (i <= j)]`, `m = r +
  r(r+1)/2`. An autoencoder whose last layer is linear (M2) is the same object
  (`B` the last layer, `phi` the hidden state); only conv / GNN decoders (M3) are
  not feature manifolds.
- Online programs take the *feature map* (`FeatureMap`, a pytree with no array
  of size N: nothing for the quadratic features), never `B`. `_OnlineModel` gained
  `features` and the static `n_unknowns` (r, since the hyper-reduction's
  `n_reduced` is now m).
- `decode_at(z, rows)` = `closure_state(rows, phi(z))` with `rows =
  sample_rows(scheme, plan)` (`sampled_modes` of `B`). It is the manifold-side
  statement of what the hyper-reduction stores (`modes`) and reads
  (`closure_state(modes, c)`): the model does not call it, the test checks it
  against the rows of the full `decode`. It becomes the entry point for the
  M2/M3 decoders whose rows are not a stored matrix.

## `basis=` and `manifold=`: one path

- `resolve_manifold(basis, manifold)`: a `LinearManifold` (in the `basis` slot or
  as `manifold=`) is replaced by its basis, so the model runs the code of the
  basis (bitwise: `array_equal` on `NonlinearROM.solve_batch`, `ReducedField.dofs`,
  `LinearROM.solve_batch`, the time `ReducedModel` RK4 trajectories). A nonlinear
  manifold is kept: `NonlinearROM.manifold` (None for a basis). `LinearROM` refuses it
  (reduced equations nonlinear in z), `ReducedModel` (time) refuses it until M4.
- A model on a nonlinear manifold is a `NonlinearROM` (not a new class): the
  states, the system and the zero-state scale are the only branches. The manifold
  also answers `reconstruct` / `coefficients` / `spaces` / `n`, so a `ReducedField`
  is built on it unchanged.

## Traps met

- **Plain Newton diverges.** The Galerkin and LSPG equations on the quadratic
  manifold are not convex in z. Unreduced Galerkin on the moving pulse, 10 plain
  Newton steps from `z = 0`, max relative error over 8 unseen mu (q = 8): with
  `gamma = 1e-8`, 148 / 1.0 / 62 / 0.99 for r = 2..5; with `gamma = 1e-4`, 8.9 /
  5.1e3 / 5.5e-2 / 2.5e-2 (a spurious root, or u ~ 0). With an Armijo backtracking
  the iteration is a damped Newton (the first step of the r = 4 case needs t = 0.5)
  reaching `||F|| = 5e-17` in 4 steps and 3.2e-2 against the FOM at that mu. A
  nonlinear manifold defaults to `line_search="armijo"` (`_default_solver`). The
  first step from 0 is the linear Galerkin step (`J(0) = Phi`). LSPG
  Gauss-Newton with a backtracking also converged (4.2e-2, objective 6.7e-4).
- **Regularisation.** `gamma = 1e-8` overfits (r = 4: 61 to 8 relative error in
  the solve depending on q); `1e-4` gives 5.5e-2 and is the test value. The
  features are scaled to unit mean square before the ridge (the leading
  coordinates are orders of magnitude above the others); the scale is folded back
  into `W`, so `decode` takes raw `x x^T`.
- **`ResidualDEIM` floor.** `m >= n unknowns` counted the m features (27 for r =
  4). `TrainingData.n_unknowns` (None = `phi` columns, so existing fits are
  unchanged) holds r. `out.n_reduced` must stay the number of features (the
  Jacobian columns): the first edit changed both and failed on a broadcast.
- **`NonlinearROM._online` under a trace.** `float(residual_scale)` in the cache key
  failed when the ROM was a traced argument (a `DiscreteBatchedProjector` operator
  is). The key is now built only when nothing is traced (what the cache already
  required); eager behaviour is identical.
- **ECSW on features.** The NNLS rows are the `(m^2 + m)` entries of `K` and `f` of
  the extended system (14 x 14 for r = 4): the fit costs more rows, not more
  columns (entities). 41-43 cells at the plan's tolerance; the reduced answer
  equals the unreduced manifold Galerkin one (5.52e-2 both).
  Superseded 2026-11-19 (`ecsw_tangent.md`): with stored modes the rows are now the `r^2 + r` entries
  in the tangent space (`n = 208` made the feature rows a 53 GB fit on the course TP).

## Measured (moving pulse, P1 200 cells, 40 training mu, q = 8, gamma = 1e-4)

Max relative L2 error on 6 unseen mu, equal r:

| r | Galerkin + ECSW, linear / quadratic | LSPG + residual DEIM, linear / quadratic |
|---|---|---|
| 4 | 2.47e-1 / 5.52e-2 | 2.48e-1 / 7.98e-2 |
| 5 | 1.59e-1 / 2.49e-2 | 1.69e-1 / 3.03e-2 |
| 6 | 1.02e-1 / 1.16e-2 | 1.10e-1 / 1.44e-2 |

- Training projection error (max over snapshots, r = 4): linear 4.24e-1, quadratic
  1.50e-1 (the worst snapshot is at the edge of the parameter range).
- vmap vs loop: 1.7e-16 (ECSW), 3.5e-15 (DEIM LSPG). Compilations with new mu, one
  mu, new ECSW weights: 0. Gradient in mu (`jacrev` of `solve_pure`) vs central
  differences: 9.7e-11 (Galerkin), 6.0e-10 (LSPG).
- Online cost, 16 mu, same 5 to 6 Newton iterations: N = 201 0.38 ms, N = 801 0.45
  ms (standalone, 50 repetitions); 43 / 41 sampled cells; largest intermediate
  dimension 82 / 86 (no array of size N). The in-pytest ratio is guarded at < 3.
- NO wrapping (`ReducedSolvePhysicNO`, 2 problems): outside = inside to 0 (fields
  and losses), wrapped output = the ROM's own solve to 3e-15 / 1.8e-14, no `while`
  in the jaxpr when `use_propagator=False`.

## Not done / open

- The family is a toy (translating pulse, P1, 1D): quadratic wins 3 to 9 times, a
  property of the family. No 2D / DG case, no nonlinear problem on a manifold in the
  tests (the nonlinear pulse is in the helpers, unused).
- Hyper-reduction on a manifold: ECSW (Galerkin) and `ResidualDEIM` (Galerkin,
  LSPG) only; `NonlinearTermDEIM`, `OperatorEIM` and the learned ones are refused.
- `PODClosureManifold` takes a one-block, one-component basis without a traced-rank
  mask; `fit` needs a basis of `r + q` modes.
- `ReducedSolvePhysicNO` is a second class beside `ReducedPhysicNO` (time): the
  two share the gate and the cuts but not the flow. A common base is a T3 cleanup.
- Time models on a manifold (`ReducedModel`, `ReducedTimeScheme`): M4.
