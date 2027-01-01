# The residual metric of LSPG / Petrov-Galerkin, phase PC

## Design

- `residual_metric=` of `NonlinearROM.build`, `LinearROM.build`, `ReducedModel.build` (projection `"lspg"`):
  an `InnerProduct` `X` (`Y = X^{-1}`) or a `PreconditionedMetric` `P` (`Y = P^T P`, `rom/residual_metric.py`).
  It is the old `norm=` argument under a new name; `norm=` is now a DEPRECATED alias (`DeprecationWarning`, same
  behaviour; both together raise) (`norm=` was already independent of the basis inner product:
  it defaulted to the L2 mass of the spaces, never read the basis product); giving both raises.
- One protocol for both families, so every site that wrote `X.solve(...)` reads the metric the same way:
  `dual_left`, `dual_right`, `dual_pair`, `dual_gram` (`A^T Y B = dual_right(A)^T dual_left(B)`).
  `InnerProduct`: left = identity, right = the solve (the old expressions, bitwise). `P`: left = right = `P v`,
  so `P^T` is never needed (a Gram matrix is `(P U)^T (P U)`), a column-by-column `vmap` of one application.
- Offline / online: `ResidualDEIM` stores `W = U^T Y U` (m applications of `P`), the online stage does not
  see the metric (same leaves, same shapes as the default). `OperatorEIM` (linear LSPG) stores the Gram
  tensors, `P` applied to the `J n + L` affine columns. `FullDecode` applies the metric online
  (`P` to the `r` tangent columns and the residual at each iteration): the report says it.
- `P` constructors: `inverse_of(InnerProduct.energy(scheme))` (the inverse of the linear part, a CG solve per
  application), `multigrid(mg, n_cycles)` (a set-up `MG`: `MultigridInverse`, cycles from zero on `A e = r`),
  `from_matrix`, or any callable pytree. `P` must be linear; a symmetric cycle also gives `solve = P^2`.
- Time (`ReducedTimeScheme`, LSPG): `r_n = X Phi d / dt + R`, in the norm `Y` the system needs
  `S^T Y S` and `S^T Y U` (`S = X Phi`), both built offline by `ResidualDEIM` when a metric is given
  (`time_maps`, `lspg_time`). The default (`X^{-1}`) keeps the old code path (`time_maps is None`).
- `test="petrov"` of `reduced_residual`: the same function as `"lspg"` (`J^T W R = (Y J)^T R`). The normal
  equations of a Gauss-Newton and of a Petrov-Galerkin solve with test space `Y J` are one and the same;
  `"petrov"` is the name that states the test space.

## Measured (the TP of the course, `tests/test_jax/helpers/rom_tp_cases.py`)

P1 FEM, 257 cells, 400 training / 100 test parameters, closure manifold `r = 4` (+16 closure modes), mean
relative L2 error: reconstruction at the exact `a` 7.8e-5, `Y = I` 1.26e-1, `P = L_0^{-1}` 8.44e-5 (the
reconstruction error), with or without hyper-reduction (`ResidualDEIM(m=60)`: 8.439e-5 against 8.439e-5, gap of
the solutions 1.1e-6; `m = 40` is not enough: 2.2e-3). The TP's finite differences give 4.8e-2 and 1.55e-4: same
mechanism, other constants (Euclidean norm of a FEM residual, another closure: random-feature ridge fit instead
of an MLP trained with Adam).
2D nonlinear diffusion, Q1 20x20, `ResidualDEIM(m=24, oversampling=2)`, LSPG max error: default L2 2.02e-3,
`Y = I` 1.78e-3, `X = energy` 8.5e-4, `P = A^{-1}` 8.199e-4, `P` = one V-cycle 8.200e-4 (24 applications offline,
none online). One V-cycle is 3% from the exact inverse, two 1e-3.
Time (Burgers): `residual_metric = X^{-1}` given explicitly reproduces the default trajectories to 9e-16,
`P = chol(X)^{-1}` to 2e-16.

## Follow-up: start and centring (2026-11-19)

- `NonlinearROM.solve / solve_pure / solve_batch(initial=...)`: `"zero"`/None (default, bitwise), `"mean"` (the
  model's `mean_coefficients`, the mean of the encoded training snapshots, stored at build), an `(n,)` / `(B, n)`
  array, or a function `mu -> (n,)`. `solve_pure(a0=)` stays; both together raise. `LinearROM`: a linear solve has no start.
- Centring: `CenteredManifold(manifold, u_ref)` / `CenteredManifold.build(snapshots, make, center="mean")`
  (`rom/manifold/centered.py`, `center_snapshots`). `decode = u_ref + decode_0`, `encode = encode_0(u - u_ref)`.
  Implemented as an extra constant column of `B` (`phi' = [phi; 1]`). The Dirichlet lifting was tried first and
  is wrong for sampled models: the jets of every sampled entity read the scheme's own lifting (full decode 4.6e-4,
  DEIM m=40 0.875 with `u_ref` in `problem.lifting`).
- Measured on the TP (150 training, 12 test, `P = L_0^{-1}`, DEIM m=40, mean relative L2): uncentred POD, start
  zero 2.3e-1, start mean 1.3e-4; centred POD, start zero / mean: see the test output (`test_reduced_start_and_centering.py`).
  Full decode, 400 training: start zero 2.25e-1 -> 8.4e-5 (mean), centred 9.3e-5 from either start.

## Traps met

- A closure manifold solved from `a = 0` is solved from `u = 0` (the POD is not centred): LSPG then stalls at
  0.2-0.7 whatever the metric. Start at the mean training coefficient (the TP's `u_ref`).
- `FeatureManifold(modes=B)` encodes with `B^T X u`: a closure whose `B` is not `[Psi_r | ...]` with the first `r`
  columns exactly `X`-orthonormal needs an `encoder=` (the first `r` entries here).
- `hyper_reduction="none"` is refused on a linear manifold (it is for a nonlinear one).
- `P` as a CG solve inside the Gauss-Newton (full decode, `energy.solve` differentiated through
  `custom_linear_solve`) is ~90 s for 100 parameters at 256 DOFs; use a dense `P` for such a small `N`.
- The metric must not be a static attribute of a model that is rebuilt: `ResidualDEIM.metric` is a string
  (report only), set only when a metric is given, so default models keep their treedef.

## Not done / open

- ECSW and the other hyper-reductions give no LSPG (`EmpiricalQuadrature`, `NonlinearTermDEIM`: Galerkin only).
- Time models on a nonlinear manifold with a metric: phase M4. `ReducedModel` LSPG needs a `ResidualDEIM`.
- No Jacobi/Chebyshev-type metric from the FOM preconditioner of a Krylov solve is wrapped: `MultigridInverse`
  takes a set-up `MG` only (the `per_solve` ones are set up on the solved scheme).
