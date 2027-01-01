# Time-dependent ROMs, phase T1 (2026-11-19)

Plan: `notes/rom_time_and_manifold_plan.md` (design in its "T1 status" section).
Files: `time_snapshots.py`, `time_bases.py`, `dynamics.py`, `residual.py`,
`physic_no.py`. Tests: `tests/test_jax/rom/test_time_rom.py` (19 tests, 33 s with
`-n 2`), `test_reduced_physic_no.py` (5 tests, 9 s); cases in
`tests/test_jax/helpers/rom_time_cases.py`. Math page: `doc_math/06`.

## Time is one more entry of the parameter

- A `TimeProblem` is a `ParametricProblem` whose parameter is `{"mu", "t"}`
  (`extend`). Nothing of phases A and B changed: pointwise data, `detect`,
  `TrainingData`, `OperatorEIM`, `EmpiricalQuadrature`, `NonlinearTermDEIM` are used
  as they are, fitted on the pairs `(mu_j, t_k)`. The "time axis" of
  `TrainingData` is the leading axis of the extended parameters.
- The FOM is `X_free v' = -free * R(lifting + v, t, mu)` on the homogeneous free DOFs.
  `X_free` is the L2 mass restricted to the free DOFs (identity on the constrained
  ones): its dense inverse is a child of `FOMField` (offline, small FOMs: O(N^2)
  memory). The FOM is stepped by an `ode_approx` flow, never by code of ours
  (`TimeSnapshots.compute(flow=ImplicitEulerFlow | Rk4Flow ...)`).
- The reduced field is `z' = -M_r^{-1} Phi^T R`, `M_r = Phi^T X Phi` with `X` the
  basis product (the L2 mass by default: `M_r = I`). The masked modes of an
  `r_max` basis get the identity (`apply_mask`).
- A flow is built from the field with `rom.flow(flow_cls, dt)`; its `dt` is an
  array leaf. The vector field is a pytree callable (`FlowTerm`): `_make_paramfunc`
  reads it live, so its leaves are traced and `dt`, weights, snapshots do not
  recompile. The plan's `GenericVectorFieldSpace` is the metriplectic field, not
  this one.
- `ReducedPhysicNO` rebuilds the flow from `rom.field` inside the propagator: a
  flow stored beside the ROM would hold the field twice (the duplicated-leaves bug
  of `VariablesDG` in July).

## Traps met

- `POD._snapshot_values` reads `.values` of a snapshot object as `(N, Ns)`: the
  time snapshots store `states` `(B, T, N)`, and `to_snapshots()` is the `Snapshots`.
- A shape coincidence hid a failed check of "no array of size N online": N = 81 =
  9 x 9 (a local 9-node closure block). The test uses N = 121.
- Heat with a source `s g(x)` and a diffusivity `kappa` has a rank-one stationary
  solution `(s / kappa) u_0`: a `LinearROM` stationary test needs `r = 1`.
- The heat trajectories span a 4-dimensional space numerically (projection 5e-16
  at `r >= 4`); the parametric DMD error is then the interpolation of
  `log(A_j) / dt` in `mu` (degree 1: 4e-4, degree 2: 6e-7), amplified by `1/dt` for
  a fast, nearly singular mode.
- A FOM advanced by RK4 and a ROM advanced by implicit Euler differ by the time
  scheme (7e-4 on Burgers): the comparison uses the same flow on both sides.
- The compile counter must not count its own eager operations (`w * 1.01`).

## Measured (CPU, x64)

Heat 2D (Q1 8x8, 8 training mu, 3 unseen, 30 implicit Euler steps, relative L2):

| basis | r=2 | r=4 | r=6 | r=8 |
|---|---|---|---|---|
| TimePOD | 1.46e-2 | 1.29e-3 | 1.53e-4 | 3.58e-5 |
| PODGreedy | 9.57e-3 | 1.46e-3 | 1.87e-4 | 4.09e-5 |
| NestedPOD (r_time = 4) | 1.46e-2 | 1.29e-3 | 1.68e-4 | 3.83e-5 |

- Heat r = 6: ROM 1.53e-4, projection of the FOM 1.15e-4.
- Nonlinear diffusion (Q1 8x8, implicit Euler), r = 3, 6, 9: ECSW (36 entities)
  5.54e-3, 1.13e-3, 1.39e-4; DEIM (75) 5.54e-3, 1.13e-3, 1.40e-4; projection
  3.99e-3, 8.80e-4, 1.12e-4.
- Burgers 1D (P1 32 cells), ECSW, r = 3, 6, 9: RK4 3.21e-3, 2.62e-5, 2.70e-7
  (17, 22, 25 entities); implicit Euler 3.29e-3, 2.81e-5, 3.26e-7; FOM advanced
  by the same flow; projection 2.55e-3, 2.15e-5, 1.93e-7.
- DMD heat (no source), fit on the first half, run over twice the window: 1.7e-14;
  map against the RK4 flow of the generator 4e-8. Parametric DMD, unseen mu: 6e-7.
- vmap against loop over mu: 1.4e-17. Compilations for a new mu, dt, t0, new ECSW
  weights, or rebuilt model on new snapshot values: 0 (compile counter on the run).
- Online cost: 200 RK4 steps of 6 parameters, 0.71 ms at N = 81 and 0.70 ms at
  N = 289 (2 sampled entities in both; OperatorEIM, linear heat).
- Build (offline) 0.6 to 1.9 s per model at these sizes (8 training parameters).
- NO wrapping: outside against inside, gap 0 (continuous projector, field at 9
  points, two problems; discrete projector, DOFs); `use_propagator=False`:
  no `scan` in the jaxpr.

## Not done / open

- Time-dependent Dirichlet data (the lifting may depend on mu, not on t; build
  refuses): `Phi^T X g'` is a full-size term to be given a reduced form.
- Optimized DMD (`method="optimized"` raises).
- Structures other than `generic` (T2); LSPG (T2); residual levels 2 and 3 (T2).
- `ReducedPhysicNO` trains nothing (`ndof() = 0`, a true `trainable` slot raises);
  the gate and the learned slots are T3. Only the field at the final step is
  decoded (`n_steps` static), one `ContinuousBatchedProjector` forward is data-only.
- FOM of `TimeProblem`: single FE/DG space, dense mass inverse (small FOMs);
  `mu` is an array `(B, p)` (the flows take arrays).
- `PODGreedy`: one scalar block only; time weights are uniform.
