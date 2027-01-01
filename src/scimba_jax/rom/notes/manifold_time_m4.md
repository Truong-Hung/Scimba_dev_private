# Time models on nonlinear manifolds, phase M4 (2026-11-20)

Design: `notes/rom_time_and_manifold_plan.md`, "M4 design (2026-11-20)" (user decisions
D1-D7 all accepted). File: `manifold/time.py`, thin branches in `dynamics.py`
(`build(manifold=)`, `encode` / `decode*` / `initial*`, `vector_field_space`),
`time_scheme.py` (`time_system` extracted, manifold branch), `residual.py` and
`learned_dynamics.py` (`field.coordinates`). Tests: `test_manifold_time.py`
(19 tests, Burgers 1D and Allen-Cahn 2D, ~45 s with `-n 2`).

## The algebra is the basis one in feature coordinates

- The time term is linear in `u`, so in `c = phi(z)`: `X (u - u_b) = X B (c - c_b)`.
  `time_scheme.time_system` (extracted from `ReducedTimeScheme._implicit`, bitwise
  for a basis) runs on `(c, c - c_b)` with `M_B = B^T X B`, then
  `manifold.elliptic.pull_back` gives `T^T F_c` and `T^T K_c T` (+ the second-order
  term for Galerkin: exact Newton, D2; LSPG / collocation: Gauss-Newton).
  `manifold_system` uses the same `pull_back` (unchanged values).
- BDF2: the base point is taken in the coordinates, `(4 c_n - c_{n-1}) / 3`; the
  iteration starts at `(4 z_n - z_{n-1}) / 3` (equal to the base point for a basis,
  so the basis path is unchanged).
- The field `ManifoldVectorField` holds the MANIFOLD (its network once in the model
  pytree); `ReducedModel.manifold` is a property of the field (setter copies the
  field, so `LearnedReducedModel.gated` can freeze the networks).
  `ReducedVectorField.coordinates(z) = z` keeps `collocated_rows` and
  `physics_rows` (loss 3 of T3) one code for both.
- Route B (`modes=None`): `closure_fit`, collocation only; Galerkin needs `J^T X J`,
  which the closure does not give, so ECSW / ResidualDEIM are refused there with
  the alternative named (D3). `FullDecode` in time: `FullDecode.system(base=, dt=)`
  adds `X (v - base) / dt` to the residual; its field reads `J^T X J` (`O(N)`).
- Initial state (D4): `initial="encode"` (default, bitwise), `"project"`
  (`PROJECT_ITERATIONS = 4` Gauss-Newton steps on `||decode(z) - v||_X`; route A in
  `O(m r^2)` per step after one `B^T X v`), an array `(r,)` / `(B, r)`, a function of
  mu. On a basis `"project"` is the encoding.
- Structures (D5): `gradient_flow` on the manifold (metric `ManifoldMetric`,
  `(T^T M_B T)^{-1}` by the callable `metric=`); `hamiltonian`, `noncanonical`,
  `semilinear` refused by `check_structure` with the alternative.

## Traps met

- BUG (M1, found here): `quadrature._tangent_columns` called `_fill` with one
  leading slice, so the group slice landed on the row axis: the rows past the
  number of entities of a group were never written (`np.empty` garbage, seen as an
  overflow warning in the NNLS scaling) and several groups were mixed. Correct by
  luck for one group with at least `r^2` entities (the M1 2D tests). Fixed (two
  leading slices); Burgers r=6 ECSW tangent route now picks 24 entities instead of 32.
- `jacfwd(..., has_aux=True)` to get `phi` and `T` in one pass was SLOWER (RK4,
  3 mu x 100 steps: 3.3 ms against 2.7 ms for two calls): kept two calls.
- `Cholesky` instead of `solve` for `T^T M_B T`: no gain (2.57 / 2.59 ms).
- Offline build: the tangent route vmapped the manifold tangent EAGER and gathered
  the batch leaves eager (49 compilations per build). Two module-level jits
  (`_tangent_matrices`, `_take_rows`) and one for the training pieces: 8
  compilations, 0.73 -> 0.46 s (also helps stationary M1 builds).
- `ImplicitEulerFlow` (the Newton of `ode_approx`) differentiates the whole field,
  network second derivatives included: 7.5 ms against 2.9 ms POD (tanh MLP). The
  discrete `ReducedTimeScheme` Galerkin is the implicit path to use (2.9 vs 2.2 ms).

## Measured (CPU, Burgers 1D, r = 6, 3 mu x 100 steps, POD + tanh MLP, route A)

| brick | programs (first call) | recompilations (mu, dt, t0, z0, weights, HR) | POD | manifold | N=33 vs N=257 |
|---|---|---|---|---|---|
| RK4 trajectories (ECSW 16) | 1 + initial | 0 | 1.18 ms | 2.60 ms | 2.60 / 2.70 |
| IE flow 3 Newton | 1 | 0 | 2.85 | 7.63 | 7.63 / 7.31 |
| Galerkin IE 2 it | 1 | 0 | 2.16 | 2.85 | 2.85 / 2.94 |
| Galerkin BDF2 2 it | 1 | 0 | 2.15 | 3.18 | 3.18 / 3.18 |
| LSPG (ResidualDEIM) IE / BDF2 | 1 | 0 | 3.48 / 3.48 | 4.03 / 4.21 | same |
| collocation IE / BDF2 | 1 | 0 | 1.98 / 1.92 | 2.53 / 2.68 | same |
| initial encode / project | 1 / 1 | 0 | 0.07 | 0.09 / 0.12 | same |
| decode_states | 1 | 0 | 1.65 (eager) | 0.11 (jit) | 0.11 / 0.15 |

vmap = loop to 1e-16 (rk4, Galerkin, collocation). Batch of 16 against a loop of 16:
RK4 x2.2, Galerkin x2.9, collocation x1.2 (POD: x1.6, x2.9, x1.0). No intermediate of
the FOM size (N = 37) in a field call, a Galerkin step or a collocated BDF2 step.

Validation: disguised linear manifold = POD ROM to 1e-15 on every path (RK4, IE
flow, Galerkin / LSPG / LSPG in a metric / collocation, IE and BDF2, route B
collocation, ECSW with the POD weights); full decode = unreduced Galerkin to 7e-16
(field) and 2e-16 (implicit step); SampledManifold in time = full decoder on its
sample, bitwise. Quadratic closure against POD at r = 4 (Burgers, no training):
2.4e-4 against 5.5e-4 (flow and scheme); at r = 6, 1.3e-5 against 2.8e-5.
Gradient flow (Allen-Cahn, closure r = 3): structured = Galerkin to 4e-16, energy
decreasing at every step.

## Online cost of route A: the ECSW on the entities' tangent columns (2026-11-20)

- Before: `hyper.galerkin(problem, mu, c)` assembled `K_c = sum_e w_e <G_e, D_e>` (n x n, `n^2 k` per
  entity) and `pull_back` formed `T^T K_c T`: route A cost a POD of n modes (training_l.md).
- `G_e` lives on the few DOFs of entity e: `G_e = B_e^T g_e(D) B_e`. Offline (`quadrature.tangent_factors`,
  eager numpy, at `_read` on the tangent route only), one SVD per entity of `[H_e, G_e (test side), G_e
  (trial side)]` gives `Q_e` (n x rho, orthonormal, the row space of `B_e`, rho = 2 for P1 1D cells) and the
  core `C_e = Q_e^T G_e Q_e` (rho x rho x k). Generic: no DOF indexing of the scheme (FEM, DG, faces,
  several spaces alike). Online `T^T K T = sum_e (Q_e^T T)^T C_e(w_e D_e) (Q_e^T T)`: one product `T^T Q`
  with the `(n, n_sel rho)` columns side by side, the rho x rho products elementwise, one final product.
- API: `HyperReduction.galerkin_tangent(problem, mu, a, tangent) -> (rho (n,), T^T J T (r, r))`, default
  `galerkin` then `T^T J T` (every other hyper-reduction, and an ECSW not fitted in the tangent space or
  without gain: `tangent_maps` None). `galerkin` itself is unchanged (bases, linear manifolds, every
  existing caller bitwise). The residual stays in the features (the second-order term and the time residual
  `M_B (c - c_b) / dt + rho` need it), from the unchanged `maps_n`: only the Newton matrix is factored.
- Callers switched: `manifold_time_system` (Galerkin, IE and BDF2: `T^T M_B T / dt + T^T K T` +
  `second_order`) and `manifold_system` (stationary M1 Galerkin). LSPG / collocation keep `time_system` +
  `pull_back` (ECSW is Galerkin only). The field (`__call__`, `residual`) reads `rho` only (unchanged).
  `gradient_flow` = field + `ManifoldMetric`: unchanged.
- Rank tolerance `TANGENT_RANK_RTOL = 1e-10`: the maps come from pullbacks with a rounding floor near 1e-13;
  `matrix_rank`'s `eps max(shape)` kept that floor (rank 10 instead of 2 on 801 DOFs, caught by
  `test_online_cost_does_not_depend_on_the_fom_size`); smallest true singular value met 1.8e-5.
- Traps: the einsum `"ear,eab,ebs->rs"` (batched 2 x 2 dots) cost 0.7 ms per iteration, the elementwise
  form 0.25 ms; a jitted probe with captured arrays is constant-folded (0.003 ms: meaningless); patching a
  function under a cached jit needs `jax.clear_caches()` or the old program runs.

Measured (CPU, Burgers 32 cells, r = 3, B = 12 POD modes, MLP 32, ECSW 27 cells, 3 mu x 100 steps,
Galerkin, trained example): per Newton iteration POD r = 3 0.50 ms, POD r = 12 2.61 ms, autoencoder 2.65 ->
0.99 ms; 3 iterations + decode 9.72 -> 3.39 ms (POD r = 3 1.74 ms); error 4.934164e-4 both (gap 4e-15). Untrained
network, IE and BDF2: 2.89 -> 1.08 and 2.87 -> 1.06 ms per iteration. Feature assembly against tangent
assembly (`test_ecsw_tangent_assembly_is_the_feature_assembly_pulled_back`): residual 0, matrix 9e-16,
trajectories 1e-15. Disguised linear manifold = POD to < 1e-12 (unchanged test). Compilations: 1 at the
first call, 0 for new mu and new weights; vmap = loop 6e-15. Offline: the factors are numpy (0
compilation). Floor left: the network (`phi`, `T`, second order, ~0.35 ms per iteration) and `rho` in
the features (~0.3 ms with the entity evaluation).

## Not done / open

- Route B Galerkin hyper-reduced (ECSW on mass and residual entity rows), route B
  `ResidualDEIM`, `LocalManifolds` in time, adaptive points, Hamiltonian /
  non-canonical on manifolds, per-mu centring, `closure=` on a manifold scheme:
  refused, after M4.
- The POD `decode_states` is still eager (1.65 ms against 0.11 ms jitted): a jit
  there changes nothing numerically but was left to keep the basis path bitwise.
- The field costs about twice the POD one on route A with a network (`phi`, `T`
  and a small solve per evaluation); the network cost, not the hyper-reduction.
- `ResidualDEIM` / `CollocatedResidual` (LSPG) still form `H_c` (n x n) then pull back; the entity
  idea does not apply as is (rows of `X^{-1}`-weighted residual, not entity sums).
