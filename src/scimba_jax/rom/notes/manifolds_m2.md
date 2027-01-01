# Feature manifolds with networks, phase M2 (2026-11-19)

Plan: `notes/rom_time_and_manifold_plan.md` ("M2 status"). Files: `manifold/base.py`
(`FeatureManifold` made concrete, `SpaceBasis`, `closure_indices`), `manifold/networks.py`
(`NetworkFeatures`, `ClosureDecoder`), `manifold/elliptic.py` (`FullDecode`, `closure_fit`,
`manifold_galerkin_residual`), `retarget` on the hyper-reductions, the manifold branches of
`nonlinear.py` (`features`, `proxy_rank`, `report()`, `hyper_reduction="none"`). Tests (`-n 2`):
`test_feature_manifold.py` (21 tests, 41 s), `test_feature_manifold_physic_no.py` (16, 12 s).
Helpers `tests/test_jax/helpers/rom_feature_cases.py`. Math page `doc_math/09`.

## One class, `FeatureManifold(phi, modes=None)`

- `decode(z) = B phi(z)`. `modes`: a reduced basis, an `(N, n)` array (+ `space=`), or `None`
  (`B = Id`, `n = N`, never stored: `feature_modes()` raises, the `basis` slot holds a
  `SpaceBasis` with the spaces, `X` and `N` only). `phi`: a `FeatureMap` or any scimba network
  (wrapped by `NetworkFeatures`, `r=` required unless `phi` is the identity). `encoder`: a network
  `E_theta` applied to `Phi^T X u` (modes) or `u` (no modes); none = the exact `Phi^T X u`, refused
  if it does not give `r` entries. `free=` zeroes the Dirichlet DOFs of a decoder with no modes.
- `LinearManifold` and `PODClosureManifold` are untouched subclasses (outputs bitwise unchanged);
  `FeatureManifold(IdentityFeatures(), basis)` is `is_linear` and `resolve_manifold` replaces it by
  its basis, so a model on it is the model of the basis, bitwise.
- Writing rule (docstring, page 09 section 2): the linear fixed part goes into `B`.

## Hyper-reduction, three routes

1. `B` given: M1's route, unchanged (hyper-reduction fitted on `B`, the online programs take `phi`).
2. `modes=None` + ECSW / residual DEIM: `closure_fit`. `B = Id` so `J^T R = sum_e J^T R_e` with
   `R_e` supported on the closure of `e`: the quadrature `sum_E w_e E_C^T R_e` with the decoded
   closure `E_C^T u(z)` as features IS the hyper-reduced `J^T R`. The sample is not known before
   the fit, so: (1) a proxy basis (POD of the decoded training states and of the tangent columns
   `J(z_k)`, `proxy_rank=16` modes) goes to the existing fitter, which picks the entities and the
   ECSW weights; (2) `retarget(data)` re-reads the same sample on `E_C` (the selection of the closure
   DOFs, built dense `N x |C|` offline): ECSW recomputes the entity maps and the sampled rows with the
   weights kept, `ResidualDEIM` re-runs its (deterministic) fit and checks the plan is the same.
   Online the features are `ClosureDecoder`: `free[index] * phi.at(z, index)`, `phi.at` = the rows
   of the last layer of an MLP (`masked_rows`), a full decode and a gather otherwise.
3. `hyper_reduction="none"` -> `FullDecode`: the exact `J^T R` and its `jacfwd` Jacobian
   (`manifold_galerkin_residual`, factored out of the M1 reference), LSPG by Gauss-Newton in
   `X^{-1}`. Allowed on every manifold; the report says `online_cost = O(N)`.
   `NonlinearROM.report()` also says `O(N)` for a sampled model whose decoder is not masked.

## Traps met

- **The same network twice in the model pytree.** The first design kept the `ClosureDecoder` (with the
  network) beside `rom.manifold` (and `FullDecode` held the manifold): the same weight arrays twice among
  the parameters, refused by the partition of the trainable parameters ("the same array object is an
  ACTIVE parameter in two places") as soon as the ROM went into a NO. The ROM keeps the closure WITHOUT
  the network (`features=None`) and the online program completes it with the manifold's (`with_features`);
  `FullDecode` reads the manifold from the online model. The M1 duplication bug in the memory notes
  (trial and test basis) is the same family.
- **Dirichlet DOFs of a decoder with no modes.** The POD modes are zero there; an MLP is not. `free=`
  multiplies the decoded field (and `decode_at`, gathered at the closure only).
- **Test fixtures mutated by a test.** The no-recompilation test replaces the network weights; it works on
  a `copy.copy` of the manifold, not the module fixture.

## Measured (moving pulse, P1, r = 4, 40 training mu, networks SET to a known map)

- `FeatureManifold(identity, Phi)`: decode, encode, tangent and the solve bitwise equal to `LinearManifold`.
- POD + MLP: decode vs `Phi phi(z)` 0; tangent vs autodiff < 1e-12; `decode_at` vs rows of `decode` 0;
  ECSW(all entities) `F`, `J` vs unreduced `J^T R` 5.0e-16; near-identity network (`tanh(0.5 z)/0.5`):
  error 2.470e-1 = the POD ROM's, 39 cells.
- Full MLP: tangent vs central differences 2.2e-10; `decode_at` vs full decode 0 (masked and unmasked
  fallback); ECSW(all entities) on the closure `F`, `J` vs unreduced 3.3e-16; sampled solve vs full-decode
  solve: ECSW Galerkin gap 4.4e-10 (60 cells), residual DEIM LSPG 3.6e-6 (72 cells); strongly nonlinear map
  `tanh(3 z)/3`: ECSW vs full decode 2e-9; `tanh(6 z)/6`: 5e-10 (the LSPG Gauss-Newton fails to converge
  for both the sampled and the full model there: a property of that map, not of the route).
- vmap vs loop: 1.6e-16 (ECSW), 2.4e-15 (DEIM LSPG), 4.2e-17 (POD + MLP). Compilations on new mu, new
  network weights, new ECSW weights: 0. Gradient in mu vs finite differences 4.8e-11.
- Online cost, 16 mu, N = 201 -> 801: `decode_at` 5.0 -> 6.2 ms (60 entities, largest intermediate
  dimension 120 -> 120, no array of size N); no hyper-reduction 4.5 -> 11.0 ms (largest dimension
  400 -> 1600, i.e. 2N). At N = 201 the full decode is not slower than the sampled one: the gain shows with N.
- NO wrapping (4 configurations: POD + MLP ECSW, full MLP ECSW / none / DEIM LSPG): outside = inside
  to 1e-12, wrapped = the model's own solve, no `while` with `use_propagator=False`.

## Not done / open

- The networks are not trained: accuracy statements are those of a network SET to the POD map, equal to the
  linear ROM's by construction. Whether a trained autoencoder gains anything is phase L.
- `closure_fit` chooses the sample on a proxy span (training states + tangents at the training `z`). A decoder
  whose tangent leaves that span at a new `z` is not validated; `proxy_rank` is a knob (16 by default).
- `E_C` is a dense `N x |C|` array offline; a sparse selection would remove it.
- `ndof()` of `ReducedSolvePhysicNO` still returns 0 (the manifold weights are not in the gate; T3).
- Only `EmpiricalQuadrature` and `ResidualDEIM` (and `"none"`) on a nonlinear manifold; CNN / GNN `phi`
  (receptive field, k-hop) are M3 and plug into `FeatureMap.at`.
- Time models on a manifold (`ReducedModel`, `ReducedTimeScheme`) stay M4.
