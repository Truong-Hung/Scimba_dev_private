# Hyper-reduced autoencoders, phase HR1 (2026-11-19)

Plan: `notes/rom_hyperreduction_autoencoders_plan.md` (Romor-Stabile-Rozza, Cocola et
al.). User decisions D1-D8 accepted as recommended. User rule for this phase: one main
path per point, every other combination a clear `ValueError` naming the alternative (or
the `FullDecode` fallback stated O(N)); no full coverage. Nothing is trained here
(training = phase L, through the `Projector`).

## What was added (all new classes or keywords, defaults bitwise)

- `hyperreduction/points.py`: `PointSelector` (`source="residual" | "state"`),
  `DEIMPoints` (wraps `collateral._deim_indices`), `QDEIMPoints` (wraps
  `qdeim_indices`), `SOPTPoints` (`sopt_indices`, new), `GivenPoints`;
  `source_modes` (Euclidean POD of the free rows, NumPy SVD), `select_points`;
  `CollocationSample.from_modes(problem, mu, modes, n_points, points)`, `GappyPOD`.
- `hyperreduction/collocation.py`: `CollocatedResidual(ResidualDEIM)` (D1 subclass).
  Default points `QDEIMPoints(source="state")` (D2).
- `ResidualDEIM(points=None)` (HR1b): `None` keeps `method=`; source `"residual"` reads
  the collateral modes, `"state"` the solution POD. Its sampling part moved to
  `ResidualDEIM._fit_sample` (shared with the subclass), values unchanged.
- `ReducedTimeScheme(scheme="implicit_euler" | "bdf2")` (D6: no `Bdf2Flow`).
- `InnerProduct.field_scaled(spaces, snapshots, scale, measure)`.
- `manifold/local.py`: `transition_map(m1, m2)` (no container: M4).
- `manifold/stochastic.py`: `GaussianEncoder(mean, log_var, r, init_log_var)`.
- `manifold/sampled.py`: `SampledManifold`, `SampledFeatures`, `teacher_targets`;
  `TrialManifold.decode_is_exact` (class attribute, True; False on `SampledManifold`)
  and `report()["decode"]`, `["output_cost"]` (D8: both).
- `manifold/conv_autoencoder.py`: `CoefficientConvDecoder`, `CoefficientConvEncoder`
  (thin subclasses of the M3 `ConvDecoder` / `ConvEncoder` on the grid `(p,)`).
- `nonlinear.py`: build refusals for a `SampledManifold`, its report keys.

## Why these choices

- **The open point of the plan, checked in the code.** `NonlinearROM.build` checks only
  `projection in PROJECTIONS`; there is no ResidualDEIM-only test (the docstring says
  "ResidualDEIM only", the code does not enforce it: ECSW with LSPG fails later, at the
  first call of `HyperReduction.lspg`). `_check_manifold_hyper_reduction` accepts
  subclasses of `ResidualDEIM` (except `NonlinearTermDEIM`). So `CollocatedResidual`
  passes with no change; the refusal of Galerkin lives in `CollocatedResidual.fit`
  (`data.projection != "lspg"`) and in `galerkin()`.
- **`ReducedTimeScheme` was not "unchanged".** The plan said the scheme dispatches to
  `lspg_time` without change. It called `hyper.galerkin` at every iterate BEFORE
  branching, so a collocation (whose `galerkin` refuses) could not run. The
  `lspg_time` branch now skips that call; on the old paths the call fed nothing in
  that branch (dead code under jit), so the values are unchanged (hash, below).
- **Collocation sets `time_maps` always** (LSPG fits): `A = S_P^T X Phi` is `p x n`,
  cheap, and without it `ReducedTimeScheme` would take the `X^{-1}`-norm algebra of
  the residual DEIM, which is wrong for a collocation. `X` is `data.time_mass` when
  given, else the basis' product (the FOM mass of `ReducedModel`).
- **`weight` is the row-weight VECTOR** `(p,)` (ones, or inverse lumped mass), not the
  `m x m` matrix of the parent: `ReducedTimeScheme` only tests `weight is not None`.
- **S-OPT ties.** With one column every row has `S = 1` (the normalised determinant of
  a single entry). Ties go to the largest determinant, which keeps the selection
  invariant to a positive column scaling (the property Romor et al. want from S-OPT).
- **DEIM / Q-DEIM over-collocation** reads the first `m` modes of a longer POD; above
  the rank of the source snapshots it is refused with a message naming
  `SOPTPoints`. Met at once in `ResidualDEIM(oversampling=2, points=QDEIMPoints(
  "state"))`: 31 points asked from 8 solution snapshots.
- **`SampledManifold` goes through the existing closure route** (`closure_fit`, proxy
  basis, `retarget`, `ClosureDecoder.with_features`): its `feature_map()` is
  `SampledFeatures(phi_s, closure)` whose `at(z, index)` gathers in `phi_s(z)`. The
  closure the hyper-reduction retargets on is the sample's (same `closure_indices`,
  same sorted set), so `at` receives the whole closure in order.
- **Bitwise needs the identity gather removed.** `phi_s(z)[arange(n_s)]` gave a 1-ulp
  difference (2.1e-16) against the full decoder's solve (XLA fuses the gather
  differently); `SampledFeatures.at` returns `phi_s(z)` itself when the positions are
  the identity, and the solve is then bitwise.
- **`field_scaled` multi-component.** A consistent mass is shared by the components
  of one space (`fe_mass` applies the same local mass to every component): two
  components with different scales are refused (use `measure="lumped"` or one space
  per field). One space returns the scaled product itself (unit scales: `l2`
  bitwise), several spaces a `block` product.
- **`transition_map` solves the Gram** `(B2^T X B2)^{-1} B2^T X B1`: equal to the plan's
  `B2^T X B1` for an `X`-orthonormal `B2`, and right for a non-orthonormal feature
  basis (`FeatureManifold.feature_basis()` is not orthonormal).
- **`GaussianEncoder.log_var = trainable(True)`**: the learned constant is the only
  declared field; `n_trainable(enc) == n_trainable(mean) + r` (tested).

## Measured (tests `test_points.py`, `test_collocation.py`, `test_hr1_time_and_maps.py`)

- Collocation on all 39 free rows = full-decode LSPG in the identity metric
  (closure manifold, nonlinear pulse 40 cells): 2.7e-15.
- Linear pulse, 7 rows (Q-DEIM state and S-OPT): the dense `lstsq` of the sampled rows
  to 2.7e-15.
- `SampledManifold` with `phi_s = ClosureDecoder(full.phi, closure)` vs the full
  decoder's `CollocatedResidual` solve on the same sample: bitwise (0.0).
- Online system: largest intermediate dimension 32 at N = 41 and N = 161 (16
  entities, 8 rows).
- S-OPT greedy / exhaustive optimum (N = 8, k = 2, m = 3): 0.999.
- Sample of 6 Q-DEIM points (P1, 40 cells): closure 18 DOFs of 41, 12 cells.
- BDF2, Burgers r = 5, final time 0.04, 10 -> 20 steps against 160: error ratio 4.04
  (Galerkin ECSW), 4.05 (LSPG residual DEIM), 4.04 (collocated LSPG); implicit Euler
  2.14 in all three.
- `field_scaled` POD (scales 1 and 1e4) vs the rescaled POD multiplied back: 2.6e-16.
  Unscaled, the second field holds 1.0000 of the norm of every mode.
- Pulse r = 4: collocated LSPG errors about 0.30 (Q-DEIM state, 8 rows), 0.32 (S-OPT,
  12 rows), residual DEIM 0.30: the error of a 4-mode POD of a moving pulse.
- Bitwise against HEAD (065582f37 + 719f11a30), hash of 8 outputs: residual DEIM LSPG,
  Q-DEIM Galerkin, NonlinearTermDEIM, closure manifold LSPG, time LSPG, time LSPG with
  a metric (`time_maps` path), time Galerkin ECSW, `InnerProduct.l2`.

## Not done / open

- Compile count for two `GivenPoints` of equal size (plan test 2.3 (iv)): NOT met and
  not testable now. The plan (`sample_plan`) and the picked entities are static NumPy:
  a new selection recompiles. It is the HR2 traced-plan decision (D3).
- `SampledManifold` in time: refused by the existing rule until M4.
- `LocalManifolds` container: M4. Teacher-student training, the VAE loss: phase L.
- `AdaptivePoints` (C-UP): HR2.
- `CollocatedResidual` with a `residual_metric`: refused (the metric needs residual
  modes). `row_weights` offers identity and inverse lumped mass only.
