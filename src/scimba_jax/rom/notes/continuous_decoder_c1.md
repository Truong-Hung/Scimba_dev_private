# Continuous decoder, phase C1 (2027-01-01)

Files: `manifold/continuous.py` (`CoordinateFeatures`, `ContinuousDecoderManifold`,
`dof_coordinates`, `least_squares_latent`), `manifold/continuous_encoders.py` (`PointNetEncoder`,
`PODCoefficientEncoder`, `AutoDecoderLatents`), `manifold/continuous_training.py` (optax loop),
`manifold/continuous_io.py` (`save_model` / `load_model`). Tests (`-n 2`, 32 tests, ~75 s on 2 vCPU):
`test_continuous_decoder.py` (T1-T12), `test_continuous_encoders.py` (U1-U6),
`test_continuous_io.py` (S1-S4). Benchmarks P1-P3: `tests/test_jax/helpers/rom_continuous_cases.py`.
Experiments: `experiments/continuous_decoder/` (driver, tracking, article assets).

## Summary before coding (what was there, what was missing)

1. `FeatureManifold(phi, modes=None, space, r, encoder, free)` is already the trial manifold of a
   full decoder: `decode = free * phi(z)`, tangent by autodiff, `decode_at` through `phi.at`.
2. `NonlinearROM.build(problem, None, mus, manifold=..., projection=..., hyper_reduction="none")`
   gives Galerkin (`J^T R`, Newton + Armijo) and LSPG (Gauss-Newton in `X^{-1}`) through `FullDecode`.
3. `decodes_in_full` already treats any `FeatureMap` overriding `at` as a masked decoder: a coordinate
   decoder with its own `at` gets an `N`-independent online cost in `report()` with no edit elsewhere.
4. `closure_fit` (ECSW / residual DEIM) reads the closure DOFs through `phi.at(z, index)`, numpy `index`.
5. `build` calls `manifold.coefficients(snapshots)` (= `encode`) even with `n_iterates=0`: a model with
   no encoder network (the auto-decoder) needs an inference encoder.
6. Phase L (`CoderSpace`, `coder_projector`) fits decoders `z -> (N,)` on whole fields; a decoder of
   `(z, x)` trained on random points does not fit it (see decision below).
7. DOF coordinates: `VariablesFE.boundary_dof_positions(np.arange(N))` returns every node position
   (Cartesian and unstructured Lagrange maps); no dedicated helper existed.
8. P3 is buildable: `gmsh_quad_disk(hole=0.25)` names `"outer"` / `"inner"`, `Robin(beta, g)` is
   `A grad u . n + beta u = g` with the outward normal of the domain.
9. Missing: the coordinate decoder, the encoders, a training loop, save/load, the benchmarks.
10. Environment: `jaxlib >= 0.10` has no Intel-macOS wheel; the work ran in a Linux sandbox
    (2 vCPU, 7 GB, JAX 0.12.2 CPU, float64).

## Design

- `CoordinateFeatures(network, coordinates, r, scale)`: `D(z, x) = scale * network([z; x])[0]`;
  `__call__` = vmap over the static `(N, d)` numpy coordinates; `at(z, index)` evaluates the
  network at `coordinates[index]` only (T1 checks no intermediate has size `N`); `evaluate(z, points)`
  is the mesh-free use. `scale` (the max of the training fields) keeps the network output O(1).
- `ContinuousDecoderManifold`: thin constructor around `FeatureManifold(phi=CoordinateFeatures,
  modes=None)`; checks the coordinate count against `N`; `encoder="least_squares"` encodes by
  `ls_iters` damped Gauss-Newton steps through the decoder itself from `latent_mean` (no second copy
  of the weights in the pytree).
- Encoders read the homogeneous field `u - lifting`. PointNet: shared `h(x_i, u_i/s)` widths
  (64, 128, 256), tanh, pooling `mean+max` (or `max`, `mean`), head (128) -> `r`; `mask=` pools over
  the kept points (U2: equal to the explicit subset to 1e-12). POD: `g(Phi^T X u / s)`, 32 modes
  (or `n_train`), head (64, 64); a mask zero-fills the dropped values (contrast only).
- Training (`continuous_training.py`, decision): an optax Adam loop, cosine decay, per step `B=16`
  snapshots x `P=512` random DOFs for the decoder loss; PointNet reads 512 random DOFs of which a
  fraction U(0.3, 1) is kept (augmentation with static shapes). Loss = relative DOF MSE
  + `lambda_mu ||z - mu_tilde||^2` (+ `1e-4 ||z||^2` for the auto-decoder, latents at 10x the
  learning rate). Best checkpoint on the validation split only; stage 2 = the decoder frozen in the
  returned manifold. One seeded numpy generator: bitwise deterministic on CPU (T12).
- Save/load: npz (JAX key paths as keys) + `.pth` flat tensor dicts (`weights_only=True`) +
  `spec.json` (constructor arguments, r, scale, coordinate shape + sha256, metadata). `load_model`
  refuses another mesh (shape or hash) or an inconsistent `r`.

## Traps met

- **LSPG first-order condition.** The stationarity of `||R(z)||^2_{X^{-1}}` is
  `(dR/dz)^T X^{-1} R = (K J)^T X^{-1} R`, not `J^T X^{-1} R` (`J = d decode / dz`). T4 first used the
  latter and failed (norm 0.72) on a converged solve.
- **A random network is not a usable test decoder.** Its least-squares mean latent was NaN and the
  manifold Galerkin system ill-posed; T4-T6 use `PerturbedModalNetwork` (POD map + 0.05 x a tanh MLP).
- **ECSW refuses LSPG** (the `X^{-1}` normal equations are not a sum over cells): the POD-LSPG
  baseline goes through the same `FullDecode` route as the decoder (`cc.pod_manifold`, POD modes as a
  `FeatureMap` with `modes=None`, not resolved to the basis), exact for both projections.
- **P3 has numerical rank 2**: POD with `r > 2` is refused (`_check_no_zero_mode`); the baseline
  stops at the rank and records it.
- **P2 tensor**: `det D = eps (x^2 + y^2)^2`, singular at the corner (0, 0) only; T11 checks SPD on
  the closed square minus that corner.

## Measured

- Linear decoder (`ModalNetwork`, POD modes looked up at the nodes) vs the linear reduced solve,
  P3: Galerkin 2.2e-16, LSPG 3.9e-16, converged in 1 iteration (T3). P3 POD r = 2 vs FOM on the
  test split: 1.9e-15 (Galerkin), 1.8e-15 (LSPG); r = 1: 1.2e-2 / 2.0e-2.
- First trained run (P3, POD-coefficient encoder, r = 1, 6000 steps, discarded for the 12000-step
  grid): reconstruction 2.3e-3, Galerkin 3.2e-3, LSPG 4.3e-3, validation still decreasing at the
  last step (training-limited), 3-4 Newton iterations, 25 ms online vs 0.62 s per FOM solve.
- Full experiment numbers: `experiments/continuous_decoder/RESULTS.md` and `article_assets/`.

## Not done / open

- The Sobolev (derivative) loss term is not implemented (weight 0, recorded in every config).
- Fourier features of the decoder input: not used (`"fourier": null` in the spec).
- Collocation residual on arbitrary points (design item E): not done.
- ECSW/DEIM on the trained decoder through `closure_fit`: validated in T5 (ECSW, all entities, gap
  < 1e-8 on a perturbed modal decoder) but not measured on the trained models.
- `rom/__init__.py` exports no manifold class; the new names are exported from `rom.manifold`
  (as the other manifolds), checked in `test_public_api.py`.
