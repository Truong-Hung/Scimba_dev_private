# Training, phase L (2026-11-20)

Plans: `notes/rom_time_and_manifold_plan.md` ("L status"), `notes/rom_hyperreduction_autoencoders_plan.md`
(sections 4, 6.9, "Status of L"). Files: `training.py` (new), `learned_dynamics.py`
(`data_projector`, `LatentLossResidual(model_type=)`, `project_learned(start=)`), `dynamics.py`
(`decode_states` of a basis jitted). Tests: `tests/test_jax/rom/test_training_l.py` (8 tests, Burgers 1D
24 cells, ~8 s with `-n 0`). Example: `examples/examples_jax/rom/burgers_trained_autoencoder.py`.

## Every network goes through the Projector, as the T3 propagators

- The coders of a manifold are an approximation space, `CoderSpace` (inputs `(u, z)`, `model_type="u_z"`,
  one variable per loss), and their losses are data residuals; `coder_projector` builds the `Projector`
  with the SAME builder as T3 (`learned_dynamics.data_projector`, extracted from `learned_rom_projector`:
  same objects for `t_z_mu`, T3 tests unchanged), `project_learned` / `learned_losses` are reused as is
  (the space answers `learned_model()`). ENG by default, any `Projector` optimiser by name.
- Losses: `"reconstruction"` `D(E(x)) - x` with `x` what the encoder reads (`encoder_input`: `B^T X u`
  with modes, `u` without, `P_s u` for a `SampledManifold`) and `D` the decoder side (`decoder_output`:
  `phi`, `free * phi`, `phi_s`); with an `X`-orthonormal POD `B` the residual in coefficients is the
  `X`-norm of the decoded error. `"decoder"` `D(z) - y` on given codes (teacher-student:
  `teacher_targets`). `"kl"` `sqrt(beta/2) [m; g(log s^2)]`, `g(v) = sign(v) sqrt(e^v - 1 - v)` written
  `v sqrt(q(v))` with `q` by its series near 0 (smooth, finite gradient at `s = 1`): its squared norm is
  `beta KL` exactly (1.2e-16).
- VAE noise: `eps` is DATA (the `z` input of the reconstruction loss, drawn by `coder_data(key=,
  n_draws=)`), not a key inside the loss: a new draw is new data of the same size (the compiled loss
  takes it, 0 compilation); training on a new draw needs a new `Projector` (below).
- Stages (the schedule): stage 1 the coders (`CoderSpace`), stage 2 the propagator with the coders frozen
  (`LearnedReducedModel.gated(propagator=True)`, T3). No new mechanism.
- Training the time model of a trained manifold = the projected M4 model (nothing to train) or a learned
  slot of T3 (`LearnedReducedField` / `LearnedReducedFlow`, losses latent / decoded / physics); the physics
  loss reads the collocated residual of a `ReducedModel` built on the manifold (M4).

## Paths that were not the Projector

- `hyperreduction/learned.py` trained with `natural_gradient_fit` (a hand-written Levenberg-Marquardt
  loop): PORTED 2026-11-20 to the `Projector` (`FitSpace` + `data_projector` + `project_learned`),
  `natural_gradient_fit` removed (notes `nonlinear_rom.md`).
- M1-M3 train nothing: `PODClosureManifold.fit` is a closed-form Tikhonov solve (no network), the M2/M3
  networks were SET to known maps in the tests.

## Traps met

- `project_scan` returns before the computation ends (async dispatch): a timing must block on the trained
  leaves (`block_until_ready`), or 200 epochs look like 0.4 s.
- ENG cost is the `(P, P)` Gram: 3151 weights (two hidden layers of 32) and 9696 residual rows took
  ~1 s/epoch; one layer of 32 (1039 weights) 52 ms/epoch and a better error. Keep the coders small.
- A NEW `Projector` compiled its training again (2 programs; 4 with a new sample draw) while its data
  samplers held the data as static leaves. Since 42ea696ac (`DataSampler` / `TensorizedSampler` pytrees
  with dynamic data, losses and evaluator compared by value): 0 compilation for a projector built alike
  and for new data values of the same size (`test_no_recompilation_for_new_weights` asserts it).
- `ReducedModel.build` on a manifold with other weights refits the ECSW (the entity count may change, so
  new shapes): to move weights online, swap the manifold of a built model (`model.manifold = ...`, the M4
  setter), 0 compilation.

## Measured (CPU, 2026-11-20; another agent's runs were on the machine)

- Example (Burgers, 32 cells, 8 training / 3 unseen mu, 100 steps, r = 3, B = 12 POD modes, two tanh MLPs
  of 32): 1039 weights, 200 ENG epochs 10.4 s (52 ms/epoch), loss 8.3e-1 -> 2.6e-8, 3 programs at the
  first call, 0 at the second. Unseen mu, Galerkin implicit Euler 3 Newton + ECSW: POD 3.29e-3,
  autoencoder 4.93e-4. Online 3 mu x 100 steps + decode: POD 1.73 ms, autoencoder 9.50 ms (3.39 ms
  since the entity tangent assembly, below).
- Tests (Burgers 24 cells, r = 2, B = 8): gradient of the `Projector` against a central difference
  2e-10 to 4e-9 for every loss (autoencoder, VAE with `log_var`, sampled decoder, student, learned field
  and flow with latent + decoded + physics on manifold coders); losses fall by 1e-2 to 1e-7; AE 1.60e-3
  against POD 3.36e-3 on unseen mu; sampled decoder Gappy-POD output 7.3e-4 on unseen mu; student 3.6e-4
  from its teacher; 0 compilation for new weights (training and online) and a new noise draw.
- `decode_states` of a basis (`concrete_jit`, the idiom of the variables' evaluation): batch 3 x 101 x 37
  1.53 -> 0.108 ms, one trajectory 1.03 -> 0.104 ms, bitwise (sha256 equal), 0 compilation for new z.

## The online cost of route A was that of a POD of n modes (lever DONE 2026-11-20)

Burgers, one Newton iteration, 3 mu x 100 steps: POD r = 3 0.68 ms, POD r = 12 4.74 ms; route A with
B of n modes and an MLP: n = 3 0.91 ms, n = 12 4.84 ms (4.70 ms with 4 hidden units, 5.43 ms with 128),
n = 24 9.44 ms. Gauss-Newton instead of the exact Newton (no second derivatives of `phi`): 8.96 against
9.43 ms. So the network was not the cost: the hyper-reduced system was assembled in the `n` features
(`rho`, `K_c` of size n, n x n per entity) then pulled back by `T`.

Done: the ECSW assembles `T^T K T` entity by entity on the entity's own tangent columns
(`EmpiricalQuadrature.galerkin_tangent`, design and numbers in `manifold_time_m4.md`, "Online cost of
route A"). Example, trained autoencoder (same machine, same run): per Newton iteration 2.65 -> 0.99 ms
(POD r = 3 0.50, POD r = 12 2.61); 3 iterations + decode 9.72 -> 3.39 ms (POD r = 3 1.74 ms); error
4.934164e-4 unchanged (decoded gap 4e-15). What is left above the POD is the network (`phi`, `T`, the
second-order term, about 0.35 ms per iteration) and the residual still read in the n features (needed by
the second-order term).

## Not done / open

- `hyper_reduction_training="refit_every(k)"`: still recorded only (a refit outside the gradient between
  stages is `ReducedModel.build` again; no in-scan refit).
- End-to-end training of coders + propagator through the NO projectors (`ReducedPhysicNO`): DONE
  2026-11-29 (section below). The learned energies / Hamiltonians, `LocalManifolds` training: not started.
- CNN on coefficients (`CoefficientConvDecoder`) goes through the same `CoderSpace` but is not run yet;
  the full MLP autoencoder (`modes=None`, `free=`) is tested (gradient 1.3e-9, loss 1.2e1 -> 2.9e-6).

# End-to-end training through the NO (2026-11-29)

Files: `physic_no.py` (`ReducedPhysicNO.discrete_operator(keep=)`, `ReducedOperator(no, keep)`,
`ReducedPhysicNO.kept_times`). Tests: `test_reduced_physic_no.py::test_discrete_operator_keeps_the_decoded_trajectory`,
`test_learned_reduced_physics.py::test_trajectory_loss_trains_the_learned_propagator`. Examples:
`examples/examples_jax/rom/burgers_learned_closure.py` (closure, two stages),
`burgers_cnn_autoencoder_rom.py` (CNN autoencoder + latent step, three stages). doc_math page 12, section 2.

## The missing brick was a trajectory output, nothing else

- `ReducedOperator` returned the decoded LAST state only: a `DiscreteBatchedProjector` could fit
  `u0 -> u(T)` but not a trajectory. `keep="all"` (or an int `k` dividing `n_steps`) returns the decoded
  rollout `(K, N)`, the states after every (k-th) step (start excluded), decoded at their own times
  (`kept_times`; the lifting is static anyway). Default `"last"`: the old program, unchanged. A trajectory
  without propagator (`use_propagator=False`) is refused.
- Everything else existed: the closure slot (`LearnedClosure`), the learned step (`LearnedReducedFlow`), the
  stage switch (`trainable=` of `ReducedPhysicNO` = `LearnedReducedModel.gated`), plugging a stage-2
  propagator into the NO (a new `LearnedReducedModel(coders, trained.propagator, dt)`), the identity
  propagator for the autoencoder stage (`use_propagator=False`).
- Kept as is: the continuous NO (`PhysicNOApproximationSpace`, the field at `x` at the final time) has no
  trajectory output: time is not an input of its decoder. The trajectory loss goes through the discrete
  operator and the `DiscreteBatchedProjector`.

## Closure: why the end-to-end stage matters (measured, CPU)

Burgers, P1 128 cells, `mu = (a, nu)` in `[0.5, 1.5] x [0.003, 0.01]`, POD r = 4, ECSW, 10 training and
4 held-out mu. FOM implicit Euler dt = 0.005, ROM implicit Euler (3 Newton) dt = 0.02.
- With ROM dt = FOM dt the offline closure (`"derivative"` loss) already reaches the projection floor on the
  training mu (9.5e-3 vs projection 9.7e-3, quick case): the end-to-end stage has nothing to gain (ENG loss
  3.42e-5 -> 3.39e-5). The offline loss closes the CONTINUOUS reduced dynamics on the true reduced states.
- With ROM dt = 4 FOM dt (the case kept): Galerkin 3.89e-2 / 3.91e-2 (train / held-out), offline closure
  1.46e-2 / 1.70e-2, fine-tuned 9.40e-3 / 1.63e-2, projection 1.00e-2 / 1.64e-2. The trajectory loss
  sees the reduced time step, the offline one cannot. Stage 1 200 ENG epochs 0.9 s (356 weights); stage 2
  100 ENG epochs 62 s (rows 10 x 40 x 129, jacfwd through 40 implicit steps).

## Autoencoder ROM in three stages (measured, CPU)

Same Burgers case, r = 3, `conv_autoencoder(space, 3, key, levels=3, base_channels=4, free=...)` (6040
weights) and an MLP latent field `[z, mu] -> dz/dt` (two hidden layers of 32, 1347 weights).
- Stage 1, `ReducedPhysicNO(..., use_propagator=False, trainable={"encoder", "decoder"})`, its
  `discrete_operator()` = `u -> D(E(u))` on the 410 training states, `DiscreteBatchedProjector` Adam 2e-3
  cosine to 0.05, 8000 epochs 110 s: reconstruction 1.04e-2 / 1.66e-2 (train / held-out). ENG is not used
  there: 6040 weights and 410 x 129 rows (a Jacobian of 2.5 GB).
- Stage 2, `LearnedReducedModel(coders, field, dt, Rk4Flow).gated(propagator=True)`, `"latent"` loss,
  windows k = 4, 10, 20 (each `learned_rom_projector` started from the previous fit), 100 ENG epochs each,
  44 s: latent rollout 1.91e-5 / 4.16e-3, decoded 1.04e-2 / 1.70e-2 (at the autoencoder floor).
- Stage 3, the stage-2 field in a new `LearnedReducedModel`, all slots open, `keep="all"`, Adam 1e-4
  cosine to 0.1, 3000 epochs 38 s: decoded 7.59e-3 / 1.33e-2 (below the stage-1 reconstruction: the coders
  move with the dynamics).
- What did not work: a `LearnedReducedFlow` (discrete increment) on 4-step windows: 1.5e-7 on the windows
  but the 40-step rollout drifted (latent 1.31e-1, decoded 1.06e-1); 10- or 20-step windows from an
  untrained step diverged under ENG (loss nan at k = 20). Stage 3 with Adam at 5e-4: the first step (a
  sign step of every weight) raised the loss from 7.4e-4 to 4e-2 and the run ended worse than stage 2;
  1e-4 with a cosine decay is the setting kept. Stage 3 on the step model fitted the training mu (2.3e-2)
  but not the held-out ones (1.25e-1); the RK4 field generalises (2.5e-2 in the same short test).
