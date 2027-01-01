# Neural operators

Method page for `src/scimba_jax/neural_operator/` and the batched projectors of `src/scimba_jax/nonlinear_approximation/numerical_solvers/`. Read `../README.md` and `pinns.md` (projector, optimisers, fine-tuning) first. Paths are relative to the repository root.

## 1. What it is, when to use it

A neural operator maps a function (a source, a coefficient, a geometry, a state) to a function. Two families with one trainer each:

| family | what the operator answers | trainer | loss |
| --- | --- | --- | --- |
| discrete (`neural_operator/discrete_no/`) | values on a fixed support (grid, mesh nodes, point cloud) | `DiscreteBatchedProjector` | data only, on pairs `(input, target)` or `(input, params, target)` |
| physics-informed (`neural_operator/physic_no/`) | a function of `(beta, x)`, evaluable at any point | `ContinuousBatchedProjector` | PDE residual, boundary, data (any mix), points drawn per step |

Use a discrete operator when a dataset exists (FEM, DG or measurement pairs) and a fast surrogate on the support is the goal; the FFT of a true FNO needs the fixed support. Use a physics-informed operator when a residual should be computed (few or no data) or the answer is needed off the training points. Use a PINN (`pinns.md`) for one problem or a small parametric family, a ROM (`rom.md`) when a solver exists and snapshots can be made, a Galerkin solver operator (section 3.3) when the learned part is a basis inside a classical solve.

## 2. Key objects and files

| concept | class | file |
| --- | --- | --- |
| support data | `GridData(dim, domain, grid_refinement)`, `MeshData`, `PointCloudData`, `MacroPatchData`, `HierarchicMeshData`, `HierarchicPointCloudData`, DOF data | `src/scimba_jax/neural_operator/data_for_no/` |
| discrete operators | `FNO`, `FNOModulated`, `UNet`, `UNetModulated`, `DiscreteGeoFNO`, `PhiFEMFNO` (`discrete_no/grid_based/`); `GINO`, `VaryingCloudGINO`, `TransformerNeuralOperator`, `PatchTransformerNeuralOperator`, `Transolver` (`discrete_no/pointcloud_based/`); `PointwiseLinearOperator`, `PointwiseMLPOperator` (`discrete_no/pointwise_operators.py`); `GraphOperator`, `GraphNetwork`, `GraphUNet` (`layers/graph_based/networks.py`) | `src/scimba_jax/neural_operator/discrete_no/` |
| physics-informed operators | `AbstractDeepONet` (subclass it), `PhysicInformedFNO`, `GeoFNO`, `ResidualDeformation`, `PhysicInformedUnet`, `PatchAttentionPhysicNO` | `src/scimba_jax/neural_operator/physic_no/` |
| solver as an operator | `GalerkinSolverOperator`, `DGSolverOperator`, `FEMSolverOperator`, `ConditionedGalerkinOperator`, `ConditionedFEMOperator`, `ConditionedDGOperator`, `FieldConditionedGalerkinOperator`, `FEMClosureOperator`, `FourierLatentNet` | `neural_operator/physic_no/solver_based/` |
| layers | `FNOBlock`, `SpectralLinear`, `ModulatedSpectralLinear`, spectral transforms and padding, `ChannelMLP`, convolutions, graph, kernel and attention layers | `neural_operator/layers/` |
| approximation space | `PhysicNOApproximationSpace(dims, list_models, model_type="x")` | `src/scimba_jax/nonlinear_approximation/approximation_spaces/physic_no_approximation_spaces.py` |
| trainers | `DiscreteBatchedProjector` (alias `NOProjector`), `ContinuousBatchedProjector` (alias `PhysicNOProjector`), `AbstractBatchedProjector` | `numerical_solvers/discrete_batched_projectors.py`, `continuous_batched_projectors.py`, `batched_projectors.py` (aliases in `no_projectors.py`, `physic_no_projectors.py`) |
| model batch | `ModelSampler` | `src/scimba_jax/physical_models/model_sampler.py` |
| fine-tuning | `fine_tune(..., spectral="spectral_tucker")` | `nonlinear_approximation/fine_tuning/` |

The examples still import the old names (`NOProjector`, `PhysicNOProjector`); they are the same classes.

## 3. Operators available

### 3.1 Discrete (one sample in, one sample out; the batch axis comes from `jax.vmap`)

- `FNO(grid_data, in_channels=1, out_channels=1, key, n_modes=8, hidden_channels=32, n_blocks=4, lifting_channels=None, projection_channels=None, activation="gelu", use_coordinates=True, **block_kwargs)`: lifting `P`, `n_blocks` spectral blocks, projection `Q`. Block weights are indexed by mode, so an FNO trained on one grid runs on another (the property that sets it apart from a U-Net). `use_coordinates` appends coordinates as channels at the incoming resolution.
- `FNOModulated`: weights `W . phi(mu)` everywhere; `param_size` (dimension of `mu`) is mandatory. The same for `UNetModulated`. One `mu` per sample.
- `UNet`: needs a grid that halves `levels` times (checked at construction); nearest-neighbour upsampling.
- `PhiFEMFNO`: input channels `(f, phi)` or `(f, phi, g)` with a level-set `phi`; predicts `w` and returns `u = phi w + g`, so the Dirichlet condition is exact (`predict_solution=True` gives up exactness and is measured slightly worse in the paper).
- `GINO` (fixed cloud, stencils built once) and `VaryingCloudGINO` (cloud passed at call, stencils rebuilt and differentiated at every sample, costlier): kernel integral to a latent grid, FNO with the SDF channel, kernel integral back.
- `TransformerNeuralOperator`, `PatchTransformerNeuralOperator`, `Transolver`: `mode` (`"nn"` or `"no"`) and `norm` arguments; the support can be replaced at the call.
- `DiscreteGeoFNO`: the data-side view of `GeoFNO`; weights are shared with the physics-informed object (fit data first, add physics after, same object).
- Graph: `GraphOperator` with `mode="gnn"` (mesh edges) or `"gno"` (ball with quadrature weights); hierarchy in `HierarchicMeshData`. Examples in `examples/examples_jax/neural_operators/graph_based/`.

### 3.2 Physics-informed

- Pattern: `model -> encoder -> alpha -> propagator -> beta -> decoder(beta, x) -> u(x)` (`examples/examples_jax/neural_operators/README.md`). The decoder is differentiable in `x`, so a residual by autodiff is possible.
- `AbstractDeepONet(in_size, model_size, encoder_size=5, encoder_hidden_sizes=[40,40,40], decoder_hidden_sizes=[40,40], model_type="x", type_model="scalar", activation="tanh")`: subclass and write `pre_encoder_size()` and `pre_encoder(physical_model)` (the PDE data sampled on a grid), as in `examples/examples_jax/neural_operators/anti_derivative_physics_informed.py`.
- `PhysicInformedFNO(grid_data, in_channels, model_size, key, channels=32, n_modes=8, n_layers=4, basis="sine", model_type="x", type_model="scalar", lifting=None, projection="mlp", boundary=None, input_scale=1.0, final_channel_mlp=True, final_activation=True, activation="gelu")`. `basis` is the main option: `"sine"` gives zero Dirichlet values at every layer, `"cosine"` zero normal derivative, `"fourier"` periodic (silently wrong on a non-periodic domain). `PhysicInformedFNO.count_encoded_fields(model, grid_data)` gives `in_channels`. The decoder ends on a plain Fourier series evaluated at arbitrary points, not an FFT.
- `GeoFNO`: a map `T` straightens the physical domain onto a latent square; `ResidualDeformation(inner, factor, offset, scale)` (`x + f(x)` initialised near the identity) is the deformation to use: an invertible network with random initialisation sent the unit disk to `[-1.49, 0.41]` and scored 1.14 relative error, worse than predicting zero (`physic_no/NOTES.md`). `learn_deformation=False` freezes it.
- `PhysicInformedUnet`: Q1 decoder (C0); use an energy (Deep Ritz) or first-order loss, a strong residual sees nothing (second derivatives vanish in every cell). A test bench of the mechanics.
- `PatchAttentionPhysicNO`: patched attention on a macro-mesh (`MacroPatchData`), continuous decoder, any geometry; `boundary(x, u)` applied last (strong Dirichlet exact, 1e-17 measured on the circle with `(1 - |x|^2) u`).

### 3.3 Solver as operator (hybrid)

`GalerkinSolverOperator` turns a Galerkin scheme (FEM or DG) into an operator: encoder builds the scheme from the model, propagator solves it (implicit-function adjoint, `custom_vjp`), decoder evaluates the expansion. What is learned is the basis (`PatchwiseParametricBasis`), a closure or a preconditioner. Exact from initialisation. Examples: `examples/examples_jax/neural_operators/laplacian_1d_dg_patchwise_bases.py`, `examples/examples_jax/no_hybride/`, `examples/examples_jax/fem/learnable_approach/`, `examples/examples_jax/rom/burgers_learned_closure.py`. `GridEvaluation(operator, points)` turns such an operator into a discrete one for `DiscreteBatchedProjector`. See `physic_no/solver_based/NOTES.md` and `dg.md`, `fem.md` in this folder.

## 4. Data and geometries

- Grids: `GridData(dim, HypercubeND(bounds), (n1, ..., nd))`; the bounds are compile constants (two domains with different bounds compile two programs).
- Meshes and clouds: `MeshData`, `PointCloudData` (padded neighbour table; `capacity` pads the number of points so shapes stay fixed), `HierarchicMeshData` (levels stored coarse to fine). Connectivity is built on the host, never a dense `N x N` adjacency inside JAX (`.agents/architecture/neural_operator.md`). On a conforming block interface coincident nodes are merged; non-conforming interfaces are not handled as ordinary edges.
- Variable geometry: `PhiFEMFNO` (level-set channel), `GeoFNO` (deformation), `VaryingCloudGINO` (cloud per sample).
- A silent transpose between a solver's DOFs and a network's grid gives a plausible picture and a wrong answer; nothing reshapes for you (`discrete_no/NOTES.md`).

## 5. Physical models and residuals

The physics-informed trainer takes a list of ordinary physical models (`AbstractPhysicalModel`) that differ by pytree leaves (a source, a coefficient), exactly as for a PINN (`pinns.md`, section 5). The family of functions: `ParametricField(function, coefficients)` (one function, data as coefficients; the batch evaluates all sources at once) or registry classes from `make_functional_field_class` (evaluated branch by branch under `vmap`, a factor 20 slower on the disk example, `discrete_no/NOTES.md`). Models: `AntiDerivative1D` (`src/scimba_jax/physical_models/ode/anti_derivative.py`), any `LaplacianDirichletND`, `GeneralElliptic`... Data terms: `CollocDataResidual` per model (`model.add_data_residual`). Weights as in `Projector`: `weights={"interior": [1.0], "bc zero": [10.0]}`.

Field encoding: `neural_operator/physic_no/grid_based/field_encoding.py` (`interior_rhs_callables`) says which PDE data condition the operator; boundary residuals are left out on purpose (override `encoder` if the boundary data must enter the network).

## 6. Solvers and training loops

```python
# discrete (examples/examples_jax/neural_operators/discrete_no/fno_source_to_solution.py)
grid = GridData(2, HypercubeND([(0.0, 1.0), (0.0, 1.0)]), (64, 64))
fno = FNO(grid, 1, 1, key_net, n_modes=FNO_MODES, hidden_channels=HIDDEN_CHANNELS, n_blocks=N_BLOCKS, use_coordinates=True)
projector = DiscreteBatchedProjector(fno, (f_train / scale, u_train), learning_rate=LEARNING_RATE)   # NOProjector in the example
_, projector = projector.project(key, fno, N_EPOCHS, batch_size=BATCH_SIZE)
pred = projector.evaluate(f_test / scale)
```

```python
# physics-informed (examples/examples_jax/neural_operators/physic_no/laplacian_2d_strong_residual_fno.py)
operator = PhysicInformedFNO(grid_data, n_fields, 1, key_net, channels=CHANNELS, n_modes=N_MODES_FNO, n_layers=N_LAYERS,
                             basis="sine", input_scale=INPUT_SCALE, projection=UnbiasedProjection(CHANNELS, 1, key_p),
                             final_channel_mlp=False, final_activation=False)
space = PhysicNOApproximationSpace(dims={"x": 2}, list_models=[operator], model_type="x")
sampler = TensorizedSampler([DomainSampler(domain)], model_type="x", bc=False)
losses = {interior_label: (ScimbaMSE(WEIGHT_RESIDUAL),), "data": (ScimbaMSE(WEIGHT_DATA),)}
projector = ContinuousBatchedProjector(train_models, space, sampler, optimizer="Adam", learning_rate=LEARNING_RATE, losses=losses)
key, projector = projector.project(key, space, N_EPOCHS_PHYSICS, BATCH_SIZE, n_colloc=N_COLLOC, n_bc_colloc=0, n_dl_colloc=N_SENSORS)
```
(`UnbiasedProjection` is defined in that example, a projection without bias.)

Signatures:
- `DiscreteBatchedProjector(operator, data, optimizer="Adam", nodes_per_sample=None, weight=1.0, loss=ScimbaMSE, **optimizer_options)`; `.project(key, operator, n_epochs, batch_size=None, verbose=False)`; default is the whole dataset per step. `n_epochs` counts optimisation steps, one minibatch each. No physics terms on this class by decision (2026-11-04): a physics loss goes through the continuous projector.
- `ContinuousBatchedProjector(models, space, domain_sampler, optimizer="Adam", weights=..., losses=..., points_per_model=None, only_data=False)`; `.project(key, space, n_epochs, n_models=10, n_colloc=1000, n_bc_colloc=1000, n_ic_colloc=1000, n_dl_colloc=1000)`: each step draws `n_models` models and `n_colloc` points shared by those models. `only_data=True` drops the physical residuals (stage one of data then physics; no Hessians computed).
- Both default to Adam, unlike `Projector` (ENG).
- Save and load like `Projector`. Aliases `NOProjector`, `PhysicNOProjector` import from the old modules.

## 7. Preconditioners

None for the operators. The solver operators accept a `preconditioner_factory` (multigrid via `with_multigrid`) inside the propagator: `physic_no/solver_based/NOTES.md`.

## 8. Optimisers

Native: `Adam`, `AdamW`, `Muon`, `Momentum`, `LC-Momentum`, `LCD-Momentum`, `L-BFGS`, `SS-BFGS`, `SS-Broyden` (options in `pinns.md` section 8; `learning_rate`, `schedule=CosineDecay(...)`). Natural gradient (`BATCHED_PHYSICS_OPTIMIZERS = ("ENG", "MFENG", "ANaGRAM")`): rows are `(model, point)` for the continuous projector (`PhysicNOResidualRows`) and `(sample, node)` for the discrete one (`DiscreteResidualRows`). DSGNAR and RATATAM are not wired and raise.

Row subsampling, unbiased: `points_per_model` (continuous) and `nodes_per_sample` (discrete). The line search still evaluates the loss on all the points. `grad_from_jactheta=False` gives the full-batch autodiff gradient with a subsampled Gram.

The Jacobian is taken model by model, `jacfwd` when `n_theta` is at most the rows of one model, `jacrev` otherwise; a solver operator declares `supports_forward_mode = False` (its propagator is a `custom_vjp`) and goes through reverse mode.

Evidence:
- Physics pre-training of a full FNO, Poisson on the unit square, 128 inputs, `P = 16 878`, 180 s per run, one seed (`numerical_solvers/notes/batched_and_multitime_projectors.md`, 2026-11-04): Adam 2.3e-2; ENG on S = 4 inputs per step (800 rows, points side, 0.35 s per step, +0.5 GB) 3.0e-4; MFENG on S = 32 (CG capped at 50, never converged to 1e-6) 1.6e-3.
- Same problem with non-sine solutions, `examples/examples_jax/neural_operators/physic_no/fno_physics_eng_pretraining.py`, equal wall-clock budget: every ENG row reaches 1.1 to 1.5 times the decoder floor; Adam (constant untuned step) ends at 7 times the floor after 120 s. Subsampling 256 points per input makes the step 4.7 times cheaper than 1024 and reaches 1.3e-2 at 12 s where all points need about 30 s; 100 points make it 12 times cheaper; 16 inputs with 64 points gave the lowest final error of the table (`optimizers/doc_math/05_physics_neural_operators.html`). Limits stated there: one seed, an Adam without schedule, a problem that favours Gauss-Newton (residual linear in the output, exact solutions in the span of the sine decoder).
- Adapter fine-tuning of an FNO (`examples/examples_jax/fine_tuning/fno_pretrain_then_physics.py`): pre-train 600 Adam epochs on 128 (source, solution) pairs (42 s, `n_theta = 16 878`), then 30 epochs on one new source with the strong residual only, `fine_tune(pre_space, None, spectral="spectral_tucker")` (320 active reals of 19 256), through `PhysicNOProjector`. Out of distribution: pre-trained error 1.83, ENG (`second_order_options("ENG")`) 9.4e-15, SS-BFGS 4.4e-1; in distribution: pre-trained 1.3e-1, ENG 2.2e-16, SS-BFGS 3.2e-3. ENG epoch costs 1.05 to 1.4 SS-BFGS epochs. Recommended use: dense ENG for fine-tuning with `n_theta` up to a few thousand; for pre-training, ENG on a minibatch of a few inputs on the points side is worth trying against Adam (doc page 05). `merge_adapters` returns a classic space.
- DeepONet antiderivative (`anti_derivative_*.py`): Adam then SS-BFGS from scratch, 2000 epochs each, results printed, none recorded; benchmark `benchmarks/benchmarks_jax/neural_operator/` runs Adam and SS-BFGS on `anti_derivative` (outputs not versioned).
- Learning rate and schedule (attention operators, lopsided domain, `discrete_no/NOTES.md`): 3e-3 with cosine decay beat 1e-4 and 3e-4 and warmup (they underfit and did not diverge). A `CosineDecay` sized `n_epochs * n_batches` decays over a fraction of the run: 1000 steps with such a decay gave 8.9 %, 8000 steps with the decay on 8000 gave 3.0 % (256 sources) and 2.8 % (1024 sources).

## 9. Performance options and costs

- **Data first, physics second.** `DiscreteGeoFNO` on data, then hand the same weights to the continuous projector. The physics pipeline costs a factor 20 in time on the disk example when the data are tabulated (registry of 320 functions makes every read of the source evaluate 640 `select_n` under `vmap`); use `encode_values` / arrays for tabulated fields.
- **`input_scale`.** A Laplacian source is about 100 times the solution; feeding it unscaled into a GELU net is "a known way to learn nothing". Divide by one constant read from the training set (`float(jnp.std(f_train))`), as the discrete examples do (`f_train / scale`).
- **GINO memory.** `gno_channels` below `hidden_channels`: a kernel produces an `(out, in)` matrix per pair, 32 channels give 1024 numbers per pair, 23 million per sample on a 512-point cloud with a 45-node stencil; 8 channels give 64.
- **GINO versus VaryingCloudGINO.** The fixed-cloud class builds stencils once; the varying one differentiates through the stencil build at every sample.
- **ENG cost.** `n_theta^2` Gram or `rows^2` kernel (points side chosen automatically when rows < parameters); ENG on a whole FNO of 16 878 parameters worked on the points side with 800 rows. Beyond that use `points_per_model` or `MFENG`, or train adapters.
- **Compile.** Operators and projectors are pytrees; `_one_step` and the loss are module-level or memoised so two trainings share a compiled step. A losses function memoised on `ProjectorLosses` once ignored the weights' values (a second projector with another `weight` reused the first loss, fixed 2026-11-04: weights are in the key).
- **Dataset as argument.** The dataset is a traced leaf; a closure constant would be baked into the HLO.
- **Resolution transfer.** FNO: evaluate on a finer grid with the same weights. Attention/transformer: `"no"` mode transfers to another discretisation, `"nn"` integrates against the point density which a new mesh changes (table below).
- **float64.** The examples set `jax_enable_x64`; the optimisers work on flat vectors and ENG needs it.
- **Batch of models.** The batched solvers solve the whole family in one compiled program (`create_batch`, `solve_batch`); the space (hence the learned basis) is shared.

## 10. Known traps

- Basis mismatch: `CONTINUOUS_SYNTHESES` shares keys with `SPECTRAL_BASES`; a decoder that evaluates another series than the propagator produced shifts the field by half a cell without raising (fixed in `PhysicInformedFNO.encoder`, 2026-10-31). A new `FNOBlock` keyword must be added to `FNOBlock._new_spectral`, a forgotten one keeps its default silently (observed: a sine request with Fourier blocks, parameter count 3.9 times off).
- Sine basis alone does not give a Dirichlet solution end to end: the projection `Q` with a bias breaks it. Use `projection` without bias, `boundary=` (`g + phi(x) u`), or a boundary term; `final_channel_mlp=False`, `final_activation=False` keep it exact.
- `GeoFNO`: a learned deformation may move the boundary inward and nothing raises; the analytic map sends the circle exactly onto the latent edge. The encoder weights are `n |det J_T| a_j`; with `|det J| / n` coefficients came out 1024 times too small and every variant scored 0.48 to 0.53 (a floor that looked structural).
- Manufactured solutions that are sums of sine modes lie in the sine decoder's span and flatter the physics-informed examples (`examples/examples_jax/neural_operators/physic_no/README.md`); the plateau of `fno_physics_eng_pretraining.py` uses non-sine solutions on purpose and prints the `decoder_floor`.
- A decoder whose variables are the mesh: the optimiser would deform it (1578 active reals for a 337-weight network). The Galerkin decoders freeze it; check `ndof() == unet.ndof()` (`PhysicInformedUnet`).
- A `PhysicNOProjector` with a data weight and a residual weight: the residual term can dominate (patch attention on the disk: 6.0 % at residual weight 1e-2 where the residual ended ten times the data term, 4.8 % at 1e-3, from 4.7 % with data alone, 720 sensors per PDE; residual adds little with many data).
- Coefficients batched as registry functional fields are evaluated branch by branch under `vmap`; prefer `ParametricField`.
- `PatchAttentionPhysicNO` and patch transformers are defined for one partition: not transferred to another macro-mesh, only the discretisation inside a patch may change.
- `GridData` bounds and the point count of a `PointCloudData` key the compilation: pad to a `capacity`, keep bounds equal.
- Measured transfer (attention operators, lopsided domain, 1024 sources, mean relative L2 on 64 test sources, trained on 49 cells x 4x4 nodes; columns: trained, 6x6 nodes, other mesh): transformer nn 20.3 / 20.3 / 30.3 %, transformer no 20.4 / 20.4 / 20.4 %, patch nn 7.6 / 16.3 / n.a., patch no 8.8 / 8.8 / n.a., transolver nn 8.0 / 8.0 / 19.1 %, transolver no 8.3 / 8.3 / 8.3 % (`discrete_no/NOTES.md`, 2026-10-13).
- Recorded results of discrete examples (`examples/examples_jax/neural_operators/discrete_no/README.md`): U-Net time stepper from FEM data, one step test error 2.79e-3 against 9.94e-2 for the identity; FNO as the field of an `Rk4Flow` from DG data, train / test one-step error 1.9e-3 / 4.3e-3 (identity 1.2e-1), rollout 5.8e-3 after 1 step and 3.1e-2 after 12, 56 s on CPU.

## 11. Closest examples, benchmarks, tests

- `examples/examples_jax/neural_operators/README.md`: DeepONet antiderivative (data, physics, both, heterogeneous), DG learned basis, FD encoder with Gaussian decoder.
- `.../discrete_no/` (README with 7 cases): `pointwise_operator_1d.py` (API check), `fno_source_to_solution.py`, `unet_source_to_solution.py`, `unet_time_stepper_from_fem.py`, `fno_rk4_time_stepper.py`, `phifem_fno_variable_geometry.py`, `gino_lopsided_laplacian.py`, `attention_lopsided_laplacian.py`.
- `.../physic_no/` (README): `laplacian_2d_deep_ritz_unet.py`, `laplacian_2d_strong_residual_fno.py`, `laplacian_2d_disk_geofno.py`, `laplacian_2d_disk_patch_attention.py`, `fno_physics_eng_pretraining.py`.
- `.../graph_based/`: `gnn_unet_lopsided_laplacian.py`, `gnn_lopsided_advection_diffusion.py`, `gno_unet_lopsided_perturbed_meshes.py`, `lopsided_hierarchy.py`.
- Fine-tuning an FNO with physics: `examples/examples_jax/fine_tuning/fno_pretrain_then_physics.py`.
- Benchmarks: `benchmarks/benchmarks_jax/neural_operator/` (benchopt, `solvers/physic_no_projector.py`, dataset `anti_derivative` with `B_BS` in `[[50,10],[50,50],[100,10],[100,50]]`, optimisers Adam and SS-BFGS, 2^11 iterations).
- Tests: `tests/test_jax/neural_operator/test_data_for_no.py`, `tests/test_jax/neural_operator/test_discrete_no.py`; `tests/test_jax/nonlinear_approximation/numerical_solvers/test_physic_no_eng.py` (ENG on a neural operator, adapters).

## 12. Deeper reading

- `src/scimba_jax/neural_operator/*/NOTES.md` (`discrete_no`, `physic_no`, `physic_no/solver_based`, `layers/*`, `data_for_no`), `neural_operator/doc_math/01_grid_operators.html` to `03_physics_informed.html`.
- `numerical_solvers/notes/batched_and_multitime_projectors.md` (row providers, `rows_jacobian`), `optimizers/doc_math/05_physics_neural_operators.html` (ENG for operators).
- `nonlinear_approximation/fine_tuning/doc_math/03_spectral_adapters.html`, `05_test_cases.html`.
- `.agents/architecture/neural_operator.md` (invariants of the data objects), `doc_dev/decision_trees.html` ("An operator over many problems").

## 13. Decisions, lessons and open questions (dated)

Details and numbers in `methods/logs/neural_operators.md`. Decisions are Franck's unless marked.

Decisions
- 2026-11-04, `DiscreteBatchedProjector` carries data losses only; physics losses go through `ContinuousBatchedProjector` (aliases `NOProjector`, `PhysicNOProjector` kept and verified in `numerical_solvers/no_projectors.py`, `physic_no_projectors.py`). `nodes_per_sample` / `points_per_model` subsample nodes (default off).
- 2026-10-31 (D1), `GalerkinSolverOperator` default solver is `NewtonSolver(max_iter=20, tol=1e-10)`: with `max_iter=1` a nonlinear scheme returned one iterate while the implicit-function gradient assumed a root (linear PDEs still converge in one step).

Lessons
- Fine-tuning an FNO on one input with a physics loss: SS-BFGS epochs cost 10-20x an MLP; ENG / MFENG through the continuous projector reached 1e-2 in 10-30 epochs on adapters and, on a full FNO pre-training (P=16878), 3.0e-4 vs Adam 2.3e-2 at 180 s (log, 2026-11-04). `points_per_model` of 256 cut the step cost 4.7x and memory 3.5 -> 1.5 GB.
- `_memoised_losses_function` ignored weight values (silent wrong weight, discrete projector only): fixed 2026-11-04.

Open questions
- Torch has no batched projectors; DSGNAR and RATATAM are not wired into the batched projector.
