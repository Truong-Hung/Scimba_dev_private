# PINNs and neural approximation spaces

Method page for `src/scimba_jax/nonlinear_approximation/` (JAX backend). Read `../README.md` and `../overview.md` first. All paths below are relative to the repository root.

## 1. What it is, when to use it

A network (or a sum of networks) is an approximation space `u_theta(x, t, mu)`. A `Projector` minimises the weighted mean-squared residuals of a physical model (PDE, boundary, initial, data) at randomly drawn points. No mesh, any dimension, parameters `mu` enter as network inputs.

Use it when:
- the domain is awkward or the dimension is high (4D Laplacian: `examples/examples_jax/pinns/stationary_pdes/elliptic_pdes/laplacian_4d_hypercube.py`);
- the unknown is parametric and one network should serve the whole family (`mu` as input);
- an inverse problem mixes a PDE and data, with a trainable coefficient (`examples/examples_jax/pinns/inverse_problems/helmholtz_inverse_nu.py`);
- a learned correction is wanted inside a classical solver (see the hybrid spaces in section 2).

**Maintainer position (Franck, 2026-11-30).** ENG is the baseline optimiser for PINNs, at least for scalar problems: start with `Projector(..., optimizer="ENG")` and compare others against it. Where a PINN can beat a mesh method: in dimension 3 and above, and above all in **parametric** problems, where one network trained on `(x, mu)` replaces a solve per parameter value. Those are the cases to propose when the user asks for neural networks.

Do not use it for a plain linear elliptic problem that a mesh handles: FEM + multigrid is faster per unit of error (README default table). Boundary layers and shocks are hard for a PINN from scratch (section 10).

## 2. Key objects and files

| concept | class / function | file |
| --- | --- | --- |
| network | `MLP`, `ScannedMLP`, `ResNet`, `PirateNet`, `ICNN`, `PICNN`, `Linear`, `ScalarParam` | `src/scimba_jax/nonlinear_approximation/networks/` (`mlp.py`, `scanned_mlp.py`, `resnet_mlp.py`, `pirate_net.py`, `icnn.py`, `scalar_param.py`) |
| input embedding | `FourierEmbedding`, `PeriodicEmbedding`, `NeumannEmbeddingOnSquare`, `BoxEmbedding`, `embedding_factory` | `networks/embeddings.py` |
| activations | `activation_function(name)`; `Elementwise`, `AdaptativeTanh`, `Sine`, `Swish`, `Rational`, `ReLUk`, radial | `networks/activations.py` |
| structure-preserving nets | `GSymplecticNet`, `PeriodicGSymplecticNet`, `LASymplecticNet`, `PSymplecticNet`, `GatedCouplingFlow` | `networks/structure_preserving_nets/` |
| approximation space | `ApproximationSpace(dims, [(net, type, size)], model_type, pre_processing, post_processing)` | `approximation_spaces/approximation_spaces.py` |
| FBPINN space | `FiniteBasisApproximationSpace`, `make_cartesian_window_function`, `make_mesh_window_function`, `make_ring_window_function`, `make_ball_window_function` | `approximation_spaces/finite_basis_approximation_spaces.py` |
| hybrid spaces (net inside a solver) | `CollocationEllipticApproximationSpace`, `DGEllipticApproximationSpace`, `DGProjectionApproximationSpace`, `TimeDiscreteCollocationApproximationSpace` | `approximation_spaces/` |
| ODE / flow spaces | `FlowsApproximationSpace` | `approximation_spaces/flow_approximation_spaces.py` |
| samplers | `DomainSampler`, `TensorizedSampler`, `UniformTimeSampler`, `UniformParametricSampler`, `DataSampler` | `integration/monte_carlo.py`, `monte_carlo_time.py`, `monte_carlo_parameters.py`, `data_sampler.py` |
| residuals | `InteriorResidual`, `BoundaryResidual`, `InitialResidual`, `DataResidual`; `DirichletResidual`, `NeumannResidual`, `RobinResidual`, `PeriodicDirichletResidual`; `CollocDataResidual`, `CollocComponentsDataResidual`; `ProjectionResidual` | `src/scimba_jax/physical_models/abstract_residuals.py`, `boundary_residuals.py`, `data_residuals.py`, `initial_residuals.py` |
| physical model | `AbstractPhysicalModel` (holds `physical_residuals[label]`, `data_residuals`, `add_on_every_boundary`, `add_data_residual`) | `physical_models/abstract_physical_model.py` |
| trainer | `Projector(model, space, sampler, optimizer="ENG", **kwargs)`, `.project(key, space, n_epochs, n_colloc, n_bc_colloc, n_ic_colloc, n_dl_colloc, scan_chunk=20, resample=True)` | `nonlinear_approximation/numerical_solvers/projectors.py` |
| losses | `ScimbaMSE` (default), `ScimbaMAE`, `ScimbaMean`, `ScimbaLoss`, `ProjectorLosses` | `nonlinear_approximation/optimizers/losses.py` |
| batched / family trainers | `DiscreteBatchedProjector`, `ContinuousBatchedProjector` (old names `NOProjector`, `PhysicNOProjector` are aliases), `EnsemblePINNProjector` | `numerical_solvers/discrete_batched_projectors.py`, `continuous_batched_projectors.py`, `ensemble_projectors.py` |
| time-dependent | `DiscretePINN`, `MultiTimeProjector` | `numerical_solvers/discrete_pinns.py`, `multi_time_projector.py` |
| fine-tuning | `fine_tune`, `merge_adapters`, `adapter_summary`, `second_order_options`, `ADAPTERS`, `SPECTRAL_ADAPTERS` | `nonlinear_approximation/fine_tuning/` |
| parameter count | `n_trainable(tree)` (the optimiser's `n_theta`) | `numerical_solvers/partition_parameters.py` |

## 3. Spaces, networks, embeddings (constructors)

- `MLP(in_size, out_size, hidden_sizes=[32], activation="tanh", activation_output="id", embedding=None, key=..., final_bias=True, **embedding_kwargs)`. The embedding is a name (`"fourier"`, `"periodic"`, `"neumann_square"`, `"box"`, a tuple composes them) with its options as kwargs (`n_fourier_features`, `fourier_features_std`, `periods`, `n_periodic_features`, `domain_bounds`; see `embedding_factory` docstring).
- `FourierEmbedding(key, in_size, n_features, std, axes=None, learnable=False)`: frozen frequencies by default (they fix the band the net can represent, `networks/NOTES.md`).
- `BoxEmbedding`: affine map of the bounding box onto `[-1, 1]^d`; needed when a coordinate is long (3D aneurysm tube, 12 long; raw `z` saturates the first `tanh`). It travels with the network, so `fine_tune` and transfers keep the same input map (`networks/NOTES.md`).
- `ScannedMLP` stacks the interior hidden layers in one `lax.scan`. Worth it for deep constant-width stacks (`hidden_sizes=[20] * 8`); for shallow nets `MLP` is as fast (`networks/NOTES.md`). Same parameters as `MLP` for the same key.
- `PirateNet`: residual blocks with a trainable `alpha` starting at 0 (the net starts near linear). Random weight factorisation is not implemented.
- `ResNet`, `ICNN` (input-convex), `PICNN` (partially input-convex): listed in `networks/doc_math/01_networks_and_activations.html`.
- Several outputs or several nets: `ApproximationSpace({"x": 2}, [(nn_u, "scalar", None), (nn_nu, "scalar", None)], model_type="x_mu")`. Each variable of the model is one entry; type is `"scalar"`, `"vec"` or `"field"`. Used by the inverse example with a `ScalarParam` for a coefficient.
- `pre_processing` / `post_processing` on the space are where a strong boundary condition lives (multiplier) or a feature map (`examples/examples_jax/pinns/stationary_pdes/elliptic_pdes/helmholtz_2d_square_with_features.py`).
- `dims` is a dict of input sizes: `{"x": 2}`, `{"x": 1, "t": 1}`; `model_type` is the matching string (`"x"`, `"t_x"`, `"x_mu"`, `"t_x_mu"`).

## 4. Domains and geometries

Meshless domains in `src/scimba_jax/domains/meshless_domains/` (`domains_1d.py` `Segment1D`; `domains_2d.py` `Square2D`, `Disk2D`, `Polygon2D`, `Circle2D`; `domains_3d.py`; `domains_nd.py` `HypercubeND`; examples: `laplacian_2d_fish.py`, `laplacian_2d_disk_parametric_dirichlet_neumann.py`). `DomainSampler(domain)` draws interior and boundary points by rejection from a bounding box (compiled once per point count). Labels: interior = `domain.get_label()`, boundaries = `model.boundaries[label]`.

Sampler construction:
- stationary: `TensorizedSampler([DomainSampler(dx)], bc=True)`; `bc=False` when the BC is strong.
- time-dependent: `TensorizedSampler([UniformTimeSampler((0., 1.)), DomainSampler(dx)], model_type="t_x", bc=True, ic=True)`.
- parametric: add `UniformParametricSampler([(lo, hi), ...])`; a degenerate box `[(m, m)]` freezes `mu`.
- data residuals: `TensorizedSampler([...], bc=True, data_samplers=model.data_residuals)`.
- a variable not named `x`: `domain_vars=["q"]` or `[]` (`integration/NOTES.md`).

## 5. Physical models and residuals already coded

Elliptic (`src/scimba_jax/physical_models/elliptic_pde/`): `LaplacianDirichletND(main_domain, f_rhs, bc="weak"|"strong", f_bc_rhs, model_type)`, `LaplacianNeumannND`, `ParametricLaplacianDirichletND`, `GeneralElliptic` (diffusion `A`, advection `b`, reaction, Robin boundary), `HelmholtzND`, `LinearElasticityND`, `StokesND`, `NavierStokesND`, `NavierStokesThermalND`, `MongeAmpere2D`, cylindrical and axisymmetric Poisson.
Time-dependent (`physical_models/temporal_pde/`): `HeatND`, `AnisotropicHeatND`, `AdvectionND`, `AllenCahnND`, `ConservationLawND`, `SteadyEuler` and multiscale Euler variants, `KdV1D`, `GrayScottND`, `CylindricalHeatND`, `AxisymmetricHeatND`, linearized Euler, shallow water, viscous Burgers, wave, incompressible Navier-Stokes, `ShockFittingConservationLaw1D`.

Writing a new residual (user API, from `examples/examples_jax/pinns/inverse_problems/helmholtz_inverse_nu.py`):

```python
class HelmholtzInverseResidual(InteriorResidual):
    def construct_residual(self, *vars):
        u, nu = vars[0], vars[1]
        return -u.laplacian("x") + nu * u

class HelmholtzInverse(AbstractPhysicalModel):
    def __init__(self, domain, f_rhs):
        super().__init__(main_domain=domain)
        self.physical_residuals = {domain.get_label(): HelmholtzInverseResidual(domain=domain, size=1, f_rhs=f_rhs)}
        for label in self.boundaries:
            self.physical_residuals[label] = DirichletResidual(domain=self.boundaries[label], size=1)
```

Variables are `ParamFunction`s: `u.gradient("x")`, `u.laplacian("x")`, `u.dot(v)`, arithmetic. Boundary residuals receive the normal automatically (`model_type_with_normals`). A data term: `model.add_data_residual("data", CollocDataResidual(size=1, model_type="x_mu", data=(x, mu, y)))`.

Coefficients as pytree leaves: a coefficient given as a `jnp` array is a leaf (batchable, one compile); a bare Python callable or float lands in `aux_data` and one value per compile (root `CLAUDE.md`, "Ce qui s'apprend"). A numpy `A` in `GeneralElliptic(bc="weak")` breaks the Robin residual: pass a `jnp` array (`advection_3D_pinn_bc_study.py` comment).

## 6. Boundary conditions: strong or weak

| | strong | weak |
| --- | --- | --- |
| how | `post_processing` multiplies the net by a function vanishing on the boundary; `bc="strong"` in the model; `TensorizedSampler(..., bc=False)` | `bc="weak"` (default of `LaplacianDirichletND`); `bc=True` in the sampler; weight on the boundary labels in `Projector(weights=...)` |
| example | `examples/examples_jax/pinns/stationary_pdes/elliptic_pdes/laplacian_2d_square.py` (first half), `heat_1d_strong_bc_strong_ic.py`, `fbpinns/*.py` | same file, second half; `heat_1d.py` |
| default weights | not applicable | 10 for `BoundaryResidual` and `InitialResidual`, 1 for interior and data (`Projector.__init__`) |

Evidence (source `examples/examples_jax/fem/learnable_approach/advection_3D_pinn_bc_study.py`, docstring, measured 2026-10-30, laptop CPU, 3D advection-diffusion with a corner layer, ENG, relative L2 error):
- MLP `[20,20,20]`, 600 epochs, 6000 points: strong 3.3e-2 (39 s); weak 4.4e-4, 2.1e-4, 7.8e-5 for boundary weight 1, 10, 100 (47 to 50 s).
- MLP `[16,16,16]`, 2000 epochs: strong 2.6e-2 (75 s); weak w=10 1.7e-4 (80 s).
- MLP `[8,10,8]`, 6000 epochs: strong 1.4e-3; weak 8.8e-3, 3.0e-3, 3.2e-3 for w = 1, 10, 100. The multiplier helps only the tiny net.
Reading (same file): the multiplier `prod x_i (1 - x_i)` carries its own profile, so the net must compensate it inside the layer. Rule of thumb for layer problems: weak BC, weight 10 to 100. One seed per configuration. For smooth solutions the strong multiplier is fine and cheaper (no boundary points): the Poisson, heat and FBPINN examples use it.

The fine-tuning example `examples/examples_jax/fine_tuning/boundary_layer_specialisation.py` uses a weak condition with weight 40; `laplacian_2d_square.py` also uses 40 (`weights_dict = {"interior": [1.0], "boundary": [40.0]}`).

Periodic and Neumann conditions can live in the architecture: `PeriodicEmbedding`, `NeumannEmbeddingOnSquare`, `PeriodicDirichletResidual`.

## 7. Training: `Projector`

```python
sampler = TensorizedSampler([DomainSampler(dx)], bc=True)
model = LaplacianDirichletND(dx, f_rhs, bc="weak", model_type="x")
space = ApproximationSpace({"x": 2}, [(MLP(2, 1, hidden_sizes=[32, 32], key=key), "scalar", None)], model_type="x")
pinn = Projector(model, space, sampler, weights={"interior": [1.0], "boundary": [40.0]})
key, pinn = pinn.project(key, space, N_EPOCHS, N_COLLOC, N_BC_COLLOC)
u = pinn.space.evaluate(xy)          # trained space; pinn.best_loss, pinn.losses.losses_history
```
(adapted from `laplacian_2d_square.py`).

Facts about `project` (`projectors.py`, `numerical_solvers/notes/projectors.md`):
- Returns `(key, new_projector)`; the projector and the space are immutable pytrees. The returned space is the best one found (lowest scored loss).
- Epochs run in jitted chunks of `scan_chunk=20` (largest divisor of `n_epochs` not above it; `scan_chunk=0` or `1`: one epoch per call, bit-identical to the old loop). `n_epochs` and the point counts are static for compilation, everything else is traced: retraining a projector, or one built alike, reuses the executable (0 programs on the second call).
- `resample=True` draws new collocation points every epoch; `False` draws once.
- Default counts: 1000 interior, 1000 boundary, 1000 initial, 1000 data points (`integration/monte_carlo.py`). `n_colloc` etc. may be dicts per label.
- Unknown keyword options raise `TypeError` listing the accepted ones (`check_options`, `utils/options.py`). Before this check, misspelled `matrix_regularization` ran silently with the default.
- Losses per label: `weights={label: [w_component, ...]}` (list length = residual size), or `losses={label: (ScimbaMSE(w), ...)}`. An energy (Deep Ritz) integrand uses `ScimbaMean` and needs ENG `gram_weights` (see `optimizers/optimizers.py`, `ENGOptimizer` docstring).
- Persistent warm state across steps (FWI, `DGEllipticApproximationSpace(warm_start=True)`): `project_persistent_state`.
- Save and load: `pinn.save(scriptname, postfix)`, `pinn.load(...)` (`_LossesCheckpoint`).
- `project_scan` runs all epochs as one scan (static `n_epochs`).

Do not write an optax / L-BFGS / `train_pytree` loop in a script: Fitting a network to data or a residual is a `Projector` (README rule 3).

## 8. Optimisers

Selected by `Projector(..., optimizer="NAME", **options)` (`PHYSICS_OPTIMIZERS` in `projectors.py`, `NATIVE_OPTIMIZERS` in `optimizers/native_optimizers.py`).

| name | class | what | file |
| --- | --- | --- | --- |
| `"ENG"` (default) | `ENGOptimizer` | energy natural gradient: Gauss-Newton on the residual rows, dense Gram, line search | `optimizers/optimizers.py` |
| `"MFENG"` | `MatrixFreeENGOptimizer` | same direction by CG without forming the Gram; options `maxit=1000`, `rtol=1e-10`, `matrix_free=True` | `optimizers/matrix_free_ng.py` |
| `"ANaGRAM"` | `ANaGRAMOptimizer` | pseudo-inverse of the Jacobian; `svd_threshold=1e-4`, `relative_threshold=False`, `solver="auto"` | `optimizers/anagram.py` |
| `"RATATAM"`, `"RATATAM-LM"` | `RATATAMOptimizer`, `RATATAMLMOptimizer` | chunked ANaGRAM with proximal anchor; `divisor=3`, `delta_reg=1e-4` | `optimizers/ratatam.py` |
| `"DSGNAR"` | `DSGNAROptimizer` | doubly-sketched Gauss-Newton, for many parameters; `residual_sketch=2000`, `parameter_sketch=2000`, reweights losses (`auto_adjust=True`) | `optimizers/dsgnar.py` |
| `"Adam"`, `"AdamW"` | `ScimbaAdam`, `ScimbaAdamW` | `learning_rate=1e-3`, `b1=0.9`, `b2=0.999`, `eps=1e-8`, `weight_decay` (AdamW 1e-4, Adam 0), `schedule` (`ConstantSchedule`, `CosineDecay`, `ExponentialDecay` from `optimizers/schedules.py`) | `optimizers/native_optimizers.py` |
| `"Muon"`, `"Momentum"`, `"LC-Momentum"`, `"LCD-Momentum"` | `ScimbaMuon`, ... | first order | same |
| `"L-BFGS"` | `ScimbaLBfgs` | `memory_size=10`, `scale_init_precond=True`, `max_linesearch_steps=20`, strong Wolfe | same |
| `"SS-BFGS"`, `"SS-Broyden"` | `ScimbaSsBfgs`, `ScimbaSsBroyden` | self-scaled BFGS with dense `n_theta x n_theta` inverse Hessian, strong Wolfe, `max_linesearch_steps=25` | same |

ENG options (`ENGOptimizer` docstring, real defaults):
- `matrix_regularization=1e-6` (damping `eps` of `A^T A + eps I`, a traced leaf); `matrix_regularization_scaling="identity"|"relative"|"diag"`.
- `linesearch="logarithmic_grid"` (default, `nb_max_steps=10`, steps `2^-9 ... 1`, all evaluated in one vmapped loss), `"armijo"` (`armijo_c1=0.01`), `"strong-wolfe"` (`wolfe_c1=1e-4`, `wolfe_c2=0.9`). `linesearch_keep_current=False`, `linesearch_on_failure="keep_current"` (Armijo), `linesearch_warm_start=False`.
- `adaptive_matrix_regularization=False` (Levenberg-Marquardt style, forces Armijo unless strong-Wolfe; factors 10 up, 0.5 down, floor 1e-12).
- `gram_solver="cholesky"|"lu"|"qr"`, `gram_assembly="symmetric"` (`gram_blocks=2`) or `"gemm"`, `gram_side="auto"|"params"|"points"` (auto solves the smaller of the `(P,P)` Gram and the `(rows,rows)` kernel), `grad_from_jactheta="auto"` (analytic MSE gradient from the Gram's rows; on when every loss is `ScimbaMSE`), `block_diagonal_preconditioning=False` with `n_subdomains` (FBPINN).
- Step scale: `eta = 1` is twice the Gauss-Newton step, `eta = 1/2` the Gauss-Newton step (`ENGOptimizer` docstring).

Which wins (evidence only):
- Root `CLAUDE.md` ("Optimiseur : ENG par défaut"): on learned DG problems (mapping, flux) ENG converges where Adam fails. Comparing two cases with two optimisers loses days.
- Physics-informed FNO pre-training, Poisson on the unit square (`examples/examples_jax/neural_operators/physic_no/fno_physics_eng_pretraining.py`, page `optimizers/doc_math/05_physics_neural_operators.html`): every ENG row reaches 1.1 to 1.5 times the decoder floor; Adam (constant step, untuned) ends at 7 times the floor after 120 s. One seed, a problem that favours Gauss-Newton (residual linear in the output).
- Adapters (PiSSA) on a PINN or FNO: ENG reaches 1e-2 in 10 to 30 epochs (0.8 to 3.9 s), then rounding level in five of six rows; SS-BFGS ends at 7e-3 to 1.7e-1 out of distribution and 1e-4 in distribution (same doc page 05, `examples/examples_jax/fine_tuning/README.md`).
- Poisson PINN with `laplacian_2d_square.py`: the file runs ENG (50 epochs), Adam (1000), SS-BFGS (100) side by side, results printed, none recorded in the repository.
- No recorded benchmark table of PINN optimisers exists in the repository (`benchmarks/benchmarks_jax/pinns/` holds the benchopt definitions: `Makefile` runs Adam, L-BFGS, SS-BFGS, SS-Broyden for 2^11 iterations and ENG, ANaGRAM for 2^9, MFENG for 2^9 on `laplacian_2d_square_weak_bc`; outputs are not versioned).

Defaults for adapted spaces: `second_order_options("ENG")` returns `{"matrix_regularization": 1e-4}`; `"ANaGRAM"` gets `svd_threshold=1e-2` (`fine_tuning/second_order.py`). The bilinear adapter parametrisation has an exact gauge kernel, `n_theta` Gram ill-conditioned to 1e16 to 1e19 (`fine_tuning/doc_math/04_second_order.html`).

## 9. Performance options and costs

- **`n_theta` check.** `n_trainable(space)` (`numerical_solvers/partition_parameters.py`) must equal the sum of the fields you meant to train. A frozen array that slips into the active set costs `O(P^3)` in the ENG Gram and is an exact kernel direction (Cholesky `nan`). `trainable` is a gate: a leaf is active only if its field declares `trainable(True)`; `trainable(obj, False)` freezes a subtree (root `CLAUDE.md`). Sharing one active network between several patches raises an error by design.
- **ENG cost.** A step costs one residual Jacobian (`n_rows x P`), the Gram `O(n_rows P^2)` and a Cholesky `O(P^3)` (`optimizers/NOTES`). Measured epoch, CPU (Apple Accelerate), parametric Poisson 2D, `gram_assembly="symmetric"`, `gram_blocks=2`: P=271 5.7 ms, P=941 27.7 ms, P=3481 368 ms (`optimizers/notes/core_and_native_optimizers.md`, 2026-10-03). Beyond a few thousand parameters use `"MFENG"` (CG, no `P x P` storage) or `"DSGNAR"`, or train adapters only. GPU timings were not measured there.
- **`gram_side="auto"`** goes to the kernel `(rows, rows)` when rows < P; `block_diagonal_preconditioning=True` needs `gram_side="params"`.
- **float64.** `import scimba_jax` enables x64. Natural-gradient methods rely on it (Gram condition numbers 1e16+ for adapters). float32 parameters stay float32 through the native optimisers (cast in `_step`, 2026-11-24); a trainable parameter created float32 under x64 was a past bug (`PirateNetBlock.alpha`).
- **Batch size and points.** `n_colloc` sets the rows of the Jacobian, hence the ENG cost. Fewer points with `resample=True` is the usual trade. `EnsemblePINNProjector` for N independent PINNs.
- **Batch training of many PDEs.** `ContinuousBatchedProjector` and `DiscreteBatchedProjector` take `points_per_model` / `nodes_per_sample` to subsample the rows without bias (ENG, MFENG, ANaGRAM only).
- **Compile counts.** Eager JAX arithmetic compiles per operation; the dominant compile cost of PINN set-up is eager code outside `jit` (network evaluation, weight init, `ravel_pytree`; root `CLAUDE.md`, "Compilation"). Two projectors built alike share the executable (`numerical_solvers/notes/projectors.md`, 2026-11-20); a fresh closure or a Python callable with identity equality in `aux_data` breaks that. The same `Projector` retrained compiles 0 programs.
- **`EnsemblePINNProjector`** (`ensemble_projectors.py`, notes `pinns_and_semi_lagrangian.md`): AntiDerivative1D, 32x32 MLPs, 3000 epochs, CPU: N=10 7.3 s against 31.4 s for a loop of Projectors, N=20 12.2 s against 60.1 s, same errors. For members of 384x384 the gain falls to x1.18 with 7x the memory: loop instead. Members must not share parameters; PDEs must differ only through pytree leaves. Default optimiser Adam. Prefer `ParametricField` to registry functional fields for a family (a scan is x2.2 slower with the registry).
- **ScannedMLP** for deep stacks, compile time constant in depth (`networks/NOTES.md`).
- **Eager forward passes stay eager**: do not jit `net(x)` yourself for evaluation loops; evaluate through `space.evaluate`.

## 10. Known traps

- Boundary layers: strong multiplier stalls (section 6). A PINN from scratch on a thin layer is at relative error 0.97 after 100 ENG epochs and needs 500 epochs to reach 1.3e-4 (`fine_tuning/README.md`, one seed); use pre-training on thicker layers and `fine_tune` (section 11) when a family is needed.
- `ENG` damping for adapted spaces: the default `1e-6` does not control the adapter curvature, use `second_order_options("ENG")`.
- Misspelled option: now an error. A removed option that used to be tolerated (`alpha`, `beta`, `learning_rate` passed to ENG) is rejected too.
- Weights as dict need the right length: `Projector` raises `ValueError` listing the residual sizes.
- `Projector.project` returns the best space found; with `resample=True` the best loss is scored on different draws.
- C0 decoders (Q1, ReLU nets) cannot carry a strong second-order residual: the Hessian vanishes cell by cell; use an energy (Deep Ritz) or a Galerkin residual (`neural_operator/physic_no/NOTES.md`).
- A hybrid space with a linear post-processing operator is invisible to a DG projection loss; bound a bare scalar by a sigmoid; start from identity plus a correction (root `CLAUDE.md`).
- `n_epochs` of a batched projector counts optimisation steps, one minibatch each; size a schedule (`CosineDecay`) on the number of steps (`neural_operator/discrete_no/NOTES.md`).
- Time stepping inside a loss with registry functional fields: see `EnsemblePINNProjector` note above.
- Inverse problems: the unknown coefficient must be declared in a user class with `trainable(True)` or be a `ScalarParam` in the space; model data are frozen by default. A mesh reachable through the loss can be deformed by the optimiser (1578 active reals for a 337-weight net on the disk, root `CLAUDE.md`): check `n_trainable`.
- `FourierEmbedding` frequencies are frozen unless `learnable=True`: choose `std` for the band the solution needs.
- Tests and examples must run in the pipeline in seconds: convergence studies go to `benchmarks/`.

## 11. Special structures

### 11.1 Time-dependent PINNs
- Space-time PINN: `t` is an input (`model_type="t_x"`), `HeatND`, `AllenCahnND`, ... with `bc="weak"|"strong"`, `ic="weak"|"strong"`, `f_ic_rhs`. Example: `examples/examples_jax/pinns/time_dependent_pdes/parabolic_pdes/heat_1d.py` (`Projector(model, space, sampler)`, `project(key, space, 50, 900, 2000, 2000)`).
- `MultiTimeProjector(windows, model_factory, projector_factory, spaces, sampler, f_ic_0, key, n_epochs, ...)`: chains PINNs over time windows with automatic initial condition hand-off. Used in `examples/examples_jax/pinns/time_dependent_pdes/parabolic_systems/gray_scott_2d.py` (README of the folder).
- `DiscretePINN(main_domain, time_domain, sampler, out_size, nt, butcher_tableau, explicit_pde, implicit_pde, ...)`: Runge-Kutta in time (implicit, explicit, IMEX, DIRK), one PINN per stage, `initialize(key, space, f_init, n_epochs, n_colloc, matrix_regularization=...)` then `solve(key, space, n_epochs, n_colloc)`. The time loop is a `lax.scan`. Examples: `examples/examples_jax/time_discrete_neural_methods/discrete_pinns/` (`nd_heat.py`, `1d_euler.py`, `1d_advection_imex.py`, `2d_multiscale_euler.py`, `1d_viscous_burgers_with_source.py`). Benchmarks: `benchmarks/benchmarks_jax/time_discrete_neural_methods/`. `nd_heat.py` initialises with 250 + 50 d epochs and then uses 5 epochs per time step, with `matrix_regularization=1e-8`.
- Shocks: `ShockFittingConservationLaw1D` (`temporal_pde/shock_fitting.py`) with `shock_fitting_approximation_spaces.py`; example `burgers_riemann_shock_fitting_1d.py`.
- The neural semi-Lagrangian solver was removed on 2026-11-18.

### 11.2 FBPINNs
`examples/examples_jax/fbpinns/` (README has the ansatz and the case list). Space: `FiniteBasisApproximationSpace(dims, [([net_1, ..., net_J], "scalar", None)], window_function=make_cartesian_window_function(...), model_type="x")`. The sum is `sum_j w_j N_j` with raised-cosine windows normalised to a partition of unity (`NormalizedWindows`, overlap 1.5 by default). Training in the README: ENG with Armijo, 1000 to 2000 points; on a Cartesian grid `block_diagonal_preconditioning=True` keeps one Gram block per subdomain, the disk and ball cases use the full Gram. All cases use the strong Dirichlet multiplier. The README records no results. `laplacian_2d_fuse_pinn.py` uses overlapping windows on triangulation vertices (`nodal_overlap_windows.py`).

### 11.3 Fine-tuning and adapters
Pre-train once, adapt with few weights (`src/scimba_jax/nonlinear_approximation/fine_tuning/`, `examples/examples_jax/fine_tuning/README.md`, doc pages 1 to 7).
- `adapted = fine_tune(space, "pissa", targets=None, exclude=(), spectral=None, freeze_others=True, key=None, r=4, ...)`: returns a copy, base weights and every other trainable field frozen, output unchanged. Families in `ADAPTERS`: `pissa` (default), `lora`, `dora`, `lokr`, `svf`, `vera`, `oft`, `diag`, `bias`; spectral (FNO) in `SPECTRAL_ADAPTERS`: `spectral_lora_shared`, `spectral_tucker`, `spectral_modescale`, via `spectral=`. `targets`: `None` (all eligible), int k (last k), path name, callable, or list. ICNN, PICNN and invertible nets are excluded by default.
- Then rebuild the projector on the adapted space: `Projector(model, adapted_space, sampler, optimizer="ENG", **second_order_options("ENG"))`. `n_theta` is the adapter count (357 for rank 4 PiSSA on a 2-32-32-1 MLP of 1185 weights, `doc_math/04_second_order.html`).
- `adapter_summary(model)` prints the adapted layers and the nominal gauge; `merge_adapters(model)` gives back a classic space (same output, original treedef); `balance_adapters` is optional.
- Evidence (boundary layer, `examples/examples_jax/fine_tuning/boundary_layer_specialisation.py`, CPU, float64, one seed, 100 ENG epochs at `eps* = 0.015`, relative L2): PiSSA r=2 on layers 1,2 (256 weights) 5.0e-4 in 1.75 s; PiSSA r=4 (650) 1.1e-4 in 3.10 s; all 2273 weights 1.1e-4 in 15.21 s; non-parametric small PINN from scratch (957 weights) 9.7e-1 after 100 epochs and 1.3e-4 after 500 (16.1 s). The pre-training (73 s, 500 ENG epochs on `eps in [0.03, 0.3]`) is paid once.
- On Poisson the PINN from scratch is as good as the adapters (`parametric_pinn_specialisation.py`: 4.4e-4 from scratch against 2.1e-4 for PiSSA r=4); fine-tuning pays when the from-scratch problem is hard.
- Low-rank adapters give an exact Gram kernel; ENG handles it with damping 1e-4 (kernel fraction of the direction 5e-8 at `eps=1e-6`, `doc_math/04`).
- A faster ENG epoch is not the gain: per epoch cost is dominated by the Jacobian (ENG 52 to 59 ms for rank 1 to 8 against 75 ms full, same page).

## 12. Closest examples and tests

- Poisson, strong and weak BC, ENG/Adam/SS-BFGS: `examples/examples_jax/pinns/stationary_pdes/elliptic_pdes/laplacian_2d_square.py`.
- Parametric, Neumann/Dirichlet: `laplacian_2d_square_parametric_dirichlet_neumann.py`, `laplacian_2d_disk_parametric_dirichlet_neumann.py`.
- Interface problems: `bi_material_electrostatic_2d.py`, `magnetostatic_2d_tri_material.py`.
- Systems: `elliptic_systems/navier_stokes_2d_lid_driven.py`, `navier_stokes_3d_aneurysm.py`, `navier_stokes_3d_aneurysm_transfer.py` (BoxEmbedding, fine-tuned transfer).
- Hyperbolic: `time_dependent_pdes/hyperbolic_pdes/burgers_shock_formation_1d.py`, `hyperbolic_systems/shallow_water_dam_break_1d.py`; dispersive `kdv_1d.py`.
- Inverse: `inverse_problems/helmholtz_inverse_nu.py` (weights 1, 10 on the boundary, 50 on data, `matrix_regularization=1e-6`).
- Optimal transport: `optimal_transport/density_transport_2d_*_bc.py`.
- ODEs: `pinns/odes/malthus_equation.py`, `examples/examples_jax/ode/`.
- 3D weak/strong study: `examples/examples_jax/fem/learnable_approach/advection_3D_pinn_bc_study.py`.
- Benchmarks: `benchmarks/benchmarks_jax/pinns/` (benchopt; datasets `laplacian_2d_square_weak_bc`, `laplacian_4d_hypercube_strong_bc`, `heat_1d`, `bi_material_electrostatic`, `malthus`, `linearized_euler_1d`, `laplacian_2d_disk_parametric`; networks MLP, ResNet, PirateNet via `solvers/pinn_network.py`); `benchmarks/benchmarks_jax/time_discrete_neural_methods/`.
- Tests: `tests/test_jax/nonlinear_approximation/numerical_solvers/` (`test_physic_no_eng.py` for adapters and batched ENG), `tests/test_jax/nonlinear_approximation/`.

## 13. Deeper reading

- `src/scimba_jax/nonlinear_approximation/numerical_solvers/NOTES.md` and `notes/` (projectors, batched, ensemble, discrete PINN).
- `optimizers/NOTES.md`, `optimizers/doc_math/01_natural_gradient.html` to `05_physics_neural_operators.html`.
- `networks/NOTES.md`, `networks/doc_math/`; `approximation_spaces/NOTES.md`; `integration/NOTES.md`.
- `fine_tuning/doc_math/01` to `07`.
- `doc_dev/decision_trees.html` (what does the network represent), `doc_dev/guide_*.html`.
- Root `CLAUDE.md`: "Ce qui s'apprend", "Compilation", "Solveurs : tout se batche".

## 14. Decisions, lessons and open questions (dated)

Details and numbers in `methods/logs/pinns.md`. Decisions are Franck's unless marked.

Decisions
- 2026-11-04, fine-tuning is a verified user option (no paper campaign): adapters (LoRA, PiSSA, IA3, VeRA, DoRA, OFT, spectral variants) through `fine_tune` / `merge_adapters`; the last-layer lstsq / VarPro phase was dropped (covered by `DeepBasis`). Defaults (shared LoRA, `freeze_others=False`, separate `spectral_targets`) were chosen by the assistant on Franck's delegation.
- 2026-10-31, Helmholtz sign: all residuals and weak forms use `Lap u + k^2 u = f` (`models/helmholtz/choices.md`).
- 2026-10-31, ENG scaling: eta=1 is twice the Gauss-Newton step, eta=0.5 is Gauss-Newton; kept and documented (`optimizers/notes/core_and_native_optimizers.md`).
- 2026-11-29, 3D PINN Navier-Stokes aneurysm: one network of 5x16 (~1.2k parameters) for every step; transfer by PiSSA / LoRA r4 took 58-60 s against 267 s from scratch (log).

Lessons
- Adapters on a parametric PINN: 100-200 adapter weights reach 1e-3 in 0.05-0.2 s at an interior mu* (7-30x cheaper than scratch), no gain at the edge of the range, and ENG with eps 1e-4 on adapters of at most 198 weights can worsen the error there (no best-iterate safeguard).
- `ScannedMLP` trained only 33 of 177 parameters before 2026-10-31 (`scan_weight`, `scan_bias` were not `trainable`): rerun any older result built on it.
- RATATAM / RATATAM-LM stagnate even on the full network (possible bug, not adapter specific).

Open questions
- Best-iterate or damping safeguard for ENG on tiny adapters (proposal, not launched).

## Pending library changes (branch fix/silent-bugs, 2026-11-30, not yet on develop)

- ENG: `adaptive_matrix_regularization=True` switches the default log-grid line search to Armijo with a warning; choose explicitly with `linesearch="armijo"` or `"strong-wolfe"`.
- `EnsemblePINNProjector` cannot use ENG today (its optimizer takes the PDE as a vmapped argument; ENG has no model-as-argument path): it stays on Adam. Franck wants ENG there: open feature.
