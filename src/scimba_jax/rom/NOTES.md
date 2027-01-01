# rom: design notes

Docstrings say what the code does; this file says why. The plan and the
user's decisions are in `notes/rom_plan.md` (phase A = this folder's bases).
Scope (user, 2026-10-28): stationary (elliptic) problems, JAX only (the
code goes through the `scimba` hat, but nothing is run or fixed on torch).
Time-dependent models (plan `notes/rom_time_and_manifold_plan.md`) start with phase T1.

## Index (split into `notes/`)

This file is the index of the design notes. The full text lives in themed files under `notes/`; sections are verbatim and in chronological order within each file. New decisions go to the themed file that fits (or a new one), then one line below.

Current state: read the latest dated section of the theme you touch. Open items: search `notes/` for "Not done", "Open" or "TODO".

### [Bases, greedy, snapshots, reduced solve](notes/basis_greedy_and_solve.md)

- Modules
- Bases follow the structure of the full spaces (user rule, 2026-10-28)
- Greedy over several blocks
- Inner product (`inner_product.py`)
- POD (`basis.py`)
- Static size `r` (user decision Q1)
- Greedy
- DEIM (`hyperreduction/collateral.py`, `CollateralBasis`)
- Snapshots and lifting (`snapshots.py`, user decision Q3)
- Reduced Galerkin solve (`reduced_solve.py`)
- Realistic cases (`tests/test_jax/rom/test_structured_basis.py`, 2026-10-28)

### [Linear ROM, detection, hyper-reduction inputs, performance](notes/linear_rom_phase_b.md)

- Examples (`examples/examples_jax/rom/`, 2026-10-29)
- Pointwise tangents (`linear_approximation/galerkin/pointwise.py`, B1, 2026-10-29)
- Detection (`detect.py`, B1)
- Operator interpolation (`hyperreduction/operator_eim.py`, B2)
- LinearROM (`linear.py`, B2)
- Supremizers (`supremizer.py`, B2)
- Hyper-reduction as an input (`hyperreduction/base.py`, user decision 2026-10-29)
- Empirical quadrature (`hyperreduction/quadrature.py`, 2026-10-29)
- Sampled state (`linear_approximation/galerkin/pointwise.py`, 2026-10-29)
- Performance (2026-10-29, measured first)

### [Nonlinear ROM, ECSW, residual DEIM, learned hyper-reduction](notes/nonlinear_rom.md)

- NonlinearROM (`nonlinear.py`, B3, 2026-11-01)
- ECSW on states (`hyperreduction/quadrature.py`)
- Residual DEIM (`hyperreduction/residual_deim.py`)
- Why the residual DEIM uses Newton states, and the classical variant (2026-11-01)
- Learned hyper-reduction (`hyperreduction/learned.py`)
- Basis size from a tolerance under jit/vmap (`basis.py`, 2026-11-01)
- Nonlinear validation (`examples/examples_jax/rom/validation/nonlinear_diffusion.py`, 2026-11-01)

### [Time-dependent ROMs, phase T1](notes/time_roms_t1.md)

- Time is one more entry of the parameter (`time_snapshots.py`, `dynamics.py`)
- Reduced field and flows; the pytree callable as `vector_field`
- Traps met
- Measured (errors against r, compilations, online cost at two sizes)
- Not done / open

### [Structured time models, phase T2](notes/time_roms_t2.md)

- A structured model hands a scalar to `ode_approx` (the energy as a line integral of the ECSW residual)
- Traps met (treedef by identity of the vector field spaces, a float in the aux, conventions of theta)
- Measured (energy decay, drift with and without a symplectic basis, IMEX / exponential, LSPG, acceptance)
- Not done / open

### [Trial manifolds, phase M1](notes/manifolds_m1.md)

- Everything is a feature manifold `decode(z) = B phi(z)`: the hyper-reductions are fitted on `B` and a small chain rule is new (`manifold/elliptic.py`)
- `basis=` and `manifold=` take one path (`LinearManifold` bitwise); a nonlinear manifold is a `NonlinearROM` branch
- Traps met (plain Newton diverges, regularisation, `ResidualDEIM` floor, `_online` under a trace, ECSW on features)
- Measured (quadratic against linear at equal r, acceptance, online cost at two sizes)
- Not done / open

### [Feature manifolds with networks, phase M2](notes/manifolds_m2.md)

- One class `FeatureManifold(phi, modes=None)` (`B = Id` never stored); POD + network on `B`, full MLP with a masked last layer through `decode_at`
- Hyper-reduction by the sampled closure (`closure_fit`: proxy fit, `retarget` on the closure DOFs) or none (`FullDecode`, report says O(N))
- Traps met (the same network twice in the model pytree, Dirichlet DOFs of a decoder with no modes)
- Measured (bitwise linear case, decode_at vs full decode, tangent vs finite differences, online cost at two sizes with and without decode_at)
- Not done / open

### [Convolutional and graph feature manifolds, phase M3](notes/manifolds_m3.md)

- Same `FeatureManifold(phi, modes=None)`: `ConvDecoder` / `ConvEncoder` (transposed / strided convolutions on the node grid, `GridStateField` adapter) and `GraphDecoder` / `GraphEncoder` (nodal graphs, multigrid transfers as pooling)
- `ConvDecoder.at`: receptive field of the sampled DOFs (online compute independent of N, stem storage O(N)); the GNN decodes in full, report says O(N)
- Measured (`at` vs full decode, tangent vs finite differences, compile counts, online cost at two sizes)
- Not done / open

### [Residual metric of LSPG / Petrov-Galerkin, phase PC](notes/residual_metric_pc.md)

- `residual_metric=` (an `InnerProduct`, or a linear preconditioner `P` with `Y = P^T P`) read through one protocol (`dual_left/right/pair/gram`); hyper-reduced, `P` is applied offline to the `m` residual modes
- Time LSPG in a metric through two offline maps (`S^T Y S`, `S^T Y U`); `test="petrov"` is the LSPG normal equations; default bitwise unchanged
- Traps met (a closure solved from `u = 0`, the encoder of a non-orthonormal `B`, a CG solve as `P` inside Gauss-Newton)
- Measured (the TP: 1.26e-1 with `Y = I`, 8.4e-5 with `L_0^{-1}`; 2D multigrid `P` = exact inverse)
- Not done / open

### [Hyper-reduced autoencoders, phase HR1](notes/hyperreduction_autoencoders.md)

- `CollocatedResidual` (LSPG on `m` rows, a `ResidualDEIM` subclass), point selectors DEIM / Q-DEIM / S-OPT / given on residual or solution modes, `ResidualDEIM(points=)`
- `SampledManifold` + `GappyPOD` (decoder known on its sample; `decode_is_exact`, report keys), BDF2 in `ReducedTimeScheme`, `InnerProduct.field_scaled`, `transition_map`, `GaussianEncoder`, CNN on POD coefficients
- Traps met (`ReducedTimeScheme` called `galerkin` before branching; an identity gather broke bitwise)
- Measured (oracles at 1e-15 or bitwise, BDF2 ratio 4.04, defaults bitwise by hash)
- Not done / open (one compilation per new sample: HR2)

### [Learned reduced models, phase T3](notes/learned_roms_t3.md)

- Coders (`ReducedModel` or `ManifoldCoders`) + one learned slot (`LearnedReducedField`, `LearnedClosure`, `LearnedReducedFlow`, `ReducedTimeScheme(closure=)`); flows and rollout reused
- Losses `latent` / `decoded` / `physics` / `derivative` are data residuals on `LearnedROMSpace`, trained by the `Projector` (`project_learned`)
- Measured (Galerkin and DMD oracles to 1e-16, ENG step = least squares to 5e-13, physics rows = FOM to 2e-15, defaults bitwise by hash)
- Not done / open (phase L, physics on manifolds = M4)

### [Time models on nonlinear manifolds, phase M4](notes/manifold_time_m4.md)

- The basis time algebra in feature coordinates `c = phi(z)` (`time_system`), pulled back by `T` (`pull_back`); route A every hyper-reduction on `B`, route B collocation or `FullDecode`; `initial=`; `gradient_flow` with the metric `(T^T M_B T)^-1`
- Traps met (the M1 `_tangent_columns` fill bug, `has_aux` slower, eager tangents at build)
- Measured (0 recompilation, vmap = loop, costs against POD at two FOM sizes, disguised linear = POD on every path, quadratic vs POD)
- Not done / open

### [Training, phase L](notes/training_l.md)

- Coders of a manifold as an approximation space (`CoderSpace`, losses reconstruction / decoder / KL) trained by the `Projector` with T3's builder (`data_projector`) and `project_learned`; stages through `gated`
- Paths that are not the Projector (`hyperreduction/learned.py`); a new `Projector` recompiles (static data samplers)
- Measured (trained autoencoder 4.9e-4 vs POD 3.3e-3 at r = 3 on Burgers, gradients vs finite differences, compile counts, POD `decode_states` jitted 1.53 -> 0.11 ms bitwise)
- The online cost of route A is a POD of n modes: the lever (entity tangents `B_e T`)
- End-to-end training through the NO (2026-11-29): `discrete_operator(keep=)` (the decoded rollout), closure offline then end to end, CNN autoencoder + latent RK4 field in three stages; what did not work
- Not done / open

### [Continuous decoder D(z, x), phase C1](notes/continuous_decoder_c1.md)

- `ContinuousDecoderManifold` = `FeatureManifold(CoordinateFeatures(net, X_dof), modes=None)`: a network of (latent, point) read at the DOF positions; `at` evaluates the sampled DOFs only; online machinery reused unchanged; seeded Adam training; P1 / P2 / P3 benchmarks (annulus with Robin on an unstructured mesh); traps (2D ECSW closure memory, build at 400 mu, ECSW Galerkin-only); measured; not done / open
