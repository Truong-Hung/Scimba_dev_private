# Time-dependent ROMs and nonlinear reduced manifolds: plan

Status: plan agreed with the user on 2026-11-08, nothing implemented yet. Class
names are provisional. It extends `notes/rom_plan.md`: phases A and B are done
(bases, LinearROM, NonlinearROM, hyper-reduction ECSW / EIM / DEIM, learned
coefficients and quadrature).

## 1. Principles

1. **A ROM is built like a FEM scheme, then handed to the learning framework.**
   - First the ROM class is built with all its options (basis or manifold,
     structure, hyper-reduction, time scheme).
   - It is then passed to the neural-operator class (`PhysicNOApproximationSpace`)
     with the right trainable flags, and trained by the existing batched
     projectors.
   - No training code is specific to ROMs.
2. **Reduction produces an ODE object; time goes through the existing ODE API.**
   - Projection plus hyper-reduction gives a reduced vector field, energy or
     Hamiltonian, which is one of the `ode_approx` vector field spaces.
   - The existing flows advance it (`Rk4Flow`, implicit, IMEX, exponential,
     symplectic), through the single engine `utils.rollout`.
3. **Three parts, each projected or learned.**
   - The parts are an **encoder**, a **propagator** and a **decoder**.
   - Each one is either projected (POD, projection plus hyper-reduction) or
     learned (a network).
   - Each one is trainable or frozen, through the trainable gate.
   - The propagator can also be switched off entirely.
4. **Residuals are written simply, as functions.**
   - The latent code `z` is a plain named variable of a `ParamFunction`.
   - The user writes nothing (the HF physical model is reduced automatically),
     or writes on the decoded field, or writes in z.
5. **Batch first, everywhere.**
   - Every per-problem quantity is an explicit batch leaf: mu, initial condition,
     data. Nothing is closed over.
   - vmap over mu, offline and online.
   - No recompilation on a new mu, dt, snapshot value or weight value.
   - The online cost does not depend on N.
6. **One high-fidelity space per ROM.** All the members of a batch share it.

## 2. Decisions (user, 2026-11-08)

- **Q1.** Continuous-time reduction by default (reduce the ODE, then any flow).
  Discrete-time projection of the FOM time scheme (`ReducedTimeScheme`) is an
  option, and the only form of LSPG in time.
- **Q2.** `"hamiltonian"` is canonical and requires a symplectic basis, built by
  the linear PSD (`SymplecticPOD`).
  - Non-canonical models learn the vector potential `A_theta`, with
    `omega_r = dA_theta` (a degenerate Lagrangian).
  - Nonlinear symplectic decoders are postponed: they cannot always be built.
    Meanwhile a nonlinear manifold with Hamiltonian dynamics uses `A_theta`.
- **Q3.** For structured models, the scalar (E, H) is hyper-reduced, never the field.
- **Q4.** DMD is both a basis builder and a linear learned reduced field.
- **Q5.** Masked decoders: `decode_at` evaluates only the sampled DOFs. The full
  decode is a reference path.
- **Q6.** Convolutional autoencoders on Cartesian and block-structured patches,
  GNN everywhere else.
- **Q7.** Order: T1, T2, M1, T3, M2, M3, M4, then L.
- **Encoder.** In time it encodes the initial condition. In elliptic it is not
  used: the classical ROM, where the propagator solves for z from the data. The
  ROM encoder then only serves training and initial guesses.
- **Hyper-reduction while training.** The sample points are fixed, and learned
  only when explicitly asked (`LearnedQuadrature`). Option
  `hyper_reduction_training = "refit_every(k)" | "off"`.
  - Typical use is fine-tuning. Basic models are pre-trained without
    hyper-reduction, and it only enters at fine-tuning, where the manifold moves
    little.
  - Default: keep the fitted points and weights fixed, with an optional refit.
- **Losses.** Three types: data, HF physics, and **reduced residual**. The loss
  mechanism stays as it is, separate from the neural-operator mechanism; only
  the z side is added.
- **Time training.** A k-step rollout is one model for training, as today:
  `rollout=k` at training and any `n_steps` at inference (for example k = 1, then
  many steps).

### Decision (user, 2026-11-19, after the M1 review): one feature manifold
- Every manifold is `decode(z) = B phi(z)`: `z` (r) -> `phi(z)` (n) -> FE DOFs (N).
  ONE class, `FeatureManifold(phi, modes=None)`: `modes = B` a fixed `(N, n)`
  matrix (POD, POD + closure, POD + MLP), or `None` for `B = Id`, `n = N`, never
  materialised (a full autoencoder: MLP, CNN, GNN, `phi` maps to the DOFs).
  `AutoEncoderManifold` and `PODAutoEncoderManifold` are not separate classes:
  they are `FeatureManifold` with `modes=None` and with `modes=Phi`.
- The reduced model is the user's choice, never refused: LEARNED (a network
  propagator in z, the trainable slots of T3) or PROJECTED (Galerkin / LSPG in z
  with `J(z) = B dphi/dz` by jvp) with a hyper-reduction to pick: on `B` when
  there is one (M1's route: the residual is the linear model's on `B`); by
  sampled entities through `decode_at` when `phi` can evaluate only the sampled
  DOFs (masked last layer, CNN receptive field, GNN k-hop neighbourhood); other
  hyper-reductions later as further options; or none (full decode, O(N) online).
- The class states its cost instead of refusing: the ROM report says "online
  cost O(N)" when a full autoencoder is projected without hyper-reduction.
  Choosing a good representation and a good dynamics in the reduced space (a
  smooth trajectory in z for a full autoencoder) is up to the user.
- With `modes=None` the M1 identity `J^T R = T^T (B^T R)` does not apply: the
  projection goes through `J(z)^T R`, and hyper-reduction only through
  `decode_at`.
- Writing rule (documented and shown in the examples): put in `B` everything
  linear and fixed at the end of the decoder, keep `phi` small. A closure
  `Phi z + Phibar g(z)` is `B = [Phi | Phibar]`, `phi = [z; g(z)]` (quadratic
  closed form `g = W vech(z z^T)` absorbs `W` into `B`; a network `g_theta` keeps
  `B` fixed and trains `phi` only), not `B = Id`, `phi = Phi z + Phibar g(z)`:
  both are allowed and decode the same, but the second makes `phi` of size N and
  loses the hyper-reduction on `B`.

### Decision (user, 2026-11-19): a preconditioned residual metric for the projections
- Source: the user's TP (scimllectures `cours_SciML/2026/TP3/
  correction_tp_reduction_fermeture.ipynb`): `-(kappa(u; mu) u')' = f`, `kappa = mu_0 + u^2`,
  closure manifold `u_ref + Psi_r a + Psi_s g(a)`, Gauss-Newton on `||W G(u(a))||`.
  With `W = I` the minimiser is wrong (an `H^2`-type norm of the error: 4.8e-2 with the
  closure); with `W = L_0^{-1}` (the LINEAR Laplacian) `||L_0^{-1} G|| ~ ||e||` and the
  closure reaches 1.55e-4 (= its reconstruction error at the exact `a`); hyper-reduced:
  `W_deim = R_G (P^T U_G)^{-1}`, `R_G` the R of `QR(L_0^{-1} U_G)`, offline, online `O(mN)`.
  Normal equations: `J^T W^T W G = 0`, a Petrov-Galerkin whose test space is `W^T W J`.
- What exists: LSPG minimises `||R||_{X^{-1}}`, `W = U^T X^{-1} U` offline on the DEIM
  modes (the same structure), but `X` is the basis inner product, L2 mass by default:
  the TP's bad case for an elliptic residual; no option on the Galerkin side.
- To add (phase "PC" below), for linear AND nonlinear manifolds, stationary and
  `ReducedTimeScheme`: `residual_metric=` independent of the basis inner product: an
  `InnerProduct` (`energy` = the linear operator's), or a linear preconditioner `P` (the
  inverse of the linear part, its multigrid, the FOM preconditioner); hyper-reduced: `P`
  applied OFFLINE to the `m` residual modes (`W = (P U)^T (P U)`, m preconditioner
  applications), online unchanged; without hyper-reduction `P` online (stated O(N) cost).
  Galerkin: `test="petrov"` with the test space `P^T P J(z)`. Default: unchanged
  (bitwise), the docs recommend the linear-operator metric for elliptic residuals.

**Status (2026-11-19): PC implemented** (local commit, not pushed): `residual_metric=` on `NonlinearROM`,
`LinearROM` and `ReducedModel` (`rom/residual_metric.py`: `PreconditionedMetric` with `inverse_of`,
`multigrid`, `from_matrix`); offline Gram `(P U)^T (P U)` in `ResidualDEIM` / `OperatorEIM`, online
application (stated in the report) in `FullDecode`; time LSPG in a metric through `time_maps`;
`test="petrov"` in `reduced_residual` (the LSPG normal equations). Measured: TP port 1.26e-1 (`Y = I`) against
8.4e-5 (`P = L_0^{-1}`, the reconstruction error), hyper-reduced = full; 2D multigrid `P` = exact inverse
(8.200e-4 vs 8.199e-4); default bitwise unchanged (A/B against HEAD). Notes: `src/scimba_jax/rom/notes/
residual_metric_pc.md`; example `examples/examples_jax/rom/tp_closure_preconditioned_residual.py`.

**PC follow-up (2026-11-19, user decisions):** (1) `norm=` is a DEPRECATED alias of `residual_metric=` (`DeprecationWarning`,
same behaviour bitwise). (2) `initial=` (`"zero"` default, `"mean"`, an array, a function of `mu`) on
`NonlinearROM.solve / solve_pure / solve_batch`; the model stores `mean_coefficients`. (3) Centred POD:
`CenteredManifold` (`rom/manifold/centered.py`, `center="mean"` or a vector through `center_snapshots`): `u_ref`
is a constant column of `B` (`phi' = [phi; 1]`), NOT an offset of the Dirichlet lifting (the sampled
hyper-reductions read the lifting from the scheme and would miss it). Not done: `LinearROM` (linear solve, no start) and
the time `ReducedModel` (no centring yet).

## 3. Architecture

### 3.1 The trial manifold
```python
class TrialManifold(ScimbaPytree):
    def decode(self, z, mu=None): ...        # z in R^r -> HF DOFs (u = decode(z) + g)
    def encode(self, u, mu=None): ...        # HF DOFs -> z
    def tangent(self, z, mu=None): ...       # J(z) = d decode / dz, operator with r columns (jvp/vjp)
    def decode_at(self, z, entities): ...    # DOFs of the sampled entities only
```
- `LinearManifold(basis)` wraps `ReducedBasis`, with `decode = Phi z` and `J = Phi`.
  The existing models become this special case, bitwise unchanged.
- Every model takes `manifold=`. The `basis=` argument stays as a shortcut for
  `LinearManifold`.

| Manifold (`FeatureManifold(phi, modes)`, decision of 2026-11-19) | `B` (`modes`) | `phi` | encode | decode_at |
|---|---|---|---|---|
| `LinearManifold` (M1) | `Phi` | identity | `Phi^T M u` | sampled rows of `Phi` |
| `PODClosureManifold` (M1) | `[Phi, Phibar W]` | `[x; vech(x x^T)]` (closed form) or a network | `Phi^T M u` (exact, linear) | sampled rows of `B` |
| POD + network (M2) | `Phi` (N x n) | `D_theta`: r -> n | `E_theta(Phi^T M u)` | sampled rows of `Phi` |
| full autoencoder, MLP (M2) / CNN, GNN (M3) | `None` (identity, not stored) | `D_theta`: r -> N | `E_theta(u)` | masked last layer; CNN receptive field; GNN k-hop neighbourhood |

### 3.2 The reduced model
```python
rom = ReducedModel.build(
    fom,                                   # a scimba scheme (elliptic or time-discrete)
    manifold,                              # or basis=
    structure="generic",                   # | "semilinear" | "gradient_flow" | "hamiltonian" | "noncanonical"
    projection="galerkin",                 # | "lspg" (elliptic, or time via ReducedTimeScheme)
    hyper_reduction=EmpiricalQuadrature(tol=1e-6),   # | OperatorEIM | ResidualDEIM | LearnedQuadrature | None
    training=snaps,
)
```
- **Elliptic:** the propagator is the reduced (Gauss-)Newton in z with `J(z)`
  (`ReducedGaussNewton`, Galerkin or LSPG), differentiated by
  `solve_with_implicit_diff`.
- **Time, generic structure:**
  `z' = (J^T M J)^-1 J^T M R(decode(z) + g(t, mu), t, mu)`.

| structure | Reduced model | `ode_approx` space | Hyper-reduction on |
|---|---|---|---|
| `generic` | Galerkin field above | `GenericVectorFieldSpace` | the residual |
| `semilinear` | `L_r(mu) z + N_r(z, t, mu)`, `L_r` affine and precomputed | IMEX / exponential flows | `N_r` |
| `gradient_flow` | `E_r(z) = E(decode(z) + g)`, `G_r = (J^T M J)^-1` or given | `GradientFlowVectorFieldSpace` | **E** (ECSW, positive weights) |
| `hamiltonian` (canonical) | `H_r(z) = H(Phi z)`, symplectic basis | `HamiltonianVectorFieldSpace` | **H** (ECSW) |
| `noncanonical` | `L = A_theta(z) . z' - H_r(z)` | `LagrangianDegenerateVectorFieldSpace` + `DegenerateVariationalIntegratorFlow` | **H** |

- `ReducedTimeScheme(fom_time_scheme, manifold, projection="galerkin" | "lspg")`
  projects the FOM time-discrete residual, one Gauss-Newton per step. It is a
  step `step(t, z, mu)`, so it goes through `rollout`.
- Methods: `initial(mu)` (time), `propagate(...)`, `trajectories(flow, mus, t0, dt, n, keep)`
  (vmap(rollout)), `field(z, t, mu)` (a `ReducedField`, anywhere in the HF space),
  and `report()`.

### 3.3 Reduced residuals as functions
`z` is a named variable (signatures `"z_mu"` and `"t_z_mu"`), and the model
argument is the ROM. Nothing new is needed: `ParamFunction` accepts any named
variable, and the vector field spaces take `state_var="z"`. There are three
levels:

1. **Nothing to write.** `rom.reduced_residual(test="galerkin" | "lspg")` reduces
   the HF physical model as written: weak form, pointwise residuals in x, u and
   grad u. It decodes at the sampled entities, applies the hyper-reduction
   weights, and contracts with `J(z)^T` (or gives the LSPG rows).
2. **On the decoded field.** The user writes a pointwise residual as for a PINN
   or a weak form, and wraps it with `reduced(residual_pf, test=..., hyper_reduction=...)`.
   Inside, `u = decode(z)`.
3. **Directly in z.**
   `ParamFunction({"z": r, "mu": p}, lambda rom, z, mu: ..., "z_mu")`, using
   `rom.reduced_operator(mu)`, `rom.decode(z)` and `rom.field(z)`. Energies and
   Hamiltonians are scalar `"z_mu"` functions, and their gradient in z (by the
   algebra) gives the reduced field.

The same function serves three uses: the propagator's Newton (its Jacobian in z),
the reduced-residual loss (one more residual label of the physical model, on z),
and the field fed to the ODE API. In time it is evaluated along the reduced
rollout, in continuous form `z' - F_r` or as the reduced step residual.

### 3.4 From ROM to neural operator
```python
no = ReducedPhysicNO(
    rom,                                   # encoder / propagator / decoder taken from the ROM
    rom_coders="outside",                  # | "inside"
    use_propagator=True,                   # False: decode(encode(u)), the propagator is not evaluated
    trainable={"encoder": True, "propagator": False, "decoder": True},
    hyper_reduction_training="off",        # | "refit_every(k)"
)
space = PhysicNOApproximationSpace(list_models=[no], ...)
projector = ContinuousBatchedProjector(space, ...)     # or DiscreteBatchedProjector
```
- **`rom_coders="outside"`** (default):
  - encoder = the HF method's encoder (data to HF DOFs), then the ROM encoder;
  - propagator = the reduced solve (elliptic) or the reduced flow (time);
  - decoder = the ROM decoder, then the HF space's decoder (DOFs to field).
- **`rom_coders="inside"`:** the NO's encoder and decoder are only the HF
  method's. The ROM coders sit inside the propagator, so they are not hit
  directly by the physics losses, and they are trained through the propagator or
  frozen.
- **`use_propagator`** is static (the program changes). **`trainable`** only
  changes which leaves the optimiser moves.
- **Time:** the encoder gives z0 from the initial condition and mu, the
  propagator is the reduced step composed `rollout=k` times (one model for
  training), and inference runs any `n_steps`.

| Use | encoder | propagator | decoder |
|---|---|---|---|
| autoencoder only | trainable | **not evaluated** | trainable |
| autoencoder + learned propagation | trainable | network, trainable | trainable |
| autoencoder + projection, end to end | trainable | projection + hyper-reduction, differentiated | trainable |
| frozen POD + learned propagator | `Phi^T M`, frozen | trainable | `Phi`, frozen |
| closure | `Phi^T M`, frozen | projected or learned | only `g_theta` trainable |
| fine-tune everything | trainable | trainable | trainable |

- **Losses:**
  - data, through `DiscreteBatchedProjector` (snapshots, trajectories, latent codes);
  - HF physics, through `ContinuousBatchedProjector` (residual of the decoded field);
  - reduced residual (section 3.3, O(r, sampled cells) per sample).
  - ENG is the default optimiser.
- **Hyper-reduction while training:** fixed points; `"off"` (full decode, refit
  at the end) or `"refit_every(k)"` (refit outside the gradient). The default for
  fine-tuning keeps the fitted ones.
- **Learned components** (network slots):
  - `LearnedReducedField` `F_theta(z, t, mu)`;
  - `LearnedReducedEnergy` `E_theta` (ICNN allowed);
  - `LearnedReducedHamiltonian` `H_theta`;
  - `LearnedReducedFlow` (a step `Psi_theta`);
  - `LearnedClosure` (added to the projected field);
  - `LearnedVectorPotential` `A_theta`;
  - the closure network `g_theta`, and the encoder/decoder networks.

## 4. Bases and snapshots

- `TimeSnapshots.compute(fom, mus, t0, dt, n, keep, store_rhs=False)`:
  - runs the batched FOM through `rollout`, with the lifting `g(t, mu)`;
  - stores the states, times and mus, and optionally the right-hand sides
    `F(u, t, mu)`, which DEIM, ECSW and the learned fields need.
- Builders (all with `r | tol` and the `r_max` mask under jit/vmap):
  - `POD(pool="time_parameter")`;
  - `NestedPOD`;
  - `PODGreedy` (Haasdonk);
  - `DMD` (exact or optimized) and `ParametricDMD`, which return a basis **and**
    a `LinearReducedField`;
  - `SymplecticPOD` (cotangent lift or complex SVD, with the check
    `Phi^T J Phi = J_r`);
  - the existing `StructuredReducedBasis` (one basis per block).

## 5. Phases (pause for review after each)

Common rules:
- local commits in scimba `double_backend` (`--no-verify`), never pushed without
  the user's go;
- rule 1 (scimba infrastructure only) and the 10 performance rules of `CLAUDE.md`;
- `jax.random.key`, `MPLBACKEND=Agg`, no plots in tests, `pytest -n 2`, the
  heavy-run lock, footprint under 4-5 GB;
- JAX only;
- existing ROM tests and examples stay bitwise unchanged, and the ODE
  paths stay bit-identical;
- bilingual EN/FR doc_math page per phase (`rom/doc_math` 06 to 12), plus NOTES;
- agents: Sonnet by default, Haiku for the FR halves and mechanical work, Opus
  only where marked.

Common acceptance for every model of every phase:
1. vmap over mu equals the loop over mu;
2. no recompilation on a new mu, dt, snapshot value or weight value (compile-count
   guard);
3. online cost independent of N (measured at two FOM sizes);
4. the error falls when r grows, on unseen mu;
5. **NO wrapping test**: the phase's model wrapped as `ReducedPhysicNO`, and a
   forward pass of both batched projectors on a batch of two problems,
   untrained. The `"outside"` and `"inside"` cuts give the same field for the same
   weights, and `use_propagator=False` evaluates no solve.

| Phase | Content | Tests | Agent |
|---|---|---|---|
| **T1** | `TimeSnapshots`; `POD(time_parameter)`, `NestedPOD`, `PODGreedy`, `DMD`, `ParametricDMD`; `ReducedModel` `generic` (time) + hyper-reduction with a time axis (`TrainingData`) + flows + `trajectories`; `rom.reduced_residual` (level 1) with the `"z_mu"` / `"t_z_mu"` signatures; the `ReducedPhysicNO` wrapper skeleton (outside/inside, `use_propagator`, `trainable`) | 2D heat (linear, POD vs POD-greedy vs NestedPOD), 2D nonlinear diffusion (DEIM vs ECSW), 1D viscous Burgers (Rk4 and implicit Euler), DMD on heat, parametric DMD on unseen mu, NO wrapping test | Sonnet |
| **T2** | `semilinear` (IMEX, exponential); `gradient_flow` with energy ECSW; `hamiltonian` canonical with `SymplecticPOD`; `noncanonical` slot (`A_theta`, checked with the given canonical A); `ReducedTimeScheme` Galerkin and LSPG; residual levels 2 and 3 (`reduced(...)` on the decoded field; functions in z, energies and Hamiltonians as `"z_mu"`) | Allen-Cahn (energy decreases at every step), wave in (q, p) (bounded H drift with a symplectic basis and flow, drift shown with a non-symplectic basis), IMEX reaction-diffusion, `ReducedTimeScheme` Galerkin = continuous ROM with the same scheme, LSPG on Burgers, non-canonical with canonical A = Hamiltonian ROM | Sonnet, Opus if the symplectic or energy hyper-reduction blocks |
| **M1** | `TrialManifold`; `LinearManifold` (bitwise); `PODClosureManifold` with the **quadratic closed form** (regularised least squares, Geelen-Willcox); elliptic manifold Gauss-Newton (Galerkin, LSPG) with `decode_at` hyper-reduction | moving front in mu: quadratic beats linear at equal r; `LinearManifold` bitwise equal to the current models; NO wrapping test | Sonnet |
| **T3** | learned components of 3.4 as slots (scimba networks, trainable gate); training data (latent trajectories, projected derivatives from the stored `F`); the three losses evaluated once untrained; `hyper_reduction_training` option | an untrained network runs end to end in every class; finite gradients in theta for each loss; `rollout=k` at training and `n_steps` at inference | Sonnet |
| **M2** | `FeatureManifold(phi, modes=None)` generalised (decision of 2026-11-19): `modes` optional (`None` = identity, never stored), `phi` any scimba network with encoder `E_theta`; POD + MLP (`modes = Phi`) and full MLP autoencoder (`modes=None`, masked last layer); projection through `J(z) = B dphi/dz`; hyper-reduction on `B` when given, through `decode_at` otherwise, or none with the O(N) cost stated in the report; learned reduced model left to T3 | identity `phi` with `modes=Phi` = LinearManifold bitwise; POD + MLP hyper-reduced on `Phi` as M1; full MLP: `decode_at` = full decode on the sampled closure, tangent vs finite differences, online cost independent of N with `decode_at`, stated O(N) without; NO wrapping test | Sonnet |
| **PC** | `residual_metric=` (InnerProduct or linear preconditioner, applied offline to the residual modes) for LSPG, `test="petrov"` for Galerkin, on linear and nonlinear manifolds and `ReducedTimeScheme` (decision of 2026-11-19) | the TP case ported (nonlinear 1D diffusion, moving source, closure manifold): `W = I` vs `L_0^{-1}` reproduces 4.8e-2 vs 1.55e-4; hyper-reduced = full metric to the TP's digits; MG of the linear part as `P` on a 2D case: same error, offline cost m cycles; default bitwise unchanged | Sonnet |
| **M3** | the same `FeatureManifold(modes=None)` with convolutional `phi` (strided and transposed convolutions, grid adapter `GridStateField`) and GNN `phi` (pooling and unpooling, from the multigrid hierarchy if possible, otherwise heavy-edge matching; readout to `R^r`); their `decode_at` | small meshes only; `decode_at` = full decode; GNN equivariant to node ordering; compile count independent of the mesh size | Opus for the GNN pooling and masked decoders, Sonnet for the conv part |
| **M4** | time ROMs on every manifold (generic, gradient flow, non-canonical `A_theta`); `ReducedTimeScheme` on manifolds | T1/T2 cases with the quadratic manifold (quadratic beats linear on Burgers at equal r); untrained networks for shapes and costs | Sonnet |
| **L** | training of everything learned: losses, schedules, which parameters each mode trains, freezing, ENG, the batched projectors, hyper-reduction refit | its own detailed plan, written after the M4 review | later |

New files, by phase:
- T1: `rom/time_snapshots.py`, `rom/time_bases.py`, `rom/dynamics.py` (the time
  part of `ReducedModel`), `rom/residual.py` (reduced residual functions) and
  `rom/physic_no.py` (`ReducedPhysicNO`).
- T2: `rom/time_scheme.py`, plus the structured branches in `rom/dynamics.py`.
- M1: `rom/manifold/{base,linear,closure}.py`.
- T3: `rom/learned_dynamics.py`.
- M2: `rom/manifold/{pod_autoencoder,autoencoder}.py`.
- M3: `neural_operator/layers/grid_based/{strided_convolution,transposed_convolution}.py`,
  `neural_operator/layers/graph_based/pooling.py` and
  `rom/manifold/{conv_autoencoder,graph_autoencoder}.py`.

## T1 status

Design written 2026-11-19, before the code (the implementation notes and
measurements follow in `src/scimba_jax/rom/NOTES.md`, "Time-dependent ROMs").

### T1 design

The idea: **time is one more entry of the parameter.** The FOM is the
stationary Galerkin residual of the existing `ParametricProblem`, whose
parameter is the pytree `{"mu": mu, "t": t}`. So the phase-A/B machinery
(pointwise data, `TrainingData`, `OperatorEIM` / `EmpiricalQuadrature` /
`NonlinearTermDEIM` fits, sampled entities) works unchanged with a "time axis":
the training pairs are `(mu_j, t_k)`.

1. `rom/time_snapshots.py`
   - `TimeProblem(build, initial, shared)`: `build(shared, mu, t) -> scheme`
     (module-level function, wrapped by a value-equal `_AtTime` so that the
     inner `ParametricProblem.build` is `shared, {"mu", "t"} -> scheme`),
     `initial(shared, mu) -> (N,)` full DOFs. It gives `scheme`, `lifting`,
     `free`, `residual(mu, t, dofs)`, `initial_state(mu)` (homogeneous),
     `fom_field()`.
   - `FOMField(problem, free, mass_inverse)`: a pytree callable
     `(t, v, mu) -> -Xt^{-1} (free * R(lifting + v, t, mu))`, the FOM
     semi-discrete vector field on the homogeneous free DOFs
     (`Xt` = L2 mass restricted to the free DOFs, dense, built once).
     It is handed to an `ode_approx` flow as its `vector_field`.
   - `TimeSnapshots.compute(problem, mus, t0, dt, n, flow=ImplicitEulerFlow,
     keep="all", store_rhs=False)`: `vmap(rollout_steps)` over `mu` of
     `FlowStep(flow)` (the one engine); stores `values (B, n+1, N)`,
     `times`, `mus`, optionally `rhs`. `to_snapshots(pool)` returns the existing
     `Snapshots` (columns `(N, B (n+1))`), `extended_parameters()` the
     `{"mu", "t"}` pairs.
2. `rom/time_bases.py` (all return the existing `ReducedBasis`)
   - `POD(pool="time_parameter")` is the existing `POD` on
     `to_snapshots("time_parameter")`; `time_pod(...)` is a thin entry.
   - `NestedPOD(r_time, r)`: POD in time per mu, then a POD of the weighted
     (singular values) per-parameter modes.
   - `PODGreedy(r | tol)`: Haasdonk-Ohlberger; at each step the parameter of
     largest trajectory projection error, one new mode = first POD mode of
     the trajectory's projection residual (`X`-orthonormalised against the
     basis). Nested, `truncate(r)` works.
   - `DMD(r, exact | optimized)` and `ParametricDMD`: a basis `Phi` and a
     `LinearReducedField` `z' = A_r z` (continuous: `log(A_dt)/dt`);
     `ParametricDMD` interpolates `A_r(mu)` (reduced matrices in one common
     POD basis, RBF/linear in `mu`).
3. `rom/dynamics.py`
   - `ReducedModel.build(problem, basis, mus, snapshots, structure="generic",
     hyper_reduction=...)`: fits the hyper-reduction on `TrainingData` whose
     `mus` are the extended pairs and whose `states` are the snapshots
     (nonlinear problems) or the zero state (linear problems).
   - `ReducedModel.field(t, z, mu)`: `z' = -M_r^{-1} Phi^T R(...)` through
     `hyper_reduction.galerkin(problem, {"mu", "t"}, z)`; the Galerkin field of
     plan 3.2 with `M_r = Phi^T X Phi` (`X` the basis product = FOM mass).
     It is a `ScimbaPytree` callable `(t, z, mu)`, the `vector_field` of an
     `ode_approx` flow with `state_var="z"`.
   - `rom.flow(flow_cls, dt, **options)`, `rom.initial(mu)`
     (`Phi^T X v0(mu)`), `rom.trajectories(flow, mus, t0, dt, n, keep)`
     (`vmap(rollout_steps)` of `FlowStep`), `rom.field_at(z, mu, t)` (a
     `ReducedField`), `rom.report()`.
   - Deviation: `GenericVectorFieldSpace` of the plan's table is the
     metriplectic field; the generic Galerkin field is a plain pytree
     callable (`FlowTerm`), which `_make_paramfunc` reads live.
   - T1 limit: time-independent Dirichlet data (the lifting may depend on
     `mu`, not on `t`); build refuses otherwise.
4. `rom/residual.py`: `rom.reduced_residual(test="galerkin")`, level 1: the
   `ParamFunction` of signature `"z_mu"` (stationary) or `"t_z_mu"` (time)
   whose value is the hyper-reduced reduced residual `Phi^T R(decode(z), t,
   mu)` (and `z' - F_r` in continuous form for a time model), its Jacobian in
   `z` by the ParamFunction algebra.
5. `rom/physic_no.py`: `ReducedPhysicNO(rom, rom_coders, use_propagator,
   trainable, hyper_reduction_training)`: a `ScimbaPytree` model of a
   `PhysicNOApproximationSpace` (encoder = `Phi^T X (u0 - g)`, propagator = the
   reduced flow, decoder = `Phi z + g`); `outside` / `inside` cuts, static
   `use_propagator`, `trainable` as the trainable gate. Skeleton: no training.
6. Tests: `tests/test_jax/rom/test_time_rom.py` (2D heat, 2D nonlinear diffusion,
   Burgers 1D, DMD, parametric DMD, the five acceptance criteria) and
   `test_reduced_physic_no.py` (the NO wrapping test).
7. `rom/doc_math/06_time_reduced_models.html` (EN/FR) + the NOTES section.

### T1 result (2026-11-19)

Built as designed (files, classes and tests of the list above); measurements and
traps in `src/scimba_jax/rom/notes/time_roms_t1.md`, math page `rom/doc_math/06`.
Deviations from the plan:
- the generic field is a plain pytree callable, not `GenericVectorFieldSpace`
  (that class is the metriplectic field);
- `POD(pool="time_parameter")` is the class `TimePOD` (a `POD` subclass fed with
  `TimeSnapshots`); the existing `POD` is untouched;
- optimized DMD is not done (exact DMD only);
- Dirichlet data must not depend on `t` (refused at build);
- `ReducedPhysicNO` records `trainable` and refuses a true slot (T3);
- `rom.reduced_residual` also has `form="rhs"` (the field `F_r`) beside the weak
  residual `Phi^T R`.
Paused for review.

## T2 status

Design written 2026-11-19 (the implementation notes and measurements follow in
`src/scimba_jax/rom/notes/time_roms_t2.md`, math page `rom/doc_math/07`).

### T2 design

The idea: **a structured model hands one scalar (or a split) to the existing
`ode_approx` objects.** Nothing is integrated here; nothing is hyper-reduced but
the scalar.

1. `rom/time_structures.py`
   - `ReducedEnergy(field, rotation, n_nodes)`: the potential of the
     hyper-reduced Galerkin residual `g(z) = Phi^T R` by a Gauss line integral,
     `E_r(z) - E_r(0) = int_0^1 <S g(s z), z> ds`; `S = I` (gradient flow) or
     `S = J_r` (Hamiltonian). Plain autodiff gives `grad E_r = S g`. A
     `defect(t, z, mu)` measures the asymmetry of the Jacobian of `S g`.
   - `ReducedGradientFlowSpace`, `ReducedHamiltonianSpace`,
     `ReducedNonCanonicalSpace`: the three `ode_approx` spaces with their derived
     `ParamFunction`s held by value (same outputs, equal treedefs).
   - `PhaseHamiltonian`, `PhasePotentials` (`[K, U]` restrictions of the energy),
     `PhaseStep` (the `(q, p)` flows as a rollout step), `CanonicalVectorPotential`,
     `ReducedPotentials`, `DVIStep` (the two-step window).
2. `rom/semilinear.py`: `SemilinearTimeProblem(linear, nonlinear)` (a sum of two
   `TimeProblem` s, stepped by the FOM flows), `ImplicitPart` / `ExplicitPart` /
   `SemilinearField`, `ModalField` / `ModalStep` (the eigenbasis of the symmetric
   `K_r` for the exponential flows).
3. `rom/symplectic.py`: `SymplecticPOD(method="cotangent_lift" | "complex_svd")`
   and `symplectic_defect` (`Phi^T J_X Phi - J_r`).
4. `rom/time_scheme.py`: `ReducedTimeScheme(rom, dt, projection, n_iter)`, the
   projected implicit Euler residual, Galerkin and LSPG; a pytree callable
   `step(t, z, mu)` for `rollout`.
5. `rom/dynamics.py`: `ReducedModel.build(structure=..., projection=...,
   theta=...)` (the existing build body extracted as `_fit_part`),
   `ReducedModel.flow` dispatching on the flow class, `step(flow)`,
   `vector_field_space()`, `energy` / `energy_function()`, `reduced_operator()`.
6. `rom/residual.py`: level 2 `reduced(...)` + `fit_point_weights`, `test="lspg"`
   of `reduced_residual`; level 3 is a user `ParamFunction`.
7. Tests: `test_time_gradient_semilinear.py`, `test_time_hamiltonian.py`,
   `test_reduced_time_scheme.py`, `test_structured_physic_no.py`; cases in
   `tests/test_jax/helpers/rom_structure_cases.py`.

### T2 result (2026-11-19)

Built as designed. Deviations from the plan:
- the energy is the potential of the hyper-reduced *Galerkin residual*
  (nonnegative ECSW weights fitted on the entity contributions of `g` and its
  Jacobian), not a weight fit on entity energy values: the scheme has no entity
  energy density. Differences `E_r(z) - E_r(0)` are exact to the fit;
- a Hamiltonian ROM needs the two-component `(q, p)` FOM as ONE FE space (the
  existing `shared` block of `POD` is the cotangent lift); the symplectic check
  and the identity mass are refused otherwise;
- `semilinear` takes a `SemilinearTimeProblem` (two `TimeProblem` s), not a split
  found in one weak form;
- the exponential flows run in the eigenbasis of the symmetric `K_r` (`ModalStep`);
- the DVI is autonomous (its time-dependent path is not exercised upstream) and
  uses the canonical `A(z) = b + gauge a`: the field space and the DVI do not
  share a sign / role convention for `theta` (documented in the NOTES);
- `ReducedTimeScheme` projects the implicit Euler residual only (no theta
  method), one iteration by default;
- level 2 decodes the field in full (the reference path; `decode_at` is M).
One existing T1 test changed (`test_refusals`: `structure="gradient_flow"` is no
longer refused, the heat equation is variational; it now uses an unknown name).
`EmpiricalQuadrature.online()` added (drops the fit's residual float, which sat
in the treedef). Paused for review.

## M1 status

Design written 2026-11-19, before the code (the implementation notes and
measurements follow in `src/scimba_jax/rom/notes/manifolds_m1.md`, math page
`rom/doc_math/08`).

### M1 design

The idea: **every manifold of this phase is `decode(z) = B phi(z)`** (fixed
modes `B`, a feature map `phi`; identity for a basis, `[x; x_i x_j]` for the
quadratic closure, the last hidden layer of an autoencoder in M2). Then
`J = B T(z)`, `T = d phi / dz`, and the Galerkin residual `J^T R = T^T (B^T R)`
is the *linear* model's Galerkin residual on the feature basis `B` at the
feature vector `phi(z)`. The existing hyper-reductions are fitted on `B`
unchanged; only the small algebra with `T` is new. Nothing is re-implemented:
Newton / Gauss-Newton and the implicit adjoint are `NewtonSolver` /
`ReducedGaussNewton` through `solve_with_implicit_diff`; the sampled state is
`sampled_modes` / `closure_state`; the snapshots and POD are phase A.

1. `rom/manifold/base.py`: `TrialManifold(ScimbaPytree)` with `decode`, `encode`,
   `tangent` (a `ManifoldTangent` by `linearize` / `vjp`, or the analytic
   `FeatureTangent`), `decode_at(z, rows)` + `sample_rows(scheme, plan)`, and the
   basis-like `reconstruct` / `coefficients` / `spaces` / `n` (so a `ReducedField`
   is built on it). `FeatureManifold` (`features`, `feature_modes`,
   `feature_jacobian`, `feature_basis()`), `FeatureMap` (the small pytree the
   online programs take), `resolve_manifold(basis, manifold)`.
2. `rom/manifold/linear.py`: `LinearManifold(basis)`: `decode = basis.reconstruct`,
   `encode = basis.coefficients`, `J = Phi`. `resolve_manifold` replaces it by
   its basis so every model runs the code of the basis (bitwise).
3. `rom/manifold/closure.py`: `PODClosureManifold(basis, closure_basis, weights)`
   and `PODClosureManifold.fit(basis_r_plus_q, r, snapshots, gamma)`: first `r`
   modes = `Phi`, the rest = `Phibar`, `W` by the scaled Tikhonov closed form.
4. `rom/manifold/elliptic.py`: `manifold_system` (Galerkin: `T^T rho`, exact
   `T^T K T + sum rho_s d2 phi_s`; LSPG: `T^T g_c`, `T^T H_c T`),
   `manifold_training_states` (decoded encoded snapshots + unreduced manifold
   Galerkin Newton iterates), `manifold_galerkin_coefficients` (the unreduced
   reference).
5. `rom/nonlinear.py`: `NonlinearROM.build(..., manifold=)` and the attribute
   `manifold`; `_OnlineModel` gains `features` and `n_unknowns`; `_system`
   branches; Armijo default solver on a nonlinear manifold.
   `TrainingData.n_unknowns` (the `ResidualDEIM` floor counts r, not m).
6. `LinearROM.build(manifold=)` and `ReducedModel.build(manifold=)`: the linear
   shortcut; a nonlinear manifold refused (`LinearROM`: nonlinear in z; time: M4).
7. `rom/physic_no.py`: `ReducedSolvePhysicNO` / `ReducedSolveOperator`, the
   elliptic wrapper (encoder = guess then ROM encode, propagator = the reduced
   solve, decoder = lifting + decode), same cuts and gate as `ReducedPhysicNO`.
8. Tests: `test_manifold_rom.py`, `test_manifold_physic_no.py`; case
   `helpers/rom_manifold_cases.py` (moving pulse 1D). Math page `doc_math/08`.

### M1 result (2026-11-19)

Built as designed. Deviations from the plan:
- the new files are `manifold/{base,linear,closure,elliptic}.py` (`elliptic.py`
  added: the chain rule and the unreduced references);
- a model on a nonlinear manifold is a `NonlinearROM` branch, not a new class, and
  `LinearROM` refuses a nonlinear manifold (its equations are nonlinear in z);
- `decode_at` is the manifold-side statement of what the hyper-reduction stores
  and reads (rows of `B`, `closure_state`); the model does not call it, a test
  checks it against the full `decode`;
- the closure takes `Phi` and `Phibar` from one POD of `r + q` modes
  (`fit(basis, r, snapshots)`), single block, no mask;
- the quadratic Galerkin / LSPG equations are not convex: the default solver on a
  nonlinear manifold has an Armijo line search (plain Newton reached spurious roots);
- hyper-reductions on a manifold: ECSW (Galerkin) and `ResidualDEIM` (Galerkin,
  LSPG); `NonlinearTermDEIM`, `OperatorEIM`, learned ones are refused;
- the elliptic NO wrapper is a second class `ReducedSolvePhysicNO` beside the time
  `ReducedPhysicNO`;
- `NonlinearROM._online` builds its cache key only when nothing is traced (a ROM
  passed as a traced argument of a projector failed on `float(residual_scale)`);
- `TrainingData.n_unknowns` added (None keeps every existing fit unchanged).
Paused for review.

## M2 status

Design written 2026-11-19, before the code (the implementation notes and measurements follow in
`src/scimba_jax/rom/notes/manifolds_m2.md`, math page `rom/doc_math/09`).

### M2 design

The idea: **`FeatureManifold` becomes the one concrete class, `FeatureManifold(phi, modes=None)`**
(user decision of 2026-11-19). `LinearManifold` and `PODClosureManifold` stay as untouched subclasses.

1. `rom/manifold/base.py`: `FeatureManifold.__init__(phi, modes, space, inner_product, r, encoder,
   free)`. `modes` is a basis, an array (+ `space`) or None (`SpaceBasis`: spaces, `X`, `N`; `B` is
   never built). `phi` is a `FeatureMap` or any network (`NetworkFeatures`). With modes everything is
   M1's (`FeatureTangent`, `sample_rows`, `closure_state`); without, the tangent is the autodiff
   `ManifoldTangent`, `sample_rows` gives the flat DOF indices of the closure and `decode_at` calls
   `phi.at(z, index)`. `FeatureMap.at` (default: full evaluation then gather) is the hook M3 will fill.
   `resolve_manifold` replaces `FeatureManifold(identity, basis)` by its basis (bitwise).
2. `rom/manifold/networks.py`: `NetworkFeatures` (an MLP's last layer read row by row), `ClosureDecoder`
   (the decoded closure DOFs, the feature map of the sampled model).
3. Hyper-reduction without modes, through the EXISTING fitters: a proxy basis (decoded training states and
   tangents) picks the sample; `retarget` re-reads it on the selection of the closure DOFs; then M1's
   `manifold_system` is unchanged. A new `HyperReduction.retarget` (ECSW: maps and rows recomputed, weights
   kept; DEIM: deterministic re-fit, same plan checked).
4. No hyper-reduction: `hyper_reduction="none"` = `FullDecode` (exact `J^T R`, `jacfwd`; LSPG by Gauss-Newton
   in `X^{-1}`), never refused; `NonlinearROM.report()["online_cost"]` states `O(N)` (also for a sampled
   model whose `phi` cannot evaluate single DOFs).
5. `NonlinearROM.build(manifold=, proxy_rank=)`; the model keeps the closure WITHOUT the network, so the
   weights appear once in its pytree.
6. Tests `test_feature_manifold.py`, `test_feature_manifold_physic_no.py`; helpers
   `rom_feature_cases.py` (networks SET to a known map: `last @ tanh(w z)/w`, an identity-activation MLP
   encoder). Math page `doc_math/09`.

### M2 result (2026-11-19)

Built as designed. Deviations from the plan:
- the files are `manifold/networks.py` (not `pod_autoencoder.py` / `autoencoder.py`: one class, so no
  per-case file); `elliptic.py` gains `FullDecode`, `closure_fit`;
- `hyper_reduction="none"` is a new spelling (`None` already means the default ECSW), a manifold only;
- the sample for `modes=None` is chosen on a proxy basis of the training states and tangents (new
  `proxy_rank` argument); the hyper-reductions get a `retarget` method; `TrainingData` gets `manifold`;
- a decoder with no modes takes `free=` to zero the Dirichlet DOFs;
- `ReducedSolvePhysicNO` is unchanged (the unified manifold goes through its `encode` / `decode`).
Open for review: the proxy-span choice of the sample (untested on a decoder whose tangent leaves the training
span), the dense `E_C` offline, accuracy of trained networks (phase L). Paused for review.

## M3 status

Done 2026-11-19 (details `src/scimba_jax/rom/notes/manifolds_m3.md`). The same `FeatureManifold(phi,
modes=None)`; `conv_autoencoder(space, r, key)` (`ConvDecoder` with transposed convolutions, `ConvEncoder`
strided, `GridStateField` reshape, `ConvDecoder.at` = receptive field) and `graph_autoencoder(spaces, r,
key)` (nested nodal graphs, pooling = multigrid transfers, blocks `build_layer`). Deviations: files are
`manifold/{conv_autoencoder,graph_autoencoder}.py` and `TransposedConvolution` sits in `convolution.py` (the
strided convolution already existed; no `layers/graph_based/pooling.py` change: cell parent maps do not
interpolate nodal values). Conv `decode_at` cost independent of N (stem storage O(N)); GNN `decode_at` is a
full decode, the report says O(N). Open: trained accuracy (L), degree > 1, k-hop GNN `decode_at`.

## ECSW tangent space + fit-size guard (2026-11-19)

Details `src/scimba_jax/rom/notes/ecsw_tangent.md`. ECSW on a nonlinear manifold with stored modes fits
the `r^2 + r` entries of `J^T A_e J`, `J^T r_e` (`J = B T(z)`) instead of the `n^2 + n` of the feature
system; `max_fit_bytes` (2 GB) refuses an oversized fit before assembling. Two memory bugs of every route
fixed (dense `n^4` identity of cotangents, chunk blind to the `N x n` backward pass). TP 150 / 257: build
13-14 s, peak 1.4-1.9 GB (was ~53 GB extrapolated), ECSW 40 cells 1.69e-2 vs full decode 1.56e-2; linear
routes bitwise. Open: `_maps` in `n^2` VJPs (12 s), tangent rows for `modes=None`.

## T3 status (2026-11-19)

Done, local commit, not pushed. Notes and measurements:
`src/scimba_jax/rom/notes/learned_roms_t3.md`.
- `rom/learned_dynamics.py`: `LearnedReducedField`, `LearnedClosure`,
  `LearnedReducedFlow`, `LearnedReducedModel` (coders + one slot),
  `ManifoldCoders`, `encode_trajectories`, `encode_derivatives` (the projected
  derivatives of the stored `F`), `learned_rom_data`, `LearnedROMSpace`,
  `learned_rom_projector`, `learned_losses`, `project_learned`.
- Branches: `ReducedModel.learned(...)`, `ReducedTimeScheme(closure=)` (Galerkin
  only), `reduced_residual(test="collocation")`, `ReducedPhysicNO` accepts a
  `LearnedReducedModel` (`flow_cls=None`) and opens the gate.
- Losses: data (latent, decoded), reduced physics (collocated rows), derivative;
  all through the `Projector` (ENG by default).
- Deviations: `LearnedReducedEnergy` / `Hamiltonian` / `VectorPotential` not
  wired; `hyper_reduction_training` still recorded only (phase L); no doc_math
  page.
Paused for review.

## M4 design (2026-11-20)

IMPLEMENTED 2026-11-20 (local commit), user decisions D1-D7 all accepted; what
changed in coding, the measurements and the traps: `src/scimba_jax/rom/notes/manifold_time_m4.md`.
Probes of the design in the session scratchpad (`m4/probe1_feature_field.py`,
`m4/probe2_tangent_cost.py`).

### Idea
Time on a nonlinear manifold is M1's chain rule `J = B T(z)` applied to the T1/T2 time
algebra, in FEATURE coordinates `c = phi(z)`. The time term is linear in the decoded
state, so it is linear in `c`: `X (u(z) - u(z_n)) = X B (c - c_n)`. Every existing time
algebra (the Galerkin field, `ReducedTimeScheme` Galerkin / LSPG / `lspg_time` /
collocation / BDF2) runs unchanged on `(c, c - c_n)` with the feature basis `B`, and the
result is pulled back by `T^T` (residual) and `T^T . T` (matrix). Two routes:
- **Route A, stored modes** (`has_stored_modes`: closure, POD + MLP, `CoefficientConvDecoder`,
  `CenteredManifold`): the hyper-reduction is fitted on `B` (ECSW tangent route,
  `ResidualDEIM`, `CollocatedResidual`); the feature mass `M_B = B^T X B` is built offline.
  Online cost `O(n r^2 + entities)`, independent of N.
- **Route B, `modes=None`** (MLP masked layer, `ConvDecoder.at`; GNN has no `at`):
  `closure_fit` (proxy basis + `retarget`); the features are the decoded closure DOFs
  (`ClosureDecoder`). Collocation is exact (`time_maps = X[P, C]`, recomputed by
  `retarget` since it re-runs `fit` with `phi = E_C`). Galerkin needs `J^T X J`, not
  available from the closure: `FullDecode` (O(N), stated) in M4.

### Algorithm
1. Build (`ReducedModel.build(problem, manifold=..., snapshots, ...)`): training states =
   the true snapshots `u_jk` (T1 idiom), `z_jk = encode(u_jk)` (vmapped, one program),
   features `phi(z_jk)`; `TrainingData(manifold=, coefficients=z, n_unknowns=r, phi=B)`
   so that ECSW takes `tangent_route`. Route B: `closure_fit`. `M_B = B^T X B` (route A).
2. Continuous Galerkin field (`ManifoldVectorField`, interface of `ReducedVectorField`):
   `(c, T) = phi(z), dphi/dz` in one forward pass (jacfwd with aux), `(rho, K) =
   hyper.galerkin(problem, {mu, t}, c)`, `z' = -(T^T M_B T)^{-1} T^T rho`. Any
   `ode_approx` flow through `FlowStep` / `trajectories_batch` (explicit and implicit).
3. Discrete step (`ReducedTimeScheme` branch, fixed `n_iter`, implicit Euler and BDF2 with
   the feature base point `cb = (4 c_n - c_{n-1}) / 3`, `dt' = 2 dt / 3`):
   - Galerkin: `F = T^T (M_B (c - cb) / dt + rho)`, exact Newton matrix
     `T^T (M_B / dt + K) T + sum_s F_c,s d2 phi_s / dz2` (the `manifold_system` pattern);
   - LSPG: `lspg_time(problem, p, c, c - cb, dt)` on the feature basis, then `T^T g`,
     `T^T H T` (Gauss-Newton);
   - collocation: `CollocatedResidual.lspg_time` the same way.
4. Initial state: `initial=` on `initial` / `initial_batch` / `trajectories`
   (`"encode"` default = today's `Phi^T X (u0 - g)` for a basis; `"project"` = a fixed
   number of Gauss-Newton steps on `||decode(z) - (u0 - g)||_X` from the encoding;
   an array, `(B, r)`, a function of mu). Centring: a fixed `u_ref` through
   `CenteredManifold` (route A, `phi' = [phi; 1]`, the constant column drops out of `T`
   and of `c - c_n`); a per-mu `u0(mu)` offset is refused.
5. Outputs: `encode`, `decode_dofs`, `decode`, `decode_states` go through the manifold
   (`decode_states` jitted, vmap over batch and time).
6. Structures: `gradient_flow` on route A (the hyper-reduced `rho` is a gradient in `c`
   entity by entity, so `T^T rho` is a gradient in `z` and `ReducedEnergy`'s line
   integral holds; metric `(T^T M_B T)^{-1}` through the callable `metric=`).
   `hamiltonian`, `noncanonical`, `semilinear` on a nonlinear manifold: refused (named
   alternative); pulled-back Liouville potential `A_r(z) = J^T theta(u(z))` after M4.
7. Loss 3 of T3 on manifold coders: `physics_rows` and `collocated_rows` read the field's
   features (`time_maps @ (c - c_b)`, `magic_residual(..., c)`), identity for a basis.

### Programs and vmap (probes, CPU, Burgers 1D P1 32 cells, r = 6, ECSW)
- Disguised linear manifold (`NetworkFeatures` of an identity-activation MLP `A z`,
  `modes = Phi`): decoded RK4 trajectories = POD ROM to 1.4e-15; discrete Galerkin
  (1 / 3 Newton) = `ReducedTimeScheme` to 1.9e-15 / 2.7e-15; `ImplicitEulerFlow` on the
  manifold field = POD ROM to 1.7e-15.
- Cost, 3 mu x 100 steps warm: RK4 1.0 ms (POD) vs 1.4 ms (feature field), implicit Euler
  3.1 vs 3.6 ms, tanh `phi` RK4 2.4 ms.
- Compilations: 0 for a new mu, a new dt, new network weights (one program per flow class,
  `n`, `keep` and architecture); vmap = loop 1.1e-16.
- Full MLP decoder (`modes=None`, batch 64, r = 6): tangent by jacfwd 0.57 / 3.3 / 29 ms at
  N = 1e3 / 1e4 / 1e5 (about 6 decodes); `at` on 60 rows 0.20 ms at every N; 0
  compilations for new weights, z or sample of the same size; vmap = loop exact.

### Scope
- M4: route A (Galerkin flows, `ReducedTimeScheme` Galerkin / LSPG / collocation / BDF2);
  route B collocation + `FullDecode`; GNN `FullDecode` (O(N) stated); `CenteredManifold`;
  `gradient_flow`; `initial=`; loss 3 on manifold coders; `SampledManifold` collocation
  in time on its own sample.
- After M4: route B Galerkin hyper-reduced (an ECSW on the mass and residual entity rows
  together), route B `ResidualDEIM` (time term inside the sampled rows), `LocalManifolds`
  in time, adaptive points (HR2), Hamiltonian / non-canonical on manifolds, per-mu centring.
- Validation: disguised linear = POD ROM (all paths); quadratic `PODClosureManifold` vs POD
  at equal r on Burgers (no training); trained autoencoders vs POD: first deliverable of L.

## L status (2026-11-20)

Done in part, local commit, not pushed (details and numbers `src/scimba_jax/rom/notes/training_l.md`, math
page `rom/doc_math/12_training.html`, example `examples/examples_jax/rom/burgers_trained_autoencoder.py`).
- `rom/training.py`: `CoderSpace` (the coders of a manifold as an approximation space, losses
  `"reconstruction"`, `"decoder"`, `"kl"`), `coder_data`, `coder_projector`; trained by the `Projector`
  (ENG) through T3's `project_learned`; the projector builder shared with T3 (`data_projector`).
- First deliverable: autoencoder (12 POD modes + two MLPs) trained, then the M4 route A Galerkin scheme with
  ECSW: 4.93e-4 against POD 3.29e-3 at r = 3 on unseen mu (Burgers); training 10.4 s; online 9.5 ms
  against 1.7 ms (the cost of route A was that of a POD of n = 12 modes, see the notes: the lever).
- Lever done (2026-11-20): the ECSW assembles `T^T K T` on each entity's tangent columns
  (`EmpiricalQuadrature.galerkin_tangent`, `HyperReduction.galerkin_tangent` default = `galerkin` then
  `T^T K T`): online 9.72 -> 3.39 ms (POD r = 3 1.74), per Newton iteration 2.65 -> 0.99 ms (POD r = 3
  0.50), same error (4e-15). Notes `rom/notes/manifold_time_m4.md`.
- Trained and tested (loss falls, gradient = finite differences): POD + MLP, full MLP autoencoder,
  `SampledManifold` (Gappy-POD output), teacher-student, `GaussianEncoder` (KL, `beta`),
  `LearnedReducedField` / `LearnedReducedFlow` with latent + decoded + physics on manifold coders; stages
  through `LearnedReducedModel.gated`.
- POD `decode_states` jitted (`concrete_jit`), bitwise, 1.53 -> 0.11 ms.
- Not done: schedules beyond two stages, `hyper_reduction_training="refit_every(k)"` (still recorded only),
  joint training through `ReducedPhysicNO`, CNN on coefficients not run. (0 compilation for new training
  data of the same size: done by 42ea696ac, `DataSampler` pytrees.)
