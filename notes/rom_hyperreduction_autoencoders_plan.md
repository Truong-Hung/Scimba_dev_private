# Hyper-reduced autoencoders (Romor-Stabile-Rozza, Cocola et al.): API plan

Status: plan written 2026-11-19; decisions D1-D8 accepted as recommended. **HR1 done
2026-11-19** (with HR1b `ResidualDEIM(points=)` and the M3 point 1b): see the status
section at the end and `src/scimba_jax/rom/notes/hyperreduction_autoencoders.md`. HR2,
T3, M4 and L not started. It extends `notes/rom_time_and_manifold_plan.md` (phases T1, T2, M1, M2,
PC done; M3 written, not committed; T3, M4, L not started) and reuses its rules.

Sources:
- **[RSR]** F. Romor, G. Stabile, G. Rozza, JCP 524 (2025) 113729: CNN decoder on POD
  coefficients, monolithic multi-field normalisation, reduced over-collocation (C-DEIM),
  S-OPT points, time-adaptive points (C-UP), teacher-student decoder, local manifolds.
- **[CTRPB]** J. Cocola, J. Tencer, F. Rizzi, E. Parish, P. Blonigan, arXiv 2303.09630:
  hyper-decoder trained on the stencil DOFs only, LSPG in collocation on the stencil,
  Gappy-POD reconstruction, Q-DEIM points on the solution modes, noisy (VAE-type)
  encoder, BDF2.

## 0. Rules this plan follows

1. **Every addition is a new class or a new keyword with a default that keeps today's
   behaviour bitwise.** No existing signature changes. Existing names (`ResidualDEIM(method=)`,
   `NonlinearROM.build(hyper_reduction=, projection=)`, `ReducedTimeScheme(rom, dt, projection,
   n_iter)`) keep their meaning.
2. **Reuse the existing protocols**, do not add parallel ones:
   - `HyperReduction` (`fit`, `retarget`, `galerkin`, `lspg`, `lspg_time`, `report`,
     `n_entity_programs`, `online`);
   - `TrialManifold.decode_at(z, rows)` / `sample_rows(scheme, plan)` and `FeatureMap.at`;
   - `sample_plan(scheme, cells)` and `sampled_state`;
   - `report()["online_cost"]` (a sentence; `FullDecode` says O(N));
   - `residual_metric=` (phase PC);
   - `rollout_steps` (any pytree state, `observe` for a window).
3. **A network is trained by the `Projector`** (batched projectors, ENG by default),
   never by a loop of this module. Everything below that needs training is split in two:
   the object and its loss functions now (testable with networks SET to known maps),
   the training in phase L.
4. **No full coverage.** Each point has ONE main path. Other combinations get either a
   clear refusal (a `ValueError` that names the alternative) or the announced fallback
   `FullDecode` (O(N) in `report()`), never a half implementation. A refused cell of the
   matrix (section 3) can be filled later by a new class or a new keyword, without
   changing a signature.
5. **Static shapes.** Numbers of points, of entities and of modes are static; their
   values (indices, weights) are data. A new selection of the same size does not
   recompile (CLAUDE.md, "treedef by value").
6. In this module the FOM residual is the FE/DG **weak** residual. "Collocation points"
   are **rows of the weak residual** (magic DOFs), as in `ResidualDEIM`; their
   "stencil" is the closure of the entities reaching them (`_reaching_entities`,
   `sample_plan`, `closure_indices`). For a finite-volume FOM ([RSR], [CTRPB]) this is
   the same object (a cell residual and its stencil).

## 1. Summary

Phases: **HR1** = now, no dependency on uncommitted work; **HR1b** = now, but touches
`ResidualDEIM` or `quadrature.py`, so after the tangent-ECSW agent commits; **M3** = needs
the M3 files (`conv_autoencoder.py`) committed; **M4** = needs time ROMs on nonlinear
manifolds; **L** = training (Projector).

| # | Point | Branch point | Signature (provisional) | Test without training | Phase |
|---|---|---|---|---|---|
| 1a | Monolithic multi-field normalisation `W = N ⊘ V` | `InnerProduct` constructor, fed to the existing `POD(inner_product=)` | `InnerProduct.field_scaled(spaces, snapshots, scale="max", measure="mass")` | two fields with scales 1 and 1e4: modes equal those of the per-field rescaled snapshots; scale 1 = `l2` bitwise | HR1 |
| 1b | CNN 1D on the p POD coefficients, `phi = (W⊙U) ∘ phi~` | `FeatureManifold(phi=CoefficientConvDecoder(...), modes=POD)` | `CoefficientConvDecoder(p, r, key, levels, ...)` (a `ConvDecoder` on the 1D grid `(p,)`) | decoder SET to a known map; modes route = M1 route (`sample_rows` on `B`) | M3 |
| 2 | Reduced over-collocation (C-DEIM) | new `HyperReduction` subclass, `projection="lspg"` | `CollocatedResidual(n_points, points=QDEIMPoints(source="residual"))` | `n_points = N` (all free rows) = `FullDecode` LSPG with `residual_metric=InnerProduct.identity` | HR1 |
| 3 | S-OPT points | point selector | `SOPTPoints()` | planted rows; invariance to column scaling; `m = p` on an orthonormal block = exhaustive search on a tiny case | HR1 |
| 4 | Time-adaptive points (C-UP) | a stateful step around `ReducedTimeScheme` | `AdaptivePoints(every, sensitivity="decoder")` | constant decoder sensitivity: same points as the static fit, same trajectory bitwise | HR2 (needs a traced sample plan), M4 for manifolds |
| 5 | Teacher-student decoder | same class as 7 (`SampledManifold`), other training data | `teacher_targets(teacher, z, sample)` | student = `teacher.phi.at` restricted: bitwise equal to the teacher's sampled solve | HR1 (object), L (training) |
| 6 | Local manifolds + change of basis | new container + a pure function | `transition_map(m1, m2)` (p2 x p1); `LocalManifolds(manifolds, selector)` | identical bases: identity; nested POD: exact embedding | `transition_map` HR1; container M4 |
| 7 | Hyper-decoder + Gappy-POD output | new `TrialManifold` subclass | `SampledManifold(phi_s, sample, reconstruction=GappyPOD(modes, relu=False), encoder=None)` | `phi_s` SET to the restriction of a known full decoder: solve = the full decoder's `CollocatedResidual` solve; Gappy-POD exact when the field is in span(Φ_r) | HR1 (object), L (training) |
| 8 | Q-DEIM on the solution POD modes | point selector | `QDEIMPoints(source="state")` | `qdeim_indices` already tested; selection on known modes = the existing function | HR1 |
| 9 | Noisy (VAE-type) encoder | the existing `FeatureManifold(encoder=)` slot | `GaussianEncoder(mean, log_var="learned_constant" or a network)` | `encode` = mean (bitwise with the wrapped network); KL closed form; reparametrised sample mean/variance on 10^4 draws | HR1 (object), L (loss) |
| 10 | BDF2 | `ReducedTimeScheme` keyword | `ReducedTimeScheme(..., scheme="bdf2")` | linear reduced ODE: order 2 against `expm`; `scheme="implicit_euler"` bitwise | HR1 |
| — | Learned reduced model (section 4) | T3 slots + `ode_approx` flows | `LearnedReducedField`, `encode_trajectories`, the three losses | untrained network runs end to end; each loss finite with finite gradient | object T3, training L |

## 2. Points

### 2.1 Point selectors (shared by 2, 3, 4, 7, 8)

There is one selection today: `ResidualDEIM(method="deim" | "qdeim")` on the residual
collateral modes `U` (`qdeim_indices` in `residual_deim.py`, the DEIM greedy in
`collateral.py`). [RSR] and [CTRPB] need two more choices: the **rule** (DEIM, Q-DEIM,
S-OPT, given) and the **modes it reads** (residual POD `U`, or the solution POD `Φ`).

```python
class PointSelector(ScimbaPytree):          # rom/hyperreduction/points.py (new)
    source: str = "residual"                # "residual" | "state" | "given"
    def select(self, modes, n_points) -> indices   # (N, k) -> (n_points,) int, free rows only

class DEIMPoints(PointSelector)             # wraps CollateralBasis indices (needs n_points <= k)
class QDEIMPoints(PointSelector)            # wraps qdeim_indices (n_points <= k)
class SOPTPoints(PointSelector)             # greedy S-OPT, n_points >= k allowed (over-collocation)
class GivenPoints(PointSelector)            # fixed indices (a SampledManifold's sample)
```
- `source="state"` reads the POD of the training states (the snapshots of `TrainingData`,
  or `data.basis` when it is a POD): no residual snapshots ([CTRPB] point 8).
- Over-collocation (`n_points > k`): DEIM and Q-DEIM fill the extra points with the
  existing rule of `ResidualDEIM(n_points=)` (points of the first `n_points` modes of a
  longer POD); S-OPT continues its greedy past `k` natively.
- **HR1:** the new file and the new classes are used by the new `CollocatedResidual`
  only. **HR1b:** `ResidualDEIM(..., points=None)` keyword (None = today's `method=`,
  bitwise), so S-OPT can also feed the classical residual DEIM. Not before the
  tangent-ECSW agent has committed (it changes `quadrature.py`, which `residual_deim.py`
  imports).
- Dirichlet rows of the modes are zero; the selectors work on free rows (`data.free`)
  and refuse `n_points` above the number of free rows or the rank (same message as
  `ResidualDEIM`).

### 2.2 Point 1: decoder `(W⊙U) ∘ phi~` and the monolithic normalisation

**Branching.** Nothing new on the manifold side: [RSR]'s decoder is
`FeatureManifold(phi=phi~, modes=W⊙U)`, exactly the M2 "POD + network" row
(`B = W⊙U` fixed, `phi~ : R^r -> R^p` small). All M1/M2 hyper-reductions on `B` apply
unchanged. Two pieces are new.

**1a. Normalisation.** [RSR] stacks all fields in one POD after scaling each by its
max (`V`) and by the cell measures (`N`), and multiplies back (`W = N ⊘ V`). In scimba a
POD is computed in an inner product `X`; a POD in `X_W = D^T X D` (`D` diagonal, `1/V_f`
on the DOFs of field `f`) gives modes `U` orthonormal in `X_W` and already in physical
units, i.e. `W⊙U` without storing `W`. The mesh measure is the mass in `X` (FE/DG), or
the lumped (diagonal) mass for the FV-like variant.
```python
InnerProduct.field_scaled(spaces, snapshots, scale="max" | "rms" | array, measure="mass" | "lumped")
# -> an InnerProduct of kind "block" (blocks scaled by 1/V_f^2); POD(inner_product=...) unchanged
```
- Monolithic = one POD over all fields (`structure=None`). The per-field
  `StructuredReducedBasis` (rule "bases follow the structure", 2026-10-28) stays the
  default; the monolithic one is the user's choice by passing this product.
- Bitwise: nothing changes unless the constructor is called; `scale` = 1 on every field
  gives `InnerProduct.l2` (test).
- Test: two fields, the second multiplied by 1e4 in the snapshots; modes in
  `field_scaled` equal the modes of the rescaled snapshots multiplied back; without it
  the second field takes every mode (shown, not asserted).
- rSVD: not added (decision D5).

**1b. CNN 1D on the coefficients.** `phi~` treats the `p` POD coefficients as a 1D signal
on a grid of `p` points: the M3 `ConvDecoder` on `grid_shape=(p,)`, `channels=1`. A thin
constructor `CoefficientConvDecoder(p, r, key, **conv_options)` (in
`manifold/conv_autoencoder.py`, after M3 is committed), and `CoefficientConvEncoder`
(strided, from the `p` coefficients `U^T X_W u`). To check when implementing:
`GridStateField(None, grid_shape, channels)` without a space (the M3 code passes `None`
already). With modes, `decode_at` reads the rows of `B` (M1 route), so the CNN's `at` is
never needed. Phase **M3**.

### 2.3 Point 2: reduced over-collocation (C-DEIM)

[RSR] C-DEIM, [CTRPB] collocation LSPG: `min_z ||S_P^T R(decode(z))||_2`, no collateral
basis, no `(P U)^+`, no weights.

**Branching.** A new `HyperReduction` subclass that reuses `ResidualDEIM`'s exact sampled
residual (`magic_residual`: the entities reaching the points, their maps, `closure_state`)
and replaces only the interpolation (identity) and the weight (identity).
```python
class CollocatedResidual(ResidualDEIM):     # rom/hyperreduction/collocation.py (new)
    def __init__(self, n_points=None, oversampling=2.0, points=QDEIMPoints(source="residual"),
                 row_weights=None)          # row_weights: None (identity) or "diagonal_mass"
    def lspg(problem, mu, a) -> (J_P^T R_P, J_P^T J_P)
    def lspg_time(problem, mu, z, d, dt)    # rows A = S_P^T X Phi built offline (p x n)
    def galerkin(...)                       # ValueError: "collocation is least squares;
                                            #  Galerkin: ResidualDEIM or EmpiricalQuadrature"
    def report() -> {"hyper_reduction": "collocation", "n_points", "entities", "points": ...,
                     "online_cost": "independent of N: n_points rows, e entities"}
```
- Use: `NonlinearROM.build(..., projection="lspg", hyper_reduction=CollocatedResidual(...))`;
  time: `ReducedModel.build(..., projection="lspg", hyper_reduction=CollocatedResidual(...))`
  then `ReducedTimeScheme(projection="lspg")`. The time residual in collocation is
  `S_P^T (X Phi d / dt + R)`; with `A = S_P^T X Phi` (offline) the Gauss-Newton system is
  `(A/dt + J_P)^T (A d/dt + R_P)`. `ReducedTimeScheme` already dispatches on
  `hyper_reduction.time_maps is not None` to `lspg_time`: `CollocatedResidual` sets
  `time_maps` and `ReducedTimeScheme` is unchanged.
- Points: `points.source="residual"` needs residual snapshots (the Newton states of
  `NonlinearROM`, as `ResidualDEIM`); `"state"` uses the solution POD only ([CTRPB]).
- `residual_metric=`: refused (`ValueError`: "a metric needs residual modes to carry it
  offline: use ResidualDEIM(..., ) with residual_metric="). `row_weights="diagonal_mass"`
  is the only weighting offered (inverse lumped mass at the points, [CTRPB]-like scaling).
- Manifolds: with modes (`B`), the M1 chain rule; `modes=None`, `closure_fit` +
  `retarget` (inherited from `ResidualDEIM`), the decoder evaluated through `decode_at`.
- Bitwise: a new class, nothing else changes.
- Tests (no training): (i) `n_points` = all free rows, `row_weights=None`: same iterates
  as `FullDecode` LSPG with `residual_metric=InnerProduct.identity(N)` (to 1e-12) on the
  nonlinear diffusion case of `rom_manifold_cases`; (ii) linear problem, POD basis,
  `n_points >= n`: exact solution of the reduced least squares compared with a dense
  `lstsq` on `S_P^T (K Phi)`; (iii) `galerkin` refused; (iv) compile count independent of
  the point values (two `GivenPoints` of equal size, one compilation); (v) online cost at
  two FOM sizes.

### 2.4 Point 3: S-OPT

Shin and Xiu (2016): choose rows of `U` (N x k) maximising
`S(P) = (sqrt(det(U_P^T U_P)) / prod_j ||U_P[:, j]||)^{1/k}`, greedy one row at a time
(rank-one updates of `U_P^T U_P`, Sherman-Morrison; while fewer than `k` rows, the
determinant of the leading block). Static `n_points` steps, traceable like
`qdeim_indices`.
```python
@scimba.jit
def sopt_indices(modes, n_points) -> indices        # rom/hyperreduction/points.py
class SOPTPoints(PointSelector): ...
```
- Tests (oracles, no network): (i) planted: `U` whose rows `i_1..i_k` are the scaled
  identity and the other rows of norm 1e-3: picks `{i_1..i_k}`; (ii) invariance:
  `sopt_indices(U D) == sopt_indices(U)` for a positive diagonal `D` (DEIM is not
  invariant: the normalised determinant is the point of [RSR]); (iii) exhaustive search on
  `N = 8, k = 2, n_points = 3`: the greedy's objective is at least 0.9 of the optimum (a
  measurement written in the NOTES, the assertion only on (i) and (ii)).

### 2.5 Point 4: time-adaptive points (C-UP)

[RSR]: every `n` steps, choose the `m` rows of largest decoder sensitivity
`|B (phi~(z_t) - phi~(z_{t-n}))|` (`B = W⊙U`), keeping `m` fixed.

**What blocks it today.** The sample is static NumPy: `sample_plan` (`pointwise.py`) and
the maps of `ResidualDEIM` are built eagerly; `ConvDecoder.at` takes a static index. A
selection made inside `rollout` is a traced array. Hence:
- **HR2.a** a traced sample of fixed capacity: per FE DOF a padded star table (the cells
  containing the DOF, padded to the max valence, a mask) built once offline (O(N x
  valence) integers, stated in the report); the residual at a point is the sum of the
  cell residuals of its star (cell residual through the scheme's element residual, to
  confirm: `element_matrices_and_residual` or `entity_sums`). Static shapes: `m` points
  x valence cells. FEM cells only; DG faces refused (`ValueError` naming
  `CollocatedResidual` with fixed points).
- **HR2.b** the step:
```python
class AdaptivePoints(ScimbaPytree):        # rom/hyperreduction/adaptive.py
    def __init__(self, collocated: CollocatedResidual, every: int, sensitivity="decoder")
ReducedTimeScheme(rom, dt, projection="lspg", adaptive=AdaptivePoints(...))   # new keyword
# state of the rollout: (z, z_at_last_selection, indices, step_count)
```
  The reselection is `lax.cond(step_count % every == 0, ...)`; its cost is O(N p) (the
  sensitivity over every row), stated in `report()["online_cost"]` ("independent of N
  between reselections, O(N p) every `every` steps").
- Decoders: POD basis (sensitivity `U (z_t - z_{t-n})`) and `FeatureManifold` with modes
  (`B (phi(z_t) - phi(z_{t-n}))`). `modes=None`: refused (would need `phi.at` with a
  traced index: an MLP masked layer can, `ConvDecoder.at` cannot; added later as a
  capability flag of the feature map, see D3).
- Test: (i) `every` larger than the number of steps: same trajectory as the static
  `CollocatedResidual` with the same initial points, bitwise; (ii) reselection with the
  same points (a planted sensitivity): bitwise; (iii) one compilation for two runs with
  different selections.
- Phase: after HR1 (needs `CollocatedResidual`) and after a decision on the traced plan
  (D3); on nonlinear manifolds in time, after M4.

### 2.6 Points 5 and 7: decoder known only on the sample (hyper-decoder, teacher-student)

[CTRPB] trains `ĝ: z -> R^{n_s}` on the restricted snapshots `P_s y` only; [RSR]'s
student is trained to reproduce the teacher on the sub-mesh. Both are **a decoder whose
output is the closure of a fixed sample**, plus an **approximate** full reconstruction.
One class:
```python
class SampledManifold(TrialManifold):      # rom/manifold/sampled.py (new)
    def __init__(self, phi_s, sample: CollocationSample, *, reconstruction=None,
                 encoder=None, r)
    decode_is_exact = False                # new class attribute of TrialManifold, True by default
    def decode_at(self, z, rows)           # phi_s(z) in the closure layout (exact: it IS the model)
    def sample_rows(self, scheme, plan)    # checks plan == sample.plan, else ValueError
    def decode(self, z)                    # reconstruction(phi_s(z)): GappyPOD; None -> ValueError
    def encode(self, u)                    # encoder(P_s u)  ([CTRPB]: the encoder reads the sample)

class CollocationSample(ScimbaPytree):     # rom/hyperreduction/points.py
    @classmethod
    def from_modes(cls, scheme, modes, n_points, points=QDEIMPoints(source="state"))
    indices, plan, closure            # magic rows, sample plan, closure DOF indices (n_s)
    def restrict(self, states)        # (S, N) -> (S, n_s): the training data of phi_s

class GappyPOD(ScimbaPytree):
    def __init__(self, modes, closure, relu=False)   # Phi_r (P_s Phi_r)^+ precomputed (N x n_s)
    def __call__(self, values_on_closure) -> (N,)
```
- Order of construction ([CTRPB]): snapshots -> POD `Φ_r` -> `CollocationSample.from_modes`
  (Q-DEIM on `Φ_r`) -> `restrict` -> train `phi_s` (phase L, the Projector, data loss on
  `P_s y`) -> `NonlinearROM.build(manifold=SampledManifold(...), projection="lspg",
  hyper_reduction=CollocatedResidual(points=GivenPoints(sample)))`.
- Contract of an approximate decode, in the API:
  - `TrialManifold.decode_is_exact` (class attribute, True everywhere today: no signature
    change); `SampledManifold` sets False;
  - `report()` gains `"decode": "approximate: gappy POD of rank r_g from n_s sampled DOFs"`
    and `"output_cost": "O(N r_g), only when a full field is asked"`;
  - `ReducedField` built on it reconstructs through `decode`, the docstring says so.
- Refusals: `FullDecode` or `EmpiricalQuadrature` on a `SampledManifold` (`ValueError`:
  "the full decode of a SampledManifold is a reconstruction, not the model; use
  CollocatedResidual(points=GivenPoints(manifold.sample))"); a hyper-reduction whose plan
  is not the manifold's sample (`ValueError` at build); `projection="galerkin"`
  (collocation is LSPG). Time: allowed on the `ReducedTimeScheme` LSPG path only after
  M4 (a nonlinear manifold in time); before M4 the existing refusal stands.
- **Teacher-student** ([RSR] point 5) is the same object with other training targets:
  `teacher_targets(teacher, z, sample) = teacher.decode_at(z, teacher.sample_rows(...))`
  (or the full decode restricted) for a batch of latent codes; the student is trained on
  them (phase L). Nothing else is new.
- `relu=True`: `max(0, .)` after the reconstruction (positive quantities, [CTRPB]);
  documented as breaking linearity of the output map, not used in the solve.
- Tests (no training): (i) `phi_s = lambda z: full.phi.at(z, closure)` with `full` an M2
  `FeatureManifold` whose network is SET to a known map: the `SampledManifold` solve is
  bitwise the `CollocatedResidual` solve of `full` on the same sample; (ii) Gappy-POD
  exact (1e-13) for a field in span(`Φ_r`), and equal to the `lstsq` oracle otherwise;
  (iii) refusals; (iv) online cost at two FOM sizes independent of N (the decoder never
  sees N).

### 2.7 Point 6: local manifolds

[RSR] partitions time/parameter, one manifold per region, and switches with a
precomputed map on the POD coefficients `T21 = U2^T X ((W1⊙U1) .) ⊘ W2` (p2 x p1).
- **Now (HR1):** the pure function
  `transition_map(m1, m2) -> (p2, p1)` = `B2^T X_2 B1` for manifolds with modes
  (`X_2` the product `B2` is orthonormal in; the `W` scalings are inside `X_2` with 1a).
  Tests: same basis -> identity; nested PODs -> exact embedding `[I; 0]`; random field in
  span(`B1`) ∩ span(`B2`) reproduced.
- **Container (M4):** `LocalManifolds(manifolds, selector, transitions)` with every member
  of equal `r` and `p` (stacked pytree, member chosen by an index leaf: no `lax.switch` on
  different shapes, see memory "lax.switch under vmap"); the latent switch is
  `z2 = encoder_2(T21 phi~_1(z1))`. Elliptic use needs no container (a model per cluster,
  grouped by member); time switching waits for M4. Different sizes per member: refused
  (`ValueError`: pad the smaller members or build separate models).

### 2.8 Point 8: Q-DEIM on the solution POD

`qdeim_indices` exists (`residual_deim.py`). New: `QDEIMPoints(source="state")` reads
`data.basis` (a POD) or the POD of `data.snapshots`, no residual snapshots. Used by
`CollocatedResidual` and `CollocationSample.from_modes`. Test: equality with
`qdeim_indices(Φ)` on the free rows; a run that does not compute a single residual
snapshot (count the calls of `_state_residuals`: zero).

### 2.9 Point 9: noisy (VAE-type) encoder

**Branching.** The existing `FeatureManifold(encoder=)` slot (and `SampledManifold(encoder=)`).
```python
class GaussianEncoder(ScimbaPytree):        # rom/manifold/stochastic.py (new)
    def __init__(self, mean, log_var="learned_constant" | network, init_log_var=-6.0)
    def __call__(self, u)            # the mean: every existing path (encode, initial) unchanged
    def sample(self, u, key)         # mean + exp(log_var / 2) * eps, eps from key
    def kl(self, u)                  # 0.5 sum(mu^2 + s^2 - 1 - log s^2)
```
- The key is a per-problem batch leaf (rule "batch first"), `jax.random.key`.
- `log_var` is a trainable field declared on the class (the trainable PORTE rule:
  trainable only because the field says so).
- The loss terms (reconstruction from `sample`, `beta * kl`) are functions handed to the
  projector in phase L; nothing trains here.
- Tests: (i) `FeatureManifold(encoder=GaussianEncoder(net))` encodes bitwise like
  `FeatureManifold(encoder=net)`; (ii) KL closed form on set means and variances;
  (iii) 10^4 samples: empirical mean/variance within 3 standard errors; (iv) gradient of
  the sampled loss in `log_var` finite (reparametrisation).

### 2.10 Point 10: BDF2

What exists: no BDF anywhere (`ode_approx` has explicit/implicit Euler, IMEX, exponential,
RK2/4, AB2/AB3 with a window, symplectic flows, DVI; `ReducedTimeScheme` is implicit
Euler only).

**Branching.** `ReducedTimeScheme(rom, dt, projection, n_iter, scheme="implicit_euler")`,
new keyword. BDF2 is implicit Euler with step `dt' = 2 dt / 3` from the base point
`zb = (4 z_n - z_{n-1}) / 3`: `M (z - zb) / dt' + g(z) = 0`. So the Galerkin, LSPG and
`lspg_time` algebra is reused with `d = z - zb`, `dt -> dt'`; nothing new in the
hyper-reductions.
- The state is the window `(z_n, z_{n-1})`; `trajectories` starts it with one implicit
  Euler step and passes `observe=lambda w: w[0]` to `rollout_steps` (the AB2/DVI idiom).
  A user calling `step` directly passes the window (documented).
- Bitwise: `scheme="implicit_euler"` is the current code path.
- Tests: linear 2D heat ROM (T1 case): BDF2 error against `expm(-M^{-1}K t)` falls as
  `dt^2` (two `dt`, ratio near 4); `scheme="implicit_euler"` unchanged; LSPG and Galerkin
  both.
- A `Bdf2Flow` in `ode_approx` for continuous models (learned latent ODEs): decision D6.

## 3. Support matrix

S = supported (main path, tested); R = refused with a `ValueError` naming the alternative;
F = fallback `FullDecode`, O(N) stated in `report()`; later = refused now, open for a new
class or keyword.

| Manifold \ use | C-DEIM stationary (LSPG) | C-DEIM Galerkin | C-DEIM time (`ReducedTimeScheme` LSPG) | BDF2 | adaptive points | output |
|---|---|---|---|---|---|---|
| POD basis / `LinearManifold` | S | R (ResidualDEIM / ECSW) | S | S | S (HR2) | exact |
| `FeatureManifold` with modes (POD + MLP, POD + CNN 1D) | S (M1 chain rule) | R | S (M4) | S (M4) | later | exact |
| `FeatureManifold(modes=None)`, MLP masked layer | S (`closure_fit`) | R | S (M4) | S (M4) | R (traced `at`, D3) | exact |
| `FeatureManifold(modes=None)`, CNN (`ConvDecoder.at`) | S (`closure_fit`) | R | S (M4) | S (M4) | R (static taps) | exact |
| `FeatureManifold(modes=None)`, GNN | F (no `at`) | R | F (M4: FullDecode, O(N); not tested on a GNN) | F (M4, idem) | R | exact |
| `SampledManifold` (hyper-decoder, student) | S (its own sample only) | R | S (M4, its own sample) | S (M4) | R (fixed sample by design) | approximate (Gappy-POD) |
| `CenteredManifold` | S (constant column of `B`) | R | S (M4, route A) | S (M4) | later | exact |

Other fixed refusals: `CollocatedResidual` + `residual_metric=` (R: ResidualDEIM);
`FullDecode` / ECSW on a `SampledManifold` (R); `LocalManifolds` with members of
different sizes (R); `LinearROM` + `CollocatedResidual` (R: "use
NonlinearROM(projection='lspg')", which also solves a linear problem; D4).
Note: `NonlinearROM.build` accepts `projection="lspg"` for `ResidualDEIM` only; the subclass
passes that check, so no change there. (Checked at HR1: the code tests only
`projection in PROJECTIONS`, the "ResidualDEIM only" is the docstring's; the
subclass passes, and Galerkin is refused in `CollocatedResidual.fit`.)

## 4. Learned reduced model (first-class path)

With autoencoders the reduced dynamics is often **learned** (`dz/dt = f_theta(z, mu)` or a
learned step `z_{n+1} = Psi_theta(z_n, mu)`) on the encoded trajectories, rather than
projected. It stands beside the projection, not below it.

**What exists.**
- `ode_approx` flows taking any pytree callable as `vector_field` (explicit/implicit,
  IMEX, RK, AB2/AB3 windows), and `FlowsApproximationSpace` / `MultistepFlowsApproxSpace`
  that make a flow trainable through the Projector (memory: "dériver un flot entraînable =
  FlowsApproximationSpace").
- `LinearReducedField` / `ParametricLinearField` (DMD: a learned linear field, closed form).
- `ReducedModel` (projected field), `ReducedTimeScheme`, `rollout_steps`, `TimeSnapshots`.
- `ReducedPhysicNO` skeleton: slots `encoder`, `propagator`, `decoder`, the trainable gate
  recorded, any true slot refused ("phase T3").
- Not there: T3 (`LearnedReducedField`, `LearnedReducedFlow` slots), M4 (time on nonlinear
  manifolds).

**API (T3 slots, extended).**
```python
LearnedReducedField(network, r, params_dim, time_dependent=False)   # (t, z, mu) -> dz/dt
LearnedReducedFlow(network, r, params_dim)                          # (t, z, mu) -> z_{n+1}
encode_trajectories(manifold, tsnap) -> (B, T, r)    # vmap of manifold.encode on TimeSnapshots
ReducedPhysicNO(rom_or_manifold, propagator=LearnedReducedField(...), trainable={...})
```
- The learned field is the `vector_field` of an existing `ode_approx` flow with
  `state_var="z"`; the learned step goes through `rollout_steps` like `ReducedTimeScheme`.
  No new integrator.
- **Losses** (functions, handed to the projectors; the loss mechanism of the plan's 3.4):
  1. *encoded data*: `||rollout_k(z_0^j) - E(u^j_{1..k})||^2` on `encode_trajectories`
     (`DiscreteBatchedProjector`, `rollout=k`);
  2. *decoder consistency*: `||D(z_k) - u_k||^2`, or on the sample only
     `||decode_at(z_k) - P_s u_k||^2` for a `SampledManifold` (cost independent of N);
  3. *hyper-reduced physics* (optional): the collocated residual
     `S_P^T (X B (phi(z_{k+1}) - phi(z_k)) / dt + R(decode_at(z_{k+1})))` at the points of a
     `CollocatedResidual`, through a new `rom.reduced_residual(test="collocation")` (a
     `ParamVecFunction` of signature `"t_z_mu"`, the existing level-1 entry, new test name).
     This is where C-DEIM, Q-DEIM, the hyper-decoder and Gappy-POD stay useful: the
     training cost per sample is independent of N ([CTRPB]).
- Hyper-reduction here does not serve an online solve: it serves loss 3 during training.
  The output reconstruction (full decoder, or Gappy-POD for a `SampledManifold`) is still
  needed and reported as in 2.6.
- **Now (T3 scope, untrained):** the two slots, `encode_trajectories`,
  `reduced_residual(test="collocation")`; tests: an untrained network runs end to end in
  `ReducedPhysicNO`, each loss finite with a finite gradient in theta, `rollout=k` at
  training and any `n_steps` at inference, one compilation for two batches.
- **Phase L:** the schedules, which slots train in which stage, ENG, `beta` of the KL,
  refits of the points (`hyper_reduction_training`).
- Refused: loss 3 with a `FullDecode` (R: "a physics loss needs sampled points:
  CollocatedResidual"), loss 3 on a GNN decoder (no `at`: F would make training O(N), so R
  with the message, D7).

## 5. Open decisions (recommendation in bold)

- **D1.** `CollocatedResidual` as a subclass of `ResidualDEIM` (reuses `magic_residual`,
  `retarget`, the maps) or as a keyword `ResidualDEIM(interpolation="collocation")`.
  **Subclass**: `ResidualDEIM` stays bitwise and its docstring stays true; the
  `galerkin` refusal lives in one place.
- **D2.** Default points of `CollocatedResidual`: `QDEIMPoints(source="residual")`
  (closest to `ResidualDEIM`) or `source="state"` ([CTRPB], no residual snapshots).
  **`source="state"`**: it needs nothing but the POD, and the manifold path has no
  cheap residual snapshots without the Newton iterates.
- **D3.** Traced sample plans (C-UP): a padded star table per DOF (FEM cells only) or a
  general traced `SamplePlan`. **Star table, FEM only**; a capability flag
  `FeatureMap.traced_at = False` (True for the masked MLP) decides which decoders may
  adapt.
- **D4.** `LinearROM` + collocation: refuse (use `NonlinearROM` LSPG) or add.
  **Refuse**, until a case needs it.
- **D5.** Randomised SVD in `POD` ([RSR] uses rSVD): **not now**; the exact POD of the
  method of snapshots is cheap at test sizes; a `POD(svd="randomized")` keyword later.
- **D6.** `Bdf2Flow` in `ode_approx` (for learned latent fields) in addition to
  `ReducedTimeScheme(scheme="bdf2")`. **Later**, with T3: it touches `ode_approx`, whose
  paths must stay bit-identical; the reduced scheme alone covers [CTRPB].
- **D7.** Physics loss on a GNN decoder: refuse, or accept with an O(N) training cost
  stated. **Refuse** now (the point of the loss is an N-independent training cost).
- **D8.** Name of the approximate-decode flag: `decode_is_exact` (class attribute)
  versus a `report()` key only. **Both**: the attribute lets builders refuse
  (`FullDecode`), the report tells the user.

## 6. Implementation order (no conflict with M3 and the tangent ECSW)

The M3 agent owns `manifold/{conv_autoencoder,graph_autoencoder,networks}.py` and
`layers/grid_based/convolution.py`; the tangent-ECSW agent owns
`hyperreduction/quadrature.py` (and `_maps`, `_selected_maps`, imported by
`residual_deim.py`). Until both commit, HR1 creates new files and touches no shared one.

1. **HR1-a** (new files only): `hyperreduction/points.py` (selectors, `sopt_indices`,
   `CollocationSample`, `GappyPOD`), `hyperreduction/collocation.py`
   (`CollocatedResidual`, importing `ResidualDEIM` and `_maps` read-only); tests
   `test_points.py`, `test_collocation.py`. Registration in
   `hyperreduction/__init__.py` at the end, one line.
2. **HR1-b**: `ReducedTimeScheme(scheme="bdf2")` (`time_scheme.py`, no other owner);
   `InnerProduct.field_scaled` (`inner_product.py`); `transition_map`
   (`manifold/local.py`, new); `GaussianEncoder` (`manifold/stochastic.py`, new).
3. **HR1-c**: `SampledManifold` (`manifold/sampled.py`, new) + the `decode_is_exact`
   attribute on `TrialManifold` (`manifold/base.py`, one line; check `base.py` is not in
   the M3 diff before editing) + the build refusals in `nonlinear.py`.
4. **After the tangent-ECSW commit:** `ResidualDEIM(points=)` (HR1b), and a re-run of the
   ROM tests to check bitwise.
5. **After the M3 commit:** `CoefficientConvDecoder` / `CoefficientConvEncoder` in
   `conv_autoencoder.py`.
6. **T3** (learned slots, `encode_trajectories`, `reduced_residual(test="collocation")`).
7. **HR2**: traced sample (star table) and `AdaptivePoints` on POD bases.
8. **After M4:** time on nonlinear manifolds for the S cells marked "later", `LocalManifolds`.
9. **L:** training of `phi_s`, the student, the VAE, the learned fields (Projector).

Common rules (as the main plan): local commits `--no-verify`, never pushed without the
user's go; `MPLBACKEND=Agg`, `pytest -n 2`, targeted tests only, small cases; existing ROM
tests bitwise; a bilingual `rom/doc_math` page (10: collocation, points, sampled
decoders) and a themed NOTES file (`rom/notes/hyperreduction_autoencoders.md`); a pause
for review after HR1.

## 7. Status of HR1 (2026-11-19)

Done, local commit, not pushed. Details, traps and numbers:
`src/scimba_jax/rom/notes/hyperreduction_autoencoders.md`; math page
`rom/doc_math/10_collocation_sampled_decoders.html`.

- Done: points 1a (`InnerProduct.field_scaled`), 1b (`CoefficientConvDecoder` /
  `CoefficientConvEncoder`), 2 (`CollocatedResidual`, stationary and
  `ReducedTimeScheme` LSPG), 3 (`SOPTPoints`), 5 and 7 objects (`SampledManifold`,
  `CollocationSample`, `GappyPOD`, `teacher_targets`), 6 (`transition_map` only),
  8 (`QDEIMPoints(source="state")`, default of `CollocatedResidual`), 9 object
  (`GaussianEncoder`), 10 (`ReducedTimeScheme(scheme="bdf2")`), HR1b
  (`ResidualDEIM(points=)`).
- Deviations from the plan: `ReducedTimeScheme` had to change for collocation in time
  (it called `galerkin` before branching; the `lspg_time` branch no longer does, old
  values unchanged); `CollocationSample.from_modes` takes `(problem, mu, ...)`, not a
  scheme (the reaching entities are read from the problem's pointwise data);
  `transition_map` solves the Gram of `B2` (equal to `B2^T X B1` when orthonormal);
  `GaussianEncoder` takes `r=` for the learned constant.
- Not met: test 2.3 (iv), one compilation for two samples of equal size (the plan and
  the entities are static NumPy: HR2 / D3).

## 8. Status of T3, the learned reduced model of section 4 (2026-11-19)

Done, local commit, not pushed (`src/scimba_jax/rom/learned_dynamics.py`, notes
`src/scimba_jax/rom/notes/learned_roms_t3.md`). The two slots of section 4
(`LearnedReducedField`, `LearnedReducedFlow`), `encode_trajectories` and
`reduced_residual(test="collocation")` as planned; the three losses are data
residuals of `LearnedROMSpace` trained by the `Projector` (`project_learned`).
Loss 2 on the sample: given DOF rows of the full decode (O(N); `decode_at` open).
Loss 3 refused without a `CollocatedResidual` (a `FullDecode`, a manifold: M4).

## 9. Status of M4, time on nonlinear manifolds (2026-11-20)

Done, local commit, not pushed (`src/scimba_jax/rom/manifold/time.py`, notes
`src/scimba_jax/rom/notes/manifold_time_m4.md`). The "later (M4)" cells of section 3
are covered (C-DEIM time and BDF2 on every manifold; GNN through `FullDecode`, O(N)
stated). Loss 3 of T3 reads the features (`physics_rows` on a `ReducedModel` built on
a manifold with a `CollocatedResidual`). Still later: adaptive points, route B
Galerkin hyper-reduced, route B `ResidualDEIM`, `LocalManifolds` in time.

## 10. Status of L, the training (2026-11-20)

Done for point 9 of section 6 (local commit, not pushed; `src/scimba_jax/rom/training.py`, notes
`src/scimba_jax/rom/notes/training_l.md`): `phi_s` of a `SampledManifold` (reconstruction on the sample,
encoder reading `P_s u`), the student (`"decoder"` loss on `teacher_targets`), the VAE (`GaussianEncoder`,
noise as data, `beta` KL), the learned fields / flows of section 4 with the three losses (loss 3 on
manifold coders). All through the `Projector`; gradients checked against finite differences.
