# Continuous decoder `D(z, x)`, phase C1 (2027-01-01)

Files: `manifold/continuous.py` (`CoordinateFeatures`, `ContinuousDecoderManifold`,
`dof_coordinates`, `drop_encoder`), `manifold/continuous_training.py` (seeded Adam loop),
`manifold/continuous_problems.py` (the three benchmarks). Tests
`tests/test_jax/rom/test_continuous_decoder.py` (16 tests, T1-T12) with the helper
`tests/test_jax/helpers/rom_continuous_cases.py`. Examples
`examples/examples_jax/rom/continuous_decoder_{poisson,anisotropic,annulus}.py` (driver
`continuous_decoder_common.py`, outputs under `examples/examples_jax/rom/outputs/`).

## Design: nothing new online

- A decoder of the pair `(z, x)` read at the DOF positions IS a feature map of a manifold with no
  modes: `phi(z)_i = D([z; embed(x_i)])`. So `ContinuousDecoderManifold` is a thin constructor of
  `FeatureManifold(CoordinateFeatures(net, X_dof), modes=None, free=)`: decode, autodiff tangent,
  `decode_at`, `FullDecode` (Galerkin `J^T R = 0`, LSPG Gauss-Newton in `X^{-1}`), `closure_fit`
  (ECSW) and `ReducedGaussNewton` are reused as they are. No Newton, residual or tangent code.
- `CoordinateFeatures.at(z, index)` evaluates `D` at `X_dof[index]` only (cost `O(|index|)`).
  `decodes_in_full` already treats any `FeatureMap` overriding `at` as sampled, so `ClosureDecoder`,
  `closure_fit` and `report()` need no edit (`masked_rows` unchanged: it is about MLP rows).
- `X_dof` (numpy) and the Fourier matrix are aux data (static topology); the weights are the only
  leaves, held once (the M2 trap of the same network twice does not arise: `ClosureDecoder` keeps
  `features=None`).
- DOF positions: `space.boundary_dof_positions(arange(N))` (nodal Lagrange, Cartesian and
  unstructured). Checked: the P1 FOM against the exact solution at these positions is 8.5e-4 at
  65^2 (second order).
- Training is not phase L's `Projector`: ENG on `S x N` rows (400 x 4225) per step is out of reach on
  this machine; a minibatch (32 snapshots x 1024 DOFs) Adam loop with a cosine rate, batches drawn on
  the host from one seed (T12: bitwise reproducible). The encoder reads the full snapshot and is
  dropped after the build (`drop_encoder`; the build still needs it for the training codes and the
  `"mean"` start).
- No offset in the lifting (the centred-manifold trap): a decoder with biases holds the mean itself.
  `CenteredManifold` needs stored modes and does not apply to `modes=None`.

## Benchmarks (`continuous_problems.py`)

- P1 Poisson `(-pi/2, pi/2)^2`, manufactured `f` (T10: `f + Lap u` < 1e-10 by autodiff).
- P2 anisotropic `D(x; mu)`, SPD away from the origin (T11; `det D = eps |x|^4`, singular at 0 only).
- P3 annulus: quadrilaterals of an `UnstructuredMesh` wrapped in angle, `label_boundary("inner" /
  "outer")`, `Dirichlet` on the outer circle, `Robin(1.0, g_R)` on the inner (n outward of the
  domain). Buildable with the repo's tools: FOM vs exact 3.4e-3 / 7.9e-4 / 1.9e-4 on 8x32 / 16x64 /
  32x128 cells (order 2). Homogeneous snapshots have rank 2 exactly (T9: s3/s1 < 1e-12).

## Traps met

- **ECSW on a `modes=None` manifold in 2D.** `retarget` re-reads the maps on the dense closure
  selection `E_C` (`N x |C|`): per entity `|C| x |C|` blocks. The default NNLS (to tolerance) picked
  so many cells that it ran out of 7 GB at N = 289; `n_entities=60` is used. At N = 4225 the NNLS
  itself was refused by `max_fit_bytes` (8.6 GB for 40 mu x 4 states x (16^2 + 16) rows x 4096
  cells): the examples fit on 40 training mu, no Newton iterates, `proxy_rank=6`. Even so, at
  N = 4225 the build had not finished after 25 min (4.8 GB, growing) and at N = 1089 it was killed
  by the OOM killer (7.9 GB); it ran at N = 289 only. The examples skip ECSW above
  `ECSW_MAX_DOFS = 300`, print the skip and record it in the JSON (the P1 / P3 JSON carry an older
  wording of the reason, "did not finish in 25 min at N = 4225").
- **Batched FOM solves of hundreds of mu** ran out of memory on P2 (14.6 GB, the mu-dependent
  operator under vmap) and killed the P3 run: the examples solve the FOM by chunks of 20.
- **The build at 400 training mu ran out of memory** (14.3 GB allocation, surfaced asynchronously
  at the next `block_until_ready`) even for `hyper_reduction="none"`, which does not use the
  training states: the reduced Newton iterates are computed at every training mu. The examples build
  on the first 40 training mu with `n_iterates=0` (the decoder itself is trained on all 400).
  The compiled online solve is 0.18 GB at N = 4225 (measured with `memory_analysis`).
- **ECSW is Galerkin only** (`EmpiricalQuadrature` refuses LSPG: `X^{-1}` is not a sum over
  entities). LSPG runs without hyper-reduction; a hyper-reduced LSPG needs `ResidualDEIM` (not run).
- **A random decoder has ill-conditioned roots.** In T5 one mu drove Gauss-Newton to `z ~ 5e2`
  (tanh saturated): sampled and full solves agree on the decoded field, not on `z` (gap 1.2e-4).
  T5 compares fields.
- **The annulus POD beyond r = 2** has zero modes (snapshot rank 2): NaN errors; the sweep stops at 2.

## Measured

Machine: cloud sandbox, 2 x86_64 CPUs, 7 GB, JAX 0.10.2 CPU, float64. Branch
`feature/continuous-decoder` (base 41d5eaf). Outputs: `examples/examples_jax/rom/outputs/*.json`.

Tests (`pytest -n 0 -s tests/test_jax/rom/test_continuous_decoder.py`, 17 passed in 92 s incl. the
public API test): T1 `decode_at` = rows of `decode` bitwise, largest intermediate 16 (< N = 81);
T2 tangent vs central differences 5.1e-12; T3 coordinate decoder linear in z vs the dense linear
ROM: Galerkin 7.6e-16, LSPG 1.4e-15; T4 `|J^T W R(z*)| / |J^T W R(0)|`: Galerkin 8.7e-13, LSPG 0;
T5 ECSW(full) F, J vs J^T R 2.8e-17, decoded solve gap 3.1e-16; T6 0 compilations (new mu, new
weights, new ECSW weights); T7 du/dmu vs finite differences 2.6e-9; T8 Dirichlet DOFs 0 exactly, P3
lifting = g_E on the outer circle to 1e-14; T9 s3/s1 1.3e-16, POD r = 2 2.0e-15, centred r = 1
2.1e-16; T10 8.9e-16; T11 smallest eigenvalue 4.0e-5; T12 bitwise.

Validation (relative L2 mass norm vs the FOM on held-out mu; decoder MLP 4 x 64 tanh, encoder
N -> 64 -> r, Adam 20000 steps, lr 2e-3 cosine to 2e-5, 32 snapshots x 1024 DOFs per step):

| problem | N | decoder train rec. | decoder Galerkin mean / max | decoder LSPG mean / max | POD-G r=p | POD-G r=16 |
|---|---|---|---|---|---|---|
| P1 Poisson, r = 2, 400/50 mu | 4225 | 1.11e-2 (1343 s) | 1.07e-2 / 1.87e-2, 50/50 conv., 3-6 it. | 8.8e-2 / 1.7e-1, 47/50 conv. | 1.42e-1 / 3.31e-1 | 1.4e-5 |
| P1 small, 5000 steps, 100/20 | 1089 | 3.94e-2 (291 s) | 4.02e-2 / 5.51e-2, 20/20 | 1.81e-1 / 2.97e-1 | 1.77e-1 | 1.4e-5 |
| P2 anisotropic, r = 4, 400/50 | 4225 | 1.68e-1 (1371 s) | median 1.11e-1, finite mean 1.14, max 26.8, 2 NaN, 45/50 conv. | median 6.4e-1, 22/50 conv. | 1.23e-1 / 2.86e-1 | 3.22e-2 / 1.03e-1 |
| P3 annulus, r = 1, 100/20 | 2176 | 1.80e-2 (1208 s) | 2.06e-2 / 4.14e-2, 20/20, 3-4 it. | 2.08e-2 / 4.16e-2, 14/20 conv. | r=1 1.16e-2; r=2 1.6e-14 | - |

- FOM vs exact: P1 8.5e-4 (N = 4225), 3.4e-3 (N = 1089); P3 3.1e-4 (16 x 128 cells). Decoder vs exact
  is dominated by the decoder error (P1 1.07e-2, P3 2.06e-2).
- P2 fixed test sets (Galerkin): mu_a 5.3e-2, mu_b 1.46e-1, mu_c (eps = 0.05, sigma = 0.12) 1.12.
- The error of the reduced solve tracks the training reconstruction error in every case: the
  failing term is the manifold approximation (training), not Gauss-Newton (Galerkin converged at
  all P1 / P3 mu in 3-6 iterations).
- Online (full decode, per solve, batch of 5): P1 276 ms Galerkin / 884 ms LSPG at N = 4225 (37 / 260
  ms at N = 1089); P3 41 / 420 ms; P2 2749 / 1794 ms. Compile 4-15 s per model. The P1 FOM
  took 11 s for 450 batched solves including compilation: without hyper-reduction the decoder ROM
  is not faster than the FOM here.
- ECSW (`--quick`, N = 289, 40 mu, 60 entities, proxy rank 6): error equal to the full decode
  (5.076e-1 both: the 200-step decoder), online 128 ms vs 7.7 ms full decode.

## Saving and reloading (`continuous_io.py`)

- `save_model(run_dir, manifold, formats=("npz", "pth"), which="last"|"best", mean_code=,
  latents=, metadata=)` writes `run_dir/checkpoints/<which>/{decoder,encoder}.npz`, `spec.json`
  and, if torch imports, `{decoder,encoder}.pth` (flat `{name: float64 tensor}`, read with
  `torch.load(..., weights_only=True)`; a missing torch is printed and recorded in spec.json).
  Keys are `layers.<i>.weight` / `layers.<i>.bias`; `decoder.npz` also holds the static arrays
  `free`, `fourier`, `mean_code` (the `initial="mean"` start) and `latents` (auto-decoder codes).
  No object is pickled; the old `*_weights.pkl` cache of the examples is gone.
- spec.json: MLP widths, activations, final bias, `r`, Fourier shape/settings, DOF-coordinate
  shape + SHA-256, problem name + mesh arguments, training config and history, git commit, seed,
  step and validation error of the checkpoint.
- `load_model(run_dir, fmt="npz", best=True, space=None, r=None)` rebuilds the MLPs from the spec,
  checks the weight shapes, the coordinate shape and hash (a different mesh raises "mesh
  mismatch") and `r` (against the argument, the decoder input and the encoder output), and needs
  no data: with `space=None` the mesh is rebuilt from the spec (`build_problem`). Only MLPs with
  the identity embedding and parameter-free activations are supported; others raise at save time.
- `train_continuous_decoder(..., validation=)` records the mean validation reconstruction error
  at every block; `history.best` is the lowest one (chosen on validation only). The examples use
  held-out validation mu (Latin hypercube seed 2: P1 40, P2 40, P3 20) and solve with `best`.
- Tests `test_continuous_io.py`: S1 decode gap 0, z* gap 0 (Galerkin) / 3.4e-15 (LSPG); S2 pth =
  npz bitwise; S3 wrong mesh, wrong `r`, edited spec all raise; S4 fresh process gap <= 1e-12.
- `experiments/continuous_decoder/load_and_solve.py <run_dir> --mu ...` solves one mu from a
  checkpoint (ROM assembled on that mu with a zero snapshot, start at the saved mean code) and
  prints the error against a FOM solve.
  P1 best, mu = (0.1, -0.2): 9.5e-3 vs FOM in 4 Galerkin iterations.
- Retrained with validation (2027-01-02): best = last in every run (validation error still
  decreasing at the last step); P1 Galerkin mean 1.084e-2 / max 2.04e-2 (1.07e-2 in the first
  run: training of this size is not bitwise reproducible across processes, T12 is at small size),
  P2 and P3 unchanged to 3 digits. Checkpoints are 1-9 MB per run. P2 ran out of 7.9 GB during
  training until the driver freed the POD ROMs' compiled code (`jax.clear_caches()`).

## Not done / open

- Sobolev (derivative in `x`) training term: needs target gradients of the snapshots.
- Optional step D (residual on arbitrary collocation points through `CollocatedResidual`): not
  started.
- The ECSW closure route does not scale to 2D meshes with many sampled cells (dense `E_C`, maps
  `|C|^2` per entity): a sparse, entity-local retarget is the fix (the M2 note "a sparse selection
  would remove it").
- `NonlinearROM.build` computes training states (Newton iterates at every training mu) even for
  `"none"`: wasteful and memory-bound at 400 mu x 4225 DOFs.
- LSPG in the default `M^{-1}` metric is much worse than Galerkin on these elliptic problems; the
  energy metric (`residual_metric=InnerProduct.energy(...)`, phase PC) was not tried.
