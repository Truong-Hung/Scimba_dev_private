# Continuous decoder: lab notebook

Machine: Linux sandbox, Intel Xeon 2.9 GHz, 2 vCPU, 7 GB, JAX 0.12.2 (CPU), optax 0.2.9,
torch 2.16 (only for `.pth` export), Python 3.12, float64. Per-run details: `runs/*/env.json`.

## 2027-01-01, setup and unit tests

- `uv pip install -e ".[jax,mesh]" optax pytest pytest-xdist matplotlib torch` into `.venv`
  (uv.lock untouched). `libglu1-mesa` needed by gmsh.
- `python -m pytest -n 2 tests/test_jax/rom/test_continuous_decoder.py
  tests/test_jax/rom/test_continuous_encoders.py tests/test_jax/rom/test_continuous_io.py
  tests/test_jax/rom/test_public_api.py`: 32 passed, 75 s. Existing `test_feature_manifold.py`:
  20 passed (unchanged).

## 2027-01-01/02, seed-0 grid (`queue.sh`)

Command: `experiments/continuous_decoder/queue.sh` (grid seed 0 -> transfer -> ablation seed 0 ->
seeds 1-4 -> ablation seeds 1-4; results committed and pushed after each stage).
Steps: P3 12000, P1 / P2 8000, batch 16 x 512 points, Adam 2e-3 cosine to 2e-5.

Test split, relative L2 error (mass norm) vs FOM, Galerkin / LSPG-M^{-1} / LSPG-energy, start
from the training-mean latent (warm starts identical to 3 digits):

| Problem | Method | Recon. | Galerkin | LSPG M^-1 | LSPG energy |
|---|---|---|---|---|---|
| P3 | POD r=1 | 6.8e-3 | 1.19e-2 | 1.96e-2 | 1.19e-2 |
| P3 | POD r=2 | - | 1.9e-15 | 1.8e-15 | - |
| P3 | POD-coef. lam 0 / 0.1 | 1.2e-3 / 1.1e-3 | 1.50e-3 / 1.25e-3 | 2.0e-3 / 1.6e-3 | = Galerkin |
| P3 | PointNet lam 0 / 0.1 | 2.6e-3 / 1.7e-3 | 4.47e-3 / 2.32e-3 | 6.8e-3 / 3.5e-3 | = Galerkin |
| P3 | Auto-decoder lam 0 / 0.1 | 1.1e-3 / 1.0e-3 | 1.55e-3 / 1.27e-3 | 2.1e-3 / 1.8e-3 | = Galerkin |
| P1 | POD r=2 | 0.178 | 0.178 | 0.179 | 0.178 |
| P1 | POD r=16 | 1.4e-5 | 1.44e-5 | 1.58e-5 | 1.44e-5 |
| P1 | POD-coef. lam 0 / 0.1 | 1.29e-2 / 1.30e-2 | 1.65e-2 / 1.49e-2 | 0.161 / 0.158 | 1.65e-2 / pending |
| P1 | PointNet lam 0 / 0.1 | 1.83e-2 / 1.65e-2 | 2.12e-2 / 1.93e-2 | 0.172 / 0.185 | pending |

(Recon. of the decoder rows = encode-decode of the homogeneous test field; of POD = the
projection error.) Galerkin converged on every test mu (3-5 iterations); LSPG-M^{-1} converged
on 64 % of P1 within 30 Gauss-Newton steps.

## Findings

1. P3 linear ROM reproduces the FOM to 1.9e-15 at r = 2 (target < 1e-10: met; also T9).
2. P3 decoder r = 1: 1.2e-3 to 4.5e-3 (target < 1e-4: missed by ~10x). Limiting term: training
   (validation error still decreasing at the last step; online error ~ 1.2-1.7x the reconstruction
   error; Newton converges to 1e-12).
3. P1 decoder r = 2: 1.5e-2 to 2.1e-2 (target < 1e-2: missed; 8-12x better than POD r = 2, i.e.
   the level of POD r = 4-5). Limiting term: training / manifold approximation (reconstruction
   1.3-1.8e-2).
4. LSPG in the inverse L2 mass is ~10x worse than Galerkin on P1 even from the warm start
   z = E(u_FOM): its minimiser on the curved manifold weights high-frequency residual. With the
   energy metric LSPG equals Galerkin (`lspg_energy.py`, post hoc, no retraining).
5. lambda = 0.1 (latent anchored to mu_tilde) helps slightly everywhere (10-50 %), and gives
   R^2 of z vs mu_tilde near 1 (`X3_latent_chart` in the metrics).
6. Online cost: 25-40 ms per solve (FullDecode, O(N)) vs 0.6 s per FOM solve on P3.

## Open issues

- P2, the cross-mesh transfer, the pooling ablation and seeds 1-4 were still running when this
  entry was written; their numbers arrive in `results_index.csv`, `runs/` and `article_assets/`
  through the queue's commits. Re-run `aggregate.py` and `make_article_assets.py` to refresh.
- Longer training (or a Sobolev term / Fourier features, not implemented) is the first lever for
  the missed targets; ECSW/DEIM on the trained decoders was not measured.
