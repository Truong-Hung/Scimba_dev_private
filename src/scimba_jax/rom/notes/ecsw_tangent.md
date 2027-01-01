# ECSW in the tangent space of a nonlinear manifold, and the fit-size guard (2026-11-19)

File: `hyperreduction/quadrature.py`. Test: `tests/test_jax/rom/test_reduced_start_and_centering.py`
(section 4, the course TP: 150 snapshots, 257 cells, closure manifold `n = 208` features, `r = 4`).

## What changed

- **Objective on a nonlinear manifold with stored modes** (`tangent_route(data)`): the NNLS rows are the
  `r` entries of `J^T (free * r(N_e))` and the `r^2` of `J^T A(D_e) J` at each training state, `J =
  manifold.tangent(z).matrix() = B T(z)` (Farhat's ECSW on the reduced forces, plus the reduced
  Jacobian, as the feature route fitted both). Before: the `n + n^2` entries of `B^T r_e`, `B^T A_e B`
  (43 264 rows per state for `n = 208`). The weights now reproduce what the reduced equations in `z`
  read, not every entry of the feature system; the second-order term `sum rho_s d2 phi_s / dz2` is
  covered by the `rho` the online stage still assembles on `B`. Online stage, maps, `retarget`, `full=True`:
  unchanged. The pullback is the existing `_reduced_operator` / `_reduced_rhs` with `Phi = J_s`, vmapped
  over the states (`_tangent_contributions`).
- Not on this route: a basis or a linear manifold (replaced by its basis), the proxy basis of a manifold
  with `modes=None` (`closure_fit`, its rows are already `proxy_rank^2`).
- **Guard** `max_fit_bytes=2e9`: `samples x (P^2 + P) x entities x 8 x FIT_COPIES (6)` checked before
  any assembly, a `ValueError` naming the sizes and the remedies (fewer snapshots / `n_iterates`, stored
  modes for the tangent route, `ResidualDEIM`, a larger limit).
- **Two memory bugs found on the way** (they hit every route, linear ones included):
  1. `_cotangents` built the dense identity of the `n^2` entries of `K`: `n^4` floats, 15 GB for
     `n = 208`. Now built per chunk.
  2. The chunk of `_maps` / `_training_columns` counted only the pulled output per cotangent, not the
     `(N, n)` cotangent of `A(D) Phi` in the backward pass: an 8.5 GB chunk for `N = 258`, `n = 208`.
     `_per_pair_floats` counts `2 N n` more.
  Also: columns filled in place, scaling in place (same values).

## Measured (TP, CPU, machine shared, load ~12)

| case | build | peak RSS | error vs FOM | vs full decode |
|---|---|---|---|---|
| before, 24 snap. / 65 cells, ECSW 20 | 34.6 s | 20.5 GB | 1.72e-2 | 8.7e-3 |
| after, same | 7.1 s | 2.8 GB (before fix 2: 9.3) | 2.00e-2 | 1.3e-2 |
| after, 150 / 257, ECSW 20 | 13.0 s | 1.4 GB | 2.66e-1 (fit residual 8.3e-2) | 2.8e-1 |
| after, 150 / 257, ECSW 40 | 14.3 s | 1.9 GB | 1.69e-2 (fit 1.7e-3) | |
| after, 150 / 257, ECSW 80 | 12.6 s | 2.8 GB | 1.564e-2 (fit 4.4e-8) | = |
| full decode Galerkin, 150 / 257 | 2.2 s | 0.5 GB | 1.564e-2 | |
| ResidualDEIM(40) LSPG energy, 150 / 257 | 5.5 s | | 2.43e-4 | |

Before, 150 / 257 was extrapolated to ~53 GB (not run). After: the fit matrix is 600 states x 20 rows x
257 entities (25 MB); the build is dominated by `_maps` "D" (12 s): `n^2` reverse pullbacks for the
picked entities, each through an `N x n` backward pass.

Bitwise: a basis, a `LinearManifold` (NonlinearROM on the TP, weights/entities/solves, sha256 identical)
and `LinearROM` (singular reaction, thermal block: weights, entities, solves `array_equal` against the
committed module).

## Open

- `_maps` "D" costs `n^2` VJPs; a forward map (one JVP per local entry of the picked entities, `n_sel k`
  of them) would be far cheaper but changes the summation order of the linear route (not bitwise).
- The `modes=None` route still fits on the proxy basis; the tangent rows would apply there too.
- Galerkin ECSW (1.6e-2) stays above LSPG + residual DEIM in the energy metric (2.4e-4) on the TP: the
  projection, not the hyper-reduction (ECSW 80 = the full decode Galerkin).
