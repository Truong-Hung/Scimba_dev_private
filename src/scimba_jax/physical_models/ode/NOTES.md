# physical_models/ode: design notes

Docstrings say what a class or function does; this file says why.

## `anti_derivative.py`

- `make_grf_and_antiderivative`: a Karhunen-Loeve expansion of a zero-mean
  GRF with exponential covariance, `f(x) = sum_n sqrt(lam_n) xi_n phi_n(x)`,
  `phi_0 = 1`, `phi_n = sqrt(2) cos(2 pi n x / L)`, and its exact primitive
  (`int_0^x phi_n = L sqrt(2) sin(2 pi n x / L) / (2 pi n)` for `n >= 1`).
  Both functions are pure JAX and differentiable.
- An earlier version for the domain `[0, 1]` (no `L`, outputs `squeeze`d)
  was kept here as a commented-out block; it was removed on 2026-10-03 and
  remains in the git history (parent commit 74fc14b0).
