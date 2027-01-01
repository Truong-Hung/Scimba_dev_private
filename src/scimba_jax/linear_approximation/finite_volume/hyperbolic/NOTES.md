# linear_approximation/finite_volume/hyperbolic: design notes

Docstrings say what the code does; this file says why.

## Generic Riemann fluxes (`flux.py`)
- `_normal_physical_flux` accepts every representation of `F(u)`: a scalar
  law may return a scalar in 1-D or a spatial vector in several dimensions; a
  system returns one 1-D flux per component or an `(n_variables, dim)`
  tensor. The normalisation keeps the Riemann solvers independent of that
  detail.
- `RusanovFlux`: `wave_speed` supplies a spectral-radius bound; the physical
  `F(state) . n` comes from the conservative PDE and is transported in
  `FVFaceContext` by the assembler.
- `HLLFlux`: `wave_speeds` returns scalar bounds `(S_L, S_R)` for the
  eigenvalues of `d(F.n)/du`, so the class serves scalar laws and systems
  alike; only the speed estimate is problem-specific.
- `UpwindFlux`: the physical flux stays owned by `construct_F`; the class
  only chooses its upwind trace, so it works for scalar transport on any mesh
  geometry.

## Burgers (`burgers.py`)
- `BurgersGodunovFlux` is intentionally Burgers-specific: unlike Rusanov and
  HLL it relies on the exact convex flux and its shock/rarefaction
  construction.

## Euler (`euler.py`)

### Written in the frame of the normal
- Every solver sees a face through its unit normal `n`: the normal velocity
  `u_n = v . n` plays the role of the 1D velocity, and the tangential velocity
  `v - u_n n` rides passively with the contact wave (the shear wave of the
  multi-dimensional system has the contact's speed). That is the whole
  difference between 1D and n-D, and why one class serves both the shock tube
  and the cylindrical explosion: the 1D solver is the n-D one with
  `n = (1,)`.
- Rusanov and HLL need only wave-speed estimates, so they are the generic
  `RusanovFlux`/`HLLFlux` fed with `euler_wave_speed` /
  `euler_hll_wave_speeds` (Davis bounds).
- All solvers read the physical fluxes `F(w) . n` the assembly already
  evaluated (`context.physical_flux_left/right`) and the state layout of
  `EulerPDE`, `(rho, rho v, E)`.

### HLLC (`EulerHLLCFlux`)
- Restores the contact (Toro, *Riemann Solvers and Numerical Methods for
  Fluid Dynamics*, 3rd ed., sec. 10.4-10.6). With `S_L, S_R` the Davis bounds
  and `u_K = v_K . n`:

      S* = [p_R - p_L + rho_L u_L (S_L - u_L) - rho_R u_R (S_R - u_R)]
           / [rho_L (S_L - u_L) - rho_R (S_R - u_R)]

      W*_K = rho_K (S_K - u_K) / (S_K - S*)
             [1,  v_K + (S* - u_K) n,
              E_K/rho_K + (S* - u_K)(S* + p_K / (rho_K (S_K - u_K)))]

      F*_K = F_K . n + S_K (W*_K - W_K)

  and the flux is `F_L, F*_L, F*_R, F_R` by the sign of `S_L, S*, S_R`. The
  momentum line is the only one the dimension touches: the normal velocity
  jumps to `S*` while the tangential part is carried unchanged, exactly the
  1D formula when `n = (1,)`.

### Roe (`EulerRoeFlux`)
- The linearised solver with Roe averages (Toro, ch. 11). Roe averages
  `(rho~, v~, H~, c~)` with `sqrt(rho)` weights, then the jump `W_R - W_L`
  decomposed on the eigenvectors of the normal Jacobian: two acoustic waves
  `u~_n -+ c~`, the entropy wave and the `dim - 1` shear waves at `u~_n`
  (Toro, sec. 11.2-11.3, written for a general normal instead of the `x`
  split). `F = 1/2 (F_L + F_R) . n - 1/2 sum_k |lambda_k| alpha_k r_k`.
- Exact on an isolated shock (Roe's property) and on a contact, which makes
  it, with HLLC, the sharp one on a shock tube.
- Harten's entropy fix on the two acoustic waves
  (`|lambda| < delta -> (lambda^2 + delta^2) / (2 delta)`,
  `delta = entropy_fix * c~`) keeps a transonic rarefaction from being
  computed as an expansion shock.
