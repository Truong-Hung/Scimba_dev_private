# physical_models/temporal_pde: design notes

Docstrings say what a model computes; this file says why it is written that way.

## Advection (`advection.py`)

### `SteadyAdvectionReactionResidualND`: the reaction is a ParamFunction expression
- `reaction` is any callable of the same `*variables` tuple that
  `construct_residual` receives (`variables[0]` is the trial function `u`, as
  for `SteadyAdvectionResidualND`, plus any further approximated field for a
  multi-component model), followed by the fixed extra `args` frozen at
  construction.
- The caller composes it in ParamFunction algebra. Example: a Riccati source
  `a * u + b * u**2`, with `a`/`b` pulled from `mu` through the usual
  `u * (lambda x, mu: mu[0:1])` idiom, or passed through `args` instead.
- `shallow_water.py` uses the same convention for `bathymetry`.

## Curvilinear heat (`curvilinear_heat.py`)

- As in `elliptic_pde/curvilinear_poisson.py`, the unknown `u` is a function
  of the physical coordinates themselves, so the diffusion operator is
  written in its curvilinear form.
- Cylindrical (polar) `(r, theta)`:
  `d_t u - (u_rr + u_r / r + u_thetatheta / r^2) = f`.
- Axisymmetric `(r, z)` (a 3D cylindrical problem with no dependence on the
  azimuthal angle): `d_t u - (u_rr + u_r / r + u_zz) = f`.
- The axisymmetric residual is multiplied through by `r`, as in
  `AxisymmetricPoissonResidual`, to remove the removable singularity at the
  symmetry axis `r = 0`: `r d_t u - (r u_rr + u_r + r u_zz) = r f`. The
  source is weighted by `r` accordingly.

## Compressible Euler (`euler.py`)

### Multiscale (low-Mach) system
- Conserved variables `W = (rho, m, E)`, `m = rho u`, `E` the total energy.
  `E` is not the specific internal energy `e_int`, which never appears as a
  state component, only through `rho e_int = p / (gamma - 1)`.
- With reference Mach number `M` (default 1.0, fully backward-compatible;
  `M = 1` recovers the standard system exactly):
  - `d_t rho + d_x(rho u) = 0`;
  - `d_t(rho u) + d_x(rho u^2) + d_x p / M^2 = 0`;
  - `d_t E + d_x(u (E + p)) = 0`;
  - `E = rho e_int + M^2 rho u^2 / 2` (kinetic energy scaled by `M^2`),
    `p = (gamma - 1)(E - M^2 rho u^2 / 2) = (gamma - 1) rho e_int`, `gamma > 1`.
- The residual returns `L(W) = d_x F(W)` (2D: `div F(W)`), so that
  `d_t W + L(W) = 0`. The system size `d + 2` is inferred from `domain.dim`.

### `p_background`
- Default 0, fully backward-compatible, independent of `M` (the two combine
  without interaction).
- For low-Mach flows the physical pressure and energy have a huge constant
  background level (`p = p_background + p~`, `E = E0 + E'`,
  `E0 = p_background / (gamma - 1)`). Learning the raw total energy as the
  last state component forces the network (and every RK-stage fit) to
  re-learn an O(1/Ma^2) constant that carries no dynamics, and any leftover
  velocity-divergence error is amplified by the huge background enthalpy in
  the energy flux.
- Setting `p_background` to that known constant makes `E` the O(1)
  fluctuation `E'`, the physical total energy being `E + E0`. The pressure
  formulas are unchanged (a spatial constant has zero gradient); only the
  energy flux gains `h_bg * div(u)`, `h_bg = p_background * gamma / (gamma - 1)`.

### IMEX splitting (`SteadyEulerResidualExplicit*` / `Implicit*`)
- The flux is split by time level. Explicit (old state `n`): every term that
  is O(1) or smaller as `M -> 0`, i.e. without a genuine `1/M^2` singular
  factor. Implicit (new state `n+1`): the rest. The two sum to the full
  residual.
- Momentum: `p = (gamma - 1) E - M^2 (gamma - 1) rho u^2 / 2`, so
  `d_x p / M^2 = (gamma - 1) d_x E / M^2 - (gamma - 1) d_x(rho u^2 / 2)`. The
  `M^2`-cancelling O(1) part is explicit; the `1/M^2`-stiff part is implicit.
- Energy: `E + p = gamma E - (gamma - 1) M^2 rho u^2 / 2` exactly. The O(1)
  part `gamma E` is implicit; the O(M^2) kinetic part is explicit and
  depends only on the explicit-state density and momentum, never on `E`.
- `p_background` is accepted by the explicit residuals for interface
  consistency only: the `h_bg * div(u)` term is carried by the implicit ones.
- The two multiscale models select the 1D or 2D parts as `SteadyEuler` does
  (2026-10-04). They used to assert `d == 2`, which left the 1D parts
  unreachable; `test_euler_imex.py` checks explicit + implicit = full in both.
- `SteadyExplicitMultiscaleEuler` / `SteadyImplicitMultiscaleEuler` (same
  `main_domain`, `time_domain`, `gamma`) are the `explicit_pde` /
  `implicit_pde` of a `DiscretePINN` IMEX scheme.
- Density flux placement differs between 1D and 2D: in 1D it is in the
  explicit part (the implicit one returns zero); in 2D the explicit part
  returns zero and the implicit one carries `div(q)`. The older docstrings and
  comments said "density has no implicit contribution" in 2D too, which the
  code does not do; the sum is the same either way.

### Explicit-flux alternative (less efficient)
- The residuals used to carry, commented out, a variant building the flux
  vector and differentiating it as a whole, noted "currently less efficient":
  - 1D: `ParamVecFunction.cat([rho * u, rho * u**2 + p, u * (E + p)]).jacobian("x")`;
  - 2D: `flux_x = cat([q1, q1**2 / rho + p, q1 q2 / rho, q1 / rho (E + p)]).partial_derivative("x", 0)`,
    `flux_y = cat([q2, q1 q2 / rho, q2**2 / rho + p, q2 / rho (E + p)]).partial_derivative("x", 1)`,
    returning `flux_x + flux_y`.
- In the 2D momentum flux, `rho * q` is a `ParamScalarFunction` and `q * rho`
  a `ParamFieldFunction`: the order of the product matters.

## Gray-Scott (`gray_scott.py`)

- `construct_residual` dispatches on `mode` in a method, instead of an
  attribute set in `__init__`: a bound method stored on the instance survived
  a pytree round trip bound to the OLD object, and compared by identity, so no
  two residuals shared a treedef.
- `_gs_pde_vec` ("single" mode) does one Hessian call (`[Δu, Δv]`) and one
  jacrev (`[d_t u, d_t v]`) on the 2-output network.

## Heat (`heat_equations.py`)

- `AnisotropicHeatResidual` is the conservative form
  `d_t u - div(A grad u) = f`, where `A` may depend on both `t` and `x`
  (`general_elliptic.GeneralEllipticResidual` has a steady `A`).
- It reuses `ParamScalarFunction.anisotropic_laplacian`, which computes
  `-div(A grad u)`: the minus sign is embedded, so the term is added.

## Shallow water (`shallow_water.py`)

- Both residuals check a genuine differential residual of the steady momentum
  balance, never a closed-form target, as
  `examples_jax/dg/enriched_approach/1d_shallow_water.py` and its 2D
  counterpart derive it. Only `Z` is supplied, never a hand-derived
  `Z'` / `grad Z`: `_bathymetry_gradient` promotes the callable to a
  `ParamScalarFunction` sharing `ref`'s dims and `f_type`, then
  differentiates it.
- The two residuals are not unified into one ND class the way `SteadyEuler`'s
  are. The 1D residual is a PINN prior on the depth `h` alone, the discharge
  held at its constant steady value `discharge` (`q` is never a learned
  output): structurally different from a system residual. The 2D residual is
  a system residual, like `SteadyEulerResidual2D`, on the conserved state
  `(h, qx, qy)`.
- 2D `components` hook: it receives `variables[0].components()` unpacked and
  returns `(h, qx, qy)`; the default identity expects the network to predict
  the conserved state directly (3 components). A PINN predicting something
  else, e.g. a swirl-parametrized `(h, u)` with `Q = (x_2, -x_1) h u`
  (`examples_jax/dg/enriched_approach/2d_shallow_water.py`), passes its own
  hook; the momentum-balance formula does not change.

## Transient residuals = `d_t(u)` + the steady one (2026-10-04)

`HeatResidual`, `AdvectionResidual` and `LinearizedEulerResidual` subclass
their steady counterpart and return `d_t(u) + super().construct_residual(...)`;
only the default `model_type` differs (`"t_x"`). The curvilinear heat
residuals reuse `cylindrical_laplacian` / `r_axisymmetric_laplacian` of
`elliptic_pde/curvilinear_poisson.py` (subclassing did not fit: argument order
and `f(x)` against `f(t, x)` differ). Residual values bit-identical on all ten
classes; `heat_1d`, `linearized_euler_1d_strong_bc`, `transport_2d`,
`heat_2d_cylindrical`: losses identical, times within +-0.7 % (sign flips with
the run order).

## `_SteadyEulerResidualBase` (2026-10-04)

The six steady Euler residuals (full, explicit and implicit parts, 1D and 2D)
had the same fields and the same `__init__`, byte for byte; only the expected
dimension differed. The base holds them, a subclass sets `SPACE_DIM` and writes
`construct_residual`. The dimension is checked at construction now (it was
checked when the residual was built, later). `SPACE_DIM` is a plain class
attribute, unannotated, so that `ScimbaPytree` does not take it for a field.
Pytree structure and residual values bit-identical on the six classes.

## Conservation laws and shock fitting (`conservation_law.py`, `shock_fitting.py`, 2026-10-17)

- Both take the flux from an `AbstractConservativePDE`, the model the
  finite-volume schemes use, so one physics object serves FV, DG
  (`HyperbolicFluxDG`) and PINNs. `construct_F` is called on each network.
- Any dimension (2026-10-17): `construct_F` returns the `(n_vars, dim)` flux
  tensor as a `ParamMatrixFunction` (or a scalar law's flux as a
  `ParamFieldFunction`), and the residual takes its `divergence("x")`, row by
  row; a scalar law is `n_vars = 1`. `ConservationLawND` used to be
  `ConservationLaw1D` with `F(W)_x`: 1D values unchanged up to round-off
  (5.6e-17 on Burgers, the divergence goes through `jacfwd`). Tested in 2D
  on advection (scalar, and a system of two) against `g(x - a t)`.
- `SteadyConservationLawResidual` is `div F(W)`, the spatial operator the
  time-discrete schemes take; `ConservationLawResidual` is `d_t W` plus it,
  the pattern of the section below. Same pair of models
  (`SteadyConservationLawND`, `ConservationLawND`).
- `LinearizedEuler*` and `SteadyIsentropicEuler*` are thin wrappers since
  2026-10-17: their residuals subclass the generic ones with
  `LinearizedEulerPDE` / `IsentropicEulerPDE`, and keep their names and
  signatures (the linearized Euler tests build the residual directly and
  check the model's residual type). Old and new residual values bitwise
  identical on 2000 random points (steady and transient linearized Euler,
  isentropic Euler); compile + gradient of a 4000-point loss: run time equal
  (1.18 ms), compilation about 25 ms longer (the divergence goes through
  `jacfwd`). The old `assert domain.dim == 1` is now the generic dimension
  `ValueError`.
- All the terms of the `AbstractConservativePDE` (2026-10-17):
  `conservative_operator` builds `div F - div(A grad W) + R - f` from those
  that are not `None` (so an elliptic `F = None` law works too). `A` takes
  the shapes `TPFADiffusionFlux` reads, by `ndim`: scalar, `(dim,)` diagonal,
  `(dim, dim)` tensor, `(n_vars, dim, dim)` uncoupled components; coupled
  diffusion between variables is refused, as in FV. `construct_rhs` is a
  function of `x` (FV calls it so); arithmetic promotes it to `(t, x)`, and
  `f_rhs` stays for a source that depends on `t`. With only a flux the sum is
  that one term: the 1D comparisons above are unchanged. Checked: heat
  solutions for each shape of `A`, and `ViscousBurgers1DResidual` reproduced
  to 1e-10 (sign of the diffusion).
- Shock fitting accepts a reaction and a source (bounded, they leave RH
  unchanged) and refuses a diffusion with a clear error: no shock to fit.
- A `construct_*` written `lambda scheme, x` only serves FV states. To serve
  PINNs too, write it by composition (`g << u`) or ParamFunction algebra, as
  `EulerPDE.flux` and `RadialEulerPDE.construct_R` do.
- Shock fitting stays 1D (its cells are cut along `x`) and says so at
  construction. Its RH residual uses the flux through the line, `F e_x`.
- `EulerPDE` (`conservative_pde/euler.py`) plugs in as is since its flux is
  composed with the state (2026-10-17); before, it only accepted FV states.
- The residual types its components with `nets[0]._like`, which keeps the
  network's type and size: one class covers scalar laws and systems.
- Merging lines: the gates `H(s_{i+1} - s_i)` are 0 or 1, so the RH residual
  mixes the precomputed fluxes instead of taking the flux of the mixed state.
  Same values and gradients (the gates have zero derivative).
- The gates only look at the neighbouring lines. The cells are exact for any
  K (sorted lines), but the RH residual is right only while each line has
  crossed at most its two neighbours: with `s_2 < s_3 < s_1`, line 1 still
  takes `N_2` on its right instead of `N_3`. Nothing can raise: crossings
  happen during training, under `jit`, and depend on the parameters.
- Component order: PDE (`n_vars`), RH for each line (`n_vars` each), then
  attraction for each attracted line (`n_vars` each). For a system the
  attraction weight is `|d_x W|` componentwise.
- Moved from the four NDNN examples (Riemann, concave flux, shock formation,
  dam break). Checked against the example-local classes, same networks,
  4000 random points: bitwise for Burgers with two crossing lines and
  attraction; 4e-15 for shallow water, whose library flux writes
  `q (q / h)` rather than `q^2 / h`. Riemann and concave flux retrained to
  the losses and errors recorded in their README.
- `ConservationLawND(bc="strong")` adds no boundary residual (the space
  imposes it), as `ViscousBurgers`. The dam break's classical PINN used to
  keep a weak Dirichlet residual on top of its exact one (≈ 0, weight 1);
  dropping it changes nothing measurable.

## Unsteady incompressible Navier-Stokes (`navier_stokes.py`, 2026-11-29)

- Written for the 3D PINN plan (Ethier-Steinman cube, then an idealised
  aneurysm with sparse velocity data): the stationary residuals of
  `elliptic_pde/navier_stokes_stationary.py` plus `d_t u`, with the same
  layouts (`_extract_u_p` and `_resolve_scalar_param` are imported from there,
  so the three layouts cannot drift apart).
- Boundary and initial residuals read the velocity only (`d` components).
  `DirichletResidual` / `ProjectionResidual` on the whole output would also
  impose `p`, which is extra data the problem does not have (and the
  Ethier-Steinman pressure is only defined up to a constant). The 2D example
  `navier_stokes_2d.py` imposes the full vector at `t = 0`; it is not changed.
- `HypercubeND` has a single boundary label (`"boundary"`, the 2d faces), so
  the cube model has three residuals. Per-face labels come from
  `set_boundaries_dict` when a face needs its own data or weight.
- `ethier_steinman_solution` lives here (like `euler_exact_riemann` in the
  Euler weak form) so the test and the example share it. Checked twice:
  against NSFnets eq. (11) (Jin et al. 2021, which uses `a = d = 1`), and by
  autodiff: momentum and continuity residuals below 3e-15 at random points,
  through the model's own residual (`test_navier_stokes_unsteady.py`).
