# physical_models/classical_weakform: design notes

Docstrings say what a weak form computes; this file says why it is written that way.

## Built-in constant coefficients (`_constant_coefficients.py`, 2026-10-04)
- A coefficient a form builds itself (Laplace's `A = I`, `b = 0`, `c = 0`,
  the vector Laplacian's `nu I`, the diagonal diffusivities, the default
  `f = 0` of the nonlinear form, the magnetostatic `b`, `c`, `f`) comes from
  a cached factory, one function object per argument. As fresh lambdas they
  were new objects in the form's `aux_data` at every construction: two forms
  built alike had different treedefs, so a rebuilt scheme recompiled its whole
  assembly. Measured on an 8x8 Q2 Laplacian: 3 rebuilds = 3 compilations of
  0.07 s; now 1 compilation, then 0.001 s per call; residual bit-identical.
- What the user passes is kept as given: a lambda rebuilt by the user at every
  construction still gives a new treedef (define it once in the script).
- Not done: `MagnetoStaticWeakForm.A` and `.M` close over the magnet domain;
  they need a value-equal domain first.

## Stokes (`stokes_weak_form.py`)

- The first genuinely indefinite system in the codebase. The matrix
  `[[A, B^T], [B, 0]]` (`B = -div`) is symmetric with eigenvalues of both
  signs, so conjugate gradient does not apply: that is why
  `EllipticSaddleScheme` exists.
- The continuity equation is written `-(div u, q) = 0`; the sign is not
  cosmetic. With `+(div u, q)` (the form until 2026-09-24) the solution is
  the same but the matrix is `[[A, B^T], [-B, 0]]`, not symmetric (6 %
  relative asymmetry measured on a 3x3 Taylor-Hood grid, 7e-18 after the
  flip), and MINRES (the short recurrence meant for a symmetric saddle point)
  does not apply. The Schur complement is `S = -B A^-1 B^T`, negative definite
  and spectrally equivalent to `-M_p / nu`: the block preconditioners of
  `linear_approximation/solvers/schur` are written for it.
- The pressure has no equation of its own: it is the multiplier enforcing
  `div u = 0`. The choice of the two spaces is therefore a stability
  question: the pair must satisfy an inf-sup (LBB) condition, and a pair that
  fails it produces pressure modes the velocity cannot see (it does not
  merely converge slowly). Taylor-Hood (velocity one degree above pressure,
  same mesh) is the classical pair that satisfies it.
- Multi-space convention: one argument per approximation space, each keeping
  the type its space declared. The velocity is a `"field"` (as many
  components as dimensions, so it has a divergence), the pressure a
  `"scalar"`; `div u` is the operator `ParamFieldFunction` provides, not a sum
  of diagonal derivatives reassembled by hand. Nothing to slice, nothing to
  rebuild. The continuity row has no right-hand side (`div u = 0` is
  homogeneous).
- `viscosity = dynamic()`: two problems of one batch (a continuation in Re, a
  vmap over viscosities) differ by it. Left a Python float it sat in the
  `aux_data`, and every value recompiled the whole solve (measured ~5 s per
  Reynolds number on the 32x32 cavity, against 0.5 s reusing the executable).
- `VectorLaplacianWeakForm` is the velocity block alone: what a multigrid on
  the velocity space is built on when the saddle point is preconditioned
  block by block (its levels' structure; the operator itself is read off the
  Stokes system's own element matrices). Its `A` is the diffusion tensor the
  DG interior-penalty flux reads (`SIPGFlux` takes `fields["A"]`), as
  `LaplacianWeakForm` has it.
- `StokesWeakFormSingleSpace` is a separate class rather than a branch: with
  a single space the form receives one argument and splits it into
  `(u_x, ..., p)` itself; no signature can be both. That space is a `"vec"`:
  a `"field"` is one physical vector whose components are tied geometrically
  (velocity, magnetic field), which gives `divergence` and `curl` a meaning.
  A space carrying velocity and pressure holds several unknowns that share a
  discretization (like the conserved variables of Euler in DG), so it offers
  no divergence; it is taken by hand on the velocity components. Mostly
  useful in DG (one broken space of equal order per variable is the normal
  setting). In CG-FEM a single space forces equal order for velocity and
  pressure, which fails the inf-sup condition (Q1/Q1 row of the Stokes
  example).

- `StokesWeakForm(vector_element=True)` (2026-11-18): the velocity is a
  vector element (the spline H(div) member, one coefficient per vector shape
  function, `dofsl` width 1), so its equation has ONE row: the momentum rows
  summed, `nu grad u : grad v - p div v - f . v`. With the per-component rows
  the assembly slices the output to the space's width and keeps the first
  component only, silently (fem NOTES, "Componentwise forms on a vector
  element"). A flag rather than a subclass: the terms are the same, only
  their grouping differs.

- `VectorLaplacianWeakForm(vector_element=True)` (2026-11-18): the same flag
  on the velocity block alone (the level of a velocity multigrid on the
  H(div) container, `SplineDeRham.container("hdiv", form, sigma=)`), for the
  same reason: one row on a vector element.

## Navier-Stokes (`navier_stokes_weak_form.py`)

- The Stokes form plus the convection, in the same symmetric convention
  (continuity written `-(div u, q)`, see `StokesWeakForm`).
- The convection is written as the PINN model writes it (`NavierStokesND`):
  component by component, `(u . grad) u_i = u_i.advection("x", u)`.
  Nonlinear in `u`, so the Galerkin solve is a Newton, whose Jacobian (the
  Oseen operator `(w . grad) du + (du . grad) w` plus Stokes) autodiff
  derives from this one line; no linearisation is written by hand.
- Not skew-symmetrised: `((u.grad) u, v)` is consistent and, with a pair
  that is discretely divergence-free enough (Taylor-Hood), what the reference
  benchmarks (Ghia, Schäfer-Turek) are computed with. The form is no longer
  symmetric, so the Krylov method is FGMRES (or BiCGStab), MINRES does not
  apply.
- `PressureConvectionDiffusionWeakForm`: the convection-diffusion operator of
  Navier-Stokes moved onto the pressure space at a frozen velocity `w`, the
  `F_p` of the PCD approximation of the Schur complement (Kay, Loghin &
  Wathen 2002; Elman, Silvester & Wathen, ch. 9),
  `S^-1 ~ -M_p^-1 F_p A_p^-1`, which reduces to the Stokes one,
  `-nu M_p^-1`, when `w = 0`. `w` is read off the velocity space at the
  linearisation point through `known_field`, so the operator follows the
  Newton iterate.
- With `w = 0` and `delta` small it is the (regularised) pressure Laplacian
  `A_p` itself, scaled by `nu`: one class for both halves. `delta` makes the
  pure-Neumann pressure Laplacian of an enclosed flow invertible (its kernel
  is the constants, which the saddle point leaves undetermined anyway).
- `viscosity = dynamic()` as in `StokesWeakForm`: it changes with Re. `delta` too
  (2026-11-24): it is `1 / (a_ii dt)` in the PCD of an implicit stage, a traced
  value there.

## Mass (`mass_weak_form.py`)

- `MassWeakForm` is the block a saddle-point preconditioner approximates the
  Schur complement by (`S ~ -M_p / nu` on Stokes) and the `M` of a time step.
  A scalar space contracts its values, a vector or field space its
  components; the product covers both.
- 2026-11-14: on a vector element (spline H(curl) / H(div), RT, Nedelec) the
  product was NOT contracted: the assembly kept its first component only (a
  zero mass block for the second component). The fast assembly now sums the
  components of a componentwise form on a vector element (galerkin/fem notes,
  "Componentwise forms on a vector element").

## Linear elasticity (`linear_elasticity_weak_form.py`)

- The displacement is a vector in `H^1`, so the space is a Lagrange basis
  with one scalar component per direction (the velocity space of Stokes), not
  an `H(div)` or `H(curl)` element: there is no divergence or curl to conform
  to, only the symmetric gradient `eps(u) = (grad u + grad u^T) / 2`.
- One equation per component, the convention of a `"field"` Lagrange space
  (see `StokesWeakForm`): the scheme differentiates the `k`-th equation with
  respect to the coefficients of the `k`-th test component, so equation `k`
  must be the form tested against `phi e_k` alone. With `sigma` symmetric,
  `sigma(u) : eps(phi e_k) = sigma(u) : grad(phi e_k) = (sigma(u) grad phi)_k`.
  The tensor structure lives in the `ParamFunction` operators (`jacobian`,
  `T`, `trace`, `@`); the assembly only sees one scalar per equation.
- `strain` and `stress` are exposed so that post-processing writes
  `sigma(u_h)` with the same expression as the form: the operator is applied
  to the expansion as a `ParamFunction`, never to sampled values.
- `lame_parameters(plane_stress=True)`: in 2D the out-of-plane stress
  vanishes (thin plate) instead of the out-of-plane strain (long cylinder).
  Plane stress keeps `mu` and replaces `lambda` by
  `2 mu lambda / (lambda + 2 mu)`, which lets the same 2D weak form solve
  either problem.

## Magnetostatics (`magneto_static_weak_form.py`)

- The magnetization jump `[[M]].n` drives the interface source term. It is
  exposed as `self.M` so that `get_fields()` hands it to
  `MagnetoStaticSIPGFlux` as `fieldsL["M"]` / `fieldsR["M"]`.
- `ScimbaPytree` handles serialization: no `tree_flatten`/`tree_unflatten`
  override.

## Helmholtz (`helmholtz_weak_form.py`)

- The source default `_zero_complex_source` is module-level, not a lambda,
  so `HelmholtzWeakForm` instances stay picklable and equal: a fresh lambda
  per instance is a different `aux_data`, so two schemes built identically
  would no longer share the solve's executable. For the same reason a user
  source `f` must be a module-level function or a pytree (a `ScimbaPytree`
  whose parameters are leaves, for a batched source), not a lambda made per
  call: the source is part of the scheme's compile key.
- `complex_product` works in vector algebra (`re u + im (u.roll(1) * (-1, 1))`
  from `(re + i im)(u_re + i u_im) = (re u_re - im u_im) + i (re u_im + im u_re)`):
  one evaluation of `u`, no component split.
- Vector algebra in the whole form: one jacobian per field instead of a
  gradient per component (`u.components()` evaluates the whole vector once
  per component and derives it four times). Measured on the shifted operator
  at 158 x 158 Q1: same blocks to `9e-16`, element assembly 39 -> 20 ms, its
  compilation 1.0 -> 0.76 s.
- Boundary terms belong to a condition (`Sommerfeld` for the absorbing
  case); on a DG mesh the interior faces are `HelmholtzSIPGFlux`.
- `κ` and `κ_im` may be functions `x -> float` for a heterogeneous medium
  (`κ(x) = k(x)^2`). A non-zero `κ_im` is the complex shifted operator
  `-Δ - (k^2 + i ε)` of the shifted-Laplacian preconditioner
  (`linear_approximation/solvers/helmholtz.shifted_laplacian_solver`):
  `κ_im = ε`, with `ε = 2 k` the additive `O(k)` shift measured to converge
  where the classical `β k^2` stalls.

### PML (`PerfectlyMatchedLayer`, Bérenger 1994)
- Outside the box `[x_min, x_max] x [y_min, y_max]` each coordinate is
  continued to complex values, `d x~_j / d x_j = s_j = 1 + i σ_j / k0`.
  `σ_max = -(degree + 1) ln(R0) / (2 δ)` is chosen so that a wave crossing
  the layer twice (to a Dirichlet outer boundary and back) is damped to
  `R0`. Dividing by `k0` makes the damping independent of the frequency.
- The equation in the stretched coordinates, times `J = s_1 s_2`, is
  `div(Λ ∇u) + k^2 J u = J f` with `Λ = diag(s_2 / s_1, s_1 / s_2)`; in the
  box `s_j = 1`, `Λ = I`, `J = 1`.
- `k0` is a leaf (`jnp`): the damping depends on the frequency, and a batch
  of frequencies (one solve `vmap`-ed over them) needs one structure for all.
  The geometry (`box`, `thickness`, profile) is static.
- With a PML, `Λ` is exposed as the fields `diffusion`/`diffusion_im` read by
  `HelmholtzSIPGFlux`; `κ`, `κ_im` and `f` stay the physical ones, the layer
  multiplies them by `J` itself. Without a PML the form is unchanged.
- `_PMLField` is a pytree, not a bound method: a bound method compares its
  instance by identity (two schemes built alike would not share their
  executable), and it would hide the layer's `k0` leaf from the pytree.

## Generic conservative weak form (`conservative_weak_form.py`, 2026-10-17)

- `ConservativeWeakForm(pde)` is the volume weak form of any
  `AbstractConservativePDE`: `-F(u) : grad v + (A grad u) : grad v + R(u) . v`
  and `f . v`, with the terms that are not `None`, in any dimension.
  `ConservationLawWeakForm1D`, `EulerWeakForm1D`, `ShallowWaterWeakForm1D` and
  `ShallowWater2DWeakForm` are now thin wrappers on it (same names and
  signatures); each used to write `-F(u) . grad v` for its own flux. The
  physics is the PDE's: `ConservationLawPDE(flux_fn)`, `EulerPDE`,
  `ShallowWaterPDE` (`conservative_pde/`), shared with FV and the PINNs.
- `grad v` is `v.jacobian("x", rev=True)`. The old forms took
  `v_i.gradient("x")` per component, i.e. `jax.grad`: reverse mode keeps the
  shallow-water forms bitwise identical, forward mode (`jacfwd`, fewer passes
  in 1D) did not (1e-16 relative) and was not faster. Measured on the DG
  examples (second call): Sod 4.25-4.33 s against 4.19 s, transport
  2.70-2.85 s against 2.65 s (2.65-4.26 s with the limiter, both versions):
  within run-to-run noise.
- Checked against the old classes, same states and test functions, 2000
  points: Burgers and shallow water (1D, 2D, flat and with bathymetry)
  bitwise identical; Euler 2.2e-16, because `EulerPDE`'s flux
  (`euler_flux_tensor`, shared with FV) orders the arithmetic differently from
  the old form's own formula. Full solves: transport bitwise, Sod 5.9e-12
  after 1280 steps, 1D shallow water with bathymetry 3.9e-15 after 200 steps
  (XLA orders the same operations differently inside the full solve).
- Only `conservative_pde` is a public attribute, and it is not callable, so
  `get_fields()` registers nothing (the trap described under shallow water).

## Euler (`euler_weak_form.py`)

- `EulerWeakForm1D` follows the conservative pattern of
  `ConservationLawWeakForm1D` (integrate by parts once, pair with a face-term
  numerical flux), generalized from a scalar law to the 3-component Euler
  system through `.components()`/`.cat()`. `ShallowWaterWeakForm1D` applies
  the same generalization to a 2-component system.
- Numerical fluxes are written once. `make_euler_flux_fns` builds the plain
  `(flux_fn, wave_speed_fn)` pair taken by the DG `LocalLaxFriedrichsFlux`
  (Rusanov) and `ArtificialViscosity`. The multi-wave solvers (HLL, HLLC,
  Roe) are the finite-volume ones of
  `linear_approximation/finite_volume/hyperbolic/euler`, written once in any
  dimension on the state layout of `EulerPDE`; DG uses them through
  `HyperbolicFluxDG`.
- `EulerPDE` moved to `conservative_pde/euler.py` (2026-10-17); its notes
  are there. The array helpers it uses (`euler_flux_tensor`, ...) stay here.
- No exponent under `vmap` (CLAUDE.md): the pressure is written
  `(gamma-1)(E - 1/2 mom*u)` with `mom*u = mom^2/rho`, never `u**2`;
  `euler_primitives` is written without `**` for the same reason.
- `wave_speed_fn` returns a value of the shape of `w`, broadcast across every
  output component. `LocalLaxFriedrichsFlux` only needs a value that
  broadcasts against the state jump, but
  `ArtificialViscosity.cell_viscosities` reduces with `jnp.max(..., axis=-1)`
  over the output axis, so a bare per-point scalar would collapse the wrong
  axis on a whole cell batch `(n_cells, out_dim)` (see that method's
  docstring on the `wave_speed` contract).
- `euler_exact_riemann` uses `numpy` and a scalar Newton: it is a reference,
  not something a scheme evaluates.

## Shallow water (`shallow_water_weak_form.py`)

- Sign convention as in `AdvectionReactionWeakForm`: for
  `u_t + f(u)_x = S(u)`, `bilinear_form(u, v) = -f(u) v' - S(u) v`. The
  bathymetry source lives in `bilinear_form`, not `linear_form`: it depends on
  the trial function `h` itself.
- No shallow-water-specific flux class. `make_shallow_water_flux_fns` (1D)
  and `make_shallow_water_flux_fns_2d` (2D) build plain `(flux_fn,
  wave_speed_fn)` pairs for `LocalLaxFriedrichsFlux` (Rusanov), which
  switches to its ND branch whenever `flux_fn` takes `(u, n)` instead of
  `(u,)` (see that class' docstring for why the Rusanov formula needs no
  direction-specific plumbing). The 2D wave-speed bound is isotropic. Same
  pattern as `make_advection_flux_fns` for the advection flux (linear, so
  direction-exact on an axis-aligned mesh) of the `transport_2d` dataset of
  `benchmarks/benchmarks_jax/dg_hyperbolic`.
- `ShallowWater2DWeakForm` generalizes `ShallowWaterWeakForm1D` to a 2D flux
  divergence through `grad_v[0]`/`grad_v[1]`.
- `bathymetry` is any callable `Z(x, *args) -> Z(x)`, e.g. the same
  `Z(x, z_max, sigma)` a PINN residual in
  `physical_models/temporal_pde/shallow_water` would use; only `Z` is
  supplied, its `x`-derivative is taken by ParamFunction autodiff
  (`bathymetry_gradient`, now in `conservative_pde/shallow_water.py`, the
  source being `ShallowWaterPDE.construct_R`). `bathymetry=None` is a flat
  bottom.
- `args` carries what `bathymetry` needs beyond `x` (e.g. a bump's
  `(z_max, sigma)`): the DG side has no per-instance `mu` channel like the
  PINN residuals get through `model_type="x_mu"`. Pass it as an array (or a
  tuple of arrays), not baked into a closure over `bathymetry`: a scheme is
  rebuilt with a fresh weak form on every draw of a parametric study (e.g.
  varying bump), and a `jnp.ndarray` leaf in `args` is a pytree child (same
  treedef across draws, one `jax.jit` compile). A closure over the bump's
  values is a plain callable in `aux_data`, compared by identity: every draw
  would recompile (CLAUDE.md "static by default" pitfall).
  `bathymetry_gradient` builds its bridging closure fresh on every call and
  never stores it, so it costs nothing for jit-cache sharing. The bathymetry
  and `args` now sit in the nested `ShallowWaterPDE`, still pytree leaves.
- Trap: both are stored as `self._bathymetry`/`self._args` (leading
  underscore). `AbstractFieldModel.get_fields()` registers every
  plain-callable instance attribute as a field, evaluated by the DG scheme at
  every face whether or not `bilinear_form` reads `get_fields()`; it skips
  `_`-prefixed names. Without the underscore, a 3-argument
  `bathymetry(x, z_max, sigma)` is silently rewrapped and called as
  `fn(x, u_val)`, raising `TypeError: missing 1 required positional argument`
  from deep inside the DG face-flux assembly.

## Scalar conservation laws (`conservation_law_fluxes.py`, `conservation_law_weak_form.py`)

- The fluxes are written in plain elementwise arithmetic (`+`, `-`, `*`, `/`,
  never `x**p`, see CLAUDE.md), which behaves identically on a bare
  `jnp.ndarray` and on a `ParamScalarFunction`. So the same callable serves
  two roles with no duplication: the raw-array `flux_fn`/`dflux_fn` a
  numerical flux like `LocalLaxFriedrichsFlux` needs at the faces, and the
  ParamFunction-algebra `flux_fn` of `ConservationLawWeakForm1D`'s volume
  term (e.g. `LocalLaxFriedrichsFlux(flux_fn, dflux_fn)` with the same
  `flux_fn`). Burgers is `0.5 * (u * u)`, never `u ** 2`.
- The fluxes are kept apart from `ConservationLawWeakForm1D` (generic,
  parameterized by the `flux_fn` it is given), as `euler_weak_form` keeps
  `make_euler_flux_fns` next to but distinct from `EulerWeakForm1D`: the weak
  form is generic DG infrastructure, the fluxes are the concrete physics that
  plug into it.
- `ConservationLawWeakForm1D` is the volume side of any conservative
  (integrated-by-parts-once) 1D scalar law; the numerical flux supplies the
  `[f_hat v]` face term left by the integration by parts.
  `AdvectionReactionWeakForm` is the non-conservative counterpart (a linear
  `speed` folded into the volume term); `EulerWeakForm1D` generalizes the
  conservative pattern to a multi-component system.
- It is shared unmodified by the `burgers` dataset of
  `benchmarks/benchmarks_jax/dg_hyperbolic` (`flux_fn = lambda u: 0.5 * (u * u)`)
  and `examples_jax/dg/time_dependent/1d_transport_equation.py`
  (`flux_fn = lambda u: a * u`): the two differ only in `flux_fn`.
- `dim` is kept for `AbstractFieldModel`'s bookkeeping; the volume term
  always integrates by parts along the single spatial axis.
- The flux is held by the wrapped `ConservationLawPDE` (as `_flux`, leading
  underscore for the same `get_fields()` reason as
  `AdvectionReactionWeakForm._reaction`). It is now composed with the state
  (`flux << u`) instead of applied to it in ParamFunction algebra: same
  values, bitwise, for an elementwise flux.
- `make_linear_advection_flux_fns`: with a constant `dflux_fn` the Rusanov
  dissipation collapses to the exact upwind flux (not an approximation of
  it). It is a 1-argument, 1D-only pair on purpose:
  `make_advection_flux_fns`'s 2-argument `flux_fn(u, n)` is built for the ND
  face term paired with `AdvectionReactionWeakForm`'s non-conservative volume
  term, so it cannot double as `ConservationLawWeakForm1D`'s `flux_fn`, which
  is always called `flux_fn(u)` (no normal, no face).

## Diagonal reaction-diffusion (`diagonal_reaction_diffusion_weak_form.py`)

- For a system where each component diffuses at its own rate,
  `diag(D_1, ..., D_n)`; one tensor shared by every component is
  `EllipticWeakForm`. Pairs with `DiagonalSIPGFlux`, which reads the
  per-component diffusivity from the `D` field as `EllipticWeakForm`'s `A`
  pairs with `SIPGFlux`.
- No advection, no `linear_form` (a linear source belongs in
  `EllipticWeakForm`): what distinguishes reaction-diffusion systems is the
  reaction, the one piece left to a subclass. `reaction` returns the
  per-component terms already tested against `v`; it may mix components and
  depend nonlinearly on the trial functions, since the DG/FEM Galerkin solve
  is already a Newton solve (CLAUDE.md post-processing note).

## Advection-reaction (`advection_reaction_weak_form.py`)

- `AdvectionReactionWeakForm` rearranges `u_t + div(speed u) = reaction(u)`
  so that every term but the time derivative sits on the weak form's side.
  The flux term is integrated by parts once as in a plain linear transport
  equation (`examples_jax/dg/solve/time_dependent/1d_transport_equation.py`
  for the scalar-`speed` 1D case, `.../2d_transport_equation.py` for a
  constant-vector `speed` in 2D). The reaction term takes a flipped sign: it
  depends on the trial function itself (not on x/t alone), so it cannot live
  in `linear_form`, exactly as
  `examples_jax/dg/solve/time_dependent/2d_gray_scott_reaction_diffusion.py`
  does for its own nonlinear reaction.
- `speed` is a constant, a scalar (1D) or a `(dim,)` vector (ND):
  `v.gradient("x").dot(speed)` collapses to `speed * v.gradient("x")[0]` when
  `speed` is a Python float (it broadcasts against the length-1 gradient),
  and to a dot product against the full ND gradient otherwise. One formula,
  no branch on `dim`.
- `reaction` is any callable of the trial function `u` (a
  `ParamScalarFunction`) plus the extra `args` frozen at construction,
  composed in ParamFunction algebra. Same calling convention as
  `temporal_pde.advection.SteadyAdvectionReactionResidualND`, the PINN
  counterpart. `reaction=None` is pure advection.
- `self._reaction` has a leading underscore: `AbstractFieldModel.get_fields()`
  registers every plain-callable instance attribute as a field (evaluated by
  the DG scheme at every face, whether or not `bilinear_form` reads
  `get_fields()`) and skips `_`-prefixed names. `reaction` is a private
  detail used only here. Same trap as the bathymetry of the shallow water
  forms.

### `make_advection_flux_fns`
- Passing the 2-argument `flux_fn(u, n)` to `LocalLaxFriedrichsFlux`
  switches it to its ND branch (see that class' docstring for why the
  Rusanov formula needs no direction-specific plumbing), so no
  advection-specific flux class is needed. Same pattern as
  `make_shallow_water_flux_fns_2d` for the (nonlinear, so isotropic-bound
  only) shallow water flux.
- On an axis-aligned Cartesian mesh every face normal is a unit vector along
  one axis, so `velocity . n = velocity[axis]` exactly. The isotropic bound
  `max_i |velocity_i|` then equals the true `|velocity . n|` on every face
  whenever all components of `velocity` share the same magnitude (e.g. a
  diagonal velocity `(a, a)`): the Rusanov flux collapses to the exact
  upwind flux, as in the constant-scalar-speed 1D case
  (`examples_jax/dg/time_dependent/1d_transport_equation.py`). For an
  anisotropic velocity the bound is tight only along the max-magnitude axis;
  on the other faces it adds more dissipation than exact upwind (still
  consistent and stable).

## Diffusion-advection-reaction (`diffusion_advection_reaction_weak_form.py`)

- `EllipticWeakForm` writes `grad_v.dot(fields["A"] @ grad_u)` in that order:
  `grad_v` is a `ParamFieldFunction` (has `.dot()`), while
  `fields["A"] @ grad_u` returns a `ParamVecFunction` (no `.dot`).

## Gray-Scott (`gray_scott_weak_form.py`)

- DG/FEM counterpart of `temporal_pde.gray_scott.GrayScottND` (the PINN
  residual for the same system): one file per framework, same physics, the
  same split as `euler_weak_form.py`/`temporal_pde/euler.py` and
  `shallow_water_weak_form.py`/`temporal_pde/shallow_water.py`.
- Rearranging, `d_t u_1 - D_u Δu_1 = -c_1 u_1 u_2^2 + b_1 (1 - u_1)` puts
  every term but the time derivative on the weak form's side, including the
  reaction, since it depends on the trial functions themselves and not on
  `x`/`t` alone. The diffusion (`D_u != D_v`, a per-component rate) is
  `DiagonalReactionDiffusionWeakForm`'s; only the reaction is specific.
- `c1`, `c2` are `1` in the textbook system; they are exposed because some
  references (e.g. the PINN/FD test case this pairs with) scale the reaction
  differently.
- `u1 * u2 * u2`, never `u2**2` under vmap (CLAUDE.md: exponent gives NaN
  through `0**0`).
- `gray_scott_fd_reference` is the independent periodic finite-difference
  RK4 solution (Laplacian by `jnp.roll`) used to validate both the DG and the
  FEM example: no analytical solution exists for this system. It lives here,
  with the same physics (`D_u`, `D_v`, `b1`, `b2`, `c1`, `c2`) as
  `GrayScottWeakForm`, so that a DG/FEM run and the reference agree on the
  constants by construction instead of two copies kept in sync (CLAUDE.md,
  "garder les valeurs inchangées"). RK4 is explicit, so `dt_fd` is much
  smaller than an implicit DG/FEM step of the same (stiff) system.
- `gray_scott_fd_grid` returns the 1-D coordinates (for plotting) and the
  flattened 2-D points, to evaluate a DG/FEM solution (or the initial
  condition `u0v0`) at the same points as the reference.

## Nonlinear diffusion-advection-reaction (`nl_diffusion_advection_reaction_weak_form.py`)

- `A : (x, u_val) -> (dim, dim)`, `b : (x, u_val) -> (dim,)`,
  `c : (x, u_val) -> scalar`, `f : x -> scalar`. Each coefficient receives
  the array value of `u` (typically shape `(out_dim,)` in DG), not the
  ParamFunction, e.g. `A = lambda x, u_val: (1.0 + u_val[0]**2) * jnp.eye(dim)`.
  `None` for `A`, `b` or `c` omits the term.
- `get_fields()` detects the 2-argument signature of `A`, `b`, `c` (through
  `inspect.signature`) and wraps them as state-dependent fields
  `fn(pytree, x, u_val)`, so the DG flux evaluates `A(x_face, u_face)` with
  no duplication. The 1-argument `f` becomes a static field
  `fn(pytree, x, u_val=None)`.

## H(div) and H(curl) (`hdiv_weak_form.py`, `hcurl_weak_form.py`)

- `HdivWeakForm` is the natural problem of the space Raviart-Thomas
  discretises: coercive on H(div), so a single space suffices and the system
  stays symmetric positive definite, unlike the mixed Darcy formulation,
  whose saddle point would need MINRES or Uzawa rather than CG. That makes it
  the first test of an H(div) discretisation: it exercises the conformity
  (`div u` must be square-integrable, which is what the shared face DOF buys)
  without a second space.
- Both terms are written on the `ParamFunction` the scheme hands over, which
  requires the trial and test slots to be `ParamFieldFunction`
  (`divergence` lives there, not on `ParamVecFunction`): that is what a
  `"field"` basis guarantees.
- `get_fields` wraps a vector-valued source as a `ParamFieldFunction`, so
  `v.dot(f)` exists; wrapped as a scalar, as it once was, it would not.
- `HcurlWeakForm` is the quarter turn of `HdivWeakForm`, as Nédélec is of
  Raviart-Thomas, and the natural problem of the space: coercive on H(curl).
  It is the time-harmonic Maxwell operator away from resonance (the `+ (u, v)`
  term standing in for a mass term of the right sign), which is why edge
  elements exist.
- The mass term makes it well posed. `(curl u, curl v)` alone has all
  gradients in its kernel (`curl grad p = 0`), so the matrix would be
  singular by a dimension equal to the number of interior nodes; `(u, v)`
  removes that kernel exactly.
- The only place 2D and 3D read differently is the curl product: in 2D the
  curl is a scalar (a product), in 3D a vector (a dot). `curl` already
  returns the right type, so the branch is on how to multiply, not on how to
  differentiate.

## Laplacian (`laplacian_weak_form.py`)

- `LaplacianWeakForm.bilinear_form` is overridden to compute `∫ ∇u·∇v`
  directly, avoiding the `A = I` matmul, the `b = 0` advection term and the
  `c = 0` reaction term that `EllipticWeakForm` would trace into the XLA
  graph.

## Time-harmonic Maxwell (`maxwell_weak_form.py`)
- Transverse electric 2D, `exp(-i omega t)`, the formulation of Fure,
  Pernet, Sirdey and Tordeux (2020): total field, `n x E = 0` on a perfect
  conductor (a homogeneous tangential Dirichlet, all a Nedelec space imposes),
  the impedance `i k0 Y n x (E x n) - n x curl E = h` outside. Real and
  imaginary parts are two fields of ONE Nedelec space (`n_fields=2`), the
  bilinear (complex-symmetric) convention of `HelmholtzWeakForm`.
- `Y = -sqrt(eps/mu)`: checked on an outgoing plane wave at normal incidence,
  which satisfies the condition with `h = 0` for this sign only. `h` of an
  incident field makes it cross the boundary, so that the scattered field
  alone is absorbed (first order: reflections at grazing incidence).
- The tangential product is `E.w - (E.n)(w.n)`: no tangent to orient.
- `shift`: `k0^2 -> k0^2 (1 + i shift)`, the operator a shifted-Laplacian
  preconditioner inverts.
- Validated: plane wave in the unit square (exact solution, rate k+1 in L2
  for Nedelec_k, k = 0, 1); the PEC disk against the Mie series with its
  exact data (k0 = pi, Nedelec_1: 2.0e-2, 7.2e-3, 2.4e-3 at h = 0.4, 0.2,
  0.1; rate about 1.5, pre-asymptotic or the curved boundary, to check).

## `NLEllipticWeakForm`: `A=None` is no diffusion, `x` read by name (2026-10-31)
- User decision: a coefficient left `None` is an absent term in every weak
  form. `NLEllipticWeakForm` made `A=None` the Laplacian while
  `EllipticWeakForm` made it no diffusion, so the same call meant two
  problems. A Laplacian now passes `A=state_identity_matrix(dim)`
  (`_constant_coefficients.py`, one function per `dim`, so two forms built
  alike keep one treedef). Only `tests/test_jax/rom/test_reduced_models.py`
  relied on the old default (updated); no example or sibling repository did.
- The composed coefficients read the point as `args[-1]`, the last symbol of
  the trial function: `mu` for `"x_mu"`. They read `args[u.argnums["x"]]`.
- The PINN residuals followed (2026-11-01, user decision):
  `GeneralEllipticResidual`, `AnisotropicHeatResidual` and `RobinResidual`
  take `A=None` as no diffusion (no `-div(A grad u)` term; no flux term in the
  Robin residual, which then reduces to `beta u`). Every caller that relied on
  the identity passes `A=np.eye(dim)`; the scimba tests and examples were
  updated, the sibling repositories are listed in the commit message.
- Test: `tests/test_jax/physical_models/test_nl_elliptic_weak_form.py`.

## `HodgeWeakForm`: one form for the four de Rham members (2026-11-14)
- `alpha (d u, d v) + tau (u, v)`, `d` = grad / curl / div / none by `kind`
  (`"h1"`, `"hcurl"`, `"hdiv"`, `"l2"`). Written for the spline de Rham
  sequence (plan P4): the Hodge-Laplacians with a mass coefficient (an
  implicit step `1 / dt`), the weighted masses (`alpha=None`) and the
  axisymmetric measure (`axisymmetric_weight(1)`: `R dR dZ`).
- A coefficient is a number (static: part of the compiled program, `1.0`
  multiplies nothing so `tau=1` traces the same graph as `HcurlWeakForm`'s
  mass term), a callable `x -> (1,)` or a `ParametricField` (leaves: a batch
  of coefficients is one `vmap`, new values compile nothing, checked in
  `tests/test_jax/linear_approximation/test_spline_hodge.py`).
- `HcurlWeakForm` / `HdivWeakForm` are left as they are (the `tau = 1` case,
  used by many tests); the solvers benchmark keeps them at `tau = 1` so the
  older rows stay comparable.
- `axisymmetric_weight` is cached per `(power, axis)` (one function object,
  one treedef, see `_constant_coefficients.py`).

## Energy forms and hyperelasticity (`energy_weak_form.py`, `hyperelasticity_weak_form.py`, 2026-11-21)
- `EnergyWeakForm(dim, psi)` is the first variation of `int psi(x, u, grad u)`:
  equation `k` is `dpsi/du_k v_k + (dpsi/dG grad v_k)_k`, the two derivatives
  of the density by `scimba.grad` at the quadrature point, wrapped as
  `ParamFieldFunction` / `ParamMatrixFunction` (the idiom of
  `NLEllipticWeakForm`). The tangent comes from the scheme's own
  linearisation: it is the Hessian of the functional, symmetric.
- Why an energy form and not a Piola-stress form only: the FEniCS tutorial
  case (example `solve_2d_hyperelasticity_neo_hookean.py`) writes its loads
  in the potential (`rho_0 J b.u`, `|cof(F) N| g.u`) and differentiates them
  with `J` and `cof F`; a stress form plus `Neumann` cannot say that.
  `EnergyBoundaryWeakForm(phi)` is the same on a boundary, `phi(x, n, u, G)`
  with the reference normal.
- The density is called directly (stored as `_density`): through
  `get_fields()` it would be wrapped as a field of `x` only. A
  `ParametricField` density keeps its parameters as leaves: a load path
  compiles one solve (measured in the example: 0 solve programs compiled
  over 100 steps after the first solve).
- `HyperelasticWeakForm(dim, material, body_force)` is the case
  `psi = W(I + G) - f.u`, with `first_piola` / `cauchy_stress` /
  `deformation_gradient` for post-processing. Materials: `NeoHookean`
  (`mu/2 (|F|^2 - d - 2 ln J) + lam/2 (ln J)^2`) and `SaintVenantKirchhoff`;
  any callable of a `(d, d)` array works.
- Tests (`tests/test_jax/physical_models/test_hyperelasticity_weak_form.py`):
  closed-form `P` for both laws, small-strain limit = `LinearElasticityWeakForm`,
  a finite rotation is stress free, the value derivative of `psi`, and a
  Newton solve at small load against linear elasticity.
- A traction given as a `ParametricField` to `Neumann` needs `dim=`: without
  it `get_fields()` builds a scalar ParamFunction of `dims={"x": None}` and
  fails (a plain lambda takes the same path; the cantilever example never
  hits it because its forms read the field differently). Not fixed here.

## Contact with a rigid obstacle (`contact_weak_form.py`, 2026-11-24)
- `Contact(gap, sigma, material)` is the first variation of `int (p^2 - s^2)/(2k) ds`,
  `k = sigma/h`, `p = max(0, -k g(x+u) - s)`, `s = nu.P n`: symmetric Nitsche
  (Chouly, Hild), and the penalty when `material=None` (`s = 0`). One class:
  the two differ by `s` only. `h` is the assembly's, of shape `(1,)`.
- The gap is read at `x + u` (exact for a flat floor at finite strain); the
  measure and `P` are those of the reference configuration.
- Measured, tire example, smooth, 4000 Q2 cells, rim drop 5 mm: force 9.517e4
  (Nitsche, sigma = 20 E), 9.348e4 (Nitsche, 100 E), 9.343e4 (penalty, 100 E).
  Nitsche at 20 E converges to another state, probably because `-s^2/(2k)` is of higher degree
  in the strain than the Saint-Venant Kirchhoff energy, so the energy is not
  bounded below and a small `sigma` gives spurious states (and FGMRES at its
  cap). At 100 E the two agree within 0.1 % at 5 mm and 10 mm.
- Penalty is the default of the example: fewer Newton steps, no spurious state
  seen, penetration of about 1e-5 m for 1 cm.
- Start: from `u = 0` with a lifted displacement, the Nitsche patch test at 10 %
  strain converged to another state (a penalty tire converged, 15 steps); from
  the rigid translation, the 1 cm overlap diverged (Nitsche, 20 E). The example
  holds the rim and raises the floor by `natural_continuation`, with
  `line_search="armijo"` and `eta_max=1e-2`; without the two (Nitsche 20 E,
  `eta_max` 0.9, no line search) the first step diverged; not separated.
- Cost (M3 Pro, second run of the path, no compilation, smooth 848 / 30 grooves
  1644 / 48 grooves 2608 cells): 29.8 / 39.8 / 72.5 s before, one compilation
  per load step because `HyperelasticWeakForm` held a fresh closure (now
  `_HyperelasticDensity` and the materials compare by value); 1.4 / 8.6 / 37 s
  after, the dense coarse factorisation at every Newton step; 4.0 and 10.9 s
  (grooved) with the multigrid set up once per load step, same Newton counts,
  FGMRES 340 to 581 and 418 to 657. `precision="float32"`: no more than 15 %.
- Open: on the 30-groove tire at three levels (6544 cells), Newton stops at
  8.2 mm, penalty 10 E and 100 E alike. A forced 3 mm step from 1 mm ended on
  inverted cells at the sharp block edge (J = -1.2); neo-Hooke reaches 1 cm.
  No mesh-converged force on a grooved Saint-Venant Kirchhoff tire.

## `EulerWeakForm`, any dimension (2026-11-28)
- `EulerWeakForm1D` was already dimension-generic (it is
  `ConservativeWeakForm(EulerPDE(dim, gamma))`, and `EulerPDE.flux` returns the
  `(dim + 2, dim)` tensor). Renamed `EulerWeakForm`; `EulerWeakForm1D` stays as
  an alias of the same class, so the 1D Sod example and the `dg_hyperbolic`
  benchmark are unchanged.
- `euler_wave_speed_bound(gamma)`: `|v| + c` of a batch of states, any
  dimension, `(n, dim + 2) -> (n,)`, for `ArtificialViscosity(wave_speed=...)`.
  `make_euler_flux_fns` stays 1D (its flux is the 1D `LocalLaxFriedrichsFlux`
  shape). Used by `examples_jax/dg/time_dependent/2d_euler_cylindrical_explosion.py`.

## SUPG with a pluggable `tau` (`supg_weak_form.py`, 2026-11-29)
- `tau` is a model `(h, b, eps) -> tau`, not a field of `x`: the classical
  formula and a learned one read the same three local quantities, and a
  network of the cell Peclet number generalises across a family where a
  field of `x` would not. `SUPGTauField` turns it into the static field the
  form needs, reading `h_K` from `current_cell_context()` (set by both FEM
  assembly paths) and `b`, `eps = tr(A) / d` from the form's own
  coefficients. It holds the same `A` and `b` objects as the form: shared
  frozen leaves, which the pytree allows; the network appears once, inside
  the `tau` model.
- `ClassicalSUPGTau` has no leaf, so it lands in an `aux_data`: it compares
  by type (all instances equal), otherwise every rebuilt form would be a new
  treedef and a new compilation.
- The diffusion term of the strong residual is dropped. Exact for P1 and for
  Q1 on rectangles with a constant isotropic `A` (`Delta u_h = 0` in a
  cell); on Q2 the stabilised scheme is not consistent. Adding it needs the
  second derivatives of the trial function in the fast assembly (jets of
  order 2), left for when a higher-order case asks for it.
- `optimal_xi` switches to `Pe / 3 - Pe^3 / 45` below `Pe = 1e-2` with the
  double `where`: `coth Pe - 1 / Pe` cancels catastrophically there, and the
  discarded branch at `Pe = 0` would put a nan in the gradient.
- `LearnedSUPGTau` keeps the scaling `h / (2 |b|)` and learns the
  dimensionless `xi`, softplus-positive: the network sees a function of
  order one in `log Pe`, and `tau >= 0` holds whatever the weights.
  `feature_space` exposes the network (with the softplus as the
  post-processing, signature `(out, *args)`) as an `ApproximationSpace`, so
  the offline fit is a `Projector` (`project_values`), as rule 2 asks.
- Measured on the example (2D, Q1 16^2, 24 + 16 problems): fine-tuned
  through the solve, `xi` stays on `coth Pe - 1 / Pe` for a flow along a mesh
  axis and grows by about `sqrt 2` at high Pe for a diagonal flow, the
  streamline length across a square cell. The 1D formula with `h = |K|^(1/d)`
  under-stabilises oblique flows; that is what the learned model corrects.

## SUPG: free tau, tau(u, grad u), square-cell features (`supg_weak_form.py`, 2026-11-29)
- `FreeSUPGTau(z)`: `xi_K = softplus(z_K)`, one trainable value per cell (or
  one for the mesh), read with `current_cell_context().cell_idx`. It exists
  for the oracle: fitted through the solve to the reference of ONE problem,
  it bounds what any closure that sets `tau` per cell can reach on that mesh
  (a `tau(u, grad u)` evaluated at the solution is such a field, up to its
  variation inside a cell). `from_xi` starts it at the classical value
  (`inverse_softplus`).
- `NonlinearSUPGTau`: `xi = softplus(N_theta(f) + c tanh(N_phi(f, s(u)) / c))`.
  The base `N_theta` is the `LearnedSUPGTau` network unchanged, so stage 1
  (offline fit to `coth Pe - 1 / Pe`) is the same; the correction `N_phi`
  has a zero output layer (`from_linear`), so the scheme starts exactly at
  the linear one (bitwise on `tau`: `z + 0.0 = z`, `tanh(0) = 0`), and `c`
  bounds it in the pre-softplus variable (`xi` within a factor of about
  `e^c`, `c = 2`). A correction added to the base, rather than extra inputs
  to one network with zero weights, keeps that bitwise start whatever `u`.
- The solution features are written as `ParamFunction` expressions of the
  trial expansion (`solution_features`): `|grad u| h / U`, `cos(grad u, b)`
  and `h |b . grad u + c u - f| / (|b| U)`, `U` a constant scale of the
  family. The network is applied pointwise inside one `ParamScalarFunction`
  (`NonlinearSUPGTau.expression`); the FEM assembly evaluates everything at
  its quadrature points through the jet probes, and the Jacobian of the
  residual (Newton, implicit adjoint) carries `dtau/du` by autodiff. No
  nodal array is built.
- With a solution-dependent `tau` the whole SUPG term moves into the
  bilinear form, `tau(u) (b . grad u + c u - f) (b . grad v)`: the linear
  form has no `u`. Same scheme as the split form for a `tau` that does not
  depend on `u` (checked to 1e-12 on the solution, not bitwise: the `f`
  term changes place in the sums).
- `CellSizeField` is the `h_K` of the cell being assembled as a static field,
  so that a form can write `h` in its expressions (`SUPGTauField` keeps
  reading it directly). Both share `_current_cell_size`.
- A `ParamScalarFunction` velocity in 1D has no `.dot`: the speed is a
  pointwise `sqrt(sum b^2)` (`_speed`), valid in every dimension.
- `supg_features_square_cells`: the direction enters sorted. On square cells
  a flow and its mirror across the diagonal have the same optimal `tau`.
  Measured on the example with the plain `|b_i| / |b|`: the nonlinear
  closure trained on 24 problems was 5x worse than classical on one held-out
  flow along `y` at high Pe (3.2e-02 against 6.2e-03), a corner of the family
  the training set only covered along `x`; sorted, that problem drops to
  1.6e-03 and every held-out problem beats classical. Not the default of
  `LearnedSUPGTau`, which must stay valid on rectangles.
