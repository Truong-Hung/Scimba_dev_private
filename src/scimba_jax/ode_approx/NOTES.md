# ode_approx: design notes

Docstrings say what the code does; this file says why.

## Flow objects (`basic_discrete_ode_nets.py`, `symplec_discrete_ode_nets.py`)

### Common convention
- A flow has no raw-array `__call__`. It exposes `self.step`, a
  `ParamVecFunction` built once at construction by `scheme`, purely through
  ParamFunction algebra (`arg`, `gradient`, `<<` / `substitute`, `pullback`,
  `inverse`, `ParamVecFunction.cat`), and called with `space` = the flow
  object itself (`step(flow, ...)`).
- One-step flows use `AbstractFlowsApproxSpace`'s merged single-state
  convention `(t?, x, mu)`. The symplectic flows keep q and p separate
  (phase-space convention, `(t?, q, p, mu)`);
  `PhaseSpaceFlowApproximationSpace.create_variables()` composes their step
  `rollout` times via `ParamVecFunction.self_compose`.
- `_make_paramfunc` / `_make_potentials_paramfunc` /
  `_make_hamiltonian_paramfunc`: the returned function reads `net` at
  `getattr(space, attr)` on the flow object, not `net` itself, so it builds
  `self.step` directly with no space adapter in `scheme`, and the trainable
  state is fetched live at eval time, so gradients keep flowing.
- `net` may be an `AbstractApproxSpace` built with `model_type == f_type`
  (e.g. a plain MLP wrapped in a generic `ApproximationSpace`, whose default
  pre-processing concatenates the physical variables into the single array a
  raw network expects; its first `create_variables()` output is used as is),
  or a callable, called positionally in `f_type`'s variable order
  (`net(t, x, mu)` for `f_type="t_x_mu"`, t dropped when absent), also read
  live at `getattr(flow, attr)`. Any `ScimbaPytree` exposing
  `create_variables` works (the vector-field spaces).
- `state_var`, `pos_var`, `vel_var` are not hardcoded to `"x"` / `"v"`, so a
  scalar ODE can use its own convention (e.g. `"u"`).
- `params_dim` is needed when the vector field is an `AbstractApproxSpace` or
  a callable.

### Shared bases (2026-10-04)
- `_OneStepFlow` holds what every `(t?, x, mu)` flow repeated (fields,
  signature, `_make_paramfunc`, `self.step = self.scheme(...)`); a flow
  writes `scheme` only. `field_size` is the field's output size in units of
  `dim` (2 for `[a, nu]`, 3 for `[a, nu, g]`). Adams-Bashforth flows differ
  only by `coeffs`. The symplectic flows share `_SeparableFlow` (one `[K, U]`
  network) and `_NonSeparableFlow` (one `H`). One `_make_paramfunc` serves
  every flow and field: the symplectic copies tested
  `isinstance(AbstractApproxSpace)` instead of `hasattr(create_variables)`,
  so a vector-field space passed as a potential was taken for a callable.
  Every step checked bit-identical against the previous classes.
- `ndof` is `n_trainable` (`partition_parameters`), the optimiser's
  `n_theta`: the size of the declared trainable leaves. It used to sum every
  `jnp` array under the field, frozen ones included: measured 4 instead of 1
  on an SIR field with a trainable `beta` and a frozen 3-vector. Only
  `plot_gram_matrix` reads a space's `ndof` (to size a sample), so no
  training changed.

### Exponential and IMEX flows
- `ExponentialEulerFlow`: the field returns `[a, nu]`, read once at
  `t + time_offset * dt` (frozen coefficients), and the update is the exact
  solution of `du/dt = a - nu u` over the step: no Newton, stable for
  `nu >= 0`, exact when `a`, `nu` are constant over it. `time_offset = 0.5`
  makes it second order for smoothly varying coefficients (a Strang
  half-step); `0` matches the other flows. A component with `a = nu = 0` is
  left untouched, so an inert part of the state rides along in one call.
- `exponential_phi(s) = (e^s - 1)/s` turns the `0/0` at `nu = 0` into the
  plain Euler step `a dt`.
- `ImexEulerFlow`: stiff `F_impl` by Newton at the new state, `F_expl` a
  forward step at the old one (stability for the stiff part without paying
  Newton for the rest).
- `ImexExponentialFlow`: Lie splitting, explicit Euler on `g`, then the
  exact affine update with `(a, nu)` read at `u_n`, never at the
  intermediate state. With `time_offset != 0` the field is evaluated twice
  (at `t` for `g`, shifted for `a, nu`).

### One-step and multistep flows
- `ImplicitEulerFlow`: F is evaluated at the unknown new state, which makes
  the scheme unconditionally stable for stiff systems at the cost of a
  per-step nonlinear solve. `x_{n+1}` is the root of
  `G(x) = x - dt F(x, cond) - x_n`, by Newton (`ParamFieldFunction.inverse`,
  whose docstring explains why "x" is both the target, the `x_n` passed in,
  and the initial guess), a fixed number of iterations (`jax.lax.fori_loop`).
- RK2 and RK4: each stage substitutes the state variable with the previous
  stage's value (`ParamFunction.substitute`, the dict form of `<<`), and `t`
  with `t + c_i dt` when time-dependent.
- Adams-Bashforth: one F evaluation per step (RK2 needs two, RK4 four), at the
  cost of not being self-starting. AB2 is second order, AB3 third order.
  `_adams_bashforth_scheme` is written with ParamFunc combinators (`arg`,
  `pullback`, `+`, `*`) like Euler/RK2/RK4: `f` (signature `(t?, x, mu)`) is
  pulled back to the window signature (e.g. `"un_unm1_mu"`) once per history
  slot, substituting its `x` (and `t`) with the named window variables, with no
  array index math. It returns only `un_next` (size `dim`, not a concatenated
  window); `MultistepFlowsApproxSpace` (`model_type="(t_)?un_unm1_mu"`) shifts
  the window (`unm1 <- un`, `un <- un_next`) between scan steps through
  `rollout_trajectory` / `create_variables`.
- `bootstrap_multistep_window`: a k-step scheme needs the k most recent states
  before its first step, which a single initial condition does not give. The
  standard fix: k-1 steps of a one-step starter (e.g. `Rk4Flow`, accurate
  enough not to dominate the multistep method's own error), packed most
  recent first, `(x_{k-1}, ..., x_0)`, as `rollout_trajectory` expects.

### Symplectic flows
- Separable flows take one potentials network with two outputs [K, U]
  instead of two separate networks: K and U then share one call convention
  and one "space" from the start, so their gradients (`.gradient(pos_var)`,
  `.gradient(vel_var)`) combine directly in `scheme` with no plumbing. The
  space must be a generic `ApproximationSpace`, not a `FlowsApproximationSpace`
  (which merges q and p into one variable).
- Non-separable flows take a single scalar H: the kinetic/potential split does
  not exist for a general H(q, p).
- `SymplecticEulerFlowNonSep`: `p_{n+1}` by Newton (`ParamVecFunction.inverse`
  in "v"). For a separable H, dH/dq does not depend on p and the implicit
  equation is solved in one Newton step: it reduces to
  `SymplecticEulerFlowSep` up to the Newton residual's tolerance.
- `VerletFlowNonSep`: second order, symmetric and symplectic for any
  H(q, p), the composition of two half-steps of size dt/2 (p implicit / q
  explicit, then q implicit / p explicit), the "generalized leapfrog":

  ```
  p_mid = p_n   - dt/2 dH/dq(q_n,   p_mid)    (implicit in p)
  q_mid = q_n   + dt/2 dH/dp(q_n,   p_mid)
  q_new = q_mid + dt/2 dH/dp(q_new, p_mid)    (implicit in q)
  p_new = p_mid - dt/2 dH/dq(q_new, p_mid)
  ```
- The second Newton solve pins "v" to `p_mid` (`inverse(..., pin=)`) instead
  of substituting it with `<<`: `p_mid` is itself a formula depending on "x",
  so substituting it would make it pick up whatever "x" the second Newton
  solve iterates on instead of staying at `q_n`. `pin` evaluates it once, at
  the unmodified outer arguments, before that Newton loop starts.

### Degenerate variational integrator (`DegenerateVariationalIntegratorFlow`)
- `LagrangianDegenerateVectorFieldSpace` (`vector_fields.py`) gives the
  continuous field `F = W^-1 grad H` of the same (theta, H); this class
  discretises the variational principle itself, which makes it a genuine DVI
  rather than an ODE integrator applied to F. From Franck, *Learning
  non-canonical Hamiltonian ODEs*, eq. (10):

  ```
  z_{n+1} = theta(q_n, p_n) + D_q(theta)(q_n, p_n)^T (q_n - q_{n-1})
            - h grad_q H(q_n, p_n)
  q_{n+1} = q_n + h (D_p(theta)(q_{n+1}, p_{n+1}))^-T grad_p H(q_{n+1}, p_{n+1})
  p_{n+1} = theta^-1(q_{n+1}, z_{n+1})
  ```
- theta and H take q and p as two separate named variables (`pos_var`,
  `vel_var`), as in the paper and in `SymplecticEulerFlowNonSep` /
  `VerletFlowNonSep`, unlike `LagrangianDegenerateVectorFieldSpace` which
  needs the merged state `u = [q, p]`. The two cannot share one space object
  (different model types); build two, e.g. from the same analytic or network
  callable (`examples/examples_jax/ode/degenerate_variational_integrator.py`).
- theta has n = dim // 2 components (the "properly degenerate" 1-form
  `phi = (0, theta)`). Wrapping it as a `ParamFieldFunction(main_var=pos_var)`
  would force `size = dims[pos_var]`, an invariant that holds only for a true
  gradient field; theta stays a plain n-sized `ParamVecFunction`, and
  `D_q(theta)`, `D_p(theta)` are its `.jacobian(pos_var)`, `.jacobian(vel_var)`.
- The scheme needs `(q_n, p_n, q_{n-1})`, `p_{n-1}` unused, so it is a 2-step
  method, and `self.step` keeps q and p separate at the window level too: use
  `MultistepPhaseSpaceApproxSpace` (`"q_p_qm_pm_mu"`), the phase-space
  counterpart of `MultistepFlowsApproxSpace` used by the merged-state
  Adams-Bashforth flows. `pm` is in the signature to match that convention.
- The first equation is explicit (a composed function of
  `(q_n, p_n, q_{n-1})`). The last two are coupled through theta's
  p-dependence and are solved jointly as one 2n x 2n system by
  `ParamFunction.inverse`, rather than eliminating `p_{n+1} = theta^-1(...)`
  through a second nested Newton solve. The initial guess is an explicit-Euler
  step of the continuous `F = W^-1 grad H` at `(q_n, p_n)`, as recommended in
  the paper.
- The residual is one `ParamVecFunction` over an extended signature with
  Newton unknowns `cq`, `cp` (standing for `q_{n+1}`, `p_{n+1}`), evaluated
  through `ParamFunction.pullback` at `(q_n, p_n)` and at the candidate, the
  same combinator as the Adams-Bashforth flows. The unknowns are local
  bookkeeping (`inverse` needs named argument slots) and never appear in
  `self.step`'s signature: `inverse(wrt=[...])` drops them.

## Vector fields (`vector_fields.py`)
- Meant to be plugged as the vector field of the generic integrators
  (`ExplicitEulerFlow`, `Rk2Flow`, `Rk4Flow`) instead of one
  structure-specific flow class per integrator.
- Each potential is independently an `AbstractApproxSpace` (trainable,
  auto-classified as a pytree child so gradients flow) or a bare analytic
  callable (auto-classified as static). In `__init__` each is turned into a
  ParamFunction once by `_make_paramfunc` (which fetches the live state
  through `getattr(self, attr)` at eval time) and stored (e.g. `self.H`); `F`
  is assembled from those in `create_variables()`.
- `LagrangianVectorFieldSpace`: the Euler-Lagrange acceleration is obtained by
  differentiating once with respect to the whole `x` and slicing.
- `NonCanonicalHamiltonianVectorFieldSpace`: W is parametrised by a 1-form
  potential `phi` so that it is closed automatically.
- `LagrangianDegenerateVectorFieldSpace`: from
  `L(q, p, qdot) = theta(q, p) . qdot - H(q, p)` (`phi = (0, theta)`),
  `F = W^-1 grad H` solved blockwise:
  `qdot = (D_q theta)^-1 [grad_p H + (D_p theta - D_p theta^T)(D_q theta)^-T
  grad_q H]`, `pdot = -(D_q theta)^-T grad_q H`.
- `GradientFlowVectorFieldSpace`: `dx/dt = -G grad E` drives the state
  downhill on E through an optional metric (a Riemannian gradient flow); with
  `metric=None` it is the plain `-grad E`, the dissipative counterpart of the
  Hamiltonian case. A symmetric PSD `G` keeps E monotone
  (`dE/dt = -grad E . G grad E <= 0`); the caller encodes it in the metric
  model.
- `GenericVectorFieldSpace`: a reversible (Poisson) part `J grad H` plus an
  irreversible (friction) part `G grad S`. The metriplectic structure (J
  antisymmetric, G symmetric PSD, `J grad S = 0`, `G grad H = 0`) is the
  caller's to encode in the J and G models.
- `GenericVectorFieldWithProjectionSpace`: instead of trusting the caller with
  the degeneracy conditions, the operators are built from A, B, D between the
  local orthogonal projectors off the two gradients (Theorem 3.4),
  `P⊥_S = I - ∇S ∇Sᵀ/‖∇S‖²`, `P⊥_H = I - ∇H ∇Hᵀ/‖∇H‖²`. Then `L grad S = 0`
  (so `dH/dt = 0`, energy conserved) and `M grad H = 0`
  (`dS/dt = ∇Sᵀ M ∇S`). If also A is skew and D symmetric PSD, L is skew, M is
  symmetric PSD and entropy does not decrease; pass A already antisymmetrised
  and `D = C Cᵀ` (or a PSD-parametrised model) to guarantee it. Both sides of
  M use `P⊥_H` (not `P⊥_S`), which keeps M symmetric PSD and the entropy
  production non-negative. Only A, B, D are formed as matrices; the projectors
  are applied matrix-free (`project_off`), right to left, only ever to `∇H` /
  `∇S`.

## Fixes of 2026-10-29
- Time advance. A time-dependent scheme flow reads `t` as the current time
  of the step. `rollout_trajectory` of `FlowsApproximationSpace` and
  `PhaseSpaceFlowApproximationSpace`, and their training rollout
  (`create_variables`, `ParamVecFunction.self_compose_traj(n, time_step=)`),
  kept `t` at `t0` for every step, while the multistep spaces advanced it:
  with `rollout > 1` every step was taken at `t0`. They now advance `t` by
  the flow's `dt`, read from the flow at call time. A raw-callable model
  (an `InvertibleNet` continuous flow) keeps its meaning: `t` is a fixed
  conditioning input of every call (a horizon), so nothing advances it.
- Runge-Kutta stage times. `Rk2Flow` and `Rk4Flow` evaluated every stage at
  `t`, so a time-dependent field was integrated to first order only:
  measured on `u' = cos t`, one step at `dt = 0.1` had error 1.6e-3 for
  both. The stages now read `t + c_i dt` (`_OneStepFlow._stage`): 4.0e-5
  (RK2) and 3.3e-9 (RK4). Autonomous fields are unchanged. Still at `t`, by
  design of the schemes as written and left as is: `ImplicitEulerFlow` and
  `ImexEulerFlow` read F at `t_n` (first order either way), the symplectic
  half steps of the Verlet flows read `H` at `t`.
- A callable vector field carrying declared trainable leaves without
  `create_variables` (a `ScimbaPytree` with `w = trainable(True)` and a
  `__call__`) was captured in a closure: counted by `n_trainable`, zero
  gradient, weights written into the HLO as constants, zero ENG Gram
  columns. `_make_paramfunc` now reads every callable live through
  `getattr(flow, attr)`, the same path as the `create_variables` one; a
  plain function sits in `aux_data` and is read back unchanged. A callable
  that closes over a network itself (a lambda around an MLP) still bakes
  it in; nothing can read that live.
- `HamiltonianVectorFieldSpace` built `J grad H` from `d` scalar components
  (`.components()` + `cat`): a trace of O(d) equations (21 at d = 2, 84 at
  d = 20) and, on torch without memo, d gradient evaluations. It now slices
  the gradient twice, as the Lagrangian space does: 19 equations at both.
- `DegenerateVariationalIntegratorFlow` called `scimba.xp.size` on a
  `ParamVecFunction` (a JAX deprecation warning, a future error); it reads
  `.size`.

## Runtime time step (2026-11-05, plan time_no phase 1c)
- Every scheme reads `dt` from the flow when the step runs
  (`live_dt(like, scale)`, via `_Flow._dt`), instead of multiplying the
  constructor's float into the ParamFunction algebra. The step is always
  called with the flow as its space, so `flow.dt` is reachable. Before, a
  `flow.dt` changed after construction moved the time advance of the rollouts
  (read live by `_flow_dt`) and left the stages at the old value; both now
  read the same `dt`.
- A Python float keeps the program: `scale` is applied in Python (`dt / 2`,
  `dt / 6` stay Python divisions) and the constant is `scimba.xp.asarray` of
  the same float, made at construction as the captured `dt` was. The operand
  order of every product is the old one (`f * dt`, which is what
  `dt * f` -> `f.__rmul__` evaluated). Checked bit for bit on 105 arrays (every
  step, rollout, training variable and gradient of the library's flows).
- Why the constant is made at construction and not cached at the first call:
  a constant created inside one trace and returned again in the next trace
  broke the chunked training loop of `test_ode_flow.py` on JAX 0.11
  ("Execution supplied 7 arguments but compiled program expected 16").
  Making a fresh constant at every call instead changed a gradient by
  1.7e-16 (more constvars, another fusion). A float changed after
  construction gets a fresh constant at each call (rare path).
- An array `dt` (constructor, `flow.dt = ...`, `flow.with_dt(dt)`) is a
  pytree leaf: frozen (not declared), traced, a new value never recompiles,
  `grad` w.r.t. it works. Measured: RK4 and Verlet trajectories with an array
  `dt = 0.07` are bitwise those of the float 0.07. `with_dt` is a shallow
  copy sharing `step`, so the treedef (step in `aux_data`, by identity) is
  the same.

## A rebuilt identical flow shares its program (2026-11-05)
- `step` is built by `scheme` from the flow's other fields alone, which are
  in the `aux_data` themselves; as a `ParamVecFunction` (a closure) it
  compared by identity, so every rebuilt identical flow was a new treedef
  and a new compilation (`rebuild_same_flow` = 1 in the phase-1a guard).
  `_Flow` keeps it in `__dict__["_scimba_step"]` and adds it to the
  `aux_data` as a `_DerivedStep`, equal to any other and of hash 0 (the
  contract of `scimba_pytree._StaticCaches`); `tree_unflatten` hands it back.
  The other fields still key the program: another class, float `dt`, field,
  sizes or options is a new compilation. A plain lambda field is a new
  object at each build and still recompiles (nothing can compare it).
- Measured: guard `rebuild_same_flow` 1 -> 0 (RK4 and Verlet); the AB2
  example 210 -> 206 compilations; 105-array snapshot bitwise unchanged.
- Consequence to know: a step assigned by hand (`flow.step = other`) on a
  flow otherwise equal to another would share the other's program. Nothing
  in the library does it.

## The baked-weights guard (2026-11-05, plan time_no phase 2)
- A plain callable field (function, lambda, bound method, partial) sits in
  `aux_data`; the networks it reaches through its closure, defaults, bound
  object, partial arguments or the globals it names are constants of the
  step. Measured: `Rk4Flow(vector_field=lambda u, mu: fno(...))` has 0
  trainable reals for an FNO of 7 665, and trains nothing without a word.
  `_make_paramfunc` now warns (`UserWarning`, with the fix: pass a pytree
  callable such as `GridStateField(fno, grid_shape)`). A warning rather than
  an error: freezing a pre-trained network by closing over it is legitimate.
- `GridStateField` (`grid_state_field.py`): flat state <-> `(*grid, C)`
  around a grid operator held as a field, so its declared weights are read
  live; `mu` passed to the operator or appended as constant channels.


## Backward Euler at t_{n+1} (`_at_new_time`, 2026-11-18)

`ImplicitEulerFlow` and the implicit part of `ImexEulerFlow` solved
`x_{n+1} - dt F(t_n, x_{n+1}) = x_n`: the Newton root kept the step's input
time. Backward Euler reads `F` at `t_{n+1}` (the explicit part of the IMEX
step stays at `t_n`); a time-independent flow is unchanged. With it, the
IMEX of an affine source (implicit part affine in `w`) gives exactly the old
Lie splitting `explicit, then implicit`: `(w + dt g(t_n, w) + dt a(t_{n+1})) /
(1 + dt nu(t_{n+1}))`.
