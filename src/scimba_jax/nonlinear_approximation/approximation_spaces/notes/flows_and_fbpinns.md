# nonlinear_approximation/approximation_spaces: Density flows, FBPINNs, ODE flows, shock fitting

Themed part of the design notes of this folder (index: `../NOTES.md`). Sections are verbatim, in chronological order.

## Density flows (`densityflow_approximation_spaces.py`, `densityflowfields_approximation_spaces.py`, `densityflowbilevel_approximation_spaces.py`)

### Dispatchers are properties
- The dispatchers (`compute_flow_forward`, `compute_flow_backward`, ...) are
  properties, not attributes set in `__init__`. A bound method stored as an
  attribute lands in `aux_data`, where JAX compares with `==`: a bound method
  equals only itself, so a space that has been through one pytree round-trip
  never matches the jit cache of the original, a recompile per round-trip,
  invisible. Computed on read, they are not attributes at all, and the flags
  they read (`dims["t"]`, `_inference_mode`) are the only thing the structure
  carries.

### `idx_current_flow`
- Set after `super().__init__`, which is where `self.models` appears: the
  setter declares which flow an optimiser may move.

### `DensityFlowApproximationSpace`
- Unlike `DensityFlowInvertibleApproximationSpace`, the models are plain
  ScimbaPytree that represent the backward flow `T^{-1}` directly; there is no
  forward flow.
- `scan_frozen_flows`: traversing the frozen flows `idx-1..0` with a
  `lax.scan` over their stacked parameters gives an O(1) traced graph per
  stage instead of O(idx) (the unrolled loop grew linearly per stage), cutting
  trace/compile time, at some runtime cost for small MLP flows (XLA can no
  longer specialise the per-stage constants). Worthwhile for many flows, large
  models or structure-preserving nets.
- The masked scan over all flows (application order n-1..0, flow i active when
  i <= idx, the outermost active flow seeing the actual time) is one O(1)
  graph instead of n unrolled switch branches; heterogeneous flows fall back
  to one unrolled branch per index.
- The local time `t - t_start` of the current flow is used because symplectic
  nets need the identity at `t_local = 0`.

### `_abs_det_jac_wrt_x`
- Structure-preserving models (symplectic nets, invertible nets) expose an
  exact analytic determinant through `abs_det_jacobian`; it is used whenever
  the model is the map (`add_id=False`), avoiding the numerical Jacobian.
  Otherwise the Jacobian is computed with `jax.jacfwd`: the state dimension is
  small, forward mode beats reverse.

### `model_type` read by tokens (2026-10-31)
- User decision. `"t" in model_type` is a substring test: a state named
  `theta` gave `dims["t"] = 1` (`FlowsApproximationSpace`,
  `PhaseSpaceFlowApproximationSpace`, `ApproximationSpace`); the multistep
  spaces already split on `"_"`. Every such test now reads the tokens
  (`model_type.split("_")`), the residual asserts and a plot helper's `"mu"`
  test included. Test: `test_model_type_tokens.py`.

### `DensityFlowFieldsApproximationSpace`
- Ported from the `310-train-a-pinn-with-a-densityflowapproximationspace`
  branch, adapted to the current mechanisms (ScimbaPytree models, kinetic
  `"x_v_t"` layout of `AbstractFlowsApproxSpace`, no equinox).
- The field networks are learned jointly with the current kinetic flow: that
  is what separates this space from the bilevel one, whose fields are solved
  by an inner projector. They were children of the hand-written
  `tree_flatten`, i.e. active under the old "everything is active" default.
  They are trained today because their own fields declare it (`Linear.weight`
  / `bias`), as for any network. The `trainable(field_model, True)` call of
  `__init__` selects nothing (CLAUDE.md, the trainable rule:
  `trainable(obj, True)` selects nothing); all it does is lift a `trainable(field_model, False)`
  freeze the caller may have put on the network. (Corrected 2026-10-31:
  this line said the call declared them trainable.)
- `idx_current_flow` is set before `super().__init__`, which calls
  `compute_ndof`; the role declaration it carries is replayed after
  (`_declare_current_flow`), once `models` exists.
- The previous `tree_unflatten` had to rebuild the dispatchers by hand from
  the flags; as properties they need nothing.
- Continuous backward composition: the current (trainable) flow at the actual
  time, the frozen flows `idx-1..0` at their end times through one `lax.scan`
  over their stacked parameters, so the traced graph stays O(1) in the flow
  index (the unrolled loop grew linearly, i.e. O(n^2) of total trace/compile
  over a multiflow training). The determinant product uses the same scanned
  structure, carrying both the transported point and the running product.
- The local time `t - t_start` is required by symplectic nets, where
  `scaling(0) = 0` guarantees the identity at `t_local = 0`.
- `compute_moments` reads its args by position in `fields_model_type` (`"x_t"`
  or `"x_t_mu"`) to avoid the `"x_v_t"` model_type strides.

### `DensityFlowBiLevelApproximationSpace`
- Ported from the same `310-train-a-pinn-with-a-densityflowapproximationspace`
  branch, adapted to the same mechanisms. The kinetic distribution is a
  backward flow (outer level), as in `DensityFlowFieldsApproximationSpace`;
  the self-consistent fields (Poisson/Maxwell) are obtained by solving an
  inner PINN problem (`field_solver`), whose source term is wired to the
  kinetic density through the abstract `moment_to_fields_solver`. The gradient
  with respect to the flow parameters goes through the inner solve by implicit
  differentiation (custom VJP of `_field_solve`).
- `moment_to_fields_solver` must return a new Projector without reassigning
  `self.field_solver`: `field_solver` stays in `aux_data` (static) and must
  keep a stable identity between the input and output of `_field_solve` for
  `jax.custom_vjp`; a reassignment inside a function differentiated by
  `jax.grad` breaks the pytree structure equality.
- `get_intermediate_values` is the analogue of
  `DGEllipticApproximationSpace.get_intermediate_values`: called once per
  `assembly_post_sampling`/`gram_matrix_function`, its result reused by every
  residual. Likewise `create_variables` mirrors the DG one: theta_p* plays
  `dofsl`, `unravel(theta_p*)` plays `local_evaluate_pure(dof, x)`; theta_p*
  is passed as the last argument (symbol `"dofsl"`, hence `in_axes=None`, see
  `get_vmap_axes`). `make_eval_fn` captures the index `i` (no late binding).
- The field variables inherit the kinetic type (`x_v_t_dofsl`), not the
  Poisson type (`x_t`), so they vmap correctly in the Vlasov context (`args =
  x, v, t, theta_p_flat`); `eval_fn` extracts `(x, t)` and unravels the solved
  field space before evaluating the field network.
- Forward of the custom VJP: kinetic moments, `moment_to_fields_solver`,
  `field_solver.project_scan` (a `lax.scan` loop, JIT-compatible). The
  distribution is handed as a ParamFunction and `moment_to_fields_solver`
  integrates over `v` as needed (Poisson: `rho = int f dv`).
- Backward: `v = (d2E/dw2)^-1 g` by CG (`jax.scipy.sparse.linalg.cg`,
  `maxiter=20`), then `dL/dtheta_f = -d/dtheta_f [v . dE/dw(w* ; theta_f)]`
  (Eq. 9 of Hao et al., ICLR 2023, "Bi-level PINNs for PDE Constrained
  Optimization using Broyden's Hypergradients"). Only Hessian-vector products
  are computed (one AD pass each): the exact Hessian would cost O(n_w) passes
  and, since the field loss already contains a Laplacian, 4th-order
  derivatives, a memory blow-up. Possible alternative, not implemented: the
  paper's low-rank Broyden method, same per-iteration cost (one HVP) but
  superlinear and applicable to a non-symmetric H.
- `solved_field_space` is wrapped in `stop_gradient` in the backward pass:
  only theta_f (kinetic) is differentiated, not theta_p* (values produced by
  the solve).
- `build_sample_func` produces the dict `{label: [arrays]}` expected by
  `assembly_post_sampling`; `sampler.sample()` returns a raw tuple,
  incompatible with `losses_function`.

## FBPINNs (`finite_basis_approximation_spaces.py`)

### The space and its window builders
- `FiniteBasisApproximationSpace` is the FBPINN generalization of
  `ApproximationSpace`: each output variable is a list of N models (one per
  subdomain), `list_models = [(list_of_n_subdomains_models, type, size),
  ...]`, combined as a window-weighted sum. It says nothing about how the
  `window_function` was built and does not normalize or check that the windows
  sum to 1: the window function alone decides overlap and blending. The
  builders of this file do normalize.
- `make_cartesian_window_function`: a tensor-product grid of equal subdomains
  on a box. Closed-form, no mesh, cheapest to evaluate: measured ~3x faster
  per call than `make_mesh_window_function` on the same 3x3 grid. It
  generalizes `window_function_cos_1d`/`window_function_cos` of
  `laplacian_1d_fbpinn.py`/`laplacian_2d_fbpinn.py` to any dimension: bumps in
  normalized global coordinates `(x - center) / half_width`, the same
  `n_subdomains_per_axis` on every axis, `i` unravelled in the row-major order
  those examples use by hand (`ix, iy = i // n, i % n` in 2D); `x` is a bare
  scalar in 1D (as `laplacian_1d_fbpinn.py`) and an array in 2D+ (as
  `xy[0]`/`xy[1]` in `laplacian_2d_fbpinn.py`). `overlap` is in units of the
  cell's own width along each axis, the same convention as the mesh builder.
- `make_mesh_window_function`: one subdomain per macro-cell, for a domain or
  decomposition a tensor grid cannot represent (a disk's O-grid, a GMSH mesh,
  curved/irregular cells). Use the Cartesian builder whenever the domain and
  its decomposition are already a box grid.
- `make_ring_window_function`: concentric rings of a disk, each ring either
  whole or split into four quadrant cells. The radial bump is written in
  `q = |x|^2`, not in `|x|`: the gradient of `|x|` is `x / |x|`, `NaN` at the
  origin, and the central window is nonzero there, so a bump in `|x|` puts a
  `NaN` in the gradient of every window at the centre of the disk. In `q` the
  bump is polynomial in the coordinates. The quadrant split is a product of
  axis bumps (two cells on `(-R, R)`), NOT an angular `atan2` window: the
  gradient of `atan2` is `[-y, x]/r^2`, `NaN` at the origin, and the `0 * NaN`
  of a vanishing radial factor does not hide it in autodiff. Axis bumps are
  smooth everywhere; a ring away from the origin has its radial bump vanish on
  a neighbourhood of it, so the product's derivatives are exactly 0 there.
  Added for the disk FBPINN examples that compare a centre + rings
  decomposition against quadrants (2026-11-29).
- `default_window_function` is a placeholder (every point weighs 1) that
  `create_variables` rejects by identity: it exists only so the class has a
  default value distinguishable from a real window.

### Local frame of `make_mesh_window_function`
- Each bump is written in its cell's own local frame `(u, v)`, so it is > 0 a
  little past the cell's edges, into the neighbour sharing the edge: exactly
  the overlap the space needs. Same normalized-by-local-size idea as the
  Cartesian builder, with each macro-cell's reference square as frame. Checked
  to give the same window functions as `make_cartesian_window_function` (to
  ~1e-15) when the mesh is a regular tensor grid.
- The frame is a fixed affine map: the mapping's value and Jacobian at the
  reference center `(0.5, 0.5)`, evaluated once per cell, not re-solved per
  point. `u, v` is then exactly affine, hence `C^inf`, in `xy`, extrapolating
  past the edge along the cell's tangent frame. The obvious choices were tried
  and measured worse:
  - per-point Newton anchored on the mapping's (clamped) `inverse`, corrected
    one unclamped step further: the clamp to `[0,1]^2` is invisible in the
    window's value (partition of unity to 1e-14), but clamping two axes at a
    cell corner is a kink, and autodiff goes through it. Laplacian of one raw
    window on an O-grid disk's central cell: peaks past -1500 at the four
    corners of a straight-sided cell, against ~40-60 elsewhere. A Poisson
    residual needs that Laplacian, and training stalled (FBPINN loss flat at
    5e4, against 1.8e-7 for a plain PINN on the same problem): the residual
    itself was poisoned.
  - per-point unclamped Newton (same anchor): removes the spikes (peaks ~-560)
    but is the failure mode `_QuadMapping.inverse` clamps against ("a mediocre
    seed can let Newton converge to [a preimage] outside [the reference
    square]"): it can jump between branches, non-smoothly, at the distance the
    overlap reaches.
  - a straight-line fit through the 4 corners (`_bilinear_inverse`): smooth
    but wrong for a curved cell far from its corners; it left 28% of an O-grid
    disk's interior with every raw window 0 (0/0 on normalization).
- The fixed-Jacobian frame keeps the good half of each: exactly affine (no
  clamp, no iteration, no branch) and anchored on the mapping's own local
  geometry (it follows a curved cell's tangent direction). Measured on the
  same O-grid disk: 0 undefined points and no corner spikes. The remaining
  Laplacian magnitude on the curved petal cells (up to ~1300) is the cells'
  own anisotropy (narrow near the hub, wide near the rim) and does not visibly
  stall training.
### `make_ball_window_function`
- The 3D analogue of the disk O-grid (1 central square + 4 curved petals): a
  central cube `[-inner, inner]^3` plus one cap per face, straight radial
  lines from the face to its gnomonic projection on the sphere (the disk's
  `outer` corners generalized from a circle to a sphere, see
  `generate_ogrid_disk_quad`). It does not go through a `MacroMesh`: GMSH has
  no 3D hex generator in this repository, and none is needed, since a window
  only uses each subdomain mapping through its value and Jacobian at one
  reference point. Each mapping is written directly and evaluated once.

## Discrete-ODE flows (`flow_approximation_spaces.py`)

### State variable naming
- `AbstractFlowsApproxSpace`: the state variable is whatever the single
  non-reserved symbol of `model_type` is ("x" in "x_mu", "u" in "u_mu"), not
  hardcoded to "x", so an ODE's own convention ("u" for a scalar ODE) is used
  directly instead of being forced into x/v. Default "u_mu" (classical ODE);
  `model_type="x_mu"` gives the historical name, also used by the
  density-transport spaces. "v" is the optional velocity slot (kinetic layout,
  sized by `velocity_dim`), never a state candidate. In the kinetic layout
  ("x_v_t") state and velocity keep their own slots and are sliced separately;
  in the merged layout the velocity slot is absorbed into the state variable,
  whose stride covers the full merged state.
- `get` uses the naming of the ParamFunction calculus (`gradient("x")`,
  `laplacian("v")`): a variable is designated by its model_type symbol,
  `get("t", args)`.
- `PhaseSpaceFlowApproximationSpace`: the two names are the two non-reserved
  symbols in order, not hardcoded to "x"/"v", so a phase-space ODE uses its
  own convention (canonical "q"/"p"). Default "q_p_mu"; `"x_v_mu"` for the
  historical names. Position and velocity/momentum share `state_dim` (true of
  every Hamiltonian system in the codebase). `.step`
  (`basic_discrete_ode_nets.py`, `symplec_discrete_ode_nets.py`) is composed
  with `ParamVecFunction.self_compose`, already generic over any number of
  state variables: only the array/named-args translation and the
  merged-vs-split convention differ from `FlowsApproximationSpace` (e.g.
  `SymplecticEulerFlowSep`).

### One base for the four flow spaces (2026-10-04)
- `_FlowSpace` holds what the four spaces had in four copies: `get`,
  `compute_ndof`, the `.step` check, the step-as-variable and
  step-composed-`rollout`-times variables, and `_trajectory` (a `lax.scan`
  with the initial state prepended). Each `rollout_trajectory` is now only its
  `advance(carry) -> (carry, out)`; the time-dependent and autonomous variants
  differ by `*time`, `(t,)` or `()`. Measured: eight integration examples
  print identical output, three training examples identical losses.
- A raw-callable model reads `[state, t?, mu]` (the conditioning after the
  state, as `InvertibleNet` expects) in training (`rolled_fn`) and in
  `rollout_trajectory`. The latter used to send `[t, state, mu]`; no caller
  passed `t`, so nothing measured changed.
- Two meanings of `t` (2026-10-29). For a flow with a `.step` (a scheme),
  `t` is the current time of the step and advances by the flow's `dt`, in
  `rollout_trajectory` and in the training rollout alike (the one-step
  spaces used to keep it at `t0`, the multistep ones already advanced it).
  For a raw callable (a continuous flow network), `t` is a conditioning
  input, the same at every call. The raw model reads `[state, t?, mu]`
  while the space's args are in model_type order `[t?, state, mu]`; both
  docstrings say which one they describe (they were reported as
  contradicting each other: they describe two different arrays).
- `rollout_trajectory` is compiled (2026-10-29). It ran eagerly and built a
  fresh closure for its `lax.scan` at every call, so every call retraced
  the field (4 field traces per call measured on RK4, call after call). One
  module-level `_jit_rollout(owner, space, args, n_steps)` serves the four
  spaces: the class and static fields come through `owner`'s treedef, the
  weights as leaves, `n_steps` is static. The body is each space's
  `_rollout`. Second call with the same shapes: no retrace.
- `_model_ndof` without a model `ndof` counts `n_trainable` (declared
  trainable leaves): it used to sum every leaf, frozen ones included.
- `rolled_fn` is a method. It used to be a bound method stored in `__init__`,
  which lands in `aux_data` and compares by identity, the trap described for
  the density-flow dispatchers.
- `.step` receives its args sliced in `model_type` order, which is its own
  `f_type` (checked). The previous code passed `t?, state, mu` whatever the
  layout, dropping `v` in the kinetic one.
- Open: `FlowsApproximationSpace.size_models = sum(dims)` is `dim + params_dim`
  while the rolled trajectory has `rollout * dim` entries; a test pins the
  current value.

### `idx_current_flow` is a property (sequential flow training)
- Sequential flow training expresses a role that changes over time (flow `i`
  is learned, the others fixed). The previous version moved the frozen models
  into `aux_data` (`"frozen_models": models[:idx] + models[idx+1:]`, a
  partition written inside `tree_flatten`), which made every frozen network a
  compile-time constant written into the HLO: the graph grew with the number
  of flows. Declaring the role instead keeps every model in `children`: passed
  as arguments, the graph stops growing, and `auto_partition` still hands the
  optimiser the current flow alone.
- The ~20 call sites that write `space.idx_current_flow = i` work unchanged,
  which is why it is a setter rather than a method they would all have to
  call.
- `_declare_current_flow` is a no-op before `models` exists: two subclasses
  set `idx_current_flow` before `super().__init__` because their
  `compute_ndof` reads it, and call it again once the models are in place.
- Only the composed-flow spaces (density transport) read it; the single-flow
  spaces leave it at 0.

### `stack_flows_for_scan`
- Stacks the leaves of flows `0..upto_idx-1` on a new leading axis, in reverse
  application order by default (innermost composition first), so a backward
  composition unrolled as a Python loop (traced graph linear in the flow
  index) becomes one scanned stage.
- The flows must be architecturally identical (class, leaf
  count/shapes/dtypes); strict treedef equality is not required, because
  functionally identical flows differ by the identity of their static aux
  (activation/embedding instances). The first stacked flow's static aux is
  reused for every stage. Returns None otherwise, and the caller falls back to
  the unrolled loop.

### Rollouts
- The training rollout returns a flat `(rollout * dim,)` trajectory (states
  after 1, ..., rollout applications concatenated), so a rollout loss can
  supervise every intermediate step instead of only the endpoint; kept flat
  (not `(rollout, dim)`) to match the ParamVecFunction convention
  (`ParamVecFunction.self_compose_traj`).
- A model exposing its update rule as a ParamFunction
  (`SymplecticEulerFlowSep.step`) is composed `rollout` times through
  ParamFunction algebra instead of looping raw calls.
- `rollout_trajectory` makes exactly one model call per scan step, advancing
  one physical dt whatever `self.rollout` (a training-only parameter);
  `n_steps = int(tf / dt)` simulates up to `tf`.

### Multistep spaces
- `MultistepFlowsApproxSpace`: `.step` operates on a window of the k most
  recent states exposed as k named variables (`"un"`, `"unm1"`, `"unm2"`),
  each of size `dim` (not `dim * k` as one merged blob). Multistep schemes
  (`AdamsBashforth2Flow`, `AdamsBashforth3Flow`, ...) are then written purely
  in ParamFunction algebra (`arg(ref, "un")`, `pullback`, `+`, `*`) like
  single-step schemes, with no array slicing: the space's
  `rollout_trajectory`/`create_variables` shift the window (`unm1 <- un`, `un
  <- un_next`), the scheme only computes the new value. Intended foundation
  for structure-preserving multistep schemes (multistep symplectic
  integrators), which need heavier algebra (derivatives, Hessians) and gain
  most from staying symbolic. `window0` comes from
  `bootstrap_multistep_window` (`basic_discrete_ode_nets.py`); `model.dt`
  advances time for time-dependent models.
- `MultistepPhaseSpaceApproxSpace` combines that windowing with the q/p split,
  for structure-preserving multistep schemes
  (`DegenerateVariationalIntegratorFlow`) whose potentials (theta, H) take
  position and velocity/momentum as separate named variables, so the scheme
  never slices a merged window variable. Naming: (`pos_var`, `vel_var`) for
  the most recent step, suffix "m" one step back, "mm" two steps back, e.g.
  `"q_p_qm_pm_mu"` (matches `PhaseSpaceFlowApproximationSpace`'s default
  naming). `model.step` returns the merged `[q_next, p_next]`, split back into
  (q, p).

## Shock fitting (`shock_fitting_approximation_spaces.py`, 2026-10-17)

- `ShockPostProcessing` is a class with value equality, not a
  `lambda y, t, x: s0 + (t - t0) * y`: post-processings sit in the
  `aux_data`, and a fresh lambda makes two identical spaces compare unequal.
- `cell_indicators` sorts the lines pointwise (`jnp.sort` on the stacked
  positions): cell `k` lies between the `k`-th and `(k + 1)`-th lines in
  sorted order, so crossing lines (merged shocks) still cover the domain once,
  for any K. The first version kept the lines in their own order, a middle
  cell being `H((x - s_i)(s_{i+1} - x))`, true in either order: exact for
  K <= 2, but with K >= 3 a single crossing made two middle cells overlap
  (`s_2 < s_1 < s_3`: cells `(s_2, s_1)` and `(s_2, s_3)`). For K = 2 the two
  versions are bitwise identical (min and max are the sorted ends; the middle
  product is unchanged when both factors swap sign).
- The helpers (`heaviside`, `cell_indicators`, `piecewise`, `coordinate`) are
  public: the residuals of `physical_models/temporal_pde/shock_fitting.py`
  rebuild the cells from the shock variables.

### The four rollouts through the engine (2026-11-05)
- `_trajectory` is gone; each `_rollout` is a step adapter for
  `utils.rollout.rollout_steps` (window shift with `observe` = newest slot,
  `(q, p)` split, raw callable reading `[state, t?, mu]`). Results bitwise
  equal, primitive histograms equal to the phase-1a reference.
- `rollout_trajectory(space, ...)` is called with `space is self` in
  practice, and `_jit_rollout(owner, space, ...)` flattened the same space
  twice: 47 us each on a small RK4 space, most of the 101 us per call at
  n = 1 (hand-written jit(scan): 5 us). `_compiled_rollout` passes None for
  `space` when it is the owner: 55 us. The rest is `ScimbaPytree.tree_flatten`
  (the `models` list is re-examined by value at every flatten).

## Density flows fitted on data (`densityflow_approximation_spaces.py`, 2026-11-12)
- The neural map of a window and
  the maximum likelihood of samples are fits of the CURRENT flow, written next to
  the Lagrangian-PINN path (which is untouched): `with_current_flow(idx, warm)`
  (a copy, models copied so the role marks are not set on `self`'s models; the
  new flow starts from the previous one), `fit_backward_map(points, targets,
  weights)` (`sum w |B_idx(z) - Z|^2`, the current flow alone),
  `fit_max_likelihood(samples, weights, probes)`, `density_at`,
  `current_backward_map`. Training: `train_pytree` (optimizers NOTES).
- MLE needs a SIGNED log-determinant: with `log |det|` the current flow folds,
  the density covers the samples twice and the likelihood grows without bound
  (OU case, 1D: mass 2.4 then 2.9, `min B' = -44`). `log_det_barrier` (linear
  below `floor`, bounded at `-cap`) at the samples, plus
  its fold part `max(floor - det, 0) / floor` at `probes` (folds between or beyond
  the samples, which the likelihood does not see: mass 10 with one narrow spike,
  measured). L-BFGS still finds narrow folds between probes at 200+ epochs; AdamW
  (lr 1e-2, 300 then 100 steps) did not on the OU campaign.
- FIXED 2026-11-12 (user request): `compute_density_classic` (and the inference
  densities, both spaces) called `initial_density(x, *args[dim:])`, the state dimension
  used as an index into the tuple of inputs (1D: `mu` or `t` passed, 2D: nothing even
  with `params_dim > 0`). Now `initial_density(x)` in every dimension (passing `mu` when
  sized broke 4 invertible-space tests with `params_dim=2` and a one-argument datum: the
  library relied on `(x)` from 2D on); a parametric datum is not supported. The
  Lagrangian-PINN examples see the same call. Test `test_densityflow_datum.py`; `lagrangian_pinn_diffusion_multiflow.py` and
  `..._rotating_transport.py` give bit-identical best losses before / after.
- Per sub-flow recompilation: `idx_current_flow` is static, so every window
  compiles its fit and every program that carries the bulk (the sub-flows
  below).

## Sub-flows fitted on whole trajectories (`densityflow_subflows.py`, 2026-11-18)
- The space's SECOND function, additive: `sub_flows(base)` returns a `SubFlows`
  state and `fit_trajectories(traj, flows, loss, ...)` trains its next flow. The
  Lagrangian-PINN path (`models`, `idx_current_flow`, `create_variables`, the
  `compute_*`, `with_current_flow`, `fit_backward_map`, `fit_max_likelihood`)
  is not read nor changed and the space's fields are the same (treedef
  unchanged): the two PINN examples give bit-identical best losses before and
  after (0.0385792; 5.04365337e-8, 4.01666842e-8 and the classic PINNs).
- `SubFlows`: the models' leaves STACKED (`stack`, a `trainable(False)` field),
  `n_fitted` a jnp int32 (dynamic), `t_windows (n, 2)`, `base`. Every
  evaluation is a masked scan over the `n` flows (flow `i` active when `i <
  n_fitted` and, at `t`, when its window started; continuous flows read
  `min(t, t_{i+1}) - t_i`). A fit = `fit_sub_flow` (module-level jit around
  `train_pytree`): the model `stack[n_fitted]` (warm: `stack[n_fitted - 1]`) is
  the optimiser's parameter, the `SubFlows` is DATA (no gradient), the result is
  written back with `at[].set` and `n_fitted + 1`. Measured: windows 2..10 of a
  run compile 0 programs; a whole run of windows in `lax.scan` is ONE program.
- TRAP (stacking): the `idx_current_flow` setter puts a `trainable(model,
  False)` barrier on every model but the current one, so the models' treedefs
  differ (`n_role`). `_stack` flattens a COPY of model 0 re-declared
  `trainable(..., True)` as the template and checks the other models leaf by
  leaf (shapes); stacking under a barrier treedef would have made the extracted
  flow untrainable silently.
- `AnalyticBase` holds a function and no array: it lands whole in the
  `aux_data` of `SubFlows`, so it defines `__eq__`/`__hash__` on the function
  (CLAUDE.md, nested pytree without leaves). `BulkBase(bulk)` keeps the bulk's
  arrays as children (a remap of the same structure is the same program).
- Losses (`TrajectoryLoss`), `"auto"` = `trajectories.deterministic`: the
  regression of the DIRECT flow (closed-form inverse of the model, relative to
  `sum w |x(t_j) - x(t_s)|^2`) or of `S` itself (`direction="backward"`, models
  without inverse such as an `add_id` MLP); the likelihood `-sum w [log f_prev(S
  x) + log |det grad S|]`, `f_prev` = the fitted flows (t = None) then the base.
  The determinant is the model's own `log_abs_det_jacobian` when it has one
  (not with `add_id`), else `slogdet(jacfwd)`. No fold barrier in the
  likelihood: the gated coupling flow is invertible by construction (an `add_id`
  MLP on samples should keep using `fit_max_likelihood`, P5).
- Which recorded times enter: a continuous space all `t_j > t_s`, a discrete
  one the end; the time weights `tw` are a dynamic input of `fit_sub_flow` (the
  adaptive fit's horizons); `fit_sub_flow` writes the window `[t[0], last t_j
  with tw_j > 0]`.
- Parametric spaces (`mu`) are refused: the trajectories carry no `mu`.
- `fit_trajectories_adaptive` (2026-11-18, the user's rule from the neural DF
  paper; replaces `ProgressiveFlow`, deleted): ONE recorded trajectory, flow `k`
  trained on `(t_k, H]`, `H` grown by `step` (warm from the previous `H`), while
  its final TRAINING loss on its own window is `<= tol`; at the first failure
  the window backs off to the last good `H` (= `t_{k+1}`) and a NEW flow (the
  space's model `k + 1`, `warm=False`) starts there. Regression: the local task
  `x(t_k) -> x(t)` on the recorded data (not the composed push of `x_0`: the
  frozen flows' error does not enter the criterion), absolute MSE per
  component (`TrajectoryLoss(scale="absolute")`), `tol` 1e-5 by default.
  Written on `SubFlows` / `fit_sub_flow` only: the data are rolled on the host
  so that `t_k` is index 0 (earlier times weight 0), same shapes for every
  window and horizon, so ONE training program; the capacity is the number of
  the space's models (a warning when exhausted). A fresh flow failing at its
  first horizon halves `step` (kept halved for the next windows); below
  `step / 64` the fit stops with a warning. Likelihood: the training NLL per
  sample against `tol` in nats, no default (an NLL has no absolute scale, the
  rule is the user's to decide; the former `"delta"` rule measured the
  entropy change of `f`, plan "P8 results").
- Compression pass (2026-11-18, behaviour bit-identical: flows, losses, pushes,
  adaptive histories and the example's printed errors compared old/new, regression
  and likelihood, discrete and continuous; the PINN examples identical). Removed
  options no test or example used: `fit_trajectories(time_weights=)`,
  `fit_trajectories_adaptive(loss_scale=, min_step=, verbose=)` (the adaptive
  regression is always absolute, the floor is `step / 64`). Both fits share
  `_sub_flow_fit` (mu check, `"auto"`, `TrajectoryLoss`, `fit_sub_flow` settings).
  `SubFlows.push` / `backward` / `log_density` are one masked scan (`_compose`,
  `reverse=not push`); `_stack` stacks the leaves with `stack_pytrees` and indexes
  with `take_slot` (`stack_flows_for_scan` of the PINN path is not reused: it takes
  the barrier treedef of model 0, the trap above, and returns None on mismatch).
  `BulkBase` is an `AnalyticBase` whose `density` reads the bulk (value equality
  restored to the pytree's own). Host stacking: the example's adaptive case
  compiles 4 programs fewer (15 -> 11).


## Sub-flow fit as a projection (`_project_sub_flow`, 2026-11-18)

- The regression of a sub-flow is a projection, not a hand-written loop (rule:
  every fit goes through a `Projector`): the projected space is a one-flow
  `DensityFlowApproximationSpace`, its `var_backward` is `S(x; t_loc)`, and a
  `CollocDataResidual` pins it to the start `z_0` of each trajectory. ENG by
  default (small networks, 100 epochs).
- Fixed sizes (one program for every window): a continuous window keeps every
  recorded time; a time with `tw = 0` becomes the start at `t_loc = 0`, a pair
  the exact flow satisfies -- a gated flow is the identity there, so its
  residual and its gradient are exactly zero. A discrete window reads its last
  weighted time.
- The point weights `w` are not read: a data residual is a plain mean, so the
  fit assumes equal weights (the Gauss points of a uniform mesh). A
  non-uniform `vol` would need a weighted data residual.
- The likelihood keeps `train_pytree` (no residual to project).


## Fuse-PINN nodal overlap windows (`nodal_overlap_windows.py`, 2026-11-21)

- A port of the weight functions of Appendix A.3.2 of Pamela et al.,
  arXiv:2611.18409 (Fuse-PINN): one window per mesh vertex, `u = sum_i w_i N_i`
  on each parent triangle of the vertex. Used through
  `FiniteBasisApproximationSpace` unchanged: FEM-NN is an FBPINN whose windows
  are barycentric/median overlap weights instead of Cartesian bumps. No new
  space class; no __init__ export (the folder exports nothing).
- The step function `T` MUST saturate at exactly 0 and 1 (paper, after Eq 32):
  a non-flat pseudo-tanh leaves weight tails that the training compensates
  with huge network values. It is the `_flat_bump`/`where` pair; both branches
  agree to all orders at the switch, so the weight stays C-infty per element.
- Cross-edge continuity mechanism, and the reason for the strange
  median-transition formulas: on a triangle edge the median blends (TL, TR, T1
  with `3t`) are FLAT-zero (all derivatives), so the weight of an edge corner
  reduces to shared quantities only (distance to the node, shared edge
  midpoint). Direct test: both adjacent triangles agree to 1e-12 on the edge.
  A finite-eps crossing probe shows O(eps) one-sided slope differences (the
  median transitions of the two elements differ inside), 0 in the limit: the
  FD test asserts decay, not equality at fixed eps.
- Vertex pairing trap: `np.roll` of the (3,2) corner array rotates corners
  into slots, it does not select corner k into slot 0, so a roll-based weight
  list swaps the weights of corners 1 and 2 (measured: the far corner got
  weight 1). The `_cyclic(m)` gather keeps weight m with corner m.
- The structured unit-square factory is TAG-FREE on purpose: the FBPINN
  window contract is `windows(x, i)`, with no element index, and point
  location is host-side eager work the traced path cannot afford. The
  containing triangle is floor/clip arithmetic on the regular lattice, and the
  exact saturation makes the dense per-node window list exact (only the 3
  containing-triangle corners are nonzero). General triangulations need
  element-tagged sampling, deliberately deferred (see the module docstring).
- Validation scale (2026-11-21, Mac, CPU): Poisson `-Lap u = 2(x(1-x)+y(1-y))`
  on `[0,1]^2`, 9 nets `[2,8,8,1]` (945 params), ENG via the default
  `Projector`, 400 epochs, 512 colloc / 256 bc: wall 6.5 s, final loss
  6e-7, rel-L2 vs exact 5e-4; nodal values match the Q1 `EllipticFEscheme`
  dofs on the same lattice within the Q1 error.
- The per-node ENGD preconditioner needs no new code path: `Projector(...,
  block_diagonal_preconditioning=True, n_subdomains=n_nodes)` slices the ENG
  Gram into one block per model (equal block sizes: all nodal nets identical,
  the optimizers cut at `ndof = P // n_subdomains`). Used by the example
  `laplacian_2d_fuse_pinn.py` (16 blocks of 105^2 instead of one 1680^2 Gram).
  This is the block form of the paper's per-node ENGD (A.5); what it does NOT
  reproduce is the paper's epoch loop with neighbours cached/detached -- the
  gradient here still sees all parameters. It matched the method well enough
  for the validations recorded above; the full Jacobi sweep (via the
  optimizers' `partition` hook) stays a follow-up if measurement ever shows
  the stale-neighbour coupling matters.
- Loop measurements (2026-11-21, same case, Mac CPU, benchmark script in
  `.agents/episodes/fuse_pinn_scan_benchmark.py`): `project` (chunks of 20
  scanned epochs, per-epoch progress traffic) 39.2 s for 100 Fuse-PINN
  epochs; `project_scan` (ONE lax.scan, no progress traffic) 17.4 s with the
  IDENTICAL loss history (same key; bit-equal final loss also at
  scan_chunk=100, so project vs project_scan is a pure dispatch/traffic
  difference). resample=False saves 2.5 s more. `project_scan` is what the
  example now uses; `project` keeps its role when a progress bar matters.
  The block-diagonal preconditioner's python loop (`for i in
  range(n_subdomains)`, 16 sequential eigh plus a dense lstsq of the
  preconditioned system) is NOT the cost at this scale: full-Gram
  `project_scan` 16.6 s vs block-diagonal 17.4 s, same accuracy. Vmapping
  it would only matter at many more nodes.
- Block-loop parallelisation investigated and DECLINED (2026-11-21, benchmark
  `.agents/episodes/fuse_pinn_block_benchmark.py`): vmap-batching the 16
  per-node eigh (`jnp.diagonal` view + vmap + einsum products, no block_diag
  materialisation) is mathematically equivalent, but at 16 nodes the wall is
  identical (16.9 s vs 16.6-17.1 s per 100 epochs: the 16 eighs are ~1e6 flops
  each against ~1e10 flops/epoch of Gram, jacobian and QR) AND it is not
  bit-identical (fp reassociation through the batched eigh/GEMM changes the
  lstsq solution; the trajectory moves: final loss 5.8e-7 vs 6.7e-7, same
  accuracy class). Not worth perturbing the shared optimiser for zero gain;
  revisit at many more nodes. The paper's LITERAL per-node direction
  (skipping the preconditioned full-system solve) failed to train (loss
  stuck at 1.1e2 vs 6.7e-7): the left-preconditioned full solve carries real
  information the naive block inverse does not.
- Compile/exec split measured (same protocol, cache cleared vs cache hit):
  the `project_scan` window is pure execution (fresh 17.10 s vs re-run
  17.11 s, identical losses); ALL JAX compilation happens inside
  `Projector` construction (build fresh 0.90 s vs re-build 0.02 s).
  Fuse-PINN: ~0.9 s compile + ~17.1 s execution per 100 epochs
  (0.17 s/epoch); classic PINN: ~1 s build (noisy) + ~0.55 s execution.
- Dof-matched example comparison (2026-11-21, user request): the first version
  compared 1 x MLP[28,28]-class ([32,32], 1185 params) against 16 x [8,8]
  (1680 params), biased. Now one MLP [28,28] (925) against 25 x [4,4]
  (25*37=925), same lattice problem, 100 epochs, project_scan. Measured:
  PINN 0.61 s / loss 2.11e-9; Fuse-PINN 28.22 s / loss 6.13e-6. At equal
  capacity on one device the nodal blend costs ~45x: the per-point window
  list and the blend's Jacobian/Gram path are the price of locality; the
  payoff is per-node independence (the paper's parallelism target).
  MLP param count for reference: hidden [h1,h2] is 3*h1 + h1*h2 + 2*h2 + 1.
- Window scatter patch, 2.2 x on the training wall (2026-11-22): the dense
  window list was built by `sum(where(ids == j, w, 0))` per window -- n_nodes
  masked sums per point, INSIDE the traced blended-residual and its Jacobian.
  A single `.at[ids].set(w)` scatter + one gather per window is
  value-identical (bitwise on 2000 jitted points), traced-slimer.
  A/B, one process, two trials each, same key: where-sum 49.3-50.2 s,
  scatter 22.1-22.3 s, for 100 dof-matched epochs (25 x [4,4], ENG blocks,
  2000 colloc). The two traced programs nevertheless converge to slightly
  different losses (7.34e-6 vs 5.04e-6, deterministic per variant, same
  accuracy class): XLA fusion/FMA choices differ between compilations, and
  100 epochs of ENG+Armijo amplify ULP differences. Report either loss as
  environment-detail, not as quality difference.
- Optimization knobs measured dead on this config (25 x [4,4], 925 dofs,
  `.agents/episodes/fuse_pinn_optim_path_benchmark.py`): MFENG (matrix-free
  CG + native block preconditioner, blocks only) had not finished ONE
  100-epoch training after ~9 minutes vs ~50 s baseline -- abandoned;
  `gram_assembly="gemm"`: same wall; 512 instead of 2000 colloc: SAME wall
  (22.3 s) and 1000x worse loss -- the epoch cost is parameter-proportional
  (the 925-column residual Jacobian), not point-proportional, so reducing
  collocation buys nothing; resample=False diverged on the [4,4] config
  (loss 445) where it converged on the earlier [8,8] config -- do not
  present it as a safe speedup.
- The structural lever this points at (not done): with flat saturation,
  each collocation point's residual depends on only 3 of the n_nodes nets,
  so dF/dtheta has ~3/25ths of its columns active per point; a
  block-sparsity-aware Gram assembly would change the scaling from
  (P, P) to per-node blocks. That is shared-machinery surgery, deferred
  until a scaling study justifies it.
- Timing correction (2026-11-22): the machine sat in low-power mode for most
  of the optimisation session, so the ABSOLUTE walls recorded above are
  roughly doubled (where-sum baseline 49-50 s -> 26.3-26.6 s at full power;
  scatter 22.1-22.2 s -> 12.2 s; example Fuse wall 28.2 s / 23.1 s ->
  12.1 s). All RATIOS survive (scatter speedup 2.15 x, dof-matched example
  ratio ~21 x, 512-vs-2000 colloc equality, MFENG abandonment: still
  unfinished after minutes), and the losses are power-independent
  (deterministic, identical). Dof-matched full-power pair for the example:
  PINN [28,28] 0.57 s / 2.11e-9 vs Fuse 25x[4,4] 12.10 s / 6.52e-6.
- Three-way dof- and inventory-matched comparison added to the example
  (2026-11-22, full power): PINN [28,28] (925) 0.52 s / 2.11e-9; FBPINN
  25 x [4,4] with Cartesian raised-cosine windows (925) 19.46 s / 3.48e-6;
  Fuse-PINN 25 x [4,4] with nodal triangle windows (925) 11.86 s / 7.07e-6.
  Same net inventory, only the windows differ: the Fuse weights BEAT the
  FBPINN on wall (~1.6x) -- the raised-cosine bumps overlap everywhere
  (no exact-zero regions), so their traced window list has no sparsity to
  exploit, while the triangle weights' flat saturation does -- but converge
  less far at the same epoch budget (3.5e-6 vs 7.1e-6, same class). Both
  nodal spaces lose to the single net on one device (~20-40x), consistent
  with the parameter-proportional Gram/Jacobian cost.
- Frequency knob and the k >= 2 stall, resolved (2026-11-21): the example's
  exact solution is now sin(FREQ pi x) sin(FREQ pi y) with FREQ = 2 and a
  shared 300-epoch budget. At FREQ = 2 BOTH nodal spaces (Fuse and FBPINN)
  sat at their initial loss ~1.9e3 forever with the default ENG+Armijo
  settings, on 100 or 400 epochs and with L-BFGS too. Diagnosis ladder:
  (1) not representability -- a static L2 fit of the exact solution in the
  raw blend (windowed MLPs, Adam, pure jax) reaches 1.5e-4 relative at k=2
  and 6.6e-4 at k=3, so the 25 x [4,4] space is fine; (2) it is Gram
  conditioning: f carries (k pi)^2, the initial loss is ~17x the k=1 one,
  and with the fixed default damping every Armijo step is rejected.
  `adaptive_matrix_regularization=True` (x10 on a rejected Armijo step,
  x0.5 on an accepted full step) restarts the descent at no measurable
  cost: k=2, 300 epochs, 2000 points, full-power example run -- PINN
  [28,28] 0.49 s / 1.4e-7, FBPINN 25 x [4,4] 8.56 s / 1.4e-2, Fuse-PINN
  25 x [4,4] 10.81 s / 1.5e-1. Note the standing of the windows flipped
  with the frequency and budget: at k=2/300 epochs the Fuse triangle
  weights are ~1.3x SLOWER than the Cartesian raised-cosine windows
  (the k=1/100-epoch run had the Fuse weights ~1.6x faster); wall
  comparisons between window families are budget-dependent, only the
  single-net dominance and the dof-matched setup are stable.
- Optimiser sweep around ENG's damping (2026-11-21, k=2, Fuse 25 x [4,4],
  300 epochs, 2000 points): nothing robustly beats the DEFAULT adaptive
  rule (x10 on a rejected Armijo step, x0.5 on an accepted full step).
  strong-wolfe + adaptive loses (loss 4.6 after 100 epochs at 9x the
  armijo wall); faster shrink rates (x0.25 to x0.01 per accepted full
  step) look like big wins on lucky key streams (min 3.4e-2 vs 1.4e-1)
  but fall back to par averaged over 3 seeds (min ~5e-1 both, finals
  worse); `relative`/`diag` matrix_regularization_scaling do not cross
  the k=2 stall at all (even with adaptive, `diag` sits at 1.5e3); a
  hand-tuned fixed eps=8e-4 works on the seed it was tuned for and
  stalls on the next one, so no fixed eps is trustworthy here. The
  example keeps the plain default adaptive setting.
  (Earlier the same day: Adam pre-warm, 100 + ENG 200 vs pure ENG 300,
  is strictly worse on all three spaces -- Adam leaves the ~1.9e3
  initial loss essentially untouched for every lr tried (1e-3 to 2e-2)
  and costs ~10x ENG's per-epoch wall on this space.)
- Topology sweep at ~1k dofs (2026-11-21, k=2, 300 epochs): coarse-but-fat
  beats fine-but-small on BOTH window families, robustly over seeds.
  Fuse: 9 nodes (2x2 lattice) x MLP [8,8] = 945 params -> final 3.4-3.7e-4
  over 3 seeds, 5.0 s; 16 nodes x [6,6] = 1072 -> 8.3e-1 (the odd one out,
  between the two regimes); 25 nodes x [4,4] = 925 -> 0.5-1.6e-1, 10.6 s.
  FBPINN shows the identical ordering (3x3x[8,8] = 945 -> 9.5e-5 vs
  5x5x[4,4] = 925 -> 7.7e-3). Interpretation: per node, the block
  Gauss-Newton system of a [8,8] net is far better informed (more dofs
  per window reach), while the extra cross-window blending of finer
  lattices adds coupling the same epoch budget cannot resolve. At k=3
  the gap widens further (9x[8,8]: 1.5e-2 vs 25x[4,4]: 28-52e0), so the
  coarse-but-fat advice holds beyond k=2 as well. The example's nodal
  spaces now use N_CELLS=2 with [8,8] nets (dof-matched trio with the
  [28,28] PINN and inventory-matched FBPINN vs Fuse); new full-example
  numbers: PINN 0.48 s / 1.4e-7, FBPINN 2.60 s / 4.4e-5, Fuse 5.06 s /
  2.6e-4. The locality narrative of the paper is weakest at this
  resolution (a 2x2 lattice's windows span half the domain), but the
  FREQ knob and the README note make the trade explicit.
- Example reverted to the k=1 default shape (2026-11-22, review pass):
  FREQ=1, trio PINN [28,28] / FBPINN 5x5 / Fuse 4x4-lattice, all 25
  nodal nets [4,4] (925 dofs each, inventory-matched). Plain Armijo with
  the default Gram damping everywhere -- the adaptive rule was a k>=2
  story and is NOT needed at k=1 (verified: no stall). Full-power
  numbers, 300 epochs, 2000 points: PINN 0.43 s / 5.5e-10, FBPINN
  12.6 s / 8.0e-7, Fuse 10.4 s / 2.3e-6 -- at k=1 the triangle windows
  trace FASTER than the raised-cosine bumps (flat saturation gives
  exact-zero regions; the bumps overlap everywhere), a standing that
  flipped at k=2/300-epochs, so window-family wall comparisons stay
  budget-dependent; the single-net dominance is the stable datum. The
  k>=2 stall and the coarse-but-fat advice stay recorded in the README
  section of the example.
- `test_fuse_pinn_poisson.py` reworked as a pure smoke test per the
  minimal-size test rules (2026-11-22), 18 s -> 4 s and NO accuracy
  assertion: 2x2 lattice, nets [2,2], 2 epochs, 16/8 points,
  resample=False, ONE training shared by a module-scope fixture (it was
  trained twice before, once per test). It runs the whole path
  (windows -> windowed space -> ENG project_scan -> pointwise
  evaluation) and pins the lattice against the Q1 FE oracle (same vertex
  count; the FE branch stays so a lattice regression fails loudly).
  The convergence numbers that used to live in it (rel-L2 1.6e-2 vs the
  exact solution, nodal values within 1.6e-2 of the Q1 dofs at 50
  epochs -- saturated at the interpolation error, probed before
  freezing) stay recorded here: they were measured, not asserted.
- Window-factory dedup (2026-11-22): the identical `_bump_1d` closures
  of `make_mesh_window_function` and `make_ball_window_function` moved to
  one module-level `_raised_cosine_bump(t, overlap)`; raw windows
  verified bit-identical on the disk O-grid (inside the disk only: the
  petal local frames are nan outside it, before and after) and the ball.
  The Cartesian factory keeps its own bump: its transition is centred in
  physical cell coordinates, not the reference cell, and the two forms
  would only relate through an opaque change of variables.
