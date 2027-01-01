# nonlinear_approximation/model_class: design notes

Docstrings say what a ParamFunction operation does; this file says why.

## `ParamFunction` (`funcparam.py`)

### Memoized evaluation (`ParamFunction.__call__`, `_ACTIVE_EVAL_CACHE`)
- The operator algebra (`+`, `*`, `<<`, `gradient`, `inverse`, ...) builds an
  expression DAG whose closures re-evaluate their operands at each reference.
  A subexpression shared by several parents (a Newton solve reused by both
  stages of a Verlet step, the `k_i` of an RK scheme) was re-traced once per
  reference, inflating trace/compile time: measured up to x5 on
  `VerletFlowNonSep`.
- ParamFunctions are pure, so the root call opens a per-call cache keyed on
  (node identity, argument identities): every shared node is evaluated once
  per distinct argument tuple. The cache is discarded when the root call
  returns. It is a `ContextVar` (not a module global) so that concurrent
  evaluations in different threads/tasks each get their own cache; it is
  `None` outside any evaluation and a dict `{(id(node), *ids(args)): (value,
  args, node)}` during one.
- Each entry keeps `args` AND `self` alive, so that no id in its key can be
  recycled while the entry lives. `args` alone is not enough: composed
  operators build throw-away nodes during evaluation (`ParamVecFunction.curl`
  makes a fresh `jacobian` node on every call); once such a node is collected,
  CPython may hand its address to the next one, the key collides with another
  node's entry and the cache silently returns someone else's value. It only
  happened when the allocator reused that address: a one-in-three flake rather
  than an outright failure.

### Promotion (`CANONICAL_VARS`, `_infer_common_f_type`)
- `CANONICAL_VARS` orders variables when two f_types are promoted (`f(x,mu) *
  g(t,x,mu) → h(t,x,mu)`). It can be overridden before building a model, e.g.
  `fp.CANONICAL_VARS = ["x", "v", "t", "mu"]` (Vlasov convention). Examples:
  `("x_t_mu", "v_mu") → "x_t_v_mu"`, `("x_mu", "t_x_mu") → "t_x_mu"`,
  `("t_x_mu", "x_mu") → "t_x_mu"`.

### Composition combinators
- `compose`/`<<` with a bare ParamFunction or callable treats self's entire
  argument list as one slot (unary `f(g(x))` pipelines); no argument-name
  scanning, the caller guarantees the shapes. With `inverse=True`, `g`
  receives the raw output array of self.
- `substitute` (also `f << {"v": v_new}`, `compose({"v": v_new})`) targets
  specific named variables: the pattern of staged schemes (leapfrog,
  multi-stage RK, the `k1..k4` of RK2/RK4) where one physical variable (e.g.
  `v`) is updated mid-computation while `x`, `mu`, ... pass through. `inverse`
  is not supported with a dict.
- `pullback` maps self entirely into an outer signature (union of the
  substitutes' dims/f_type, promoted as `ParamVecFunction.cat` promotes its
  operands). It lets a k-step multistep scheme (a vector field `F(x, mu)`
  evaluated at k past states) stay pure ParamFunction algebra:
  `F.pullback(x=un, mu=mu_outer)` pulls F back through each named window slot
  of an outer `"un_unm1_..._mu"` signature, instead of slicing a concatenated
  array. Also useful when a sub-model's signature does not match the one it is
  embedded into (a field network over `"x_mu"` in a residual over
  `"t_x_v_mu"`).
- `drop` is only safe when self never reads `var`'s incoming value: the
  textbook case is the `wrt` slot of an `inverse` result, which Newton always
  overwrites before evaluating the residual. It turns an `inverse()` result of
  f_type `"cand_un_unm1_mu"` back into a plain `"un_unm1_mu"` function, with
  no pullback/dict bookkeeping at the call site.
- `compose_with_mx`: `h = self ∘ g` takes g's dims and f_type (h takes g's
  inputs); `h = g ∘ self` takes self's.

### Signature extensions (`with_normals`, `with_local_size`)
- The wrapped function ignores the extra argument, so every existing form
  works unchanged; the slot lets a form that wants it reach it
  (`AbstractBoundaryWeakForm.local_size` for `h`). `domain_var` is the
  variable sampled on a bounded domain; pass the matching name if it was
  renamed (a `TensorizedSampler` built with `domain_vars=["q"]`).
- `h` is declared of dimension 1 and passed as a `(1,)` array: in this
  convention a dimension of 0 means the variable is absent (that is how `mu:
  0` is tolerated), so a genuine scalar must be a one-element vector.
- Both rebuild in the same class, not the base one: a scalar function keeps
  `.gradient`. Nitsche composes `grad u . n` and was the first boundary form
  to do so; Neumann and Robin never differentiate, which is why the base-class
  rebuild `with_normals` used to do went unnoticed.

### `freeze`
- `"model"` stops the gradient on the first argument (the nonlinear network
  parameters); `"dofsl"` on the linear DOFs captured in the closure (DG
  variables from `EllipticDGscheme.local_variables`). Spatial derivatives in
  `x` are always preserved.

### Removed commented-out code
- The `# DEPRECATED` commented-out `_check_arguments_ops`, `add_mf/add_ms`,
  `sub_mf/sub_ms`, `mul_mf/mul_ms`, `div_mf/div_ms` were removed on
  2026-10-03; they are in git history.

## Projections (`funcparam_vectorial.py`)
- `project_off` is matrix-free by design: `u - (f·u / f·f) f` costs two dot
  products, O(d) per point, and never forms the d×d rank-one matrix `f fᵀ /
  ‖f‖²` (O(d²)). It stays cheaper per application even when the projector is
  reused many times.
- `orthogonal_projector` builds the explicit matrix, for when the operator
  itself is needed: to compose operators, or to apply the same projector to
  many right-hand sides at once as one `P @ U` matmul.
- The denominator is `‖f‖² = fᵀf` (not `‖f‖`): that is what makes the map
  idempotent, a genuine orthogonal projector.

## Vector, field and scalar functions (`funcparam_matrix.py`)

### `ParamVecFunction.jacobian`
- Works for any vector-valued ParamVecFunction, not only a ParamFieldFunction:
  a Jacobian does not need `size` to match the differentiated variable's
  dimension, so there is no need to wrap a plain "vec" output of arbitrary
  size (the theta 1-form in `DegenerateVariationalIntegratorFlow`) into a
  ParamFieldFunction to reach it.

### `self_compose`, `self_compose_traj` (`_self_compose_scan`)
- Example of a step: a discrete ODE step `(x, v) -> (x_new, v_new)`;
  t/mu/n/dofsl pass through as conditioning.
- `jax.lax.scan` instead of unrolling `n` copies of `self` at trace time (an
  earlier version did, via named `substitute`/`self << {var: ...}`): the
  compiled graph and its reverse-mode AD (the jactheta/Gram-matrix computation
  of the ENG optimizer) no longer depend on `n`, since `scan` has its own VJP
  rule that does not unroll either. Trade-off: the composed rollout is no
  longer a symbolic `ParamFunction`, so no
  `.gradient("x")`/`arg()`/`substitute()` on the composed step, only numeric
  evaluation. Nothing in the codebase does that: the symbolic algebra builds
  the single uncomposed step (dU/dx, dH/dx), never on top of a rollout.
- `time_step` (2026-10-29): `None` keeps `t` a fixed conditioning input; a
  number, or a callable reading it from the space at call time (the flow
  spaces pass `attrgetter("dt")`), makes `t` the current time and advances
  it per application, carried next to the state in the scan.
- `self_compose_traj` returns `(n * state_size,)` (concatenated, not stacked):
  a ParamVecFunction of declared `size` is expected everywhere (loss
  splitting, jactheta/Gram reshape in the optimizers) to return a flat vector
  of exactly that length. Meant for a rollout loss supervising every
  intermediate step, not just the endpoint, which otherwise leaves early steps
  with a gradient diluted through the whole composition chain.
- Both go through `utils.rollout.rollout_steps` (2026-11-05). `self_compose`
  keeps the final carry (`keep="last"`) instead of stacking the n states and
  taking `[-1]`: same values, no stacked output.

### `ParamVecFunction.inverse` (Newton)
- Square system: `sum(dims[w] for w in wrt) == size`. `wrt="x"` matches a
  ParamFieldFunction's invariant (`main_var`'s dim == size); a
  ParamScalarFunction (size 1) needs `dims[wrt] == 1`.
  `ParamFieldFunction.inverse` defaults `wrt` to `main_var` instead of "x".
- Single `wrt`: the result (`ParamFieldFunction`, `main_var=wrt`) keeps the
  call signature of `self`, so it plugs in wherever `self` did. `b`, `x0` and
  `pin` are evaluated once at the outer call args before iterating, so `wrt`
  itself may be used as `b` or `x0` (via `arg(f, wrt)`) to mean "the value
  passed in", without that meaning shifting with the iterate. This is what an
  implicit scheme needs: implicit Euler solves `x_new - dt F(x_new, mu) =
  x_old` as `G.inverse(b=arg(G, "x"), x0=arg(G, "x"))` with `G(x, mu) = x - dt
  F(x, mu)`, the "x" passed to the result being `x_old` (`ImplicitEulerFlow`).
- `pin` holds other variables at a derived value instead of their raw call
  arg: needed when composing implicit stages, e.g. a second Newton solve that
  must hold an earlier stage's result fixed. Substituting it with `<<` would
  be wrong, since that result's formula reads its arguments afresh from the
  iterate, including the `wrt` slot being varied (`VerletFlowNonSep` pins "v"
  to the first stage's solution while solving for "x").
- Several `wrt`: for a coupled system whose unknowns are not real state
  variables of `self`, e.g. a Newton candidate `[q_next, p_next]` split into
  throwaway names `["cq", "cp"]` rather than one merged name sliced by hand
  (`DegenerateVariationalIntegratorFlow`). The slots are concatenated into one
  Newton vector in the given order, solved jointly and split back; unlike the
  single case, every name is dropped from the returned functions (`drop`), so
  `b`/`x0` must not read "the value passed in for wrt". `x0` is then one
  concatenated value of the total size.
- `n_iter` is a `fori_loop`: the compiled graph does not grow with it, unlike
  a Python-unrolled loop.

### `arg`
- A variable's position and size depend on the surrounding signature ("x" is
  at another position in "x_mu" and "t_x_mu"), so `arg` reads them from a
  ParamFunction, normally already at hand at the call site. A building block
  for update schemes written in ParamFunction algebra.

### Slicing (`__getitem__`)
- `pf[i:j]` gives a ParamVecFunction (`dL[:n]`, first n components of a
  gradient field); a tuple index gives a ParamMatrixFunction, e.g. a block of
  a `.hessian("x")`, which is 2-D despite being labelled ParamScalarFunction.

### 2D curl and `grad^perp` (`ParamScalarFunction`)
- `gradient_perp`: the gradient turned a quarter turn counter-clockwise, the
  scalar counterpart of what the quarter turn does to a vector field, and one
  half of the pair that makes 2D H(curl) and H(div) mirror each other:
  `grad^perp` maps a stream function to a divergence-free field, as `grad`
  maps a potential to a curl-free one. The quarter turn exists only in the
  plane.
- `curl` overrides `ParamVecFunction.curl`, which refuses a size-1 field:
  right in general, wrong in the plane, where the curl of a vector is a scalar
  and the curl of a scalar is a vector, the two being adjoint. This is the
  second one, the operator that turns the strong form of `(curl u, curl v)`
  into `curl(curl u)`, so a manufactured H(curl) source is written `u +
  u.curl("x").curl("x")` instead of by hand. It is exactly `-gradient_perp`;
  both names exist because the physics uses both, and writing one for the
  other is a sign error no shape check would catch.
- `hessian` is the same pattern as `laplacian` (trace of the Hessian),
  returning the full matrix. `det_hessian`/`log_det_hessian` serve the
  Monge-Ampère residual `g(∇u) det(∇²u) − f = 0` and its log form `log g(∇u) +
  log det(∇²u) − log f = 0`.
- The commented-out `# DEPRECATED` `dot_mf` was removed on 2026-10-03 (git
  history).

## Derivative modes (2026-10-03)
- `d_t`, `d_tt`, `partial_derivative` (forward mode) and both Laplacians go
  through `directional_derivative` (nested `jvp` along one direction) instead
  of a full `jacrev` / `jacfwd` / `hessian`. Measured per point under `vmap`,
  MLP [32, 32, 32], 2 000 points, CPU, as value / derivative w.r.t. theta (what
  ENG and Adam differentiate):
  - scalar Laplacian, d = 2: hessian 0.95 / 5.41 ms, diagonal jvp(jvp)
    0.99 / 2.77 ms; d = 3: 1.03 / 5.70 against 1.25 / 2.76 ms;
    `jacfwd(jacfwd)` is faster on the value only (0.79 ms, d = 2) and slower on
    the theta derivative (6.29 ms);
  - three-component output of (t, x): `d_t` jacrev 0.85 / 13.61, jvp
    0.69 / 4.50 ms; `d_tt` hessian 1.16 / 19.69, jvp(jvp) 0.75 / 5.62 ms;
    `d/dx_0` jacfwd column 0.65 / 9.97, jvp 0.71 / 4.41 ms; vector Laplacian
    1.10 / 23.04 against 1.05 / 5.11 ms.
  Same values to 1e-16. `gradient` stays `jax.grad`: forward mode was slower
  (1.97 / 13.30 against 1.07 / 8.79 ms).
- End to end the gain is small, the operator being a small part of an epoch:
  Poisson 2D parametric 500 SS-BFGS epochs 4.82 -> 4.41 s, 50 ENG epochs
  2.87 -> 2.82 s; Laplacian 4D 200 epochs 30.9 -> 32.1 s and 53.3 -> 52.0 s
  (noise). Same losses and errors.

## Constants from Python numbers (`_to_paramfunc`, 2026-10-24)
- A Python number (or a list or tuple of them) becomes a constant directly.
  The general path records the conversion's warnings
  (`warnings.catch_warnings`, `simplefilter`) to re-emit them, which
  torch.compile cannot trace ("Dynamo does not know how to trace
  `_warnings._filters_mutated`"): `u * 2.0` in a weak form stopped the
  compiled cell assembly (Helmholtz). A number converts without warning.

## Type-preserving operations (`_TYPE_PRESERVING`, `_like`, 2026-10-03)
- Each subclass used to override about 15 inherited operations (arithmetic,
  `compose`, `d_t`, `with_normals`, ...) only to re-wrap the parent's result
  in its own type: 65 methods, 602 lines. Each subclass now lists them in its
  own `_TYPE_PRESERVING` and defines `_like(pf)`; `ParamFunction.__init_subclass__`
  generates `cls.name = cls._like(self, parent result)`.
- `cls._like`, not `self._like`: the generated method converts with the class
  it was generated for, so the chain stays the one it was (a field's `freeze`,
  not in the field's list, still returns a `ParamVecFunction` through the
  vector class's list). Checked by evaluating 16 operations on the four classes
  against the previous version: same result classes and values.
- The lists only name inherited operations; a method a class defines itself
  (`ParamFieldFunction.inverse`, `ParamScalarFunction.laplacian`) is untouched.
- The generated methods pass their arguments through: `with_normals` of the
  subclasses now also accepts `domain_var` (it was dropped and defaulted).
- `ParamMatrixFunction.divergence(var)` (2026-10-17) is row-wise,
  `(div M)_i = sum_j dM_ij / dvar_j` (the divergence of a flux tensor, one
  component per conserved variable). It returns an untyped `ParamFunction`:
  the number of rows is not known without evaluating, and `ParamVecFunction`
  needs its size. Callers retype it with `_like` (`ConservationLawResidual`
  does `w._like(flux.divergence("x"))`).
- `minimum` / `maximum` (2026-10-17) join the four lists next to `__add__`:
  they promote like the arithmetic and keep the type. Prefer them to the
  `a - relu(a - b)` trick, which is not exact in floating point
  (`a - (a - b)` need not round to `b`).
