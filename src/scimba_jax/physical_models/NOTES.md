# physical_models: design notes

Docstrings say what a class or function does; this file says why.

## Galerkin boundary conditions (`weak_boundary_conditions.py`)

### Physics only
- A condition describes the physics ("u = g", "du/dn = h") and says nothing
  about how a scheme enforces it: strong constraint, Nitsche or a ghost state
  in the boundary flux are discretization choices. The same `Dirichlet` means
  the same thing in CG-FEM and DG; each scheme applies its own policy.
- Two families. `Dirichlet` prescribes the solution, so it is a constraint
  and not a term: CG-FEM imposes it on its boundary DOFs (exact at the nodes,
  no penalty parameter, no face integral); DG has no DOF on the boundary, so it
  builds a ghost state and lets the numerical flux do the work. Everything else
  is an `AbstractBoundaryWeakForm`: a term of the weak form integrated on the
  boundary, with the interface of an interior weak form (bilinear `a(u, v)`,
  linear `l(v)`, both `ParamFunction` expressions, contributing
  `a(u, v) - l(v)`). `Neumann` and `Robin` are the two cases already coded; a
  user needing `(b . n) u v` on an outflow, or a Nitsche term, writes their own
  the same way.
- The normal is reached as a PINN boundary residual reaches it: the trial and
  test functions arrive with `n` in their signature (`with_normals()`), and
  `normal(u)` exposes it as a field. `u.gradient("x").dot(self.normal(u))` is
  the same line as in a `BoundaryResidual`. The module mirrors
  `boundary_residuals.py` on the PINN side.
- Where a condition applies is the key it is registered under, as
  `physical_residuals[label]` on the PINN side: `"boundary"` for the whole
  boundary, or a side name: `"west"`/`"east"` (axis 0), `"south"`/`"north"`
  (axis 1), `"bottom"`/`"top"` (axis 2), `"axis{i}-"`/`"axis{i}+"` beyond. The
  mesh publishes those groups (`Mesh.boundary_groups`), so a scheme assembles a
  condition over exactly its faces: no geometry, no predicate, no branching.
- Boundary data are static by default: given data, usually a plain callable
  or float. Making them dynamic is the inverse problem's job: that user writes
  their own condition class and marks the field dynamic.
- Space keys (`split_space_key`): one dict holds every condition, as on the
  PINN side, so a system of several unknowns needs the key to say which unknown
  as well as which side, by space INDEX (`"1/west"`; spaces have no names, so
  `"u/west"` is refused with a `KeyError` that says so). Mono-space keys
  carry no space part and are returned unchanged, so the two cases are spelled
  the same when there is nothing to disambiguate.

### Neumann, Robin, Wall
- Neumann is natural: the boundary integral asks for `A grad u . n`, so
  prescribing it leaves a purely linear `g v`; no constraint, no penalty,
  identical in FEM and DG.
- Robin, `alpha A grad u . n + beta u = g`, interpolates between Neumann
  (`beta = 0`) and, as `beta / alpha` grows, a penalized Dirichlet.
  Substituting the flux leaves `(beta / alpha) u v` on the bilinear side,
  which is why Robin, unlike Neumann, contributes to the Jacobian.
- One naming for both sides (2026-10-31, user decision): `alpha` multiplies
  the flux, `beta` the value, as `RobinResidual` (PINN) always had it. The
  weak `Robin` called the value's coefficient `alpha` with a flux coefficient
  of 1; it is now `Robin(beta, g, alpha=1)`, same positional order, so every
  existing `Robin(c, g)` call imposes the same condition (no caller in this
  repository or its siblings used the keyword). Defaults: `RobinResidual`
  keeps `alpha = 0`, `beta = 1` (a Dirichlet residual, which a loss can
  impose); the weak form refuses `alpha = 0`, which is a Dirichlet condition
  a natural boundary term cannot express (`Dirichlet` or `Nitsche` impose
  it). The TPFA finite-volume flux reads the same two coefficients.
  Test: `tests/test_jax/physical_models/test_robin_one_convention.py`.
- `Wall`: what "mirrored" means is the physics' to say
  (`AbstractConservativePDE.reflect(w, n)`, the normal momentum reversed for
  Euler). The finite-volume assembly builds the ghost state from it before
  calling the numerical flux, as it evaluates a `Dirichlet` datum. The wall is
  then a Riemann problem against a mirror image, whose solution has zero normal
  velocity: no flux of mass or energy, the pressure force only.

### `local_size` (the `h` of a stabilised form)
- Supplied by the assembly so a user cannot pass a global `h` by mistake:
  that would be wrong by a factor 39 as soon as the mesh is not uniform.
- It arrives `stop_gradient`-ed. With a learned mapping, `h` depends on the
  learned parameters, and differentiating a penalty through it gives the
  optimiser a spurious path: lower the loss by shrinking cells instead of
  fitting the physics. A penalty is a stabilisation parameter.

### Complex Robin and Sommerfeld
- `ComplexRobin` follows `HelmholtzWeakForm`'s sign convention: the boundary
  term of the integration by parts, with the flux substituted, contributes
  `-β u v` and `-g v`, the complex product coupling the two real equations,
  written in vector algebra (`helmholtz_weak_form.complex_product`).
- Its default `g` is the module-level `_zero_complex_data`, and a user `g`
  should be a module-level function or a pytree: a lambda made per instance
  makes two identically built conditions compare unequal, and two schemes
  never share the solve's executable.
- `Sommerfeld(k)`: for a heterogeneous medium, `k(x)` on the boundary is a
  float too, since the boundary sits where the medium is.

### Nonlocal boundary forms (`NonlocalBoundaryWeakForm`)
- The weak form of an exterior problem eliminated exactly (the far field of
  an open domain), and more generally of any Dirichlet-to-Neumann map written
  as an integral operator. `a_loc` is an ordinary boundary form integrated face
  by face.
- The kernel is a plain function of two points (`kernel`), since a
  `ParamFunction` is a function of one point: the justified exception to "all
  physics in ParamFunction".
- The difference form makes the term symmetric and blind to constants, and
  keeps a hypersingular kernel (`k ~ 1/|x - y|^2`, the normal-normal
  derivative of a Green function) integrable: `(u(x) - u(y)) (v(x) - v(y))`
  vanishes to second order on the diagonal.
- Discretisation: both integrals on the boundary faces' quadrature. On the
  diagonal the formula is 0 * inf but the integrand has a finite limit,
  `(d_t u)(d_t v) c(x)` with `c(x) = lim |x - y|^2 k(x, y)` (`d_t` the
  tangential derivative); `kernel_diagonal` gives `c` (finite for the
  hypersingular kernel, zero for a weaker one, used in 2D only). Without it the
  diagonal is dropped, as in the MFEM free-boundary solver of Serino et al.,
  which costs a first-order error. Measured on the half-disk far field of
  `test_nonlocal_boundary.py` (Q2, h = 0.4 / 0.2 / 0.1): 5.2e-3 / 2.0e-3 /
  9.7e-4 with the diagonal dropped, against 2.3e-3 / 2.1e-4 / 3.6e-5 with it.
- The result is a dense operator on the boundary's DOFs, assembled once at
  construction: the kernel is frozen data, as every coefficient of a model is
  by default. A scheme that cannot assemble it refuses the model instead of
  silently keeping only `a_loc`.
- `kernel` is called with `x != y` only; the symmetrised kernel is what the
  double integral sees anyway.
- Cases coded: `LaplaceCircleFarField`, and in `test_nonlocal_boundary.py`
  the half disk's (axis Dirichlet, odd extension: kernel `k(x, y) - k(x, y*)`
  and local part `2/(pi x_0) u v`).

### `LaplaceCircleFarField`
- Outside a circle of radius `R` holding all the sources, `u` is harmonic and
  bounded, `u = a_0 + sum_n (R/rho)^n (a_n cos n t + b_n sin n t)`, so
  `-c du/dn = c (n/R) u_n` mode by mode. The kernel `c / (pi |x - y|^2)`
  reproduces `c (n/R) int u_n v_n` exactly; the chord length carries the
  radius and the centre, so neither is given.
- Typical use: 2D magnetostatics `-div(nu grad A_z) = J` on a disk that
  contains every conductor and magnet, with `c = nu_0`, replacing `A_z = 0` on
  a far-away box.
- Bounded at infinity means zero net source: with a net current `I` the
  exterior potential grows like `I log(rho)`, which no trace condition carries.
  The constants are in its kernel (mode `n = 0`): with this condition alone,
  `u` is determined up to a constant, so fix it elsewhere (a Dirichlet side, a
  symmetry axis) or accept the gauge.

### `BoundaryScale`
- `EllipticFEscheme`, `EllipticDGscheme` and `FiniteVolumeScheme` read one
  factor per registered boundary condition, by name:
  `pde.boundary_conditions` is a `dynamic()` pytree child, and JAX's dict
  flattening reorders it by key at every jit boundary, so a positional index
  computed at construction would silently pair the wrong scale with the wrong
  side as soon as the sides were not in alphabetical order.
- The name -> position mapping (`names`) is fixed at construction and travels
  with the packed values through this class's own pytree round-trip, so a
  lookup by name stays correct across any number of jit boundaries.
- One packed array instead of one `jnp` scalar per name: the first cut, a
  dict `{name: jnp.asarray(...)}`, made each scalar its own leaf. Measured on
  the suite: several eager `jnp.asarray` calls at construction and several
  extra leaves per flatten/unflatten, up to +45 s on the slowest
  multi-boundary/multi-patch tests. One packed array restores the single-leaf
  cost.
- `make_boundary_scale` accepts an already-built `BoundaryScale`, e.g. handed
  back through a scheme's own `tree_unflatten`.

### Nitsche
- Three terms, all necessary; this is not "a penalised boundary form", and
  confusing the two is the classic way to get a method that looks right and
  converges at the wrong order:
  - consistency (`-int (dn u) v`) cancels the natural boundary term of the
    integration by parts; without it the method solves another problem;
  - symmetry (`-int u (dn v)`, adjoint consistency): without it, "incomplete
    Nitsche" is still consistent, but the Aubin-Nitsche duality argument fails
    and L2 convergence is one order short;
  - the penalty restores the coercivity the first two destroy. `sigma` must
    beat the inverse-inequality constant, of order `p^2`; too small is
    unstable. `10 p (p+1)` is a safe default in the examples.
- `Robin` is a natural condition (the flux combination itself is prescribed):
  no consistency term, no symmetry term, no h-scaling.
- `h` comes from the assembly (`local_size`): a global `h` is wrong by a
  factor 39 as soon as the mesh is not uniform.
- Why it exists: strong Dirichlet is the right default for a nodal space on a
  conforming boundary (exact at the nodes, no parameter), and the wrong one
  when the DOFs are not nodal values. Spline coefficients are not point
  values: the datum is interpolated at the Greville abscissae, which is second
  order. Measured: it caps a p=3 spline solve at order 2 while Robin holds
  order 4 on the same problem. Nitsche never evaluates `g` at a point; it only
  integrates it.
- With a diffusion tensor (2026-10-31, user decision): the three terms use
  the conormal derivative `(A grad u) . n`, and the penalty is
  `sigma |A|_F / h` (the Frobenius norm bounds the largest eigenvalue, so
  `sigma` keeps its `A = I` meaning). `Nitsche(g, sigma, A=1.0)`: the
  interior form's `A` is passed again (a boundary form does not see the
  interior one); the default 1.0 is the Laplacian, the only case the former
  `grad u . n` was consistent for. Measured on `-div(A grad u) = f`,
  `A = [[3, 1], [1, 0.5]]`, Q1, n = 4, 8, 16: L2 rates 1.32, 1.08 with
  `grad u . n`, 1.97, 1.99 with `(A grad u) . n`
  (`test_nitsche_anisotropic.py`). `(A grad w) . n = grad w . (A^T n)`: one
  conormal field serves trial and test.

### TangentialNitsche (2026-11-18)
- The boundary half of a divergence-conforming Stokes velocity (spline
  H(div) member): its normal trace is essential (a `Dirichlet` of zero on the
  same side: the vector element's boundary DOFs, homogeneous only), its
  tangential trace is Nitsche's, the same three terms on `w_t = w - (w.n) n`
  with `(grad w) n`, all times `nu`. A `Nitsche` subclass: `g` and `sigma`
  are its parent's, `viscosity = dynamic()` (a batch over `nu`; it is not a
  field, the Stokes form's own `nu` is read by the container factory when it
  builds the condition).
- Two conditions on one side need two keys: `"0/west"` (the `Dirichlet`) and
  `"0/boundary west"` (this form). `boundary_faces` reads the second as the
  PINN spelling of the same side; `boundary_scale` releases both at an
  interface.
- `dim` must be given (the factory passes 2): without it `get_fields` wraps
  `g` as a scalar and the batch path (a model rebuilt in the trace) fails on
  `self.dims[symbol] > 0`.

## Weak forms (`abstract_weak_form.py`)

### Assembly contexts
- The cell (`CellContext`) and the pre-computed values are context variables,
  not attributes of the form: a form that wraps another one (a Runge-Kutta
  stage around the spatial form, the artificial viscosity around its base
  form) calls the inner `bilinear_form` directly, and an attribute set on the
  outer form would not reach it.
- `_cell_context(None)` keeps what is already set: a wrapped form re-entering
  `_eval_bilinear_form` without a context must not erase the assembly's. A
  boundary term, or any caller with no notion of a volume point, passes `None`.
- `evaluate_in_cell` is what a face term uses to evaluate one side's fields:
  each side reads the region of its own cell, which is what a coefficient
  discontinuous across a material interface needs.
- `known_fields_as_zeros`: for an abstract trace that only asks how a form
  treats its unknown (the jet order the fast assembly needs), the values of the
  known fields are irrelevant and evaluating them is not: through the general
  basis on a curved mesh it costs an inverse map per point (0.25 s per form
  measured on the reduced MHD).

### `known_field` reads a space with its own expansion (2026-10-11)
- It called `VariablesFE.local_expansion_pure` whatever the space. For a vector
  element (RT, Nedelec) that drops the orientation signs, and `_read_off_tables`
  returns None for it (not a nodal contract), so a known Nedelec field (a time
  stage's previous state) was read wrong. Measured on the shallow water equations with
  a Nedelec velocity: the spatial form was balanced at the exact state (residual
  8e-4 against terms of 0.23), the time stepping drifted to a 45 % wind error in one
  day; with the space's own `local_expansion_pure`, 7e-3, converging at order 2.

### Known fields (`known_field`, `TablePoint`)
- For a form that reads a field it does not solve for (the previous stage of
  a Runge-Kutta scheme, the linearisation point a Schur complement is built
  at), `dofsl` lives on the same mesh as the assembly, so the cell of a
  quadrature point is known: the volume assemblies thread it through the
  current `CellContext` and the field is read with
  `VariablesFE.local_expansion_pure`, no search. `variables` may hold more
  components than the form solves for: a scalar Schur form reads the whole
  state this way.
- Without a cell context (a caller that is not a CG-FEM volume assembly) it
  falls back to point location, `O(n_cells)` per point: defensive only, it does
  not scale.
- The fast schemes set one `TablePoint` per space around the evaluation of a
  form at one point; a known field on the same space as the assembly (nodal
  contract, same basis structure, checked by `basis_structure`) is read off the
  tables, no basis evaluated. A jet has no second derivative: a form taking the
  Hessian of a known field raises `SecondDerivativeError` and belongs to the
  general scheme.

### Pre-computed values and regions
- `pre_computed`: what a form needs that its cell cannot see (`psi_axis =
  max psi`, the flux at an X-point, any functional of the global state). The
  model computes them in `pre_computation_without_diff` (the PINN model's
  hook, same name and contract) once per residual evaluation; the forms read
  them as constants. `EllipticFEscheme` calls it.
- `per_region`: one read per cell, no geometric test whatever the regions'
  shape, and the values may be traced (a coil current being optimised): the
  gradient flows through the read. `in_region` is for a term that exists in one
  region only (`self.in_region("limiter") * plasma_source * v`).
- `RegionValue` is the attribute form of `per_region`, so that what reads the
  form's fields finds it too: the DG fluxes read `fields["A"]` or
  `fields["M"]` on each side of a face and each side gets its own cell's
  region (`self.A = RegionValue({"magnet": jnp.eye(2) / 1.01},
  default=jnp.eye(2))`). Its values are pytree children: traceable and
  trainable.
- `AbstractWeakForm` fields can be fixed callables or dynamic approximation
  spaces; `AbstractFieldModel.get_fields` exposes both uniformly while
  preserving the live pytree path JAX differentiation needs.

### `table_point(points, x_q)` (2026-10-24)
- `x_q`, the point of the tables when the fast assembly's probes are the
  plain ones (torch): the known field read off the tables is then an
  `affine_probe` too, without custom rule (galerkin/fem/NOTES.md, known
  fields). None on JAX: the custom-rule probe, as before.

### `complex_product` multiplies by numbers (2026-10-24)
- `_I_TIMES` is a tuple: torch.compile (2.14) takes a ParamFunction times a
  tensor for a tensor operation and stops ("Failed to convert args/kwargs
  to proxy"), which made the compiled cell assembly of every Helmholtz
  scheme fail in mode `on` (ORAS example). Numbers go through
  `_to_paramfunc`'s number path.

### `known_field` read off precomputed jets (2026-10-23)
- `known_jets({id(dofsl): (value, slope, x_q)})` makes `known_field` return a
  jet probe of those values instead of the cell expansion;
  `record_known_fields()` lists the `(variables, dofsl)` pairs read. Used by
  the sum-factorised assembly of a tensor space (galerkin/fem/NOTES.md,
  tensor_assembly.py), which computes the jets for all points at once.

### Known fields on a container's global DOFs (`GlobalSpace`, 2026-11-01)
- A conforming container's state is one global vector `g`; a patch reads
  `E_p g`. The model is shared by the patches and evaluated per group under
  a `vmap`, so the form cannot hold patch DOFs. It holds `g` and says so with
  its space: `known_field(container.known_space, g)`. The container sets a
  `PatchFields` context around each patch evaluation (the patch's
  variables, `g -> E_p g`), and `known_field` swaps `(GlobalSpace, g)` for
  `(patch variables, E_p g)` before anything else. Every path after it
  (cell context, `_TABLE_POINT`, `_KNOWN_JETS`, `record_known_fields`) then
  sees a known field on the patch's own space, as on one mesh: nothing in
  the fast or sum-factorised engines knows about containers.
- `localise` is memoised per array (`id`, the array kept alive by the
  memo): the sum-factorised assembly records the known arrays, then looks
  their jets up by `id` while evaluating the form; a fresh gather per call
  would never be found again.
- The gather is the container's (`extraction.gather(g, members)`, the one
  the unknown goes through), taken inside the group's `vmap` but on an
  unbatched `g`, so it runs once per group and per field; the patch takes
  its slice by its slot. No point location: the user first asked for the
  locate-then-read version, then for this one (cheaper at run time).
- Without a patch context: zeros under `known_fields_as_zeros` (an
  abstract trace), else a `RuntimeError` naming the cause (a patch evaluated
  alone would read a global vector on a local connectivity, silently wrong
  where shapes happen to fit). The fast assembly's preparation installs a
  wildcard context (`space=None`, ones on the patch, the stand-in of a
  traced known field) in `_preparation_context`, so plans and zero patterns
  are probed as for one space.
- `GlobalSpace` sits in the stage form's `aux_data`: value equality on
  `(n_global, out_dim, basis_type, key)`, `key` the container's patch shapes.

## Fields (`abstract_field_model.py`)

- A weak form and a post-processing operator share a formula written in
  `ParamFunction` and fields; that is the whole of what they share, so it
  lives in `AbstractFieldModel` instead of one inheriting the other's
  half-used interface.
- The `pde_accessor` matters more than it looks: a dynamic field must be
  reached through the live pytree, not captured by closure, or its gradient is
  silently cut. Each subclass injects the accessor around the call to the
  user's formula.
- `get_fields`: an `AbstractApproxSpace` attribute is a dynamic field; a plain
  callable `(x,)` a static one; a callable `(x, u_val)` a state-dependent one,
  callable only from the DG flux, which passes the solution trace. Scalars,
  arrays and `_`-prefixed attributes are not fields.
- A dynamic field is evaluated with its space's pre- and post-processing.
  Calling `models[i]` raw (what this did) silently dropped both: an
  `ApproximationSpace` built with a softplus to keep a coefficient positive,
  or a radius to make it radial, handed the assembly the bare network. Nothing
  raised, and any reading of the field that applied the hooks disagreed with
  the solve. The field goes through the composition `create_variables` uses.
- Only required positional parameters are counted. Counting all of them made
  `lambda x, side=side: ...` (the ordinary way to capture a loop variable)
  look state-dependent: wrapped with 3 arguments, called with 2, and a
  `TypeError` about a missing `u_val` three frames below the user's code.
- `_wrap_static_field`: a plain callable does not say its shape, so JAX is
  asked (`jax.eval_shape`, abstract: a field dividing by `|x|` is not called
  at the probe point). Without it a vector-valued coefficient came back as a
  `ParamScalarFunction`, which evaluates correctly and denies `divergence` and
  `curl` (on `ParamFieldFunction`) and `dot` (on the vector classes). It falls
  back to the historical `ParamScalarFunction` when the shape cannot be
  obtained (`self.dim` unknown, a callable that refuses a single point), so it
  only adds capability. A vector whose size is the space dimension is a field,
  the only case where divergence and curl mean something.
- `LazyFields` (what a flux receives as `fields`): the dict comprehension it
  replaces evaluated every field at every face quadrature point on both sides
  before the flux read one, the source `f` with its nested Jacobians included,
  for an SIPG flux that reads `A` and `h_face`. XLA drops the dead values at
  run time but the trace pays them: measured on the geometry benchmark, 8 % of
  the equations of a 5-patch DG container's block assembly and 15 % of a
  square's, in the two-thirds of its compile time that is Python tracing.
  `fields["A"]`, `"alpha" in fields`, `fields.get("h_face")` and
  `fields["h_face"] = h` work as on the dict; `items()` and `dict(fields)`
  evaluate everything, as before.

## PINN residuals (`abstract_residuals.py`)

- `precomputed` is forwarded only when given and declared by the residual
  class (`_accepts_precomputed`, cached per class, read once at trace time): a
  model pre-computes for the residuals that read it and hands the dict to all
  of them; a boundary residual that does not take the keyword does not need
  the values either.
- `build_rhs_zero` is one function per size, cached: it sits in the
  residual's aux_data, and a fresh closure per residual would make two
  identical residuals differ.
- `f_rhs` placement: no marker, the writing places it. A functional field (a
  family of sources, batched: `func_id` is a traced array) goes to the
  children, a `FixedFunction` (no leaf) to the aux_data, compared by value.
- A functional field only when one is given: it exists to batch a family of
  problems in one program (one class for the family, a `func_id` per member,
  what `ModelSampler` builds). Wrapping every source in a class of its own
  made a class per residual, and the class is part of the treedef: two
  identical residuals never shared a compiled program, and rebuilding one
  recompiled. A single source is a `FixedFunction`: still a pytree (it can be
  passed to a jitted function), equal to another holding the same function.
- `DataResidual`: the third axis, the batch one (see the project CLAUDE.md).
  `data_args` is the same set of observations for a whole batch of models; in
  the children it would be replicated B times. What the placement buys here is
  "no duplication" (the trainable rule handles gradients), hence the
  conversion to `numpy` in `__init__`: the writing places the field, and `np`
  means "one copy, read as a constant". A tracer there raises, which is the
  right direction. `data_args_dyn` is the other branch, one set per model, kept
  in `jnp`, so in the children. An empty `data` is accepted for backward
  compatibility (data used to be attached to the sampler) and warns.

## Galerkin model (`abstract_physical_weak_model.py`)

- The counterpart of `AbstractPhysicalModel` on the variational side: a PINN
  model holds dictionaries of residuals, a Galerkin model dictionaries of weak
  forms and boundary conditions. This moves the boundary condition out of
  `solve`'s argument list into the model: a scheme is handed one object
  describing the whole problem, interior and boundary alike, as a PINN is. The
  conditions describe physics only, so the same model handed to CG-FEM or DG
  means the same thing.
- `dim` is static, as on the PINN model: it is an int, and leaving it dynamic
  makes `jax.grad` refuse the whole model ("got int64"). The dictionaries stay
  dynamic so that a dynamic field anywhere inside them (a coefficient modelled
  by an `ApproximationSpace`, dynamic boundary data) keeps receiving gradients
  with no extra wiring.
- `pre_computation_without_diff`: the Galerkin counterpart of the PINN hook,
  for what a form needs and its cell cannot see (the magnetic axis, an X-point,
  a maximum, an integral). The scheme (FE and DG alike, since 2026-10-14)
  calls it at every residual evaluation on the current DOFs (FEM: Dirichlet
  data substituted). Every value is
  `stop_gradient`-ed: the linearisation sees constants, the element matrices
  stay local and every solver route works unchanged. The price is the
  Newton's: it ignores how these quantities move with the solution and
  converges linearly on that part.
- `pre_computation` (differentiated): Newton is exact, one step on a problem
  affine in `u` even through them. The price: every cell depends on the DOFs
  these quantities read, which no element matrix can hold, so only a
  matrix-free linearisation (`linearization="jvp"`) is exact, and the adjoint
  with it; the scheme refuses the blocks as Newton operator. A preconditioner
  built from the blocks sees the local part only, which is still a
  preconditioner. Both hooks may be defined.
- `from_weak_form(dirichlet=...)` covers the whole boundary; for a
  boundary-by-boundary problem register the conditions keyed by side name.
- `weak_form`: every scheme today discretizes one interior form; the
  dictionary is there for block-structured, where each macro-cell may carry a
  different problem.
- The non-Dirichlet conditions (Neumann, Robin, Nitsche, ...): they sit in
  `boundary_conditions` with the Dirichlet ones (there is no separate
  `flux_conditions` attribute any more; a FEM scheme selects them with
  `EllipticFEscheme._flux_conditions`). They enter the weak form the same way
  whatever the scheme and, in DG, whatever the numerical flux: the boundary
  integral picks up `-(prescribed flux) v`.
- `create_batch` is the exact counterpart of
  `AbstractPhysicalModel.create_batch`, and it was missing: batching existed
  only on the residual side (PINNs, neural operators), though both are
  `ScimbaPytree` and the stacking is the same code. A user batching
  variational PDEs had to rewrite what the other half of the repository
  offered.
- What varies between models must be a leaf. A function is not one: a
  varying functional coefficient goes through an `AbstractFunctionalField`,
  which replaces it by an integer `func_id` (the neural-operator mechanism,
  working here unchanged). A bare callable stays in the `aux_data`, and the
  stacking keeps the first model's, discarding the others without raising.

## Post-processing operators (`abstract_postprocessing_op.py`)

- `Op` may be algebraic (`u**4`), differential (`u.gradient("x")`) or
  anything expressible on a `ParamFunction`; it must not be a function of
  sampled values, since a derivative of a sampled field does not exist. So it
  receives the expansion as a function.
- It shares the formula-plus-fields machinery (`AbstractFieldModel`) without
  inheriting a weak form's bilinear/linear interface, which an operator has no
  use for. An `AbstractApproxSpace` field becomes a pytree child, so a dynamic
  post-processing is tracked as a dynamic coefficient is in an inverse
  problem: nothing to declare beyond writing the attribute. `_eval_formula`
  injects the accessor as `AbstractWeakForm._eval_bilinear_form` does, which
  keeps a dynamic field's gradient connected.
- Cost: a non-affine `Op` makes the projection nonlinear in the DOFs, so the
  fit takes a Newton solve instead of one linear solve; in DG it is local to
  each cell. `linear=True` declares the affine case (one linear solve, one
  Newton iteration); the default assumes it is not.
- `kills_constants`: for a purely differential operator the DOFs are
  determined only up to a constant per cell and the fit is singular; the
  projector pins that freedom by requiring the cell mean of `u` to vanish.
  Only the operator knows this, so it is declared, not guessed: zeroing the
  constant of an operator that depends on it (`u**4`) would silently give the
  wrong answer.
- No concrete operators are provided: there is no useful catalogue (`u**4`
  and `u.gradient("x")` have nothing in common), so they are written where
  they are used, in the examples, in the same `ParamFunction` algebra as any
  weak form.

## Conservative PDE (`abstract_conservative_pde.py`)

- The conservative counterpart of the weak forms: the physics in
  `ParamFunction` algebra, while an FV scheme decides how to integrate cells,
  reconstruct states and select a numerical flux. `x`, `t` and `mu` remain in
  the state function's signature, as for weak forms. The source constructor
  takes no state, which keeps the source/reaction distinction explicit.
- `_with_accessor` (on `AbstractFieldModel`, shared with the weak forms and
  the post-processing operators): a constructor may call `self.get_fields()`,
  and the accessor makes a learnable field resolve through the scheme/model
  pytree instead of a stale Python closure. `None` is for a static
  (non-learnable) field. The accessor is carried by a shallow COPY, never
  written on the model: torch.compile refuses a write to an outer object
  inside a `vmap`/`grad` body and replays it on the real object elsewhere
  (which dropped its flatten cache and recompiled at the next call).
- `ConservationLawPDE(flux, dim)` (2026-10-17): the generic implementation,
  for a pointwise flux, scalar or system. It lives here, not in
  `classical_weakform/`, because it is no weak form. `construct_F` is
  `flux << u`, so it accepts any `f_type` (FV states of `x`, PINN networks of
  `(t, x)`), as `EulerPDE` now does. The flux sees arrays,
  never ParamFunctions, so indexing (`w[0]`) is allowed:
  `make_shallow_water_flux_fns(g)[0]` plugs in as is. `construct_F` reshapes
  the result to the `(n_vars, dim)` tensor, the shape `EulerPDE` and the FV
  normal flux (`F @ n`) already use, so the flux may return `(n_vars, dim)`,
  `(dim,)` for a scalar law or `(n_vars,)` in 1D. A concrete law can also
  override `flux(w)` instead of passing `flux` (`conservative_pde/euler.py`),
  which keeps its parameters as attributes rather than in a closure. `_flux` has a leading
  underscore so that `get_fields()` does not register it as a field.

- `construct_rhs` was `construct_f` until 2026-10-17: next to `construct_F`
  (the flux) the two names differed by one letter's case. The new name
  matches the PINN residuals' `f_rhs`, which plays the same role.

## PINN models and samplers

- `AbstractPhysicalModel.pre_computation_without_diff`: the `Projector`
  wraps the returned dict in `jax.lax.stop_gradient`, so every value is a
  constant with respect to the network parameters during the optimisation
  step. Override it for quantities that depend on the current network but must
  not contribute gradients (`psi_axis`, `psi_min`, X-point locations,
  normalised flux `psi_n`).
- `ModelSampler`: build the batch from the whole set of models once, then
  slice it in `sample`. Building batches inside `sample` compiles once per
  sample, which is needlessly expensive.
- `PeriodicDirichletResidual` works on the full boundary group (left and
  right at once): the mirror of `x` is `x_sum - x`, `x_sum = x_left + x_right`.
- `RobinResidual`: the obsolete commented-out defaults and a stale French
  comment on `A` being defined for `(x, mu)` were removed on 2026-10-03.

## `add_on_every_boundary` / `add_initial_condition` (2026-10-04)

The same two blocks were copied in every model: a loop putting
`Residual(domain=self.boundaries[label], ...)` under each boundary label (36
copies) and the initial condition under `"ic " + main label` on
`(main_domain, (t0,))` (11 copies). Both are methods of
`AbstractPhysicalModel` now, taking the residual class and its other
arguments; the `physical_residuals[label]` layout is unchanged. Checked by
building every model of the package with every `bc`/`ic` option in 1D and 2D
(270 builds) before and after: same labels, types, attributes and domains.

## pre_computation.py: one hook signature for every method (2026-10-14)

- `pre_computation_without_diff(self, field)` / `pre_computation(self, field)`:
  `field` is the solution as the method holds it (Galerkin: a copy of the
  variables with the current DOFs, `with_dofs`; residual methods: the
  approximation space). Before, Galerkin passed `(variables, dofsl)` and the
  projectors `(space, sample_dict)`: one model could not serve both.
- What a model asks of `field` has the same names everywhere:
  `local_evaluate(x)`, `evaluate(points)`, `critical_points(box, spacing,
  inside, seeds)`. A Galerkin field ignores `box`, `spacing`, `seeds` (its
  cells are the search: a grid search fails on a C^0 field, see
  `linear_approximation/variables/NOTES.md`).
- The samples are passed as a second argument, `samples=None` by default:
  the residual methods (projectors) call `hook(space, sample_dict)`, a
  Galerkin scheme `hook(field)` (it has none, its quadrature is its mesh's).
  (Corrected 2026-10-31: these lines described a `current_samples()` context
  variable and an arity-based fallback with a `DeprecationWarning`, neither
  of which exists in the code.)

## Static fields: shape cached, value memoised per point (2026-10-23)
- `_wrap_static_field` picks the ParamFunction class from the field's output
  shape, probed by `eval_shape` at every `get_fields`; on torch `eval_shape`
  runs the function (a spline gradient for the JET field-aligned tensor).
  The shape is cached per plain function (`_field_shape`, a weak-key dict).
- `static_field_memo()` (entered by `_point_flux`): a static field read
  several times at the same point object within one evaluation (bilinear
  form, mass, known stages) is evaluated once. JAX merges the repeats in the
  compiled program anyway; eager torch paid each (8 evaluations per product
  of the JET stage operator, 2 now). The key holds the function and the
  point objects: only the very same point, at the same transformation level,
  hits.
- `static_fields_as_zeros()` (2026-10-24): a static field of a cached shape
  reads as zeros within the block. `tensor_assembly._known_fields_of`
  evaluates the form at one point only to learn which known fields it reads
  (the value is discarded); eager torch evaluated every coefficient there at
  every Jacobian product (JET: the spline of psi and the backward of its
  gradient). Torch, one JVP of the JET stage at 9 modes: 737 -> 473
  operations on one-element tensors, about 148 -> 110 ms. The remaining
  ones are the coefficient's own gradient (a backward under `vmap`).

## Closures and batches (2026-11-13)
- A value a model needs per member (a coefficient, an amplitude) goes through
  the object, `ParametricField(func, params)` with `func(params, x)`, never
  through a closure (`lambda x: a * source(x)`). A closure shares `a` across a
  batch, and with a traced `a` the gradient through `solve_pure` fails; that
  failure is now a `TypeError` that names `ParametricField`. Python floats in
  `params` are converted to array leaves (see `utils/NOTES.md`).
- Boundary keys name spaces by index (`"1/west"`), as noted above.

## `Transmissive` boundary condition (2026-11-28)
- Zero-gradient outflow: the ghost state of the face flux is the interior trace.
  Registered under a label like `Dirichlet` (`boundary_conditions={"east": ...}`,
  the PINN-like label dict), no data. `is_ghost_state_condition` names the two
  conditions the DG scheme (and the pointwise DG path) imposes through the flux's
  ghost state; every former `isinstance(bc, Dirichlet)` test of those paths uses
  it. The finite volumes take it as their exterior state. CG-FEM does not support
  it (it would go to the boundary weak-form path).
- Value equality (`KeyEquality`, empty key): it sits in the scheme's aux_data.

## Synthetic slices and component data (2026-11-29)
- `synthetic_data.py`: `plane_points` (regular grids on planes `z = const`
  inside a domain, by its signed distance) and `noisy_subset` (a share of
  each plane, Gaussian noise). Host numpy on purpose: the observations go to
  a data residual's `data_args`, shared by a batch without duplication.
- Noise level relative to the largest value norm (the peak speed), one level
  for every component, as the velocity encoding of a phase-contrast MRI. A
  level relative to each component's own scale would make the small
  transverse velocities as noisy as the axial one in relative terms, which
  no device does.
- `CollocComponentsDataResidual(components, ...)`: data on some components of
  the first variable. A network `x -> (u, v, w, p)` ("vec" layout, the 5 x 16
  budget of the aneurysm PINNs) is measured on its velocity only; the plain
  `CollocDataResidual` returns the whole first variable.

## Navier-Stokes with a residual on part of the boundary (2026-11-29)
- The aneurysm WS-PINN (`pinns/stationary_pdes/elliptic_systems/
  navier_stokes_3d_aneurysm.py`) knows the wall and the slice data only:
  `NavierStokesND(..., bc_residuals={"wall": VelocityDirichletResidual(...)})`
  and no term on the inlet and outlet groups. Nothing to add to the library:
  the residuals are a dict by label, the projector sums the labels present.
  `VelocityDirichletResidual` (the unsteady module's public no-slip, with
  `time_domain=None`) serves the stationary model; `_NoSlipResidual` stays
  private.
- The sampler draws every boundary group of the domain, residual or not; a
  dict `n_bc={"wall": n, "inlet": 1, "outlet": 1}` keeps the unused draws at
  one point (an int is split evenly across the groups).
- Test: `tests/test_jax/physical_models/test_navier_stokes_wall_and_data.py`
  (labels, weights, `n_theta`, a few ENG steps; 3 s).
- Measured on the aneurysm (2026-11-29, details in the example README):
  dense clean slices give the velocity to 0.4 % by themselves and the
  physics is what yields the pressure; with 20 % of the points and 15 %
  noise the data-only fit follows the noise (0.62) and the physics brings
  the velocity to 7 %. Transfer to a bulge stretched by 1.3 (wall + old
  slices, new slices, physics): full weights 98 s, PiSSA / LoRA rank 4
  58-60 s, from scratch 267 s, all at 2.2e-3. The wall stays in the
  second transfer stage: the no-slip is known on the new geometry, there
  is no reason to release it while the new slices are fitted.
