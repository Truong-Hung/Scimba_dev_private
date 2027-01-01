# neural_operator/physic_no/solver_based: design notes

Docstrings say what the solver-based operators do; this file says why.

## Latent networks (`latent_nets.py`)
- What a conditioned Galerkin operator asks of this layer is narrow, and
  saying so keeps it replaceable: given the field's values at fixed sample
  points, produce a fixed-length `z`. Nothing here knows about meshes, schemes
  or solves.
- The compression has to be real, or the exercise measures nothing. Reading
  `z` off the field rather than the parameters lets the operator work on
  families with no parameters at all. But if the field is affine and the code
  is its Fourier spectrum, the code is the parameters up to a bijection, and
  one has merely rewritten the oracle. Keep the field's shape richer than the
  code's length.
- The code must not depend on how finely the field was sampled:
  `FourierLatentNet` divides by the number of points, otherwise doubling the
  grid doubles every coefficient and the trained weights stop meaning anything
  the day the sampling changes.
- `latent_size` is declared rather than inferred: the operator reads it before
  any PDE exists, to size the `z` placeholder its basis network carries.
- `FourierLatentNet` is the ordinary encoder for a field on a regular grid: a
  truncated spectrum keeps what varies smoothly and drops what the grid
  resolves badly, has a fixed length whatever the field, and is linear, so the
  MLP learns the map from spectrum to basis, not the Fourier transform.
- The imaginary part of mode 0 is identically zero (a real signal's mean is
  real), so one MLP input is always a constant; its weights count in
  `n_theta` and never move. Kept rather than trimmed: a special case on the
  first mode costs more clarity than a few dead weights cost anything.
- Asking for more modes than the grid carries raises: the rest would be
  zeros, and reading them as information is a mistake that stays silent.
- `spectrum` is split from `__call__` so a test can read the transform without
  the network, and an example can plot it.

## `solve_preconditioned` (`preconditioned_solve.py`)
- Why the file exists: `Galerkin.solve` carries the nonlinear strategy, hence
  its preconditioner, in the `nondiff_argnums` of the `custom_vjp` of
  `solve_with_implicit_diff`, where it is also a cache key of `jitted_solve`.
  Two consequences, both fatal to a preconditioner one wants to refresh:
  it is hashed, so a relinearised multigrid is a new key and retraces the
  whole Newton step although only its leaves changed; and it is captured, so
  its probed diagonals and the LU factors of its coarse level become
  compile-time constants written into the HLO.
- The repository already knows the remedy on the solver side: `_newton_step`,
  under `newton_krylov_relinearised`, passes `mg` as a pytree; its structure
  does not move when its data does, so the step compiles once. What this
  function adds is differentiability: a neural operator differentiates
  through its propagator, which a solver does not need.
- One preconditioned Newton step suffices for a linear scheme, where the
  residual is affine and one iteration solves exactly (up to Krylov).
- The backward pass uses the implicit function theorem, as the solver layer
  does: at `F(theta, u*) = 0`, `du*/dtheta = -(dF/du)^-1 dF/dtheta`, so solve
  the adjoint `J^T lam = g` and push `lam` through `F`'s dependence on `theta`.
  The transpose is not written by hand: `jax.linear_transpose` produces it
  exactly from the same JVP as the forward pass; a hand-written one would be a
  second implementation to keep in sync.
- The adjoint is preconditioned by the same cycle, built on `J`, not `J^T`. On
  a non-symmetric operator (advection) it is not the ideal preconditioner of
  the transpose, but in practice still a good one, and it is what codes do.
  Preconditioning the adjoint with a cycle built on another operator would be
  wrong, hence the same object serves both passes.
- The preconditioner receives a zero gradient. It is differentiable in JAX's
  sense (a pytree of floats) but not part of the model: letting the gradient
  reach it would optimise how to solve instead of what is solved. The zero is
  returned explicitly rather than through a `stop_gradient` at the call, so
  the property holds whatever the caller. The initial iterate also gets zero:
  the solution does not depend on it.
- `assembly_fn` and `jvp_fn` are static and memoised per class, so they are
  sound cache keys.
- Under `vmap` the `while_loop` does not stop per member: the whole batch runs
  until the last member converges.

## `GalerkinSolverOperator` (`galerkin_operator.py`)
(Translated from the French docstrings this text replaced.)

### A solver as a neural operator
- The three movements of a neural operator already exist in a Galerkin
  scheme, under other names: the encoder turns the PDE data into a scheme on
  the approximation space; the propagator solves the scheme (the physics acts
  there, and it is a real solver, not a network); the decoder evaluates the
  expansion `sum_i alpha_i phi_i` where the caller asks.
- What changes compared with an ordinary neural operator: the latent state is
  not a learned vector but a discrete object whose meaning is known (DOFs on a
  basis). The operator is exact from initialisation (it is a solver), it
  generalises to any PDE the scheme can pose, and what remains to learn is no
  longer "the solution" but the basis: which local functions best represent
  the solutions of the PDE family of interest.
- What learns: the space (`VariablesDG`, `VariablesFE`) is the only field that
  carries parameters, and only if its basis declares some
  (`PatchwiseParametricBasis` does, `AnalyticBasis` does not). Nothing else is
  optimised: not the mesh (repository rule: in geometry what learns is the
  mapping, not the nodes), not the flux, not the physical model.
- The gradient goes through the solve without differentiating through the
  Newton iterations: the propagator uses `jitted_solve`, a `custom_vjp`
  whose backward pass solves the adjoint `(dF/du)^T lam = -g` once at the
  solution. A gradient costs one more linear solve, whatever the number of
  forward iterations.
- The batch: a PDE family is solved in one compiled program; models are
  stacked by `create_batch` and `solve_batch` vmaps. It vmaps over the models,
  not the space: the space (hence the learned basis) is shared by the batch,
  which is exactly what is learned (a basis good for the whole family) and
  what makes the batch possible (one geometry, one set of weights).

### Constructor
- Default solver: a dense-Jacobian `NewtonSolver`, the right default here:
  a learned operator's spaces are small (that is their point), and a dense
  factorisation costs less than convincing a Krylov, especially under `vmap`
  where a Krylov `while_loop` can no longer stop per member. It iterates to
  `||F|| <= 1e-10` (`DEFAULT_SOLVER`, `max_iter=20`): one step on a linear
  scheme (the loop stops as soon as the residual is below the tolerance), a
  converged root on a nonlinear one. It used to be `max_iter=1`, whose output
  on a nonlinear scheme was the first iterate and whose implicit gradient
  (which assumes `F = 0`) was the gradient of nothing. Under `vmap` members
  may take different counts, the batch runs to the slowest. A fixed-step
  strategy is passed explicitly (`NewtonSolver(max_iter=k, tol=0.0)`);
  `propagator_with_report` returns the `SolveReport` to check convergence.
- `weak_model_fn` bridges the two ways scimba describes a PDE: a
  `PhysicNOProjector` samples `AbstractPhysicalModel`s (residuals, PINN side),
  a Galerkin scheme expects a weak form. The translation is physics, so it
  belongs to the user, like the weak form itself. `None` when the caller
  already provides what the factory expects.
- The solver is built once and kept: it travels in the `nondiff_argnums` of a
  `custom_vjp` and is a cache key of `jitted_solve`, so it must be hashable
  and stable; a new solver per call would retrace the whole solve at each loss
  evaluation.
- The preconditioner is a field of the operator, not of the solver, which is
  what lets it be refreshed. Stored in the solver it would travel in the
  `nondiff_argnums` and be a cache key: relinearising would retrace the whole
  step. Here it is a pytree whose structure does not move when its data does.
- `preconditioner_factory` is a factory rather than an object: called in the
  propagator, it rebuilds the cycle on the current basis at each solve. It
  lives in `aux_data` (a callable), so it must be a stable object (a module
  function or a kept closure, never a rebuilt lambda), or each call gets a new
  treedef.

### Encoder
- The space is reread from `self` at each call, which is what makes learning
  possible. A reference scheme built once would freeze the basis: it would
  carry the weights of its construction day, the optimiser would update the
  others, and the loss would stop depending on what is optimised, with nothing
  raised (the gradient exists and is zero).

### Propagator
- Goes through `jitted_solve` rather than `Galerkin.solve`. Both do the same
  solve, but `solve` ends with `scheme._store_dofs(...)`, a Python mutation:
  impossible under `vmap`, and useless here since an operator wants the DOFs,
  not a scheme caching them. The version used is pure, jitted, memoised on its
  callables, differentiable by the implicit function theorem.
- ⚠ BACKEND DIFFERENCE (torch), known limit: training runs eagerly, about
  11 s per epoch against 25 ms on JAX (advection-diffusion example, 2026-10-07).
  The epoch does not compile on torch: the adjoint's custom rule, the cell
  context written inside the `vmap` body, Newton unbounded under `vmap`, then
  an AOTAutograd internal assertion (see notes/dual_backend_plan.md, "NO
  hybride compilé"). Correct, only slow.
- The cycle is rebuilt in the trace on the current basis. Measured: its values
  (L2 transfer matrices, inverse masses, smoother blocks, assembled and
  factorised coarse operator) cost 0.26 ms once compiled against 2.75 s eager,
  a factor 10 700. The preconditioner is always up to date at an invisible
  price: no ageing, no relinearisation to schedule, no leaving the training
  loop to refresh it (which cost 24 s per round trip).
- What stays outside is the topology, and not by choice: the domain calls
  `.item()` on its bounds when a physical model enumerates its boundaries, so
  domain, model and schemes cannot be built under trace. The factory captures
  them and only recomputes values.
- The preconditioned path does not go through `jitted_solve`, which hashes the
  solver and thus its preconditioner; `preconditioned_solve` redoes the
  adjoint to keep the preconditioner as an argument.

### Decoder
- Pointwise, and the `vmap` over points belongs to the loss. Not a calling
  convention: it keeps the variable differentiable in `x`. A PINN-type term
  can be added to the data loss, written `u.gradient("x")` on the `"x_beta"`
  `ParamFunction` that `PhysicNOApproximationSpace.create_variables` builds,
  which is inexpressible on a decoder that already returns an array of values.
  Second virtue: `beta` is computed once per PDE, not once per point.
- Uses `_classical_local_evaluate_pure`, which locates without branching, as
  differentiability requires. The batch variant is faster for reading values
  but walks a front in a `while_loop` and repairs under a `cond`: under the
  loss's `vmap` the `cond` becomes a `select` evaluating both branches, and
  every point pays the repair.

### `with_multigrid`
- Four things a user would need to know to build the cycle by hand, and no
  longer has to:
  - the transfer must be the local L2 projection (`CellwiseL2Transfer`). Fast
    transfers prolong by nodal interpolation, which coincides with the L2
    projection only for a nodal basis; a learned basis is neither nodal nor a
    known modal one, and interpolation transfers the wrong thing silently;
  - the levels share the network: a learned field `m(x)` lives on the domain,
    not on a grid, so coarse spaces must carry the same object, otherwise the
    cycle corrects an operator that is not the one being solved. The caller
    builds them so; it is the only thing still asked;
  - the cycle is cut from the gradient: a preconditioner is an accelerator,
    not part of the model; letting the optimiser see through it would optimise
    how to solve. The transfer matrices and smoother data are functions of the
    basis, hence of a learned parameter;
  - BiCGSTAB, not CG: with advection the Jacobian is not symmetric, and CG
    does not converge slowly, it stagnates or diverges while returning an
    iterate that looks converged.
- The docstring said the cycle is built once on the current basis and ages as
  the basis is learned (licit: an approximate preconditioner costs
  iterations, it does not lie; `MG.relinearise` would correct it the day the
  training loop offers a per-epoch hook). The current propagator rebuilds it
  in the trace at each solve (see above), so this note describes the earlier
  behaviour.
- `max_iter_linear` is bounded by default: under `vmap` a Krylov
  `while_loop` cannot stop per member, so the whole batch runs until the last
  converges. But too low a cap buys time with accuracy, with a confusing
  symptom: an error that grows under refinement, because it is the solver's,
  no longer the discretisation's.
- Default smoother: damped block Jacobi (`omega=0.8`), the right choice in DG
  (a cell owns its DOFs, blocks do not overlap).
- `scheme_for_level` is required: only the caller knows which PDE the levels
  discretise (the cycle is a preconditioner, so one member of the family is
  enough).
- What is done once, off-trace, is the topology: schemes (hence domains and
  physical models, which cannot be built under trace) and children tables.

### `with_preconditioner`
- The preconditioner is stored on the operator and traced as a pytree:
  replacing it by a refreshed version only changes leaves, the compiled
  function stays valid, and relinearising every epoch no longer costs a
  compilation.
- It is frozen as a block, and this is required. The cycle's levels carry the
  same network as the operator (a learned field lives on the domain), so the
  same arrays appear twice in the pytree. Active on both sides,
  `auto_partition` refuses: a shared active leaf does not survive a `jit`
  boundary (it becomes two independent tracers and the parameter count
  differs inside and outside).
- `jax.lax.stop_gradient` is not enough: it cuts the gradient, it does not
  change the role. The two axes are independent in this repository, and
  `auto_partition` reads declarations, not gradients. `trainable(obj, False)`
  is the barrier: the whole subtree is frozen.

### `ndof`, shapes
- Parameters, not leaves: the space also carries mesh, quadrature and DOFs,
  leaves nobody optimises; counting them would read thousands of parameters
  where a network has three hundred. "What is active?" has an answer in the
  repository: `auto_partition`.
- `alpha` is not an array here: the encoder returns a scheme (a pytree).
  `alpha_shape` describes what the propagator draws from it, the only
  fixed-shape thing on this path.

### Multigrid factory and network substitution
- `_scheme_with_network` is a shallow copy, and this is essential: rebuilding
  the scheme would rebuild the physical model, whose initialisation
  enumerates the domain's boundaries and calls `.item()` on its bounds;
  impossible under trace, which long made building the cycle in the graph
  fail.
- `_MultigridFactory` is the split that makes a multigrid usable under a
  learned operator. Captured: domains, physical models, schemes, meshes,
  children tables (independent of the basis, and not buildable under trace
  anyway). Recomputed at each call: L2 transfer matrices, inverse masses,
  smoother blocks, assembled and factorised coarse operator (entirely
  basis-dependent), 0.26 ms once compiled against 2.75 s eager.
- It has a value `__eq__` because the factory is a callable, hence
  `aux_data`: without it two identically built operators would have different
  treedefs and share no executable. The same rule had to be applied to
  smoothers and meshes.
- `substitute_network`: the repository usually refreshes a learned basis by
  rebuilding the space (mesh, quadrature, connectivity, basis), although only
  the basis changed; the rest is geometry, independent of `u`. And it is not
  only arithmetic saved: rebuilding a `Mesh` gives an object not equal to the
  previous one (value equality was given to `ref_quad`, not to the mesh), so
  everything memoised on it misses silently (cell colouring, pure topology,
  would be recomputed at each refresh). Keeping the object makes
  identity-based memoisation possible again.
- The sharing `trial_basis is test_basis` is preserved. In Galerkin both are
  the same object and `VariablesDG.tree_flatten` lists both: separating them
  would give two copies that diverge at the first optimisation step (the
  Helmholtz DG bug, found three days later as "the gradient is wrong").
  `basis` is a property following `trial_basis`, as is `test_basis` in the
  Galerkin case; a different test basis (Petrov-Galerkin) is stored on its
  own and left as is, only the trial basis carries the network.

## Conditioned operators (`conditioned_galerkin_operator.py`)
- `GalerkinSolverOperator` learns one basis for a whole family: the network is
  shared by the batch and only the model varies. Right when the family is
  tight (one enriched basis serves everybody); wrong as soon as the best basis
  depends on which PDE is solved: a basis cannot place its boundary layer in
  two places at once. Here the basis is a function of the PDE's data,
  `phi_theta(x, z)` with `z = latent(pde)`; only `z` changes across the batch,
  the weights `theta` stay shared (still what is learned).
- The cut follows the neural-operator one, not the solver's: the encoder only
  reads and samples (never solves or conditions); the propagator turns the
  code into `z`, conditions the basis, builds and solves the scheme. The scheme
  is built in the propagator, and has to be: it must sit on the already
  conditioned basis (the assembly integrates the basis), so it cannot exist
  before `z`. Sampling in the encoder and everything after `z` in the
  propagator makes `alpha` a real discretisation of the input, as a
  DeepONet's branch net receives a sampled function. The encoder returns the
  model with the code because the propagator still needs it for the scheme.
- Two ways to produce `z`, the same class: conditioned by `mu`
  (`code = pde.mu`, `latent_net = None`) or by a field `b`
  (`code = b` at grid points, `latent_net = FourierLatentNet`). The first is
  the oracle of the second: it hands the basis the exact parameters for free
  and adds no trainable weight (`pde.mu` is a frozen leaf). It answers "at
  equal parameter count, does seeing the PDE help?" before any encoder is
  written; if not, the family is too tight and no encoder will rescue it.
- `z` is carried by the network, never passed to the basis. The assembly calls
  `basis(i, points)` and inside the network as `net(y)` (one argument). Making
  `z` a second argument would touch `__call__`, `derivative`,
  `at_unit_cell_point`, `_at_unit_cell_point`, `basis_values` and every
  assembler calling them. The network holds `z` as a leaf and stays a function
  of `x`, so nothing in `linear_approximation` changes; it only has to answer
  `with_latent`.
- `beta` carries `z`: the decoder is called per point, long after the encoder,
  and needs this PDE's basis, so the propagator returns
  `concatenate([dofs.ravel(), z])` and the decoder splits it. Rebuilding the
  conditioned space per point costs nothing at run time (a `copy.copy` at
  trace time).
- `with_latent` is the whole protocol asked of a conditioned network. A
  network wanting more (splitting `z` between factors) defines its own
  `with_latent`; one holding a `z` field needs nothing. It is a shallow copy,
  deliberately: the network is rebuilt once per PDE and, at the decoder, once
  per evaluated point; reconstructing would rebuild the weights. Only one
  field is rebound and leaves are shared with the original, sound because they
  are shared frozen data on that path (the optimiser sees the operator's own
  network, not these clones).
- `code_fn` and `field_of_pde` must be stable objects (module functions or
  memoised closures, never a lambda rebuilt per call), on pain of a fresh
  treedef and a compilation per construction.
- `latent_size` is read off the placeholder `z` the space's network carries,
  which must have the final shape: `beta_shape` is declared once, and a `z`
  changing length would change the treedef on the first call and recompile
  everything.
- `code` is the one method a subclass overrides to change what conditions the
  operator.
- `conditioned_variables` goes through `substitute_network`, keeping the mesh
  (a rebuilt `Mesh` is not equal to the previous one, so memoisation misses
  silently) and `trial_basis is test_basis` (whose loss is the DG Helmholtz
  bug).
- The decoder is pointwise and the `vmap` over points belongs to the loss, for
  the same reason as the parent (the variable stays differentiable in `x`).
- `ndof` counts both the basis network and the latent one: the inherited
  version counts the space alone, right when `z` is read off the PDE and wrong
  as soon as a `latent_net` exists; the repository's acceptance criterion is
  `n_theta` equal to the sum of the declared fields, exactly.
- `alpha_shape` keeps the inherited meaning (the DOF shape, the one fixed
  shape on the path) rather than inventing one for the `(pde, code)` pair.

### `FieldConditionedGalerkinOperator`
- The step the oracle exists for: handed only the field evaluated at fixed
  points, it has to recover whatever the basis needs.
- It must never read the parameters, or it is the oracle in disguise:
  `field_of_pde` returns a callable of `x` and everything downstream sees
  values only. A test setting `mu` to `nan` and still getting a finite answer
  makes this checkable.
- The grid is written as `jnp`, and that is the declaration: as `numpy` it
  would be a compile-time constant in the HLO and an unhashable array in a
  treedef. As `jnp` it stays a value, shared by the batch (the space travels
  at `in_axes=None`), and nothing declares it trainable, so it is frozen, as
  sample points should be.
- `latent_net` is required: raw samples are not a latent code, and handing
  them to the basis would make its width depend on the grid.

## `SchemeFactory`: value equality instead of a closure per operator (2026-10-04)

The five Galerkin operators built their `scheme_factory` as a local closure,
which landed in the `aux_data` and compared by identity: two operators built
alike had two treedefs (measured, it was the only differing entry). It costs
nothing in a training run, where one operator is flattened and rebuilt with
the same closure; it costs a full compilation per identical rebuild, and
blocks `create_batch`. `SchemeFactory` compares its parts through `StaticRef`.
Measured on `advection_diffusion_1d_basis_conditioned_by_mu.py`: identical
output, same time (278 s), as expected.

## `FEMClosureOperator` (`closure_operator.py`, 2026-11-29)
- The other place a solver operator can learn: the basis is plain (an
  analytic Lagrange space, nothing active), the trained part sits in the
  weak form (a stabilisation or subgrid coefficient). A field `closure` of
  the operator rather than of the PDE model: the projector batches the
  models and trains the space, so a network inside the model would be
  stacked per problem and never trained.
- `closed_model_fn(pde, closure)` replaces `weak_model_fn(pde)`: the
  translation from the sampled model to the weak form is physics (the user
  writes it), and the closure must be read from `self` at each call, as the
  space is in `GalerkinSolverOperator.encoder`, or the loss stops depending
  on the weights. A module-level function: it sits in the `aux_data`.
- `ndof` counts `auto_partition(self)`, not the space alone: the inherited
  count would read 0 here.
- `ContinuousBatchedProjector` with ENG picked `jacfwd` when the parameters
  were at most the rows of one model, and the solve is a `custom_vjp`, which
  has no forward rule (the example only escaped with 353 parameters against
  289 rows). Fixed in the projectors (2026-11-29, `rows_jacobian`, see
  `nonlinear_approximation/numerical_solvers/notes/batched_and_multitime_projectors.md`):
  `GalerkinSolverOperator.supports_forward_mode = False`, and a refused
  forward trace falls back to reverse mode.
- `warm_start` (2026-11-29): a closure that makes the scheme nonlinear (a
  `tau(u)`) is solved by the operator's Newton, which has no damping and
  starts from zero DOFs by default. `warm_start=ClassicalSUPGTau()` closes
  the same PDE by a reference closure, solves it first and starts the Newton
  there; the encoder then returns the pair `(scheme, reference scheme)`,
  `propagator_with_report` unpacks it. The reference solve is under
  `stop_gradient`: the implicit gradient of a root does not depend on the
  starting point (and the reference closure is behind `trainable(.., False)`,
  so a learned reference is not trained through this path). Measured on the
  SUPG example: 3 to 5 Newton iterations per problem with the trained
  `NonlinearSUPGTau`.
- A scheme first met under trace takes the general FEM assembly (warning
  "reached its assembly unprepared"): the fast plan of a space structure is
  verified on a concrete run. The example evaluates a new closure once
  before training it; a training loop that starts cold pays the general path.
