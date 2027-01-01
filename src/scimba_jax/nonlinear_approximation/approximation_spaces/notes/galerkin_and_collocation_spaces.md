# nonlinear_approximation/approximation_spaces: Galerkin, collocation, interpolation spaces

Themed part of the design notes of this folder (index: `../NOTES.md`). Sections are verbatim, in chronological order.

## `approximation_spaces.py`

### The space declares nothing about its models
- `trainable` is a door: a leaf is active only because the field holding it
  says so (`Linear.weight`, `SIRVectorField.beta`). An earlier version marked
  every model here with the instance form; since the mark no longer selects
  anything (it only freezes, in the negative direction), that call only added
  a static field to each model's `aux_data`, while reading as though it
  decided what is learned. Freezing one model out stays available and useful:
  `AbstractFlowsApproxSpace.idx_current_flow` does exactly that.

### No hand-written `tree_flatten`
- The hand-written one put `*self.models` in `children` and dropped every
  attribute not declared `static()`, which is why subclasses had to declare so
  much. It existed to say what is differentiated; now that the role is
  declared separately (`trainable`), the generic `ScimbaPytree` classification
  is enough, and it keeps unknown attributes instead of silently losing them.

### `jac_intermediate_value_theta(i, partition, combine)`
- `partition`/`combine` must match whatever the caller (ENG's Gram-matrix
  assembly) uses for its own theta, otherwise this Jacobian's parameter axis
  has another size than the caller's other theta-Jacobians it is
  concatenated/summed with. That used to be silently guaranteed by always
  differentiating the whole unpartitioned space, ignoring any custom
  partition: a real bug, fixed with this signature change. A caller passing a
  partition that excludes some leaves (a scheme's `dofsl`) got a
  shape-mismatch crash, since the method never mirrored that exclusion.
- `None` (the default) means `partition_parameters.auto_partition`, the rule
  the projectors use, so a direct call outside an optimiser (the two
  diagnostic examples do exactly that) counts the same parameters as the
  training that follows. It used to mean "the whole space is active", the old
  default everywhere; with the split declared, "everything" would put geometry
  and dofs on the parameter axis.
- The import of `partition_parameters` is local because that module imports
  this class.

### Shared helpers (2026-10-04)
- `typed_variable` replaces seven identical copies of "compose the processings,
  then wrap as ParamScalar/Field/VecFunction" (the copy in
  `densityflowfields` is left until that file is reworked).
- `per_model` normalises a processing argument to one callable per model and
  checks the length. `PhysicNOApproximationSpace` broadcast a length-1 `pre`
  list twice and a length-1 `post` list never, so `post_processing=[f]` with
  two operators raised.
- `dofsl_pre_processing` is the one "concatenate all but the last argument,
  pass the dofsl apart" function; `dg_`, `collocation_` and `physic_no_`
  pre/post processings are aliases (post = `default_post_processing`), kept
  because examples and `inverse/fwi.py` (now in scimba-waves) import them.
- `AbstractApproxSpace` copies `dims`: it used to keep the caller's dict and
  write `"t"`/`"mu"` into it, including the shared mutable default `{}`.

### FBPINN windows: normalized once per point (2026-10-04)
- `window_function(x, i)` normalized by the sum over all subdomains, and
  `create_variables` summed over `i`: N^2 bump evaluations traced. XLA removes
  the duplicates at run time, not at compile time.
- The builders now return a `NormalizedWindows`: `raw_windows(x)` gives every
  raw bump as a list, `each(x)` normalizes once, `all(x)` stacks, and
  `windows(x, i)` keeps the old contract (plots, hand-written callers). The
  space uses `each` when it gets a `NormalizedWindows`, otherwise calls
  `window_function(*args, j)` as before.
- A list of scalars, not an array: stacking then slicing per subdomain was
  17 % slower to run at N=9. The list also keeps the old evaluation order
  (`1.0 * b_0 * b_1 ...`, Python `sum`), so the windows are bit-identical.
  The Cartesian builder computes each 1D bump once per axis (n*d instead of
  N*d).
- Measured, Laplacian of a 2D FBPINN (MLP [16, 16] per subdomain, 2000
  points), first call / run: N=9 2.84 s -> 0.6 s, 37.6 -> 38 ms; N=16
  9.1 s -> 1.3 s, 61 -> 54 ms; N=36 58.8 s -> 2.95 s, run equal. Examples,
  same losses: 2D 158 -> 84 s, disk 53 -> 37 s.

## `collocation_approximation_spaces.py`
- The assemblers are pytree children (declared `dynamic()`), so gradients flow
  through the kernel/center parameters via the Newton solver's implicit
  differentiation; `matrix_free` and `newton_kwargs` are static. No manual
  `tree_flatten`: the ScimbaPytree markers handle it.
- `gauss_newton_adjoint` and `danskin` select the adjoint (backward pass) of
  each assembler's `EllipticCollocationScheme.solve()` and are forwarded
  explicitly, not through `newton_kwargs`, which is reserved for forward
  solver mechanics (`max_iter`, `tol`, `square_solver`,
  `matrix_regularization`). Exact semantics in
  `scimba_jax.linear_approximation.collocation.collocation_solve.newton_solve`.
  `danskin` is valid only when the downstream loss matches what each
  assembler's solve minimizes (same points, same regularization term).

## Time-dependent collocation (`time_discrete_collocation_approximation_spaces.py`)

### The space
- Extends the idea of `CollocationEllipticApproximationSpace` (solve inside
  `get_intermediate_values` so gradients flow through the solver's implicit
  differentiation) to a `TimeDiscreteCollocationScheme`: each assembler's
  `initialize()` (fits the initial condition) then `solve()` (Runge-Kutta time
  stepping, a sequence of `EllipticCollocationScheme` Newton solves) runs
  fresh at every call, so the whole trajectory is differentiable with respect
  to the trainable basis network (through the RK stepping and, within each
  step, the Newton solver's implicit-function-theorem VJP).
- Three states are stacked per assembler on a new axis right after the
  assembler axis: the final state `u_i` (at `t0 + nt*dt`, index 0), the
  one-step-before `u_n` (at `t0 + (nt-1)*dt`, index 1), the fitted initial
  `u_0` (at `t0`, index 2). Still the same 1-tuple `(dofsl_stacked,)` as
  `CollocationEllipticApproximationSpace` (now `(n_assemblers, 3,
  *dofsl_shape)`), so `model_type`/`get_vmap_axes` need no new reserved symbol
  and every collocation model_type ("x_dofsl", "x_mu_dofsl", ...) keeps
  working.
- `no_tqdm` defaults to `True` here (unlike `solve()`'s own default):
  `get_intermediate_values` re-runs the whole `nt`-step trajectory at every
  call, once per training epoch under a `Projector`, so a per-call progress
  bar would print once per epoch.

### `get_intermediate_values_shapes` must describe the stacked array
- `AbstractApproxSpace.jac_intermediate_value_theta` (ENG's Gram-matrix
  assembly) uses `math.prod(shapes[i])` as the target size when reshaping the
  Jacobian of `get_intermediate_values()[i]`, so the shape must be that of the
  same array. Returning one assembler's bare `dofsl.shape` (ignoring the
  `N_STATES` packed states) silently reshaped the Jacobian to `n_dofs` instead
  of `N_STATES * n_dofs`, which ENG's Gram matrix then failed to reconcile
  with its correctly sized per-point Jacobian: `ValueError: Size of label 'j'
  ...`.

### `RKStageConsistencyResidual`: self-supervised training
- Lets a physical model express a self-supervised signal analogous to the
  stationary case's "re-check the PDE residual at fresh points": the
  strong-form residual of the last RK stage, `u_i + a_ii dt A(u_i) - u_n`,
  uses only `u_i`/`u_n`, and the initial-condition anchor `u_0 - u0(x)` only
  `u_0`; both are evaluable at held-out points without the exact
  time-dependent solution (`u0` is problem data). It generalizes to arbitrary
  points the "known field" trick `_RKStageResidual` and
  `TimeDiscreteCollocationScheme.initialize` use at the fixed collocation
  points; it is a ready-made residual built from the three fields the space
  exposes, for any single-assembler space, as `LaplacianResidual` is for the
  stationary space. Plug it into `physical_residuals["interior"]` of the model
  driving the outer `Projector`; full pattern in
  `examples/examples_jax/kernel/time_dependent/1d_heat_equation_deep_basis.py`.
- Component 0 is the equation the inner Newton solve already zeroes at the
  collocation points (`_RKStageResidual`'s strong-form recurrence, for one
  purely implicit stage); `spatial_residual` is bound to the last stage's own
  implicit time, matching what that stage solved.
- Component 1 is needed because component 0 alone has a null space: any
  feature combination with `A(u_i) ~ 0` and `u_i ~ u_n` (near-affine features)
  satisfies it everywhere, and training on it alone collapses the basis toward
  that trivial, wrong solution. Measured on the 1D heat equation: trained L2
  error 0.40 against 0.0035 for the untrained basis, with the training loss
  down to 8e-14: a genuine minimizer of the wrong objective (see the module
  docstring of `1d_heat_equation_deep_basis.py`).

## `d dofs / d theta` of a Galerkin space: implicit, not `jacrev` (2026-10-08)
- The chain rule of #357 (`dr/dtheta = dr/dtheta|_dofs + dr/ddofs . d dofs/dtheta`,
  the second factor computed once for all collocation points) was right; the
  ONE computation of `d dofs / d theta` was the generic `jax.jacrev` of the
  solve: one cotangent per DOF, each through the implicit VJP (an adjoint
  solve, then `lam^T F` back-propagated through the whole assembly: `lam` is
  full, so every cotangent touches every cell), all vmapped. Memory
  `N_dofs x N_cells x n_local x n_quad x width`: 34.8 GB on the 3D Q2
  advection of `fem/learnable_approach/advection_3D_fem_patchwise.py`
  (729 DOFs, 353 parameters; measured by F. Lecourtier), invisible in 1D/2D.
- `DGEllipticApproximationSpace.jac_intermediate_value_theta` now applies the
  implicit function theorem on the other side: `-K^-1 dF/dtheta`, with
  `dF/dtheta` taken on the assembly alone at the solution (forward mode,
  `JACOBIAN_CHUNK` columns at a time) and ONE solve for all its columns
  (dense from `assemble_level_operator` up to `DENSE_SOLVE_MAX` DOFs,
  matrix-free Krylov beyond). The DOFs are taken in the solver's layout
  (`solve_pure`) and each column brought to the stored layout (`_dofs_view`:
  a container's `split`, stacked, the rule of `BlockStructuredVariables.dofsl`).
- Measured on that 3D case: 3.7 s and 1.2 GB for the whole process (was an
  OOM); dense ENG trains, 2.1 s per epoch, loss 0.98 -> 1.7e-4 in 20 epochs,
  L2 error 1.2e-3 against 1.5e-1 for the classical FEM (gain 125).
- The `jacrev` also returned NaN on every strongly imposed (Dirichlet) row
  with the space's matrix-free BiCGSTAB (98 whole rows of 125 at
  `n_cells = 2`), which makes the whole Gram NaN; the implicit Jacobian has
  exact zeros there. Cause not investigated (presumably the adjoint
  BiCGSTAB breaking down on a right-hand side carried by an identity row).
- Equal to the `jacrev` to 1e-9 (relative) on the DG and FEM containers of
  `test_container_learnable_coefficient.py`, and to 5.7e-11 on the finite
  entries of the 3D case. Small 1D/2D examples are 5-10 % slower and give the
  same results to the last digit (learned DG basis 9.8 -> 10.3 s, DG inverse
  reaction 5.3 -> 5.9 s); kept everywhere for the NaN rows and the memory.
- `warm_start=True` gives the space the FWI's contract (`warm_state =
  {"dofsl_init", "adjoint_init"}`, one start per assembler in the solver's
  layout, and `with_warm_state`): `get_intermediate_values` and the implicit
  Jacobian start their solves there, and the solve's backward rule returns
  `(u, lambda)` as the cotangents of the two starts, which is what the
  projector reads as the next state. `None` by default: same treedef, same
  solves as before. Measured on the 3D advection (729 DOFs, BiCGSTAB, 30
  epochs, idle machine): 0.416 s per epoch cold, 0.433 s warm, the refresh
  evaluation eating what the starts save; the slow epochs stay (the
  line-search trial points with a large step have a badly conditioned basis,
  whatever the start). The LU through the blocks is 0.306 s there. Not
  measured on a mesh where the LU no longer fits.
- `get_intermediate_values` stores the solved DOFs into its assemblers (as
  `solve()` always did): a function that closes over the space instead of
  taking it as an argument leaks the traced DOFs into it.
- `dF/dtheta` local, per scheme family (2026-10-08). Measured on that 3D case
  ([10, 10, 10], 271 parameters): the forward-mode `dF/dtheta` was 1.6 s of a
  1.8 s epoch (271 passes over the whole assembly; the solves, `K` and its LU
  cost milliseconds). A scheme class may now provide
  `parameter_jacobian(scheme_of, theta, dofs, chunk)`; the space calls it and
  falls back on `forward_parameter_jacobian` (galerkin.py) when it is absent
  or returns None, the idiom of `element_matrices` for the blocks.
  - The common part is `local_parameter_jacobian` (galerkin.py): a cell's or a
    face's rows are `d/dc` of a contribution linear in the test coefficients
    `c`, so their theta-Jacobian is one reverse pass in theta then forward in
    `c`. The other order (`jacrev` of the rows) repeats the forward derivative
    in `c` for every row: 710 ms against 88 ms on that case.
  - `EllipticFEscheme.parameter_jacobian`: volume rows that way (through
    `_volume_cell_integrals`, the contribution `_assembly_local_volume_cell_pure`
    now differentiates), scattered, a constrained row keeping `1 - s` of it;
    face, nonlocal and Dirichlet terms forward with the volume rows frozen
    (2.8 ms). 1553 -> 85 ms, equal to 6e-15; epoch 1.9 -> 0.40 s, the same
    loss curve to 6 digits.
  - `EllipticDGscheme.parameter_jacobian`: volume, interior faces (both
    sides' test coefficients, each side keeping its own rows) and boundary
    faces, all local. The face and volume functions take an optional
    `test_coeffs` and then return the contribution instead of the rows;
    the residual is unchanged. Equal to the forward Jacobian to 1e-12.
  - `LOCAL_JACOBIAN_MIN_RATIO = 4`: local only when the parameters outnumber
    the local coefficients 4 times (DG faces count both sides). The local one
    costs a pass per local coefficient, the forward one a pass per parameter.
    Measured: 2D DG mapping, 1 parameter for 32 coefficients, the local one was
    13 % slower over the whole run (now declines); DG inverse reaction
    (321 parameters, 80 DOFs) takes it, same results, 5.1 -> 5.7 s of a run
    dominated by compilation.
  - A subclass assembling its own residual (`PeriodicEllipticDGscheme`)
    gets None and the forward fallback.
  - Containers and other schemes keep the fallback until measured. NOProjector
    and batched solves never call any of this (one cotangent of a scalar
    loss through the implicit solve).
- MFENG cannot run on these spaces: its `G v` linearises through the solve, a
  `custom_vjp` (no forward mode).

- Where an ENG epoch goes on a learned FEM basis (2026-10-29, CPU, 2
  threads, warm timings, dense ENG with its default line-search grid of 10):
  - 2D nonlinear (`fem/learnable_approach/nonlinear_elliptic_learned_basis.py`,
    Q2 8x8, 289 DOFs, 337 parameters, 4000 points): 67 ms; line-search grid
    34 ms (10 Newton solves and residuals), `d dofs/d theta` 10 ms (local
    `dF/dtheta` 6.1 ms, forward fallback 101 ms; `K` dense 1.1 ms), one loss
    3.8 + 1.3 ms, the per-point Jacobians and the Gram the rest.
  - 3D advection (`advection_3D_fem_patchwise.py`, Q2 4^3, 729 DOFs, 271
    parameters, 6000 points): 295 ms; line search 179 ms, `d dofs/d theta`
    99 ms (local `dF/dtheta` 96 ms), one loss 15 ms.
  - So the backward is 15 % of an epoch in 2D, a third in 3D; the forward
    evaluations of the line search dominate both. The learned basis already
    takes the fast engine (tables recomputed through the network at every
    evaluation): residual 0.72 ms against 1.01 general, 0.20 for the plain
    Lagrange basis on the same mesh.
  - What would cut the local `dF/dtheta` further: `local_parameter_jacobian`
    runs one reverse pass in theta per local test coefficient (27 in 3D), and
    each re-traverses the network at every quadrature point. A basis that is
    pointwise linear in a fixed one, `(phi, grad phi)(x) = T_theta(x) (L, grad
    L)(x)` (a multiplier, a mapping Jacobian), declared by the basis, would
    let the network Jacobian `dT/dtheta` be taken once per quadrature point
    and contracted with `d rows / d T` (no network), and the assembly use the
    plain tables of `L` with `T^T D T`. Not implemented: a protocol on the
    bases, a route in the fast engine and in `parameter_jacobian`, on both
    backends; the measured ceiling is the third of a 3D epoch.

## `d dofs / d theta` of a collocation space (2026-10-08)
- `CollocationEllipticApproximationSpace.jac_intermediate_value_theta`: the
  solve is a regularised least squares differentiated by the Gauss-Newton
  adjoint, so `d dofs/dtheta = -(J^T J + lambda I)^-1 J^T dR/dtheta` (QR of
  `[J; sqrt(lambda) I]` as the solver's own adjoint; `-J^+ dR/dtheta` when
  `lambda = 0`). `dR/dtheta` from `EllipticCollocationScheme.parameter_jacobian`,
  one collocation point per reverse pass (each row is the equation at one
  point). Matrix-free solve, Danskin, the exact adjoint or a scheme without
  the hook keep the generic `jacrev`.
- Measured on the kernel_learned_basis configurations (DeepBasis, ENG):
  50 bases 7.2 -> 1.7 ms, 150 bases 25.6 -> 8.6 ms, 500 bases 674 -> 187 ms
  (about 15 % of a 4.5 s epoch there; the Gram, 5000 x 5000 kernel, is ~70 %).
- The closed form and the `jacrev` differ by 3e-4 at 500 bases, and a third
  computation (normal equations, numpy) by as much: the attainable precision
  of a least squares with a nonzero residual is ~kappa^2 eps (kappa 2.6e6).
  `dR/dtheta` itself is equal to 8e-16. On a well-conditioned case they agree
  to 1e-9 (test). Both are the Gauss-Newton adjoint, 95 % off the exact
  derivative (finite differences) on that configuration: the term
  `(dJ/dtheta)^T R` it drops is not small when the residual is not.
- The benchmark trains with SS-Broyden, which never calls this (one cotangent
  of a scalar loss). With ENG, 20 epochs: L2 3.7e-6 against 2.9e-3 (50
  bases), 1.2e-5 against 3.6e-3 (150 bases); not changed in the benchmark.

## `interpolation_approximation_spaces.py` (2026-11-06)

The reconstruction block of a semi-Lagrangian method on any mesh:
`u = B . (E theta)`, `theta = A d`, `d` the interpolation data. Maths:
`doc_math/06_interpolation_spaces.html`.

### What is stored (2026-11-22)
- The weights are the DOFs (spline coefficients, glued DOFs of a container),
  as in DG; the data `d` are kept beside them (`values`, the leaf
  `stored_values`, None when `A = I`). `A` runs once when data come in
  (`with_values`, `weights_of`, `with_function`); `with_weights` (a least
  squares fit, projection coefficients) reads the data back at the points.
  `evaluate` is `E theta` and the contraction, nothing on one mesh
  (`operator` None).
- Before: the weights were the data and `M = E A` ran at EVERY evaluation
  (Franck: the interpolation recomputed while the data had not changed), and
  a least squares fit had to go coefficients -> values -> coefficients, exact
  only with the collocation. `sample_projection` now returns the DOFs.
- `n_weights` = DOFs, `n_points` = data points (a window restarts on
  `n_points` points): they differ for a C^1 container (fewer DOFs) and a
  periodic axis (the DOFs are the raw coefficients, `n + p` per axis, set
  periodic by `A`).
- The `Projector` moves the trainable weights only: a B-spline space's
  `stored_values` then lag; `with_weights` refreshes them.

### `A` per basis
- Lagrange and HB: `A = I`, the weights are the global DOFs (nodal values;
  HB vertex jets, or the vertex-frame DOFs of a glued HB container, which
  `weights_of` reads off the patches' jets by the left inverse `L`). The
  point of a global DOF is that of the local DOF `L` reads it from.
- B-splines: the values at the Greville points (`BSplineDofMap.boundary_dof_positions`
  of every DOF). Default: the local quasi-interpolant of
  `bspline_interpolation_1d` (per `B_j`, the polynomial through the `p + 1`
  nearest Greville values, written on a span of `supp B_j` in the `p + 1`
  B-splines that live there, its `j`-th coefficient kept). `p + 1` entries
  per row, exact on `P_p`, no solve; tensor product `A_1 x A_2`. It is not a
  projector on the spline space (Greville values of a spline are not
  reproduced), only on `Q_p`: order `p + 1`, the interpolation property
  `u(g_k) = theta_k` does not hold. Option `"collocation"`: the 1D Greville
  collocation matrices inverted once (dense, `n_a x n_a`), applied axis by
  axis (`_KroneckerOperator`): the true interpolant, mono-patch only.
- Measured max-error rates at random points (4 then 8 cells per side, mapped
  rectangle): Lagrange Q3 4.0, B-spline QI 3.8, collocation 4.3, HB 4.0; Q2
  curved unstructured 2.6 then 2.9.

### Glued containers
- B-splines: the weights are the patches' Greville values, merged where
  points coincide (`_merge_points`, KD-tree pairs within `merge_tol` times
  the domain size: interfaces and a collapsed pole carry one weight); each
  patch's QI gives raw coefficients, `L` reads the glued DOFs off them
  (masters, or the solved left inverse of a frame `E`), `E` gives the patch
  coefficients: `M = E L blockdiag(Q_p) G`, assembled once with scipy and
  stored as fixed-width rows (`_SparseOperator`). Exact on the polynomials
  the glued space contains (affine patches); on curved patches order `p + 1`
  is kept because the raw coefficients satisfy the gluing rows up to
  `O(h^{p+1})`. Measured on the four C^1 annulus sectors: 2.2, 3.1, 3.6, 3.9
  from 2 to 32 cells (pre-asymptotic below 16).
- `"collocation"` on a container: each patch's Greville interpolant (its 1D
  inverses, applied axis by axis, patches of one shape vmapped:
  `_PatchwiseOperator`), then `E L`. Exact on the glued space (each patch
  reproduces its splines, `L E = I`); patch-local solves only. A global
  square collocation is not posed (a C^1 space has fewer DOFs than
  Greville points). Measured on the annulus sectors: 2.3, 4.6, 3.9 from 2 to
  16 cells, the error at 16 cells 7 times below the quasi-interpolant's
  (5.6e-5 against 3.7e-4).
- `kron` (product) extractions are refused (not needed yet).

### Periodic axes (2026-11-10)
- `BSplineInterpolationSpace(..., coefficients="collocation", periodic=(axis,))`
  on one tensor patch: the classic semi-Lagrangian periodic spline. The
  periodic 1D factor comes from `bspline_interpolation_1d(..., periodic=True)`:
  `E (B(y) E)^-1`, where `E` spans the null space of the `p` end conditions
  `d^j u(0) = d^j u(1)` (scipy `null_space`). The result does not depend on the
  basis. `y` are the periodic Greville points.
- Why not the kron extraction: `periodic_extraction` (continuity.py) needs a
  `PatchSpace` and returns a product factor, and `_extraction_matrices` refuses
  products. The periodic factor is a 1D object, so building it from the knots
  is 15 lines and needs no product machinery. It plugs into `_PatchwiseOperator`
  as a rectangular factor (that operator already took `(n_a, m_a)` factors).
- Measured: interpolatory to 1e-13, `p - 1` derivatives periodic. Max-error
  rate 16 -> 32 cells: 4.3 for cubic, 3.4 for quadratic. On a linear Vlasov
  case, the mass drift is 4e-8 against 1e-6 when the
  feet are folded into a non-periodic space.
- The quasi-interpolant is not interpolatory. In a semi-Lagrangian loop its
  error builds up step after step: 50 times the collocation's at 64 cells.

### Point location and the per-point kernel
- One mesh: `Mesh.locate` (index arithmetic behind the inverse map) or the
  unstructured `CellLocator` (walk + repair). `hint_cells` = the walk's
  start (`CellLocator.locate(points, starts=...)`, added for this): the
  cells of the previous reconstruction for points that moved little. A bad
  hint is worse than none (8 greedy steps).
- Containers: `BlockCellLocator.locate_one` inverts the best-ranked patch
  only (patch corner planes). On JET's wall mesh (292 pieces) it put 488 of 1996
  points drawn inside known pieces in a wrong patch (`ok=False`, round trip
  off): thin curved core pieces. `_Pieces._locate_in_blocks` inverts the
  best-ranked patch of EVERY group instead: under `vmap` a `lax.switch`
  over the groups computes every branch anyway, so one inverse per group is
  what the existing path already paid, and it now yields one candidate per
  group. The first one that maps back (smallest rank) wins. With the patch
  corner planes as the rank, 129 of 4964 JET points were still lost (the
  true patch ranked second or third inside its group: 191 and 71 of 1996).
  The rank is now the outside measure of the patch's nearest CELL (its
  corner planes, ties by the cell centre distance, `_patch_ranks`), and the
  `CANDIDATES = 2` best of each group are inverted (vmapped, one trace per
  group): 10 of 4964 lost, 0 of 3000 in another draw.
- Cost on JET (292 pieces, 18 groups, CPU): about 0.5 ms per located point
  and 60 to 110 s of compilation of the prepare program, against 0.1 to
  0.2 us per point for a prepared evaluation. The location is the cost:
  36 Newton inverses of spline maps per point (2 per group, a switch would
  pay all groups anyway). A group-agnostic map kernel (one program for
  every patch map, as the cell family does for the bases) would cut it by
  the number of groups; until then, prepare once per point set and reuse.

### JET (2026-11-06): what limits the error
- Max error of `sin(2 y_R) cos(1.5 y_Z)` at points of every piece, cubic
  B-splines, refine 1 / 2: QI 1.8e-2 / 7.5e-3 (rms 6.5e-4 at refine 2).
  The same per patch without gluing (identity `E`): 1.1e-2 / 8.7e-3, so the
  gluing is not the limit. The pieces' spline maps have many more knot
  spans than analysis cells (a wall piece: 1 x 1 cell, a 3 x 16 map; a core
  piece 4 x 1 cells, a 6 x 9 map): `f o F` is only C^2 inside the cells,
  and any interpolant of the cell space (QI, collocation, Lagrange) is
  limited there by the map's resolution, not by `p`.
- Derivatives: the point's `y(x)` is the second-order local inverse around
  the located preimage (`_local_inverse`: exact value, gradient, Hessian of
  `F^-1`), and `jacfwd` of `phi(y(x))` gives the physical gradients and
  Hessians. The same function with `order=-1` is what the `ParamFunction`
  variable differentiates.
- When the patch bases form one cell family (`meshes/cell_family.py`,
  B-splines and parametric HB of one degree), the values go through one
  kernel on the cell's parameters (no group switch); only the derivatives
  read the patch map, one branch per group.
- `pieces` is a plain object (aux_data, identity equality): its bases and
  tables are constants of the compiled programs. One space = one set of
  programs (`traces` counts them); new weights or new points of the same
  count do not retrace.
- Collocation, refine 1 / 2: 1.7e-2 / 4.8e-3 (core 3.9e-3 / 3.2e-4, cap
  1.2e-4 / 3.8e-6). The g1 fill (245 pieces), refine 1: QI 8.9e-3,
  collocation 9.6e-3, 2 of 3 920 points not located. A few points (2 to 10
  in 4 000) are still not located on both fills: reported by `ok`.

## Container location (2026-11-06)
- The interpolation spaces no longer carry a locator of their own (cell
  corner planes, `_locate_in_blocks`, `CANDIDATES`): they call
  `block_mesh.locator()` (`BlockCellLocator`: block-plane patch ranking, round
  trip test, `ok` flag), which also fixed the wrong-patch bug there (see
  meshes/NOTES.md, "SUPERSEDED").

## `DGProjectionApproximationSpace(project_function=None)` (2026-11-10)
- Without a function the space holds its models' current `dofsl` (it used to
  call `projector(None)` and fail). Used by fits that write new DOFs into copies of
  the models. With a function, unchanged.

## Interpolation spaces on cell lists with poles (2026-11-16)
- One unstructured mesh locates with the mesh's own strategy (`UnstructuredMesh(locator=)`,
  `"buckets"` by default since 2026-11-16; the walk lost 6 % of the JET flux cell list's nodes and
  9-12 % of moved points, silently: meshes notes, "Bucket candidates").
- The pointwise value (`_Pieces.functions(order=-1)`, what a `ParamFunction` and
  `evaluate_pointwise` read) is now `phi(y0 + y(x) - sg(y(x)))`: the value at
  the located preimage `y0`, the derivatives through the second-order local inverse `y`.
  Before, it was `phi(y(x))`: at a point off the mesh (its `y0` clamped to its cell,
  `F(y0) != x`) or in a cell with a near-singular Jacobian (a pole, `det J` 4e-6 on a
  JET separatrix cell) the expansion extrapolated to 8e15 while the batch path read 2e-5.
  Located points: unchanged up to rounding (the expansion is exact at `x = F(y0)`). A
  singular `J` is replaced by the identity in `_local_inverse` (no `nan` in a gradient).
- `HermiteBezierInterpolationSpace.weights_of` reads a cell list's DOFs (vertex frames,
  `HermiteBezierCellDofMap`, no `interpolate`) through the DOF map's own `interpolant`
  (the jets of `g o F` at the representative corners).
