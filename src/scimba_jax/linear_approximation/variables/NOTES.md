# linear_approximation/variables: design notes

Docstrings say what the code does; this file says why (decisions, traps,
measurements).

## Kernel collocation variables (`collocation_variables.py`)
- `CollocationVariables` is a `ScimbaPytree`: `dofsl` and `basis` are
  differentiable children (arrays, array-carrying pytrees); sizes, the
  polynomial exponents (a static numpy array) and flags are `aux_data`.
- The polynomial augmentation (`poly_degree`) is meant for conditionally
  positive-definite kernels.
- Batched fast path: bases with shared structure (`DeepBasis`'s single MLP,
  `RandomFeaturePOU`'s per-patch window) expose `all_values` to evaluate every
  basis function at once, avoiding the redundancy of vmapping
  `kernel_function` over the index.
- `basis.centers` has one row per basis function for `KernelBasis` /
  `RandomFeaturesBasis`; `kernel_function` takes the index `i` and indexes
  internally, ignoring the passed center for non-kernel bases. The center is
  indexed modulo its length so shapes always match.

## Mass inversion (`mass.py`)

Projecting onto an FE space means solving `M u = b`. The routes differ less by
their code than by what they cost and return; the choice belongs to the
caller, who alone knows whether it projects once or ten thousand times.

### `"cg"` (the default)
- The consistent system, solved without assembling: `M v` cell by cell and
  glued back through the connectivity, inside a CG preconditioned by the
  assembled diagonal (Jacobi). Linear memory, and the iteration count does not
  depend on `h`: a mass matrix is conditioned in `O(1)` once its diagonal is
  scaled out, unlike a stiffness matrix.
- The preconditioner is what makes the route worth it: the Jacobi-scaled mass
  is spectrally equivalent to the identity with constants depending only on
  the degree and the cell shape, so the iteration count depends neither on
  `h` nor on the number of dofs. A stiffness matrix with the same Krylov
  method would degrade in `O(1/h)`.
- Differentiable through `lax.custom_linear_solve` with respect to the
  right-hand side and to the mass itself (geometry, a learned basis): the
  tangent and cotangent of `u` are one more solve with `M` (`M^T` for the
  adjoint), the dependence of `M` enters through the matrix-free product, and
  the Krylov loop (a `lax.while_loop`) is never differentiated. The Jacobi
  preconditioner of `M^T` is that of `M`, so one `solve` serves both.
- A Petrov-Galerkin mass (test basis different from the trial basis) is not
  symmetric and goes through GMRES, with the same preconditioner and adjoint.
- It replaced a `"dense"` route that assembled `M` in full and called
  `jnp.linalg.solve`: `O(n^2)` memory (80 GB at 100 000 dofs) and `O(n^3)`
  time, for the same result to 1e-12. `mass="dense"` was accepted with a
  deprecation warning until 2026-11-18, now an unknown rule (no caller left).
- `CONSISTENT_RTOL = 1e-13`: measured against the former dense solve on 1D/2D,
  Q1/Q2, uniform, stretched and unstructured meshes, the projections agree to
  a relative 1e-12 or better. Raised to a hundred machine epsilons when the
  dtype cannot reach it (float32).
- `mass_matvec` costs `n_cells * nb_basis^2` multiplications against
  `n_dofs^2` for the assembled matrix. It takes a vector `(n_dofs,)` and not
  `(n_dofs, out_dim)`: scimba's CG measures residuals with `jnp.dot`, which on
  a two-index array computes a matrix product instead of a norm, silently.
  Several variables go through `vmap` over the columns, which is right anyway:
  the mass is scalar and acts on each variable identically.

### Lumpings: `"row_sum"`, `"hrz"`, `"lobatto"`
- `M` is replaced by a diagonal and the inversion becomes a division: what an
  explicit time loop wants, since it projects at every step. Computed from the
  per-cell blocks without assembling the global matrix: `O(n)` memory, the
  only way on a mesh where the global matrix would not fit.
- The three are not interchangeable. The criterion is consistency, more than
  accuracy: a lumped mass projects 1 onto `u_a = (integral phi_a) / d_a`, so
  it reproduces constants iff `d_a = integral phi_a`, and a projector that
  does not reproduce constants does not converge at all.
- `row_sum`: `d_a = sum_b M_ab`, which equals `integral phi_a` since the basis
  functions sum to one. The only one consistent by construction, whatever the
  basis. Positive only if the integrals of the basis functions are (true for
  a B-spline and for scimba's tensor Lagrange basis). Franck's "classical sum
  for B-splines", and after measurement the only safe default.
- `lobatto`: a choice of quadrature (integrate at the basis nodes, so
  `M_ab = w_a delta_ab`). When it applies it is the best: Q2 on 16x16,
  projection error 1.8e-05 against 1.7e-05 for the exact projection, where
  `row_sum` gives 4.0e-04 (twenty times worse). It applies only if the basis
  nodes are the Lobatto points: true up to Q2 for scimba's equispaced
  Lagrange basis (`{0, 1}`, `{0, 1/2, 1}`), false from Q3 on
  (`{0, 0.2764, 0.7236, 1}` against `{0, 1/3, 2/3, 1}`). The failure is not
  gradual: in Q3 the error stays at 1.46e-01 from 8x8 to 16x16 (no
  convergence). `VariablesFE` therefore refuses the rule by checking at
  construction that the assembled mass is diagonal; `mass_locals` must be
  assembled with the Lobatto rule (the calling class takes care of it).
- `hrz` (Hinton-Rock-Zienkiewicz): keep the diagonal of `M` and rescale it to
  the total mass. Its virtue is positivity (`integral phi_a^2 > 0` whatever
  the basis). But `d_a` is proportional to `integral phi_a^2`, which equals
  `integral phi_a` only by symmetry: true in Q1 and Q2 on a grid (where it
  coincides with `row_sum`), false from Q3 on, where it does not converge
  either (1.53e-01 at 8x8, 1.52e-01 at 16x16). It is the fallback for a basis
  whose integrals change sign, trading consistency for positivity.
- Practical consequence: beyond Q2, lumping is an error, and the right answer
  is `"cg"`.

## Finite-volume unknowns (`variables_fv.py`)
- `projection="average"` (default) computes the quadrature cell average and
  remains valid on a mapped mesh; `"center"` is a cheap initialisation on
  affine symmetric cells.
- `mesh` is `dynamic()`: a node of the tree whatever it holds. A mesh without
  storage and with an identity mapping has no array leaf, so the automatic
  classification sent it to the `aux_data`, where the rebuilt tree shares the
  object: a scheme built inside a trace (`request_storage`) then filled the
  original mesh with tracers (UnexpectedTracerError, two `no_hybride`/NO
  examples). The hand-written flatten it replaced always made it a child.
- The compiled projector is a `_scimba_` cache, outside the pytree, never
  carried through a transformation.

## Finite-element unknowns (`variables_fe.py`)

### Construction
- `_test_basis` is stored only when it differs from the trial basis: the
  Galerkin case is the `test_basis` property, not a second reference.
  Flattened twice, one basis became two independent copies that a gradient
  update made diverge. `_test_basis is None` is exactly the Galerkin case
  (used to pick CG or GMRES in the projector).
- The DOF map says which global DOF each cell's local DOFs write to: nodal
  `Q_k` gluing by default, swappable because the gluing is a property of the
  discretization and not of the basis (the same basis glued by
  `DiscontinuousDofMap` gives the broken space a mixed formulation pairs with
  Raviart-Thomas, see `basis/dof_map.py`). The map's class travels in the
  `aux_data`; the map itself holds numpy tables that have no business crossing
  a pytree boundary, so it is a `_scimba_` cache rebuilt on demand after a
  round trip (`_dof_map`; the tables are built on demand by the map).
- Topology is static, wrapped once in a `StaticTable`; `connectivity` is its
  device view for the traced gathers.
- `mass` is an attribute rather than a `project` argument, as `dof_map` is a
  construction argument: it is a property of the space, and two projections
  of the same object that did not invert the same mass would no longer be
  comparable. `mass="dense"` (assembled mass + `jnp.linalg.solve`) was
  replaced by the matrix-free consistent solve, which returns the same
  projection to 1e-12 at linear memory. `getattr(..., "mass", "cg")` in the
  projector: an object rebuilt by the `tree_unflatten` of an earlier version
  has no such field.
- Dispatch methods (`evaluate`, `projector`, ...) are one method per
  operation, dispatching on the post-processing. Bound methods used to be
  stored on the instance, which a round trip left bound to the old object and
  compared by identity.

### Boundary DOFs and Dirichlet data
- `boundary_dofs`, `boundary_dof_positions`, `dirichlet_values` are owned by
  the variables, not by the scheme, because they depend on what a DOF is:
  nodes here, faces for an H(div) space. A scheme deriving them from
  `nb_basis` would answer for a face space too, with something well-formed
  and wrong.
- A node on a side satisfies `midx[axis] == 0` (min side) or
  `== n_nodes_per_dir[axis] - 1` (max side) in the tensor layout, so a side is
  selected without a geometric predicate; corner nodes belong to every side
  that meets there. `tree_unflatten` bypasses `__init__`, so a round-tripped
  object may have no map; the nodal path is then the right default.
- A nodal DOF holds the value of `u` at its node, so the datum evaluated there
  is it (one number per component, matching `dofsl`'s second axis).

### Local expansion contract
- `local_expansion_pure` is the contract a scheme uses instead of gathering
  and contracting itself: how coefficients meet shape functions is a property
  of the element. `VariablesVectorElement` answers differently (one scalar per
  vector-valued function, with a sign); nodal spaces carry one coefficient per
  (shape function, component), whence `iv,qiv->qv`.
- `local_expansion_from_gathered` exists as its own entry point because the
  gather `dofsl[connectivity[cell_idx]]` is the only place the element sees the
  global DOF vector: a cell-wise `jacrev` through it gives a
  `(nb_basis, n_dof)` block, dense in the global size, instead of
  `(nb_basis, nb_basis)`. Differentiating with respect to the gathered
  coefficients gives the element matrix directly (see the block assembly of
  `galerkin/fem`).
- `local_test_expansion_pure` mirrors it on the test slot, the only other
  place an element's convention enters an assembly. Signed DOFs apply their
  sign here, which makes the later scatter a bare one: the assembly
  differentiates w.r.t. `c`, so a sign applied to `c_j` comes back in row `j`
  by the chain rule, where the global DOF expects it.

### Point evaluation and location
- `_classical_local_evaluate_pure` goes through `locate_pointwise`, which is
  branch-free. The batch `locate` is faster still, but walks a front in a
  `while_loop` and repairs failures under a `cond`; called per point inside an
  outer `vmap` (a data residual, a cross-mesh coupling) that `cond` becomes a
  `select` evaluating both branches, so every point pays the repair.
  Measured: 7.4 ms of reading became 10.25 ms. The branch-free form ranks
  every cell by its straight-sided merit (vectorised) and inverts only the
  two best: `n_cells` Newton solves become two.
- `_classical_evaluate_pure` locates as a batch, then evaluates. The two
  halves belong together: the search produces the preimage `x_hat`, and the
  basis needs exactly that, so splitting them inverts the cell map twice.
  Measured on a 180-cell disk: reading 1 500 points went from 568 ms to 4 ms.
  No branch on the kind of mesh: every mesh answers `locate` its own way
  (index arithmetic on a Cartesian grid, a walk on an unstructured one, patch
  then cell on a container). Asking `hasattr` instead is the duck-typing that
  `unit_cell_quad_points` records having cost 52 tests.
- `_evaluate_located_pure`: for a caller that has cells and preimages
  without searching (points located once and read many times: control
  points, probes; or points found in reference coordinates: the critical
  points of a field). No search, no inversion of the cell map.
- The preimage is handed over only if the basis can use it: passing `x_hat`
  to one without `local_basis_by_logical` raises, and many have none
  (B-splines, the vector elements). `basis_values` takes `None` to mean "work
  it out yourself". Read off a declared field, not guessed from the presence
  of a method (`unit_cell_quad_points` records what that duck-typing cost).
  Either way the search is already saved, the larger half.
- `evaluate_at_unit_point_pure(v, dofsl, cell, x_hat)` (`cell_expansion.py`,
  2026-11-21): one point given by its cell and unit-cell coordinate, the
  physical point recomputed by the cell map. Written for the moved meshes
  (`meshes/moved_mesh.py`), whose maps read the field at logical points: no
  location, no inversion, so `DisplacedMap` stays exact and differentiable.

### Post-processing (`_apply_op`)
- The operator gets the expansion as a function, so a differential operator
  can differentiate it; the sampled value would make `Op(u) = u.gradient("x")`
  inexpressible. Same contract as `VariablesDG._apply_op`; only the DOF
  gathering differs (through the connectivity).

### Projection
- `_local_mass_and_rhs` is pulled out of the projector because the four mass
  routes share exactly this computation and differ only afterwards (lumping
  reads the blocks, the consistent solve applies them). `ref_rule` is handed
  to the mesh as-is: this is how the Lobatto lumping integrates at the basis
  nodes rather than at the Gauss points.
- As in the DG projector, the quadrature is the reference rule pushed through
  the cell map, so handing over the preimages spares the basis a Newton solve
  per point on a mesh with no closed-form inverse (`None` on a Cartesian
  mesh, already direct). Under `ref_rule` the mesh preimages are no longer
  those of the requested points, so the general route is taken.
- The scalar mass is the same for every component (the basis is repeated
  across `out_dim`).
- `_check_lobatto_is_diagonal` is a guard: Lobatto integration makes the mass
  diagonal only if the basis nodes fall on the Lobatto points; scimba's
  equispaced Lagrange basis coincides up to Q2 only. At Q3 on
  `sin(3x) cos(2y)` the projection error stays at 1.46e-01 from 8x8 to 16x16
  (no convergence). Without the check the only symptom would be a wrong
  solution that looks like one (same trap as the FEM Dirichlet in CLAUDE.md).
  The criterion assumes nothing about the basis: assemble the first cell's
  mass with the Lobatto rule and check it is diagonal.
- `_lobatto_rule`: only for a nodal Lagrange basis, and `order + 1` points per
  direction are imposed, otherwise the points miss the nodes.
- Petrov-Galerkin (`trial_basis != test_basis`) is supported by all four
  routes; the consistent mass is then not symmetric and `"cg"` uses GMRES.
- Tensor spaces (2026-10-23): a section x Fourier cell holds `nb_a nb_b`
  functions, and the dense cell masses of the general route are `(nb_a
  nb_b)^2` per cell: 85 GB on the JET section x 201 modes (killed at 101
  modes). When `tensor_assembly.applies_to_space` (product rule, scalar,
  Galerkin) and the mass is `"cg"`, the projection goes factor by factor:
  the right-hand side of a product cell is `phi_a^T (w f w) phi_b`, the mass
  `M_a (x) M_b`, solved as `M_a X M_b^T = B` (the section's consistent CG
  with the second factor's functions as columns, then the second factor's
  cell blocks, not glued). `evaluate_quad` takes the same route
  (`phi_a theta phi_b^T`). Equal to the general route to 5e-14; at 101 modes
  0.9 s and 3.9 GB.

### Projection of scattered samples (`sample_projector`, 2026-11-10)
- `sample_projector(points, values, weights)` projects `sum_p w_p g_p
  delta_{z_p}` with the mass and solve of `projector` (DG: per cell, stored
  factorisation if any; FE: `_solve_assembled`, the mass rule). Only the
  right-hand side is new, built by `samples.located_test_values` (one batched
  `mesh.locate`, the test basis of each point's cell), shared by DG and FE.
  `_dofs_from_local_mass_and_rhs` now scatters then calls `_solve_assembled`
  (same arithmetic as before; the FE projection tests are unchanged).
- On the mesh's own quadrature it equals `projector` to 1e-15 (the test).
- DG takes `out_dim` columns (its masses are per component); FE takes any
  number `k` of columns.
- The tensor fast path of the FE projection is not used here (dense cell
  masses): fine in 2D, to revisit for section x Fourier spaces.

- `sample_projector(..., mass="samples", regularisation=)` (2026-11-11): the mass
  is the samples' `M_p = sum_p w_p phi_i phi_j` (discrete weighted least squares:
  reproduces the space, `M_p^-1 M_p = I`); DG per cell, FE assembled; singular
  check on concrete points (nan when traced).
- `shifted_projector(phi, u, rule)`: `phi` may return `(feet, J)` (the target is
  `u(phi) J`, Lagrange-Galerkin with `J = det grad phi`); `rule` (a reference
  rule, e.g. `quad.gauss_quad.composite_rule`) enriches the right-hand side only.

### Projection with post-processing (`_projector_with_local_postprocessing_pure`)
- Newton on the global residual, each step a least-squares solve
  (Tikhonov-regularised, `1e-6`: a saturated operator, a network whose
  Jacobian collapses, leaves the systems singular otherwise). Stops once
  converged; differentiated implicitly (`custom_vjp`) through the operator's
  and basis's parameters and through the target (an input of the solve).
- The least squares are CGLS on the cell blocks, matrix-free (2026-11-18). It
  replaced an assembled dense `(n_dofs, n_dofs)` matrix and `lstsq`
  (`n_dofs^2` memory, 800 MB at 10 000 DOFs). An operator that kills a family
  of functions (`du/dx` kills any function of `y`) leaves the system singular
  and non-symmetric with a near-zero diagonal, and a Krylov solve of the
  system itself fails: Jacobi-preconditioned GMRES through the element
  blocks, measured again on 2026-11-18 on `Op = du/dx`, Q1, target
  `cos(3x)(1+y)`: NaN at 4^2, rms misfit 992 at 8^2. CGLS (normal equations)
  gives the `lstsq` result: misfit 0.2574913558558 vs 0.2574913558551 (4^2),
  0.120984750932 vs 0.120984750930 (8^2). On the regular cases of
  `test_variables_fe_projection` the DOFs and both implicit gradients agree
  with the dense route to 2e-15 (relative).
- Why not the scheme's `solve_pure`: the target `f` is a plain callable whose
  parameters are differentiated (`lambda x: b + x`); `solve_pure` refuses a
  gradient that reaches a value captured in a closure of the model (a
  `custom_vjp` cannot differentiate a closed-over tracer). Here the target
  enters as an input of the solve (`targets`), sampled once at the
  quadrature points.

## Critical points (`critical_points.py`, 2026-10-14)
- `VariablesFE.critical_points` / `VariablesDG.critical_points`: a Newton in
  unit-cell coordinates in every cell, through `local_expansion_pure` (hence
  `VariablesDG.local_expansion_pure`, the FE contract with `dofsl[cell]`).
  Asked by the tokamak equilibrium (axis and X-points of the flux, any
  space). A global Newton on a C^0 field does not do: its gradient jumps
  across cells, the iterate oscillates between two of them and never meets
  a convergence test. Measured on MAST-U's fixed-boundary FEM equilibrium:
  the grid + global Newton found no saddle at all, even on the converged
  flux, and the equilibrium's Newton then stalled at `||F|| = 5e-2`; cell by
  cell, it converges in 3 steps as before.
- Smooth fields (networks, kernels, splines) use
  `utils/critical_points.grid_critical_points` instead (grid seeds, autodiff
  Newton). Both return `utils.critical_points.CriticalPoints`; the cell-wise
  search fills `cell` and `x_hat`, so another field can be read there
  without locating it.
- Positions are not differentiated (`stop_gradient`): `grad u = 0` there,
  the value's derivative in the DOFs is exact without them.
- Through `local_expansion_by_logical_pure` (the logical basis, a polynomial
  of `x_hat`, no cell map) when the basis has `local_basis_by_logical`; the
  mapped expansion otherwise (B-splines). Measured on 412 Q2 cells: 0.8 ms
  against 4.5 ms through the cell map and its local inverse.
- An instance method since phase 2 of the pre-computation contract
  (`field.critical_points(box, spacing, inside, seeds, cells=...)`, reading
  `self.dofsl`): the signature an approximation space shares
  (`AbstractApproxSpace.critical_points`, a grid search). Here `box`,
  `spacing` and `seeds` are unused; `inside` filters what is found.

## Discontinuous Galerkin unknowns (`variables_dg.py`)

Shared with `variables_fe.py` (see above): `_test_basis` stored only when it
differs from the trial basis (flattened twice, one basis became two
independent copies: the Helmholtz bug), one dispatch method per operation,
branch-free `locate_pointwise` per point, batch `locate` then evaluate, the
preimage handed only to a basis with `local_basis_by_logical`, and `_apply_op`
handing the expansion to the operator as a function. `local_test_expansion_pure`
mirrors `VariablesFE.local_test_expansion_pure`; the fast assembly reads its
tables off it.

### Local mass and shape functions
- The local mass `M_vij = sum_q w_q test_qiv trial_qjv` is block diagonal by
  construction, which is what makes a DG projection local.
- `_local_shape_functions`: the quadrature is the reference rule pushed
  through the cell map, so every point's preimage is already known. Handing
  it over spares the basis a Newton solve per point on a mesh whose map has
  no closed-form inverse (the same fast path the DG and FEM schemes take, and
  the reason `wants_unit_cell_points` exists). Measured on a 240-cell curved
  tokamak: 2.7 s to 1.7 s eager, 0.43 s to 0.22 s for the first jitted call.
  `None` on a Cartesian mesh, whose inverse is closed-form.
- `_jitted_mass` is defined once at module level: a `jax.jit` built per call
  is a fresh wrapper with an empty cache, so it retraces every time.

### Stored mass (`factorise_mass`, `store_mass`)
- The mass does not depend on the projected function, so a repeat projection
  need not reassemble or refactorise it: a right-hand side and a
  back-substitution. Paying at setup instead of per projection is what a time
  loop cares about (it projects thousands of times, builds the mesh once).
- It buys time with memory, hence an option (off by default): the factors are
  `n_cells x out_dim x nb_basis^2` numbers, so a Q2 tokamak of 2 560 cells
  costs 15 MB (measured) and one of 100 000 cells 580 MB. Which of compute
  and memory binds is the caller's to know.
- The gain is smaller than expected: -36 % on that 2 560-cell tokamak (42 ms
  per projection down to 27 ms, for a 240 ms setup, so it pays for itself
  after about sixteen projections). What dominates a repeat projection is not
  the solve but assembling the right-hand side, which evaluates the basis at
  every quadrature point of every cell. Caching the shape functions would bite
  harder than caching the factors, at a much larger memory cost.
- The cache is valid only while the geometry is. It is keyed on nothing: move
  the mesh, learn a mapping, change the basis, and the stored factors silently
  belong to a different problem. Hence opt-in, and dropped by
  `tree_unflatten` (a `_scimba_` cache, like the hand-written flatten it
  replaced): a factorisation that survived a JAX transformation would be a
  constant folded into the wrong trace.
- The pure projector never uses the stored factor: a cached factor is a
  constant, and differentiating with respect to the mesh through a constant
  mass would silently drop half the derivative.
- **Default `"auto"` (2026-10-26).** An explicit inverse is not backward
  stable: on an ill-conditioned cell mass (an additive enrichment by a nearly
  constant prior, condition 1.7e9) it loses about 3e-8 relative on both
  backends, where a Cholesky back-substitution keeps 1e-12. A factorisation
  everywhere cost 1.2-1.6x on the explicit DG stage in JAX for nothing on
  well-conditioned masses (user: "c'est moins bien, c'est quoi l'interet").
  `"auto"` computes the cell masses' condition numbers once (numpy, at
  setup) and stores the inverse when all are <= `INVERSE_MAX_COND` = 1e6
  (error ~ eps x cond <= 2e-10), the factors otherwise; a traced mass takes
  the factors. Explicit DG stage back to 0.48 / 1.05 ms (16 / 128 cells).
- The former default stored the explicit inverse, against the rule "never invert a
  matrix". Measured, the two routes are indistinguishable in time and
  accuracy over the whole practicable range, up to 125 x 125 blocks (3D Q4):

  | block        | factor   | inverse  | setup factor | setup inverse |
  |--------------|----------|----------|--------------|---------------|
  | 2D Q3 16^2   | 9.53 ms  | 9.34 ms  | 94.0 ms      | 83.0 ms       |
  | 3D Q2 27^2   | 14.94 ms | 14.74 ms | 117.2 ms     | 88.9 ms       |
  | 3D Q3 64^2   | 16.31 ms | 15.94 ms | 120.9 ms     | 83.4 ms       |
  | 3D Q4 125^2  | 15.86 ms | 15.57 ms | 123.6 ms     | 92.4 ms       |

  The inverse always wins at setup (-25 to -30 %, no pivots to produce) and
  the rest is noise, checked by repeating the only apparent reversal, 2D Q2,
  where the two distributions overlap entirely (7.95-8.49 against
  8.06-8.43). The inverse mode is one `einsum` over every cell, where the two
  substitution routes are two nested `vmap` around a sequential solve: that
  is the reason for the mode.
- What decides is the basis, not the block size. `cond(M)` of the mass block:

  | block      | Taylor  | Lagrange |
  |------------|---------|----------|
  | 3D Q2 27   | 3.8e+08 | 3.3e+02  |
  | 3D Q3 64   | 1.0e+15 | 8.2e+02  |
  | 3D Q4 125  | 1.6e+22 | 2.8e+03  |

  Nineteen orders of magnitude. In Lagrange, `cond` stays under 3e+03 even at
  125 x 125, so the explicit inverse is safe wherever one can compute. In
  Taylor, the mass is numerically singular from 3D Q3 (`eps * cond` exceeds
  1), and then neither route saves anything: in 3D Q4 the gap to the unstored
  computation is 4.0e-03 for the factorisation and 6.0e-03 for the inverse,
  both wrong. The answer to an ill-conditioned block is to change the basis
  (the Taylor basis limit noted in CLAUDE.md, quantified here).
- Both modes stay offered: there is no measured regime where `"factor"` wins;
  it is there for an unmeasured situation (a much larger block, an exotic
  basis). Cholesky in the Galerkin case (SPD mass: half the flops of an LU,
  no pivot array); a Petrov-Galerkin mass falls back to LU.
- Only the Cholesky factor is mapped: `cho_factor` also returns the `lower`
  flag, which `cho_solve` reads as a static argument; carried through `vmap`
  it arrives as a tracer and the solve refuses to hash it. Keeping it a
  Python bool is the fix.

### Projection with post-processing
- Per cell, a Newton on the local residual, differentiated implicitly
  (`custom_vjp`).
- Damped step: a full Newton step is fine for a mild operator but diverges on
  a stiff one (`u**4` against a target that vanishes somewhere has a singular
  Jacobian exactly there, and the undamped step overshoots by orders of
  magnitude). Trying a few lengths (1, 0.5, 0.25, 0.1, 0.05, 0.01) and keeping
  the one that reduces the residual costs a handful of evaluations; the full
  step is among the candidates.
- A while loop, not a scan of `n_iter` steps: a converged cell no longer moves
  (its step is skipped below `tol`), so stopping once every cell has
  converged gives the same coefficients without idle iterations. Measured
  (Taylor 32^2, `Op = u**2`): 95 -> 14 ms (Q2), 175 -> 26 ms (Q3). Reading the
  operator off tables of the basis was tried and gained nothing on top: the
  idle iterations were the cost.
- Adjoint: from `F(theta*, p) = 0`, `dtheta*/dp = -J^-1 F_p`, so the cotangent
  of `p` is `-F_p^T J^-T g = F_p^T lambda`. It used to be `F_p^T (-lambda)`:
  every gradient through this projection had the wrong sign (checked against
  finite differences on `Op(u) = a u**2`: +9.893 against -9.894). The target
  is differentiated too (its cotangent used to be returned as zero).
- Initial guess `0.1`: for an operator like `u**4` the Jacobian vanishes at
  `u = 0`, so Newton could not start there.
- `_pin_constant`, only for an operator that kills constants: the fit leaves
  one constant per cell free, and the fitted DOFs would depend on the initial
  guess and on how the singular local system was solved. Fixing that constant
  to zero is a convention applied here rather than left to the linear solver,
  so it holds whatever the solver does. Basis-agnostic: the coefficients of
  the constant 1 are recovered by least squares on the cell's quadrature
  points (Taylor: 1 is one basis function; Lagrange: their sum).

## Face-based vector elements (`variables_vector_element.py`)

### Projection and evaluation as `VariablesFE` does them (2026-10-11)
- Projection: the signed local masses go to `mass.solve_consistent` (matrix-free CG,
  Jacobi), not a dense solve, which needed `O(n_dofs^2)` memory (6 GB for a Nedelec
  order 1 space on a C24 sphere, 27 648 DOFs). The shape functions are read at the
  unit-cell quadrature points when the mesh gives them (`unit_cell_quad_points`), as
  `VariablesFE._local_mass_and_rhs`: a surface has no inverse map.
- Evaluation: `mesh.locate` / `locate_pointwise` and the preimage handed to a basis
  that can use it, instead of `find_cell_index` (refused on a surface).
- `project_jit(f)` takes `f` batched, as `VariablesFE.project_jit` (the multi-space
  time scheme projects every space the same way).
- Checked: the 208 targeted tests (vector elements, Maxwell, RT, fast assembly, DOF
  maps) pass; on the sphere, Nedelec order 1 projects a tangent field at order 2
  (max error 1.2e-2, 3.4e-3, 1.3e-3 at C8, C16, C24).

### 3D hexahedral meshes (2026-10-12)
- Nothing in the class depended on the dimension except the default map:
  `dof_map=None` now reads the basis's `dof_layout` and takes `EdgeDofMap` when
  it declares edge DOFs (3D Nedelec), `FaceDofMap` otherwise. Explicit maps are
  unchanged; the same writing serves 2D and 3D.
- On an `UnstructuredMesh` the default is `UnstructuredEdgeDofMap` /
  `UnstructuredFaceDofMap` (2026-10-12): the map follows the mesh, as the
  Construction section says. The structured default could not run on such a
  mesh, so no existing call changes; the 2D examples that pass
  `dof_map=UnstructuredFaceDofMap` explicitly get the same object. Validated in
  3D on turned and curved hexahedral meshes (basis NOTES.md, "Unstructured
  3D").
- Projection, evaluation, boundary DOFs and the homogeneous strong trace work as
  in 2D (`test_vector_elements_3d.py`): projection order k+1, `u - grad div u`
  (RT) and `curl curl u + u` (Nedelec) order k+1, and the projections onto RT_k
  / N_k equal those onto the B-spline de Rham spaces of degree k+1, regularity
  0, to 1e-13. A non-homogeneous datum is still refused (the moment of `g.n` or
  `g x n` is not implemented, as in 2D).
- Measured on 8^3 cells (M3 CPU, one Newton step, Jacobi CG to 1e-10):

      element  DOFs   setup  compile(solve)  solve   CG its  L2 error
      RT_0      1728  0.23 s    0.31 s        3 ms      70    1.5e-1
      RT_1     13056  0.20 s    0.33 s      224 ms    2057    6.9e-3
      N_0       1944  0.16 s    0.30 s        3 ms       2    1.1e-1
      N_1      13872  0.22 s    0.38 s      101 ms     316    4.9e-3

  N_0 converging in 2 CG iterations is the problem's, not the element's: the
  B-spline space of degree 1 does the same and gives the same solution to 9e-15.

### One class for Raviart-Thomas and Nedelec
- RT (H(div), flux through the face) and Nedelec (H(curl), circulation along
  the edge) share the class: in 2D edges are faces, the two elements are a
  quarter turn apart, and everything depends only on "one signed scalar
  coefficient per vector-valued shape function". Only `local_basis` and the
  Piola transform inside it distinguish them.

### Sister of `VariablesFE`, not a subclass
The two differ in what a DOF is rather than in how a shared implementation is
parameterised:
- The expansion contracts differently. A nodal space carries one coefficient
  per (shape function, component), `einsum("iv,qiv->qv")`, the same scalar
  shape function serving every component. A vector element carries one scalar
  coefficient per vector-valued shape function, `einsum("i,qiv->qv")`.
  Branching inside `VariablesFE` would put a static flag in the `aux_data` and
  a test in the hot path, for two classes that share almost no numerical code
  once the contraction differs.
- DOFs are signed. A face carries one global orientation; its two neighbours
  disagree on which way is out, so each cell reads the shared DOF through a
  sign (`FaceDofMap`). Every gather is `signs * dofsl[connectivity]`, never a
  bare gather. The sign is the difference between "the flux through this
  face" and "the flux out of this cell through this face"; forgetting it
  makes two neighbours write opposite values into the same DOF.
- The DOF is a flux or a circulation, not a value. Nothing that reads a DOF
  as a point value applies: a strong constraint takes the moment of `g.n` (or
  `g.t`) over the face, and the L2 projector is the honest way to get DOFs
  from a field.
- Restricted on purpose to the Galerkin case with no post-processing: both are
  meaningful, neither is needed to establish the space, and a stub that
  silently did the nodal thing would be worse than a refusal.

### Construction
- Which map glues the faces is a property of the mesh, not of the element:
  the same RT basis is glued by index arithmetic on a tensor grid and by the
  stored face list on an unstructured one. The map's class travels in the
  `aux_data`; the map (numpy tables) is a cache rebuilt on demand.
- A map with nothing to orient (the spline de Rham spaces: no face DOF, so no
  neighbours disagreeing on which way is out) declares `signs=None`. It is
  materialised as ones rather than special-cased at the four gather sites:
  the multiply is fused away, and one code path cannot drift.
- One scalar per face, not one per face and per component: the vector nature
  lives in the shape function.
- `ndof` is set before flattening: `tree_flatten` reads it, and counting the
  leaves is what defines it.
- Methods are class-level aliases: bound methods used to be stored on the
  instance, left bound to the old object by a round trip and compared by
  identity.

### Several fields in one space (`n_fields`)
- Two vector fields on the same element share the basis, the DOF map and
  its signs, as two scalar unknowns share a Lagrange space: the real and the
  imaginary part of a time-harmonic field. `dofsl` is `(n_dofs, n_fields)`,
  one moment per face and field; a residual row has `n_fields` entries.
- `n_fields`, not `nb_variables`: `nb_variables` has always been the field's
  component count here (`== mesh.dim`), so giving it the `VariablesFE`
  meaning would have turned every existing 2D call (`nb_variables=2`, one
  field) into two fields without a word. A documented interface difference.
- The forms read the trial function as a TUPLE of fields (curl and div need
  a field of the space's dimension, not one of size `n_fields * dim`), test
  with one field and return one row per field: the convention of the
  multi-space volume forms. A boundary condition sees every field, which is
  what an impedance coupling `E_re` and `E_im` needs; a multi-space scheme
  would have given each space its own boundary key, unable to couple them.
- Complex DOFs were tried first (2026-10-07): the assembly differentiates
  real-valued outputs (`jacrev`), so the whole chain would have to become
  holomorphic. Two real fields reuse everything.
- The fast assembly (jet probes) keeps one field; several go through the
  general assembly.

### Dirichlet data
- `boundary_dof_positions` gives somewhere to sample the datum, not to impose
  it. A nodal space returns where its DOF lives; here the DOF is a flux or a
  circulation, so no single point carries it. The positions exist only so
  that `check_strong_constraint` can look at the datum. Face midpoints for a
  face element, Greville abscissae for a spline one: the map chooses, both
  being conventions.
- Constraining a flux DOF prescribes `\int_F g.n`, not `g` at a point, and the
  moment is not implemented. The homogeneous case is exact: when `g` vanishes
  so does every moment, so "set these DOFs to zero" is the constraint.
  Sampling cannot prove `g == 0` everywhere, only catch a datum that obviously
  is not. The alternative (accept any `g` and impose something else silently)
  is the failure mode the post-processing section of CLAUDE.md describes for
  `Op(u)`.
- `dirichlet_values` returns zeros of the DOF's shape: writing `g` (a vector,
  of the wrong shape and meaning) into a face DOF holding `\int_F u.n` is the
  whole difference between the two spaces.
- Under a trace (a scheme built inside `solve_pure_batch`, 2026-10-28) the
  check samples `g` under `ensure_compile_time_eval`: a datum independent of
  the traced parameters is still checked; one that depends on them cannot be
  and is refused (NotImplementedError) rather than skipped.
- `_local_mass_and_rhs` (2026-10-28) returns the signed cell masses (and the
  load when `f` is given); the L2 projector and `rom.InnerProduct.l2` read
  the same masses.

### Signs in the expansion contract
- `local_expansion_from_gathered`: as in `VariablesFE`, differentiating with
  respect to the `k` gathered coefficients gives a `(k, k)` element matrix
  (`EllipticFEscheme.element_matrices`). The face sign is applied there, to
  the gathered (unsigned) value, exactly as `_gather` applies it, so the chain
  rule returns `s_j` in column `j` and the element block is signed on both
  sides.
- `local_test_expansion_pure` is signed, unlike the nodal case. Applying the
  sign to the coefficient rather than to the assembled row keeps the scatter
  bare: the assembly differentiates w.r.t. `c`, so the chain rule returns
  `s_j` in row `j`. In both places it would be squared; in neither, the two
  cells sharing a face would cancel instead of adding.
- L2 projection: the mass contracts the shape functions over their components
  (`sum_v phi_i^v phi_j^v`), where the nodal projector uses one component and
  relies on the others being copies. Signs enter both `M` and the right-hand
  side, so they cancel wherever a DOF is interior to one cell and matter where
  it is shared.

## `VariablesDG` on a surface (2026-10-11)
- `_apply_op` and the post-processed projector build their `ParamFunction` on the
  ambient dimension (`mesh.ambient_dim` when the mesh has one): the points of a
  `ManifoldMesh` are 3-D while its cells are 2-D, as in `EllipticFEscheme`.


## Dirichlet values through the DOF map (2026-10-26)

- `VariablesFE.dirichlet_values(value_fn, positions, indices=None)` is an
  instance method: when the DOF map defines `dirichlet_values`
  (Hermite-Bezier, `GluedTensorDofMap`) the map answers, with the
  constrained DOFs' indices, since a derivative DOF is not determined by its
  position alone. A nodal space is unchanged (`g` at the nodes); a map that
  needs the indices raises without them. The five call sites (the lifting
  and constrained rows of `EllipticFEscheme`, the Nitsche and C^0
  containers, the time-discrete scheme) pass the indices they already hold.
- `solve_consistent`: the CG cap is `4 n_dofs` (it was the Krylov default,
  `n`). In floating point CG needs more than `n` iterations on a mass whose
  Jacobi-scaled condition is in the thousands: the HB L2 projection on a
  2 x 2 rectilinear mesh stopped at residual 1.7e-6 with an O(1) error on the
  DOFs, silently. A solve that converged before is unchanged (the cap is not
  reached).

## Tensor projection with a glued second factor (2026-11-12)

``_tensor_projection`` assumed an unglued factor (Fourier: one cell, its
block inverted). A ``GluedTensorDofMap`` (periodic Lagrange in phi) failed
with ``matvec() output shapes must match b`` (the section solve read the
product right-hand side as ``(n_a, n_cb nb_b)``). Now the right-hand side is
``(n_a, N_b)`` in both cases, and a glued factor gets its own consistent-mass
solve on its numbering (``M_a (x) M_b``, two solves of the factors' sizes).

## `boundary_dofs` fallback only for the tensor Lagrange map (2026-11-13)
- `VariablesFE.boundary_dofs` / `boundary_dof_positions` fall back on a node
  grid (`n_cells * order + 1` per axis) when the DOF map has no such method.
  That layout is the one of `LagrangeDofMap` only; with any other map the
  fallback returned wrong DOFs. It now raises `NotImplementedError` unless the
  map is a `LagrangeDofMap` (or the map is missing after a bare round trip, the
  old nodal path). Test: `test_boundary_dofs_refuse_a_map_that_is_not_tensor_lagrange`.

## Eager `evaluate` as one compiled program (2026-11-16)

- `VariablesFE`, `VariablesDG` and `VariablesVectorElement._classical_evaluate`
  (the `evaluate` of a concrete object) go through `concrete_jit`
  (`utils/padded_batch.py`): the batch location and the basis contraction are
  one program per (variables structure, input shape) instead of one per
  primitive. Inside a trace the pure function runs as before. Measured on the
  14 test files that evaluate most (HB, G^k products, Schwarz modes, Helmholtz
  PML, vector elements): 7375 -> 5561 programs, 120 -> 96 s of compilation,
  no file worse.

## Eager projections: the target eager, the rest compiled (2026-11-16)

- `projector(f)` on a concrete `VariablesFE` / `VariablesDG` evaluates `f`
  eagerly at every quadrature point (`vmap(f)` over the cells, the same call
  as inside the per-cell `vmap` before) and runs the masses, right-hand sides
  and solve as one program per space structure (`concrete_jit`, module-level
  functions). `f` is not a static argument: a fresh closure per call would
  compile the whole projection per call. The tensor-factorised FE path and a
  traced space are unchanged; the stored DG factorisation is applied as
  before, on a compiled right-hand side.
- `transfer/oracle.py` projects through one compiled function of the two
  spaces and the DOFs (tests only).
- Measured on the 16 test files that project most: 8988 -> 7115 programs,
  135.6 -> 116.8 s of compilation (transfer tensor 554 -> 43, spline 587 ->
  107, oracle 875 -> 288). Taken alone, a file of many unrelated small
  projections (`test_projection_from_table`) compiles 8.2 -> 9.9 s.

## Shared base of the FE and DG unknowns (`cell_expansion.py`, 2026-11-18)

- `CellExpansionVariables` holds what `VariablesFE` and `VariablesDG` wrote
  twice line for line: the properties (`test_basis`, `basis`, `mesh`,
  `variable_type`, `n_iter`), the dispatch on the post-processing
  (`evaluate`, `local_evaluate(_pure)`, `evaluate_quad`, `projector`,
  `project(_jit)`), `critical_points`, `local_expansion_by_logical_pure`,
  `_apply_op` and the post-processed evaluations. The one difference, where
  a cell reads its coefficients, goes through `type(v).cell_coefficients`
  (a gather by the connectivity, or the cell's block): the same indexing as
  before, so the same values.
- A mixin with NO field, placed after `ScimbaPytree`: the treedefs and the
  `concrete_jit` keys are unchanged. `_classical_evaluate_compiled` is now one
  object for both classes (one cache, distinct treedefs, so distinct programs).
- `n_iter` of a nonlinear post-processing: `_postprocessing_iterations`, 20
  (FE, global Newton) and 50 (DG, damped Newton per cell), as before.
- `_apply_op` takes `mesh.ambient_dim` when the mesh has one (the DG
  spelling): FE on a surface mesh with a post-processing now gets the point
  dimension; every other mesh has no `ambient_dim` or the same value.
- Removed as dead (no caller in scimba nor the sibling repositories):
  `VariablesDG.forget_mass`, the three `_local_evaluate_quad` (FE, DG,
  vector element).

## Reasons moved from private docstrings (2026-11-18)

Moved when the docstrings of private functions became one line (architecture
audit, batch 4); the code did not change.

### variables_dg.py: `_well_conditioned`
- A traced mass (a learned geometry) is not well conditioned for this
  purpose: the choice is made once, so the safe route is taken.

### variables_dg.py: `VariablesDG._local_shape_functions`
- Under ``ref_rule`` (another reference rule) the preimages are those of
  the rule's points (as ``VariablesFE`` does with its Lobatto rule).

### variables_dg.py: `VariablesDG._local_mass_matrices`
- With ``weight`` (a callable ``x -> scalar``), the field-weighted mass
  ``M_ij = sum_q w_q weight(x_q) test_i(x_q) trial_j(x_q)``; a constant
  weight gives the plain mass times that constant.

### variables_dg.py: `VariablesDG._local_rhs`
- With ``weight`` (a callable ``x -> scalar``), the field-weighted right
  hand side ``sum_q w_q weight(x_q) f(x_q) test_i(x_q)``.

### variables_dg.py: `VariablesDG._classical_projector`
- On a concrete space, ``f`` is evaluated eagerly at every quadrature
  point and the rest is compiled once per space structure (see the NOTES).

### variables_dg.py: `VariablesDG._dofs_from_local_rhs`
- Shared by :meth:`projector` and :meth:`shifted_projector`: the stored
  factorisation when there is one (:meth:`factorise_mass`), the fresh local
  masses otherwise.

### variables_dg.py: `VariablesDG._local_rhs_from_values`
- The sibling of :meth:`_local_rhs` for a target that is not a function of
  the cell's own points: ``values[K, q]`` is the target at quadrature point
  ``q`` of cell ``K``, in the order of ``mesh.evaluate_mesh_weights_points()``
  (the call each cell makes here, so the alignment holds by construction).

### variables_fe.py: `_tensor_projection`
- The product rule makes the mass the Kronecker product of the factors'
  masses, and the right-hand side of a product cell ``phi_a^T (w f w)
  phi_b``. The dense ``(nb_a nb_b)^2`` cell masses of the general path
  took 85 GB on a JET section x 201 modes.

### variables_fe.py: `VariablesFE._classical_projector`
- On a concrete space, ``f`` is evaluated eagerly at every quadrature
  point and the rest (masses, right-hand sides, solve) is one compiled
  program per space structure (see the NOTES).

### variables_fe.py: `VariablesFE._local_mass_and_rhs`
- ``values`` (``(n_cells, n_quad, ...)``, ``f`` at the points of
  :func:`_projection_points`) replaces ``f`` when given.

### variables_fe.py: `VariablesFE._dofs_from_local_mass_and_rhs`
- Shared by :meth:`projector` and :meth:`shifted_projector`.

### variables_fe.py: `VariablesFE._solve_assembled`
- Shared by :meth:`_dofs_from_local_mass_and_rhs` and
  :meth:`sample_projector`.

### variables_fe.py: `VariablesFE._local_mass_and_rhs_from_values`
- ``values[K, q]`` is the target at quadrature point ``q`` of cell ``K``, in
  the order of ``mesh.evaluate_mesh_weights_points()`` (the call each cell
  makes here, so the alignment holds by construction).

### variables_vector_element.py: `_shape_functions_at`
- The preimage is passed only to a basis that can use it (as in ``VariablesFE``).

### variables_vector_element.py: `VariablesVectorElement._gather`
- ``(nb_basis,)`` for one field, ``(nb_basis, n_fields)`` otherwise.

### variables_vector_element.py: `VariablesVectorElement._local_mass_and_rhs`
- ``M_ij = s_i s_j int phi_i . phi_j``, shared by the fields; the load is
  ``(n_cells, nb_basis, n_fields)``, or None without ``f``. The shape
  functions are read at the unit-cell quadrature points when the mesh gives
  them (a surface, which has no inverse map).

### variables_vector_element.py: `VariablesVectorElement._classical_projector_pure`
- ``f`` gives the fields one after the other, ``(n_fields * dim,)``.

## Shared constructor checks and one local right-hand side (2026-11-18)
- `CellExpansionVariables._set_bases`: the trial/test basis checks that
  `VariablesFE` and `VariablesDG` wrote twice (with an `if/else` whose two
  branches raised the same error). The commented-out draft in the DG
  constructor went.
- `VariablesFE._local_mass_and_rhs(values=...)` replaces
  `_local_mass_and_rhs_from_values` (the same loop on a table; the broadcast
  of a table already of the right shape is a no-op), and `VariablesDG._local_rhs`
  takes `values=` and `ref_rule=` in place of `_local_rhs_from_values`.

## Cut-cell semi-Lagrangian DG (`characteristic_projection.py`, 2026-11-23, rewritten 2026-11-25)
- Why: the Lagrange-Galerkin remap with a Gauss rule of `f^n o X` on `K_j`
  is unstable (Morton-Priestley-Suli: `f^n o X` jumps inside `K_j`). A
  composite 4 x 4 rule is stable but costs 256 located, foot-evaluated
  points per cell (33 s/step on the diocotron disk). Here `K*_j = X(K_j)`
  is cut by the mesh and each piece integrated where `f^n` is ONE
  polynomial (SLDG, Cai-Guo-Qiu); feet only at the mesh vertices.
- Mass exact: the feet are at SHARED vertices, so the upstream cells tile
  the domain; each piece is integrated in its candidate's UNIT square (its
  vertices sent back by the candidate's bilinear map), where `f^n |det|` is a
  polynomial. Integrating the pieces in `y` instead is exact only on
  parallelograms: on gmsh quads the still foot was off by 1e-2 (Q1, worst
  cell) and the mass by 3e-6 per remap.
- Sides of a piece in the unit square (2026-11-25): first taken straight. A
  straight side in `y` is a conic there on a cell that is no parallelogram,
  and mass went to the wrong cell: `T(1) - 1`, cell means, 2.0e-3 rms per
  remap on gmsh quads of `h` 0.02 (non-parallelism `kappa` 0.14, independent
  of `h`: it does not converge), 2.4e-4 on a mesh split twice (kappa 0.05).
  Now the parabola through the preimages of the ends and the middle: shared
  by the two cells, straight along the candidate's own sides, so the tiling
  stays exact; `T(1) - 1` is then the area defect of `K*_j` itself (3.5e-4,
  2.2e-4; straight edges between feet, second order). A linear field rotated
  on gmsh quads of h 0.3: error 3e-2 -> 2e-3 (the cubic term of the side).
- Parabolic upstream sides (`curved`, from degree 2 on): the feet of the
  edges' middles. The area between a chord and its parabola is integrated
  along the edge (thin by two orders), opposite for the two cells, and
  `X^-1` is that of the quadratic map (one Newton step from the bilinear
  one). Both are needed: the sides alone make it worse (L2 error in a frozen
  shear, t = 5, nested mesh of h 0.0175: straight 3.6e-3, sides without
  `X^-1` 6.4e-3, both 8.6e-4). `T(1) - 1`: 1.3e-2 -> 1e-5 (distorted 8 x 8
  grid, displacement h / 6).
- Why it matters: the straight sides are an error of the transport at FIXED
  `dt`, one per remap, which refining the mesh at that `dt` does not remove.
  Diocotron, `|phi_5|` at t = 20 (linear theory 1.0246e-5, splines 64 and 80
  cells 1.0234e-5 and 1.0232e-5): straight 1.013e-5 (5952 cells) and 1.004e-5
  (14912, further away), parabolic 1.024e-5 and 1.020e-5; `max rho` stays at
  0.866 and 0.862 (exact 0.857 at t = 0), `int rho^2` decreases.
- Rule: a fan of quadrilaterals (three for an octagon) instead of triangles:
  half the pieces, and more accurate (remap against the 14-point rule, gmsh
  Q2: triangles of 6 x 6 points 6e-8, quadrilaterals 3e-10). `2p + 1` points
  on parallelograms (a still foot exact), `max(2p + 2, 5)` otherwise (the
  mass with parabolic sides: 5e-12 per remap with `2p + 2` points for Q1, so
  one more there; round-off for Q2). Signed Jacobians: a
  non-convex polygon is integrated exactly.
- `psi o X^-1`: `X^-1` the inverse of the bilinear map of the 4 feet, closed
  form on arrays (`_bilinear_preimage`: the root is known from the
  orientation, no comparison of the two).
- Candidates. Structured: the 3 x 3 block from `floor(min)` of the feet in
  cell units. Unstructured: the cells sharing a vertex with `K_j` while every
  foot stayed within `CutCellPlan.reach` (the distance from `K_j` to the edges
  around its patch: a point of `K*_j` is no further from `K_j` than its
  corners' displacements), nothing located; else those sharing a vertex with
  the cells of the located feet, box-filtered, at most `MAX_CANDIDATES`.
- Clipping: Sutherland-Hodgman on lists of coordinate arrays. Each pass of a
  CONVEX polygon is masked sums (rotation to the entering edge, then the two
  crossings): no cumsum, no scatter, 3 times faster than the compaction by
  selection, which is kept for the upstream cells the flow made non-convex
  (`lax.cond` on the coverage of the convex pass). `CLIP_TOLERANCE`: without
  it a side lying on a clipping line crosses it several times in round-off
  (still feet) and the masked sums add the crossings.
- The vertices a pass repeats (fixed size) are rotated into the middle by the
  next: `_without_repeats` compacts them once at the end (1.53 -> 1.02
  quadrilaterals per pair).
- Chunks: the meeting pairs (separating edges), then the non-empty
  quadrilaterals, are listed by `nonzero` and taken by `lax.scan` over chunks,
  the empty ones skipped by `lax.cond`. The cost follows the pieces there are
  (4.1 pairs and 4.4 quadrilaterals per cell at a Courant number of 0.1), the
  memory is a chunk's, reverse mode works (no `while_loop`). Before: 16
  candidates x 6 triangles per cell, 20 integrated, most of them empty.
- XLA on the CPU (2026-11-25, 14 912 cells Q2, 12 cores): a maximum or minimum
  over four entries as a chain of `xp.maximum` on whole arrays, not as a
  reduction over an axis (the meeting test 4.5 -> 0.7 ms, the containing cells
  of the side points 3 times less CPU); the arrays of a piece with its points
  last (`(n, m^2)`): points first, the sums over them written as `m^2`
  additions of rows, doubled the integrals (3.5 -> 7.6 ms per chunk). The
  remap with its feet: 258 ms on 5 183 cells before, 28.5 ms on 13 824 now;
  clipping and preimages are 40 % of it, the integrals 45 %.
- Second pass of the same day (`whole remap` 33 -> 27 ms, CPU 250 -> 160 ms,
  14 912 cells): (1) 97 % of the pieces have at most four vertices (measured
  at displacements of h / 13, h / 6.5 and 0.6 h): one quadrilateral, four
  preimages; the others are listed apart (`MANY_CHUNK`); (2) the bends of the
  sides in closed form from the ends' preimages (`_bends`) instead of the
  preimages of the middles; (3) thin quadrilaterals (`THIN`, 75 % of them at a
  small Courant number) take `p + 2` points across, from degree 2 on: the mass
  stays exact on straight sides, `f psi` to 2e-8 at worst for Q2 (a width of
  1/4; the error is the width to the power `2p + 5`), and the long side keeps
  its points. In degree 1 the mass with bends needs every point (9e-13 in 3
  remaps otherwise): no thin class.
- Not kept: quantities of the cutting reused from a step to the next (the feet
  move by 0.2 h between the two remaps of a step, every polygon changes);
  float32 (the mass and the 1e-10 coverage need the double precision; the
  meeting test, which does not, is 0.7 ms); a tabulated `f^n` at cell points
  (the pieces' points are in no cell's table). The feet already take the
  neighbours' table (`reach`), and the masses are stored inverses.
- Coverage check (unstructured, interior cells): the pieces' area equals
  `K*_j`'s to 1e-10, else NaN. Not on the wall cells: there the straight
  chords between the feet and between the mesh vertices differ (the curved
  Q2 cells are cut as straight quads; their `|det|` is the curved map's).
  Mass leaks only there (rotated step on the disk: round-off for 3 steps,
  then 1e-8 by the 20th once the Gibbs tails reach the wall).
- `CutCellPlan`: vertices, `|det|` as polynomials (`Q_{2q-1}`, monomials),
  inverse masses, reach: data of the compiled step (`cut_cell_backward_projection(...,
  plan=plan)`). `VariablesDG.factorise_mass` stays outside the pytree, so
  a compiled step never saw it and assembled the masses at every remap.

## Critical points on a face (`critical_points.py`, 2026-11-24)

The gradient of a continuous field jumps at a face, so a critical point lying on a mesh line has one
version per cell, and all of them may fall outside their own cell: the point was lost and the extremum
search took another candidate, silently. Measured on the symmetric O-grid disk (even `n`, the magnetic
axis on `Z = 0`, Q3, `n = 8`): `psi_axis` 0.2388 at a mesh vertex instead of 0.2596. The weak residual
of the equilibrium is 3e-10 either way (a consistent equilibrium, of a profile normalised by the wrong
axis): it detects nothing; the nodal flux above `psi_axis` does.

Now a point less than `OUTSIDE = 0.05` unit-cell lengths beyond its cell is kept, moved back onto the cell, and
candidates of one type (extremum or saddle) closer than twice that are merged, the least outside kept
(pairwise among at most `MERGED = 64`). Beyond the band the point is still lost: the gap between
the cells' own points is of the order of the discretisation error (1e-4 on the disk).
