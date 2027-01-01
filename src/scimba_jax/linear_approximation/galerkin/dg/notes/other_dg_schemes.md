# galerkin/dg: Block, time, periodic DG, artificial viscosity, interface flux

Themed part of the design notes of this folder (index: `../NOTES.md`). Sections are verbatim, in chronological order.

## block_structured_dg_scheme.py

- Everything but the scatter lives in `BlockStructuredScheme`, shared with
  CG-FEM (Nitsche and SIPG are the same term). DG's own part: a
  discontinuous patch owns a block of DOFs per cell, so a face's rows are
  added to that cell's block with no connectivity in between.
- Sharp test: cutting a DG mesh into patches does not change the discrete
  problem, so this scheme on `k` patches and single-mesh DG on their union
  agree to round-off (`test_block_structured_dg`).
- `flux=None` (default) takes each face's left patch flux, so an interface is
  treated exactly as an interior face; this is what makes the sharp test
  sharp.
- `_scatter` uses `.at[].add`, which accumulates duplicates: a cell touched by
  two interface faces needs it (the corner cells of the O-grid centre patch).

## time_discrete_dg_scheme.py

### A stage is a combination of whole DG operators
- The FEM way (one synthetic weak form `mass(u, v) + a_ii dt a(u, v)` handed
  to the stationary scheme) is wrong for DG: `EllipticDGschemeMonoSpace`
  assembles the volume term from `bilinear_form`/`linear_form` and the face
  term from the numerical flux separately, and the flux reads the trial
  function's raw trace, gradient and `get_fields()` (e.g. `fields["A"]` for
  SIPG) directly. A synthetic weak form would scale the volume term by
  `a_ii dt` and leave the face flux unscaled: silently the wrong equation.
- So the stage residual is
  `Res(U_i) = M(U_i) - M(u_n) + a_ii dt A_h(U_i, t_i) + dt sum_j w_j A_h(U_j, t_j)`,
  with `A_h(., t) = a_h(., t) - l_h(., t)` the complete (volume + flux +
  boundary) residual from `_assembly_scheme_pure` with the real flux. Both
  pieces are the scheme's own assembly; nothing is reimplemented.
- `M` is the DG mass operator, block-diagonal per cell: there is no face term
  in `(u, v)_K`, but the scheme calls some flux on every interior and boundary
  face whatever the weak form represents. `_MassWeakForm` (`u v`, linear form
  0) assembled with `_ZeroFlux` makes that call contribute exactly zero, which
  gives `M(u)` and nothing more.
- The mass operator always uses the base `EllipticDGschemeMonoSpace`, even
  with a custom `scheme_cls`: no boundary treatment, periodic or otherwise,
  changes a block-diagonal mass matrix.

### The stage solve: the shared Galerkin solve, adjoint included (2026-10-23)
- Each implicit stage is a `GalerkinStage` (time_discrete_galerkin_scheme.py):
  `R(U) = M(U) - M(u_n) + a_ii dt A_i(U) + dt sum_j w_j A_j(U_j)` from the
  schemes' own `_assembly_scheme_pure` / `_jacobian_vector_product` /
  `_jacobian_scheme`, solved by `NewtonKrylov` (matrix-free) or `NewtonSolver`
  (assembled) through `solve_with_implicit_diff`, the solve of every
  stationary Galerkin problem. It replaced a hand-written `lax.while_loop`
  Newton with no adjoint: `scimba.grad` now goes through the implicit DG time
  loop as through the FEM one (`test_time_discrete_inverse.py`). Rule: what
  does not depend on the spatial method is written once (the stage problem,
  its solve, its adjoint); a subclass only for a performance reason.
- Same numerics as before: Newton to `||R|| <= tol`, each linear step by
  `linear_solve(cg_solver, ..., tol, preconditioner, max_iter_linear)`; every
  DG time test passes unchanged.
- The preconditioner is still built on the stage's spatial scheme (the stage
  names it: `preconditioner_scheme`), and a `wants_operator` one still gets
  the stage blocks (`preconditioner_operator`): two hooks `NewtonKrylov` reads
  on the problem it solves.
- `u_n` is always a fine starting iterate: `U_i` is `u_n` plus an `O(dt)`
  correction. The user's `guess` replaces only the starting iterate (`u_n` of
  the recurrence lives in `M(u_n)`).
- The spatial schemes are copies of templates built on the construction-time
  spaces and prepared at once (`TimeDiscreteGalerkinScheme._from_template`):
  built in the traced loop and left unprepared, they came out of the stage
  adjoint prepared, a different pytree (`Custom VJP bwd rule must produce an
  output with the same container`).

### A learned geometry (2026-10-23)
- `learned_geometry(variables)` (time_discrete_galerkin_scheme.py): the mesh
  mapping or the trial basis declares a trainable leaf. Every cache computed
  once from the geometry consults it; fixed geometry keeps the constant (the
  fast path), learned geometry recomputes from the traced space. Found by
  `test_grad_through_a_learned_geometry` (a mapping `x -> a x`, `a` learned,
  gradient against a finite difference), which failed three ways:
  - `_mass_scheme` was built in `__init__` on the space: the same learned
    array active twice in the pytree (refused). It is now a property, a
    template copy with the current space attached;
  - the explicit `inverse_mass` was computed in `__init__`: stale once `a`
    moves. `_inverse_mass()` recomputes it (`inv(_jitted_mass(variables))`,
    once per step, in `_step_context`) when the geometry is learned;
  - the spatial templates carried the starting face tables (normals, `h_face`):
    gradient 1.57 against 2.54. `_from_template` builds on the current spaces
    when the geometry is learned (traced in the solve and its adjoint alike,
    so never prepared, one structure both ways).

### Matrix-free by default
- Same reason as `EllipticDGschemeMonoSpace.solve`'s `matrix_free`: the
  assembled route builds a dense `(n_dof, n_dof)` Jacobian whatever DG's block
  sparsity, fine at a few hundred DOFs and prohibitively slow well before
  `1e4`. The stage JVP reuses the scheme's `_jacobian_vector_product`
  (cell/face-batched, no dense matrix), composed like `_assembly_scheme_pure`.
  `matrix_free=False` keeps the assembled path, which the equivalence tests use
  as reference; both must converge to the same answer for any tableau.
- CG (`"lax"`/`"jax"`) is for SPD Jacobians only (pure SIPG diffusion); use
  `"gmres"` (or `"gmres:50"`) or `"bicgstab"` for advection or reaction
  cross-coupling.

### `solver=` and the stage's blocks (2026-10-15)
- `solver=NewtonKrylov(...)` is the argument the FEM time schemes take: its
  `max_iter`, `tol`, `cg_solver`, `preconditioner` and `max_iter_linear`
  replace the scheme's own (matrix-free), so one builder hands the same solver
  to a FEM and a DG time scheme.
- A preconditioner that reads blocks (`wants_operator`, a block Schur sweep)
  is handed the blocks of the STAGE operator `M + a_ii dt A_h` at the initial
  iterate (`_stage_blocks`, a `BlockMatvec`). Before, it got the spatial
  scheme alone, whose blocks miss the mass: the FEM stage form carries both,
  the DG stage is a sum of two schemes and has to add them.
- Measured on the shallow water on the cubed sphere (scimba-climate-dev,
  DG Q2, Crank-Nicolson, dt = 1 h): without preconditioner 109 BiCGSTAB
  iterations per solve at C12 and 174 at C24 (the cap of 200 reached, residual
  2e-6); with the sweep `[q_x, q_y, q_z, h]` (cells of the momentum's stage
  block, then `M + a dt D_h + a^2 dt^2 g H K_SIPG` by one V-cycle) 25 and 58.

### `scheme_cls` and dispatch through `type(...)`
- `scheme_cls` is a hook for a scheme that assembles something the base cannot
  (e.g. `PeriodicEllipticDGscheme` for a periodic domain). It must be built as
  `cls(pde, variables, flux)` and expose
  `_assembly_scheme_pure`/`_jacobian_scheme` with the same signatures; the
  expected way to extend is to override them and call back into the base.
- The residual, JVP and Jacobian dispatch through `type(scheme)` instead of
  naming `EllipticDGschemeMonoSpace`: calling the base method by name would
  silently skip what a subclass adds.

### Artificial viscosity
- Re-flagged from `dofsl_n` once per step (not per stage) and held fixed for
  the step's stages; the wrapped factory and flux (`WithArtificialViscosity`,
  plus a `SIPGFlux` in a `SumFlux`) are returned by `_step_context`, while
  `self.spatial_weak_form_factory`/`self.flux` stay untouched for the next
  step's flagging.
- Meant for a hyperbolic (or otherwise unlimited high-order) problem whose DG
  solution rings at a discontinuity; not needed for an elliptic or parabolic
  one.
- With an explicit tableau, `dt` must satisfy the added term's own parabolic
  limit (`O(h^2/p^4)`-ish), beyond the base problem's hyperbolic CFL. A `dt`
  picked for the CFL only (as every example under
  `examples_jax/dg/time_dependent/` does) can blow up once the limiter
  activates, and unlike a plain CFL violation this can happen for any
  `nu0 > 0`. Observed at `p = 3` on the former Burgers example (now the
  `burgers` dataset of `benchmarks/benchmarks_jax/dg_hyperbolic`, which stops
  at `p = 2`) even under forward Euler's hyperbolic-CFL `dt`, before turning
  the limiter off would help diagnose it.

### Curved cells
- On a curved `UnstructuredMesh` cell, size `SIPGFlux`'s `sigma` well above
  the affine rule `p (p + 1)`: a value that looks fine in one stationary solve
  can blow up step after step (already in `dg/NOTES.md`, SIPG penalty, with
  the figures).

### `ExplicitTimeDiscreteDGscheme` (2026-10-11)
- With an explicit tableau the base class still solves every stage by Newton-CG on
  the mass operator, and each CG iteration is a JVP through the whole DG assembly
  (faces included, with `_ZeroFlux`). The DG mass is block-diagonal, so its inverse
  is stored once (`VariablesDG.factorise_mass("inverse")`, the explicit inverse that
  `variables/NOTES.md` measured as safe for Lagrange bases) and a stage is
  `u_n - dt M^-1 sum_j a_ij A_h(U_j)`: one residual and one `einsum`.
- A subclass (new entry, same `step` loop) rather than a branch in `_solve_stage`:
  the implicit path stays as it was. `_step_context` returns a per-step dict that
  caches `A_h(U_j)` by the identity of the stage value, so each stage's residual is
  assembled once per step although `known` lists every earlier stage again.
- The inverse is a `jnp` attribute, hence a pytree child (the `_scimba_` cache of
  `VariablesDG` is dropped by `tree_unflatten`, so the scan could not read it there).
- Checked against the Newton path (RK4, heat equation) to 1e-10
  (`test_time_discrete_dg.py`).
- Since 2026-10-26 the stored data follow `factorise_mass("auto")`: the
  inverse (one `einsum`) when every cell mass is well conditioned, the
  Cholesky (LU for Petrov-Galerkin) factors and a back-substitution per cell
  otherwise (see `variables/NOTES.md`). Always factorising cost 0.5 -> 0.6 ms
  (16 cells) and 1.0 -> 1.6 ms (128 cells) for 50 RK4 steps in JAX; with
  `"auto"` the well-conditioned heat problem is back to 0.48 / 1.05 ms.
- The per-step cache of `A_h(U_j)` is a list searched with `is` (2026-10-26),
  no longer a dict keyed by `id()`: in a torch loop body compiled whole,
  `id(dofsl_n)` made dynamo guard on the identity of its input, and every step
  compiled again (114 s a run instead of 0.06 s, 8^2).
- First user: the shallow water equations on the cubed sphere
  (`src/scimba_climate_jax/shallow_water/discontinuous.py` of the scimba-climate-dev repository), C12 Q2 in 3 s per simulated day.

### DG on a surface (`ManifoldMesh`, 2026-10-11)
- The trial and test functions are `ParamFunction`s of the AMBIENT point (3 on a
  sphere): `_ambient_dim` where the scheme builds them, as `EllipticFEscheme` does.
  The mesh's `dim` (2) stays where it means the cells (`_cell_size`, the reference
  quadrature). The time scheme's mass form takes the same dimension.
- Nothing else changes: the faces read `face_unit_cell_points` (topology) and the
  surface's edge geometry (`meshes/NOTES.md`), the volume reads tangential gradients
  through `local_inverse_expansion`. The epsilon push of `interior_face_geometry`
  moves a field's point along the co-normal, i.e. along the surface.

## periodic_dg_scheme.py

### Periodicity is an interior face
- `EllipticDGschemeMonoSpace` imposes a boundary condition weakly through the
  flux's `boundary_call`, against a ghost state `g(x)` that is a pure function
  of `x` (the datum is always `x -> g`, how to enforce it is the scheme's
  business). A periodic domain has no such datum: the value at `x = 0` is the
  solution's own current trace at `x = 1`, which is what an ordinary interior
  face's flux call computes from both sides' live traces. So periodicity is
  one more interior face per axis, pairing that axis's two boundary sides,
  that the mesh does not know about.
- `PeriodicEllipticDGscheme` adds those faces axis by axis with the flux's
  `__call__` (never `boundary_call`), on top of what the base
  `_assembly_scheme_pure`/`_jacobian_scheme` compute from the mesh's interior
  faces. Register no Dirichlet condition (`dirichlet=None`): the base boundary
  handling runs only over `pde.boundary_conditions`, so with an empty dict the
  real boundary faces contribute nothing on their own, which is correct since
  this class supplies their contribution for every axis.
- A wrap pair differs from an ordinary face in one way: its two sides meet at
  two different physical points (one per side of the domain) where an
  ordinary face shares one point. The per-pair flux is the same building block,
  `_paired_face_flux_pure`; only the geometry lookup differs (`_axis_pairs`).
- 1D: one axis, each of its two faces a single point
  (`Mesh._1d_local_weights_points_interface`: one quadrature point, weight 1).
  This used to be the module's whole hand-written 1D-only class. ND: each axis
  contributes `prod(n_cells) / n_cells[axis]` wrap pairs (one per transverse
  row/column), each with a genuine `(N-1)`-D surface quadrature, all in one
  `jax.vmap`. Same loop for both.

### Cartesian only: pairing by index
- `Mesh.boundary_groups[side_name(axis, ...)]` gives the two matched face-id
  arrays of an axis, index for index by construction (`_mesh_index_arrays` in
  `meshes/mesh.py` ravels both sides of an axis the same way), and
  `Mesh._face_fidx_to_neighbors_fidx` reads each face's live interior cell
  generically from 1D to 3D+ (the per-dimension dispatch of `Mesh`, fast paths
  in 1D/2D and a general fallback beyond).
- The pairing lines up only because of how a Cartesian mesh's boundary-group
  arrays are ravelled: curved or unstructured meshes are not supported. Any
  `Mesh` works, identity- or affine-mapped.
- In `_axis_pairs`: a low face's own face coordinate is already the interior
  cell (second neighbour returned), a high face's is the decremented one
  (first neighbour returned). The high cell sits at index
  `mesh.n_cells[axis] - 1` (east/north/top), its outward normal along `+axis`;
  the low one at index 0 (west/south/bottom), normal along `-axis`.
- The constructor tests `isinstance(mesh, Mesh)` instead of
  `hasattr(mesh, "boundary_groups")`: an `UnstructuredMesh` now carries named
  boundary groups too, and the old guard let it through to a pairing by
  Cartesian index that means nothing there.

### `is_identity_mapping` must match the mesh's mapping
- Nothing periodic-specific: `_axis_wrap_faces_pure` reads the wrap-face
  quadrature weights from `Mesh._local_weights_points_interface`, the same
  dispatch every interior face uses. Correct (full Nanson formula) with
  `is_identity_mapping=False`; silently wrong (det_J and nanson_norm assumed
  1) when a mesh whose mapping is not a literal identity is marked
  `is_identity_mapping=True`.
- Measured by a manufactured-solution regression
  (`test_periodic_dg.py::test_periodic_dg_solves_manufactured_reaction_diffusion_on_affine_mesh`):
  on a `[0, L]^2` box with `L != 1`, order 2, 10x10 cells, marking the genuine
  affine map as `is_identity_mapping=True` gave ~9 % relative L2 error (should
  be sub-percent); `is_identity_mapping=False` on the same mesh reached ~3e-4.
- Build the mesh with `cartesian_mesh` (which sets the flag correctly by
  default) and never force `is_identity_mapping=True` to make periodicity
  work: it was never required for that.

### Every linearisation must include the wrap faces
- `element_matrices_and_residual`: the base `element_matrices` knows only the
  mesh's interior faces, and a block linearisation missing the wrap would
  solve a different problem without saying so. Each wrap pair is
  differentiated with respect to its two cells' coefficients (`_CellDofs`);
  its two diagonal parts go into the cells' blocks, its two off-diagonal parts
  become two more couplings.
- `_jacobian_vector_product`: the base one hardcodes
  `cls = EllipticDGschemeMonoSpace` instead of reading `type(scheme_pytree)`,
  so it differentiates only the base volume and interior-face terms. Without
  the override, `Galerkin.solve(..., matrix_free=True)` (Newton-Krylov, the
  default) silently solved a linear system missing the periodic coupling at
  every step and diverged; only `matrix_free=False` (through
  `_jacobian_scheme`) saw the coupling. The override mirrors
  `_jacobian_scheme`'s per-axis loop with `jax.jvp` (a directional
  derivative) in place of `jax.jacrev` (the dense block), the cost a
  matrix-free solve is meant to pay.

## artificial_viscosity.py

### Design
- Modal-decay artificial viscosity is a cheap, general alternative to a slope
  limiter for an unlimited DG discretization near a discontinuity (shock,
  steep layer). It does not modify the DOFs (Cockburn-Shu style): it flags
  troubled cells and adds a small `-div(nu(x) grad u)` term there.
- The term reuses the diffusion machinery: `WithArtificialViscosity`'s
  bilinear form is exactly `LaplacianWeakForm`'s scaled by `nu`, exposed as
  `fields["A"] = nu(x) I`, which is what `SIPGFlux` already expects. No new
  flux code is needed for the face term (pair with
  `SumFlux([base_flux, SIPGFlux(sigma=..., h=None)])`). Hence it composes with
  any `spatial_weak_form_factory` / flux pair; the module has no Burgers- or
  hyperbolic-specific code.
- Vector field (`basis_type="vec"`, `out_dim > 1`): the same diffusion is
  added to each component, `nu` shared across components (a per-component
  diffusivity is a different flux, see `DiagonalSIPGFlux`).
- `TimeDiscreteDGscheme` re-flags troubled cells once per time step (not per
  Newton stage, a stage being a whole DG operator) from the previous step's
  state, and adds the viscosity for that step only. Lagging the indicator by
  one step is standard practice: the same base flux/weak form works unchanged
  for explicit and implicit tableaux, and the indicator is never
  differentiated through Newton.
- `WithArtificialViscosity` calls `base`'s own `_eval_bilinear_form` /
  `_eval_linear_form` with an accessor chained through `.base`, so a dynamic
  coefficient inside `base` resolves against the live pytree instead of a
  closure captured at construction (see `AbstractFieldModel`'s docstring on
  why this matters for gradients).
- `nu_field` looks up the cell with a single-point
  `mesh.find_cell_index(x[None, :])`, as
  `VariablesDG._classical_local_evaluate_pure` does: safe under an outer
  `vmap` over quadrature points, where a batched call would not be (see the
  mesh fast-path trap in CLAUDE.md). The `(1, dim)` query de-batches to a
  scalar index (`Mesh._1d_find_cell_index` / `find_cell_index`).

### Multi-D tensor bases, explicit scheme (2026-11-28)
- Bug found writing the 2D Euler example: the class assumed 1D. The degree
  was `nb_basis - 1` (3 for a 2D Q1 Taylor basis: `nu_max` divided by 3,
  `s0 = -4 log10 3`, SIPG `sigma = 20`), and `"single_mode"` read the LAST
  mode only, the `x^p y^p` one, which is zero for a front aligned with an
  axis: a planar x-jump read as smooth.
- Now `tensor_mode_shells(nb_basis, dim)` gives the degree `p` from
  `(p + 1)^dim` and groups the modes into shells `n = max_l p_l` (the modes of
  `Q_n` not in `Q_{n-1}`). `"single_mode"` uses the energy of shell `p`,
  `"decay_rate"` fits over shells `1..p`. In 1D shell `n` is mode `n`: every
  1D result is bit-identical (the shell sum is a product with a one-hot
  matrix). A non-tensor basis (`nb_basis` not a perfect power) raises.
- The 2D row of `benchmarks/benchmarks_jax/dg_hyperbolic` (`transport_2d`,
  limiter on) changes with this fix (larger `nu_max`, other threshold); it
  was not re-run.
- `wave_speed` may return `(n_cells,)` (a speed per state) as well as
  `(n_cells, k)`; the old code took a `max` over the last axis, which on a
  1-D result reduced over the cells.
- `ExplicitTimeDiscreteDGscheme` takes `artificial_viscosity=` too: both
  schemes build the step's weak form and flux in
  `TimeDiscreteDGscheme._step_operator`. Test: the explicit path equals the
  Newton path with viscosity (4e-16 after 3 SSPRK3 steps) and differs from
  the inviscid run.
- `_before_solve` also builds the viscous operator's template (its flux is a
  `SumFlux`, another template key) from the initial state. Built the first
  time inside the scan, the fast-assembly plan probe read the closure over
  the step's traced `nu_cells` (`TracerArrayConversionError` in
  `_program_key`, seen at 2D Q2).
- 2D cylindrical explosion (example above), Taylor Q1, 160^2 cells, nu0 = 0.5:
  stable, 388 flagged cells at t = 0.25 (all on the shock), minimum density
  over the run 0.116 against 0.105 without viscosity (ambient 0.125). Q2 is
  not stable with this viscosity alone: NaN after 3 steps (nu0 = 0.5 or 1.5)
  or 40 steps (CFL 0.3), the high modes give a negative pressure at the
  face points before the viscosity damps them. A positivity limiter
  (Zhang-Shu) would be the missing piece. The sharp disc projected on Q_p
  already has negative densities at quadrature points: the example starts
  from the cell averages.

### Value equality of `ArtificialViscosity`
- It sits in the scheme's `aux_data`, which JAX compares to find a compiled
  executable. With identity comparison every rebuilt instance recompiled the
  whole time loop: measured on the Sod case, 11.7 s per repetition against
  0.27 s with `ValueEquality`.
- It is not a `ScimbaPytree`: plain Python scalars and a callable, only read
  from Python code (like `dt` or `max_iter` on `TimeDiscreteDGscheme`), never
  passed to a `jax.*` transform as an explicit argument.

### Indicators (references)
- `"single_mode"` (default): Persson & Peraire, "Sub-Cell Shock Capturing for
  Discontinuous Galerkin Methods", AIAA 2006-112. `S_e = log10(E_top /
  E_total)`: very negative on a smooth cell (hierarchical coefficients decay
  geometrically with degree), O(1) up to 0 at a discontinuity.
- `"decay_rate"`: Klockner, Warburton & Hesthaven, "Viscous Shock Capturing in
  a Time-Explicit Discontinuous Galerkin Method", Math. Model. Nat. Phenom.
  6(3), 2011 (arXiv:1102.3190). Fits `|q_n| ~ c n^-s` for `n = 1..order` by
  least squares on `log|q_n|` vs `log n` (eq. 4.7-4.8): `s` near 1 is a
  discontinuity, near 2 a `C0` kink, near 3 or more smooth (analogy with
  Fourier decay). Two corrections (Sec. 4.1) fix concrete failure modes of the
  single-mode indicator: an odd-even pattern can make the one mode it looks
  at spuriously near zero, and it is not meaningful below degree ~2
  (Persson-Peraire's threshold `s0 = -4 log10(p)` is exactly this indicator's
  theoretical supremum at `p = 1`, capping it at half strength there whatever
  the other parameters).
  - Skyline pessimization (eq. 4.9): each magnitude replaced by the largest at
    or above it, so a spurious near-zero dip (odd mode next to a large even
    one) does not read as false smoothness.
  - Baseline decay: a tiny fixed `1/n^order`-shaped floor, scaled by the
    cell's norm, added in quadrature so floating-point noise of a smooth cell
    reads as smooth instead of derailing the fit.
  - `"decay_rate"` uses the paper's fixed, order-independent ramp (Sec. 5.1,
    `_DECAY_S0 = 2`, `_DECAY_KAPPA = 1`): there is no `kappa` knob.
  - Needs two non-constant modes to fit a slope: `order >= 2`;
    `cell_viscosities` returns zero at `order == 1` for `"decay_rate"`
    (`"single_mode"` stays defined there, capped at half strength). Zero at
    `order == 0` for both: no higher mode, and a piecewise-constant scheme is
    already maximally diffusive.
- Both use raw coefficient energy instead of a mass-matrix-weighted L2 norm:
  cheap (no quadrature) and exact enough for a flag, since in a Taylor basis
  normalized by `h` mode k scales like `h^k` for a smooth solution, so
  magnitude tracks smoothness. Requires a hierarchical basis ordered low to
  high degree (`local_taylor_basis`, mode k the k-th derivative term, or a
  Legendre-type modal basis); a nodal Lagrange basis needs a modal transform
  first.
- `1 / n**order` is built by repeated division: `order` is static and there is
  no `vmap` there, so it is not the "exponent under vmap" trap of CLAUDE.md.

### Why `"decay_rate"` is not the default
- Shu-Osher test of `examples_jax/dg/time_dependent/1d_transport_equation.py`,
  orders 1-3, `nu0 = 1` (Linf / TV, exact TV ~ 7.98):

  | order | single_mode          | decay_rate                       |
  |-------|----------------------|----------------------------------|
  | 1     | 0.510 / 8.22 (no-op) | 0.510 / 8.22 (no-op, by design)  |
  | 2     | 0.529 / 7.76         | 0.800 / 1.36 (over-smoothed)     |
  | 3     | 0.673 / 3.46         | 0.692 / 3.47 (a wash)            |

- Reason: a least-squares slope needs several points, and at `order = 2`
  there are only 2 non-constant modes. Klockner et al. (Sec. 4.1) say degrees
  "N >~ 5" are needed for "sufficient smoothness information"; the examples
  here run at order <= 3. Kept for problems run at higher order.

### Bug found: the footnote fold of eq. 4.9 is not implemented
- The paper also folds the last mode into the second-to-last one's suffix max
  (footnote to eq. 4.9), to protect that mode from the odd-even artifact when
  no higher mode is left. At `order = 2` (`n_modes = 2`) it forces both points
  to the same value: the fitted slope is always 0, every cell reads as
  maximally rough (`s = 0`). Measured: full-strength viscosity applied
  uniformly (even to a smooth sine), an explicit-Euler Burgers run blew up
  within ~35 steps. At `order = 3` it still collapses 2 of the 3 fit points.
  Invisible in the paper, whose examples use `order = 9` (1 of 9 points
  touched).

### Parameters
- `wave_speed`: e.g. `|f'(u)|` for `u_t + f(u)_x = 0`; sets the physical
  scale `nu ~ h * wave_speed / p`, applied to each cell's mean (mode 0).
  Default 1, fine for constant speed or non-hyperbolic problems; pass
  Burgers' `dburgers_flux` for a problem-consistent scale.
- `nu0`: Persson & Peraire scale the maximum viscosity as `h/N` (in
  `nu_max`). Klockner et al. refit that scale from a heat-kernel argument,
  find `h/N` too narrow to resolve a shock and recommend `3h/N`, a 9x larger
  effective `nu0`. Tried up to `nu0 = 9`: `p <= 2` mildly more diffusive but
  not obviously better, `p = 3` blows up within the run even under RK4 (so
  not a forward-Euler CFL artifact). Not adopted; default stays O(1).
- `kappa` (`"single_mode"` only): neither paper gives a value. `1` (the
  original default) was a guess. Set to `0.5` from a grid search over
  `kappa in [0.25, 2]` on the p=2 Shu-Osher case
  (`examples_jax/dg/solve/time_dependent/1d_transport_equation.py` in the
  original text; the file now lives at
  `examples_jax/dg/time_dependent/1d_transport_equation.py`): L2 error ~25 %
  lower, total variation within 3 % of exact (`1.0` overshoots the exact TV
  by ~10 %); p=1 (structural cap) and p=3 (noisy indicator) essentially
  unaffected.
- `sigma`: `None` gives `(p + 1)(p + 2)`, the standard Laplacian choice at
  degree p.

## limiters.py (2026-11-28)

### Interface
- `AbstractLimiter`: `prepare(variables)` on the host once (returns a copy
  holding arrays), `__call__(dofsl, ctx)` traceable. Static settings compare
  by value (`KeyEquality`), the prepared arrays are pytree children: in the
  `aux_data` they would be constants of the compiled loop (root CLAUDE.md).
- `limiter=` on `TimeDiscreteDGscheme`/`ExplicitTimeDiscreteDGscheme` is a
  field of its own, applied in an override of `_transform` after the user's
  hook at positions `1..s`, and on the initial state through the new
  `_initial_state` hook of the stage loop (called by `solve` after
  `_before_solve`). It is not merged into the `stage_transforms` dict, as the
  accepted spec said: a dict holding one pytree with arrays (the prepared
  limiter) goes to the children as a whole, and a plain function hook beside
  it is then an invalid jit argument (`TypeError ... _Composed`, seen in the
  test). Same behaviour, measured equal to 1e-14 against the hand-written
  `stage_transforms` (`test_dg_limiters.py`).
- Prepared in `_before_solve` (once per scheme, skipped when already
  prepared): the user's limiter object stays unprepared, a scheme on another
  mesh prepares its own copy.

### PositivityLimiter (Zhang-Shu)
- Check points: cell quadrature + face quadrature (`ref_quad.surfacic_points`)
  + the interior Gauss-Lobatto x Gauss points (`N = ceil((p + 3)/2)`), the
  latter being what Zhang-Shu's mean decomposition needs; without them only
  the traces and the volume points are guaranteed. 21 points at 2D Q1, 40 at
  2D Q2.
- Mean from the basis (quadrature weights x basis values), not mode 0: a
  Taylor basis has `x^2` with a nonzero mean (test). The mean is put back on
  the DOFs through the coefficients of `1`, solved per cell from the mass:
  the same code serves Taylor and Lagrange bases.
- Tables equal in every cell (Cartesian + Taylor) or every variable (vector
  basis) are stored once, to 1e-12 of their size; the per-cell solves for
  `1` differ by ~2e-14 between cells (2D Q2), hence not 1e-13.
- `theta == 1` cells are returned bit for bit (`where`), so an admissible
  state is unchanged exactly (test).
- Concave constraint: 30 bisection steps in a `fori_loop` on every point, the
  result masked where the point is admissible, the whole search behind one
  `lax.cond` on "any point bad" (a select of both under vmap). Measured at
  160^2 cells, 2D Q1 (537 600 check points), one call: 2.2 ms without the
  search, 72 ms with 50 steps; the 50-step limiter made the explosion's time
  loop 67 -> 178 s. 30 steps leave `theta` within 1e-9 of the 60-step value;
  60 steps even gave `p = -2e-11` at a point rebuilt next to `rho = eps`
  (round-off amplified by `1/rho`), 30 steps `+5e-12`.
- Regula falsi (Illinois) instead of bisection: tried and dropped. After the
  density step a point sits at `rho = eps`, where the pressure falls like
  `-1/rho`; the chord steps stall (`theta = 1e-9` instead of 0.985 after 8
  steps).
- After scaling, the check-point values are `>= eps` up to the round-off of
  the state rebuilt from the scaled DOFs: measured 9.2e-14 for eps = 1e-13
  (E ~ 3), the test floor is `eps - 1e-14`.
- Inadmissible mean: threshold `min(eps, g(mean))` as in the paper; for
  `g(mean) <= 0` `theta = 0` (the bisection alone converged to ~sqrt(eps):
  `t = 3e-8`, the pressure being quadratic in t near the mean).
- `euler_positivity_limiter(gamma)` lives next to the Euler weak form
  (`EulerPressure` value-equal on gamma); the limiter module knows no physics.

### Closed-form pressure crossing (`QuadraticConstraint`, 2026-11-28)
- Profile of the 2D Riemann example (Q1, SSPRK3, CPU, ms per step inside the
  compiled loop): 17.8 at 48^2 of which 12 in the limiter, 111 at 128^2 of
  which 68. The 30 bisection steps on every check point were the time loop's
  largest item (some cell is below the bound in 63 % of the steps, so the
  `lax.cond` rarely skips the search).
- `rho p / (gamma - 1) = rho E - |m|^2 / 2` is quadratic in the state, so along
  a check point's segment `q(t) = rho(t) (p(t) - eps)` is a quadratic read off
  `p` at `t = 0, 1/2, 1` (two of them already computed). One root in `(0, 1)`
  at a bad point (`q(0) > 0 > q(1)`), taken without cancellation
  (`Q / a`, `q(0) / Q`). `QuadraticConstraint(fn, weight_index)` declares it;
  the module still knows no physics (the Euler limiter declares weight 0).
- The root is stepped back by `1e-10` relative and checked (`g >= eps`); where
  the check fails (no root in `[0, 1]`, a weight not positive, round-off) the
  bisection runs, behind a `lax.cond`, and only those points take its value.
  Without the margin the check fails at about half the points (`g(t*) = eps` up
  to round-off) and the bisection would run every time.
- Measured: theta within 1.0e-10 of a 60-step bisection (the margin; 1D/2D,
  Q1/Q2, random states, test), pressure at the check points after limiting
  >= 1e-10 (eps = 1e-13). Loop 17.8 -> 7.5 ms per step (48^2), 111 -> 55 ms
  (128^2); compiled programs unchanged (105 at 48^2, 149 at 128^2); final state
  of 50 steps at 48^2 equal to 3e-14 (sum of squares).
- A polynomial of higher degree along the segment (MHD: `rho |B|^2` makes it
  cubic) is not covered; such a constraint stays a `ConcaveConstraint`.

### Artificial viscosity breaks the positivity of the means (measured)
- Cylindrical explosion 48^2, Q2, CFL 0.8 (dt at both the hyperbolic and the
  Zhang-Shu bounds): with `ArtificialViscosity(nu0=0.5)` the mean pressure of
  a cell is negative after 6 steps, then NaN (sound speed of the viscosity).
  With `nu0 = 1e-9` the means stay admissible over the run. At CFL 0.4 with
  the viscosity the run finishes but 900 of 2304 cells sit at the bound every
  step, every cell is flagged, and the L1 gap to the radial reference is 0.10
  (0.0075 without viscosity). The SIPG diffusion is not covered by the
  Zhang-Shu argument, and the Q2 viscosity (indicator, sigma = 12) seems to
  feed the oscillation. Not investigated further; the examples run Q2 with
  the limiter and no viscosity.
- One cause found: `ArtificialViscosity` reads the wave speed of mode 0, the
  centre value of a Taylor basis, which at Q2 may have a negative pressure
  while every check point of the limiter is positive: `sqrt` gave a NaN
  viscosity in the first steps of the 2D Riemann problem. `euler_wave_speed_bound`
  now clips `c^2` at 0 (unchanged on admissible states). The means still
  leave the admissible set afterwards (step 7, Riemann Q2 48^2).

### 2D Riemann problem, Q2 at the transmissive sides (measured, open)
- Lax-Liu configuration 3, limiter on, no viscosity: Q1 runs. Q2 grows a
  density blob where a shock meets a transmissive side (x = 1, y ~ 0.4; y = 1,
  x ~ 0.3; normal velocity about 0): the mean density of the boundary cell
  climbs 3 -> 20 between steps 475 and 578 (48^2, CFL 0.8), then NaN. Same at
  96^2; at CFL 0.4 the run ends with two blobs of density ~12. With Dirichlet
  sides (initial states) it ends. The ghost state equal to the trace makes
  the boundary flux the physical one, with no dissipation; at Q2 the trace
  oscillations near the shock foot then pump mass in. A TVB/minmod limiter (or
  a ghost from the cell mean) would be the next thing to try.

### Profile of the 2D Euler examples (2026-11-28)
- The time loop is one compiled `lax.scan` over all the steps (no Python
  loop, no host sync per step: `dt` is fixed before the loop). Set-up is
  < 0.4 s; compilation 2-5 s (105-150 programs, Riemann 48^2-128^2); the rest
  is the loop. Measured inside the loop (ms per SSPRK3 step, Riemann Q1, no
  viscosity, CPU): 48^2 17.8 (limiter 12, residual 3 x 1.9), 128^2 111
  (limiter 68, volume rows ~25, interior faces ~15, mass solve < 1, the
  example's observer < 1). XLA trace (`jax.profiler`, ops grouped by shape):
  the bisection of the pressure constraint, then the reverse-mode point
  program of the volume engine, then the general face path (a `jacfwd` over
  the `2 nb` test coefficients, basis re-evaluated at the face points every
  stage).
- Steps: Riemann dt = min(CFL h / (dim (2p + 1) S), Zhang-Shu) is the
  hyperbolic CFL at Q1 (3.5e-4 against 6.5e-4 at 128^2); with viscosity the
  parabolic bound of the SIPG term decides (2.2e-4). Explosion Q1 + viscosity:
  parabolic (5.2e-4 against 8.3e-4 hyperbolic), 480 steps instead of 300.
- Changes: closed-form pressure crossing (limiters, above), forward-mode
  `N_s` in the volume engine (galerkin/fem notes). Riemann 128^2 (no
  viscosity): 111 -> 35 ms per step, time loop ~96 -> 35 s. Explosion 160^2:
  Q1 + viscosity 68.7 -> 54.7 s, + limiter 73.4 -> 59.2 s, Q2 + limiter
  172 -> 68.7 s (time loop, compile included). With viscosity the step is
  dominated by the interior faces (HLLC + SIPG of a 4-component system in
  the general path, ~70 % of the traced op time at 160^2).

### 2D Riemann problem, Q1 with viscosity and limiter (2026-11-28)
- Without viscosity, Q1 + limiter leaves streaks behind the shocks in the
  upper-right quadrant (the ringing of the unlimited scheme, near the
  transmissive sides x = 1 and y = 1); with 30 black contour lines they showed
  as combs in the flat state. `ArtificialViscosity(nu0 = 0.5, kappa = 0.5)`
  with the limiter removes them at 128^2 (as on the explosion at Q1) and keeps
  the state admissible (min rho 0.087, p 4e-12 at the check points). The
  parabolic bound of the viscosity sets dt: 1383 steps instead of 864, and a
  step costs about 2.5x (the SIPG face term of a vector system goes through
  the general face path): time loop 110 s against 35 s without viscosity.
  The example now uses it by default at Q1 (none at Q2) and plots 30 filled
  levels (contourf) instead of lines. What remains: faint lines along the
  initial discontinuities (x = 0.5, y = 0.5, start-up errors of the projected
  data) and a few streaks near the triple point.

## interface_flux.py

### One function for block-structured DG
- An interior face of one mesh and an interface between two patches ask the
  same question (the two traces, the normal, the length scale), so the flux
  object, the weak form and the assembly are unchanged; only the two sides
  come from two meshes, two schemes and two DOF blocks.
- Written against `InterfaceTrace` rather than a mesh: the conforming pairing
  and the non-conforming localisation produce the same trace, so this term
  will not notice when the second one arrives.
- It duplicates `_assembly_local_interior_flux_face_pure` instead of
  generalising it: that function reads its geometry from
  `scheme.variables.mesh` at four places and its two cell indices from one
  face index; threading a second mesh through would change a signature every
  DG path depends on, for a case that also needs its own scatter.
  `test_interface_flux` pins the two equal to 1e-14 on a face interior to one
  mesh and an interface to the other.
- `flux=None` takes the left scheme's flux, which a DG patch carries. A CG-FEM
  patch has none; passing SIPG there is what Nitsche is (same term on a space
  continuous on either side).
- `trace.normals` point out of the left patch, the orientation an interior
  face gives its left cell.
- `dofsl_is_gathered=True`: differentiating with respect to the two cells'
  coefficients gives the face its `(k_l + k_r)^2` block
  (`BlockStructuredScheme._face_group_blocks_and_rows`). The returned rows are added to
  the cell's block by a DG patch, scattered through the connectivity by a CG
  one.

### Mixed order
- The two sides may carry different numbers of shape functions: the test slots
  are two separate blocks of the same `jacfwd`, so their widths are added.
  What mixed orders really need is the grouping key, in the container.

### Face length scale
- As on an interior face (`_face_length`, the mean of the inverse heights). The two patches may
  be refined differently, so this is where an interface between two
  finenesses is decided; using the single-mesh rule is what lets the two be
  compared.

### Unit-cell evaluation is mandatory (trap)
- An interface lies exactly on each patch's reference boundary, where
  `_QuadMapping.inverse` has its clamp active. JAX differentiates the clamp's
  `min` at a tie by averaging both branches, so a basis evaluated through the
  inverse has its gradient exactly halved there, with the right value.
  Measured: 2.0 at x = 0.4999999, 1.0 at x = 0.5. `trace.x_hat_*` are exact
  and computed without any inverse. A basis without `local_basis_by_logical`
  is refused: a fallback would run and return a plausible wrong answer.

### One `jacfwd` over both test slots
- As on the interior-face path: the flux is linear in the test function, so
  its rows are that derivative; one pass instead of `nb_basis`.

### Row width read off the flux (2026-10-12)
- The rows used to be sliced at `scheme.out_dim`, the basis's output size. For
  a vector element that is the field's dimension while the flux returns one
  row per side (one coefficient per shape function), so the slice took both
  sides' rows. The width is now half the flux output, the same number as
  before for every nodal space: identical graph, 2D Nitsche disk (Q2, 16 cells
  per patch, 5 445 DOFs) first solve 1.17-1.25 s before, 1.08-1.18 s after,
  re-solves 0.040-0.048 s against 0.040-0.041 s.
