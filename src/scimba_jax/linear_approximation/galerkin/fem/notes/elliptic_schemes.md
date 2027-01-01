# galerkin/fem: Elliptic FE, saddle, mono-space, block, container, time schemes, HB

Themed part of the design notes of this folder (index: `../NOTES.md`). Sections are verbatim, in chronological order.

## The scheme (`elliptic_fe_scheme.py`)

### Spaces
- One mesh for every space; each space has its own basis (order, family,
  `out_dim`) and is read in the current cell through its own connectivity.
  Spaces on different meshes, read by point evaluation, were supported until
  2026-09-11 and removed (`check_same_refinement`).
- How coefficients meet shape functions, where boundary DOFs sit and what a
  Dirichlet datum writes are the variables' answers (`local_expansion_*`,
  `boundary_dofs`, `dirichlet_values`), never the scheme's. A nodal Lagrange
  space and a signed RT/Nedelec one sit side by side
  (`test_multi_space_vector_element.py`: Maxwell, Nedelec + Q1).
- Two widths per space: the DOF width (`dofsl.shape[1]`, `out_dims`, the
  columns of a residual row) and the field dimension (`trial_basis.out_dim`).
  They differ for a vector element (RT: one signed coefficient per face for a
  two-component field).
- A one-space model sees its function, not a list of one (`_one_or_all`):
  every single-space weak form runs unchanged.
- Boundary keys name the space (`"1/east"`). Registration order used to decide
  the space, so a condition moved silently when the dict was reordered.
- A flux condition (Neumann, Robin) on space `s` goes to the one equation
  that lives on `s`; checked at construction.

### Dirichlet by lifting
- Replacing a row by the identity kills the boundary row but leaves the
  boundary column `A_ib`: CG no longer applies, invisibly when `g = 0`.
  Substituting the data into the constrained DOFs makes the interior residual
  independent of them, so `jacrev` gives a zero column: symmetric by
  construction. Newton stays exact in one step (the `A_ib g` term is in the
  residual). See the CLAUDE.md trap "Dirichlet FEM: par relèvement".
- With several spaces, an equation on `s` may read `t`, so `t`'s constrained
  DOFs must hold their data before `s`'s rows are assembled.
- The constrained rows `u_i - g(x_i)` are applied last: at a corner shared
  with a natural side, Dirichlet wins.
- `boundary_scale` blends (`s * data + (1 - s) * dofs`) instead of an `if`:
  it is data, so a patch whose side is an interface keeps the same traced
  signature as one whose side is a boundary. A Python branch would split a
  multi-patch domain into several batching groups. Looked up by name
  (`BoundaryScale`), never by position.
- `_dirichlet_slopes` replays the lifting's sequence of `set` without the data
  term, so it cannot drift from it.
- Constrained node indices are static (integer topology), their positions
  dynamic (float data, different on every patch). Positions in the `aux_data`
  were HLO constants and put each patch in its own treedef: five batching
  groups instead of two on the O-grid disk.
- Nodes are computed at construction: under `jit` the mapping that gives
  their positions is traced. `check_strong_constraint` also runs there, so a
  space that cannot impose a datum fails before any assembly.

### Linearisation
- `"blocks"` (default) vs `"jvp"`: same solution to machine precision.
  Measurements in `project_tensor_galerkin` memory: solve x4-11 Cartesian,
  x20-23 unstructured.
- `element_matrices_and_residual`: the residual differentiated with respect
  to each cell's gathered coefficients (map/reduce split of TensorGalerkin,
  Wen et al., arXiv:2602.05052), not a hand-written `B^T D B`. The residual is
  the primal of the same `vjp`: one trace of the weak form for both.
  `_GatheredSpace` is what makes the block `(k, k)` instead of `(k, n_dof)`.
- Contents, so that the blocks are exactly the Jacobian of
  `_assembly_scheme_pure`: volume terms; flux-condition face terms added into
  the block of the cell behind the face, scaled by `boundary_scale` (Robin's
  `alpha u v` is in the Jacobian); the lifting as an affine map on the local
  coefficients (columns of a constrained node carry `1 - s`). Constrained rows
  and nonlocal terms (they couple cells that share nothing) are applied by
  `_block_apply`.
- Chunking of the general path changes only peak memory: at 641 601 Q2 DOFs,
  4 039 MB as one `vmap`, 113 MB with `chunk=512`.
- `BLOCK_COLUMNS = 4608` (the old 512 cells of a scalar Q2): a cell costs one
  pullback per local DOF, so the batch scales with `cells * nb_basis * width`.
  128x128 Q2 scalar: 30-32 ms at 512-1024 cells per batch vs 43 at 128;
  current-hole stage (1 680 cells, 36-wide blocks): 49-56 ms at 96-240 vs 80
  at 512.
- The fast engine reads off the point program's jaxpr which (equation, space)
  pairs are zero (Stokes pressure-pressure is never computed). Taylor-Hood
  32^2: volume assembly x4-5, Navier-Stokes cavity solve x1.1 (cold) to x1.5.
- `_block_apply`: gather, cell products, scatter-add. XLA has no SpMV; a
  scalar scatter of `E k^2` entries measured no faster than the matrix-free
  JVP, `einsum` + scatter of `E k` is x6.
- `cell_products` (2026-10-12): with several components per node the einsum
  `eiajb,ejb->eia` has two contracted and two free axes per cell, and XLA:CPU
  lowers that `dot_general` far from the bandwidth bound: 25.6 ms for the 3D
  vector Q2 velocity block at 16^3 (215 MB, i.e. 8 GB/s) where
  `(blocks.reshape(E, n, m) * x.reshape(E, 1, m)).sum(-1)` takes 2.2 ms
  (one pass over the blocks, 100 GB/s); 4.2 -> 0.56 ms for a 2D vector Q2
  at 128^2. One component per node (`eij,ej->ei` in effect) the einsum is
  as fast or faster (2D Q1 0.18 vs 0.26 ms), so it is kept there; torch keeps
  the einsum (an eager broadcast product would materialise the blocks).
  `optimization_barrier` on the reduction: without it XLA fused the
  velocity and pressure terms of a Stokes row (and the scatter) into one
  loop, 9.2 ms instead of 3.4. Same values up to summation order (2e-14).
  Effect on the 3D Stokes MINRES (16^3, 52 iterations): V-cycle 136 -> 17 ms,
  system product 27 -> 3.5 ms, solve 10.1 -> 1.3 s. DG and the
  block-structured container still use the einsum (`elliptic_dg_scheme.py`,
  `block_structured_scheme.py`): same remedy, not applied there yet.
- `_dirichlet_blend` is a masked blend, not `out.at[nodes].set`: gmres
  through `custom_linear_solve` transposes the operator, and a scatter-set
  with repeated indices is not transposable. Same value.
- `_linearize_scheme` hands an operator that carries its blocks, so a block
  preconditioner built at the same point reads them instead of tracing the
  weak form again (`BlockSchurPreconditioner.build`).
- Row-major blocks (2026-10-24): torch keeps the strides the assembly leaves
  (a vector field's blocks come out permuted, `(64, 4, 32, 1, 16)` for a
  two-component Q1), and the reshape of `cell_products` copied the whole
  block array at every Krylov product. `_linearize_scheme` makes them
  `xp.ascontiguousarray` once (a no-op on JAX, whose arrays are row-major):
  Helmholtz ORAS at k = 80, eager torch, 2121 -> 1877 ms. `cell_products`
  takes `math.prod` of the row shape: dynamo turned `int(np.prod(...))` into
  a data-dependent size inside a compiled Krylov loop.
- `stored_blocks`/`stored_residual` are `dynamic()`: children even when
  `None`, so the treedef does not depend on whether a time-stepper pinned
  them. With both, an affine time step assembles nothing.
- `pin_affine_operator` (2026-10-12) sets both for an affine elliptic problem
  (Stokes): the caller says the Jacobian does not depend on the state, the
  scheme does not guess. One stored set then serves the solve (no assembly in
  its trace), the block preconditioner's couplings (`stored_blocks` is read
  first) and `MultigridInverse.frozen_component`'s velocity cycle, whose
  finest level holds the same array (`is`, checked in
  `test_block_schur_spaces.py`). Before, the 3D Stokes run held two copies
  of the 215 MB velocity block and assembled a third inside the solve.
- Dense Jacobian (`_jacobian_scheme`, what `NewtonSolver`'s LU reads): the
  element matrices scattered through `coo_from_blocks` (`_dense_from_blocks`).
  Before, each local term was `jacrev`-ed with respect to the full flat
  vector (`_local_jacobian`, kept as the fallback and as the tests' oracle),
  one pullback per local DOF carrying `n_dof` entries. Measured on a 3D Q2
  learned basis (729 DOFs, traced under jit): equal to 5.6e-17, 10 Jacobians
  in `vmap` 472 -> 75 ms. Fallback when a subclass assembles its own residual
  (`ScatteredFEscheme`) or the pattern is traced. Before that, the global
  `jax.jacobian` retraced the whole graph once per DOF in forward mode.

### Sparse export
- `coo_from_blocks`: duplicates are summed by the reader; the pattern is
  `numpy` (the smoothers group entries into diagonals and dense sub-blocks in
  Python). Blends compose at a node held by two sides: entries keep
  `prod(1 - s)`, the diagonal gets `1 - prod(1 - s)` once.
- `_blend_coo_values` is one `jit` for what was 4-6 eager ops per Dirichlet
  side and per level: 28 to 55 op-by-op compilations in a four-level setup.
- `csr_pattern` is recomputed from the connectivity, never stored (a function
  of the mesh alone).
- `sparse_jacobian` is for an external direct solver (scipy `splu`). As a
  scalar SpMV it is no faster than matrix-free. It calls the jitted setup
  assembly: eager `element_matrices` compiled 124 operations, 2 s, for a 2D
  export.

### Other
- `STORAGE_NEEDS = "volumes"`: CG-FEM/Nitsche has no interior face flux.
  Storing faces cost +8 % to +29 % total time on the 100 000-DOF benchmark,
  where it saves 9-12 % for DG. The request is a union, so spaces on one mesh
  do not starve each other.
- The face `h` is `stop_gradient`-ed: with a learned mapping, differentiating
  a penalty through it lets the optimiser lower the loss by shrinking cells.
- A form reading `pre_computed` (Grad-Shafranov's axis flux) is traced at
  preparation too, hence `_preparation_context` (now `FastAssembly`'s
  default, so DG has it; the hook itself is in `galerkin.py`, see
  `../NOTES.md`).
- A differentiated `pre_computation` couples every cell to the DOFs it reads:
  no element matrix holds it, so blocks are refused and the dense Jacobian
  goes through the global `jacrev`.
- A nonlocal condition is a Python loop over a tuple fixed at construction,
  empty otherwise: a model without one traces as before.

## elliptic_saddle_scheme.py

### Why a class for saddle-point systems
- The assembly is the parent's, unchanged: a saddle-point problem is a
  multi-space problem, and writing `-(p, div v) - (div u, q)` is like writing
  any other coupled form. What differs is solving it. The class exists so
  that the default solver cannot be the wrong one by omission.
- A constrained system has no equation for its multiplier. Stokes is
  `[[A, B^T], [B, 0]]`: symmetric with a zero pressure block, so eigenvalues
  of both signs. Conjugate gradient assumes they are all positive; on such a
  system it breaks down, and it can return an iterate that looks converged.
  Setting `cg_solver="lax"` explicitly is allowed (caller's business) but is
  CG on an indefinite system.

### MINRES by default
- MINRES is the short recurrence for a symmetric indefinite system, with a
  residual that never grows. It needs the system to be symmetric, which is
  why `StokesWeakForm` writes the continuity equation `-(div u, q) = 0`.
- With the other sign, the previous default BiCGStab took 580 and 1 336
  iterations at 659 and 2 467 DOFs; MINRES takes 271, 686 and 1 365 at 659,
  2 467 and 9 539 DOFs (Q2/Q1, tolerance 1e-8). BiCGStab on the symmetric
  form does not converge in 20 000 iterations beyond 659 DOFs.

### Preconditioning
- Unpreconditioned, the iteration count still grows with the mesh (the
  velocity block conditions like h^-2). Remedy: a block preconditioner whose
  Schur complement is approximated by the pressure mass matrix
  (`solvers.schur.BlockSchurPreconditioner` over the spaces, one V-cycle on
  the velocity, Jacobi-Chebyshev on the mass). Measured 32 MINRES iterations
  (block-diagonal) or 18 FGMRES (block-triangular) from 659 to 37 507 DOFs,
  flat. Example: `solve_stokes_block_preconditioners_2d.py`.

### Stability is the pair's job
- The class does not make an unstable pair stable. The spaces must satisfy
  an inf-sup (LBB) condition (Taylor-Hood: velocity one degree above
  pressure on the same mesh). A pair that does not still assembles and
  solves, and returns a pressure full of modes the velocity cannot control;
  this is why the accompanying tests check the pressure as well as the
  velocity.

### 3D saddle points on hexahedra (2026-10-12)
- No code changed: the multi-space assembly, the saddle class and the block
  preconditioner are dimension-free. Measured (`test_multi_space_3d.py`,
  relative discrete L2 at three points per cell and direction):

  | problem | spaces | errors at 2 / 4 / 8 cells | rates |
  |---|---|---|---|
  | Stokes | Q2 / Q1 | u 0.198, 0.0287, 0.00368; p 0.200, 0.0588, 0.0084 | u 2.79, 2.96; p 1.77, 2.81 |
  | mixed Poisson | RT_0 x DQ_0 | sigma 0.59, 0.30, 0.15; u 0.67, 0.36, 0.18 | 0.97 / 0.89, 1.00 / 0.98 |
  | mixed Poisson | RT_1 x DQ_1 | sigma 0.097, 0.024, 0.0059; u 0.117, 0.029, 0.0073 | 2.03 / 2.00, 2.01 / 2.00 |
  | Maxwell + multiplier | N_0 x Q1 | E 0.265, 0.083, 0.032 | 1.68, 1.35 (from above to 1) |
  | Maxwell + multiplier | N_1 x Q2 | E 0.033, 0.0048 | 2.75 |

  Solves: 1-2.3 s each (dense LU for the mixed and Maxwell systems, MINRES for
  Stokes), compilation dominated. The multiplier vanishes up to quadrature
  (max |p_h| 1e-4, 1.7e-6, 2.6e-8 for N_0 at 2, 4, 8 cells).
- ⚠ The Stokes pressure needs a manufactured solution whose pressure is not
  dwarfed by the viscous term. With `u = curl(g, g, g)`, `g = (sin sin sin)^2`,
  `|Delta u|` is about 40 `|grad p|`, the pressure error is the velocity's H1
  error over that small pressure, and it came out 0.20, 0.40, 0.034 at 2, 4,
  8 cells (non-monotone) for a perfectly stable pair: the inf-sup constant
  was measured flat (`beta^2` = 0.095, 0.113, 0.112 at 2, 4, 6 cells) and a
  dense solve gave the same pressure. A polynomial `g` (degree 6 per
  direction) gives the rates above.
- Block preconditioner (MINRES block-diagonal, FGMRES block-triangular; one
  V-cycle of the Q2 vector Laplacian down to 2^3, Chebyshev on the Q1 mass):
  MINRES 46 / 49 / 52 and FGMRES 24 / 25 / 26 at 4^3 / 8^3 / 16^3 (107 000
  DOFs at 16^3); unpreconditioned MINRES 73 / 554 at 4^3 / 8^3 on the
  manufactured problem.
- Memory of the 16^3 MINRES solve (112 724 DOFs; phases timed separately,
  RSS sampled every 10 ms, `jax.live_arrays` and `tracemalloc` per phase):
  peak 11.8 GB, of which 7.4 GB transient in the finest smoother's setup, and
  2.3 GB of numpy kept by the fast engine's caches. Neither was a dense object
  nor a Jacobian over all DOFs: the element matrices (215 MB per Q2 vector
  scheme) are what they must be.
  - The transient: `coloured_jacobi` reads the diagonal off the blocks, then
    warms the colour cache (a relinearisation inside a jit probes with it).
    That colouring took every pair of DOFs of two face-adjacent cells, 75 M
    pairs on top of the 27 M of the cells, built as int64 lists and
    symmetrised: 7 GB and 6 s for a Q2 vector space whose Jacobian couples only
    DOFs sharing a cell. CG-FEM now declares it (`JACOBIAN_COUPLES_FACES =
    False`, phi-FEM's ghost penalty `True`, anything undeclared `True`) and is
    coloured on "share a cell", built as the pattern of `C^T C` (C the
    cell-DOF incidence). Only the coloured Jacobi's colouring changed: a valid
    colouring probes the same diagonal bit for bit; Gauss-Seidel and Schwarz
    keep their colourings (`coupling_edges` untouched), so no 2D iteration
    count moves.
  - The kept memory: see "Table cache" below (679 MB of jet tables plus a
    226 MB slice per prepared set of spaces, three of them here).
  - Measured after both, same run: peak 11.8 -> 5.3 GB; phases scheme 0.2,
    hierarchy 2.2 -> 2.3, MG 7.9 -> 1.5, velocity block inverse 3.4, mass
    0.7, first solve 9.7 -> 9.9 s (compilation dominated); 52 iterations
    both. Total 24 -> 18 s. What is left of the RSS (4.5 GB
    after the solve) is 0.7 GB of JAX arrays (two copies of the velocity
    element matrices: the multigrid's level and the saddle scheme's own
    linearisation), 0.5 GB of numpy (the COO pattern of the velocity blocks,
    the reference maps) and XLA's compiled code and buffer pool.
  - 2D effect (A/B in separate processes, Q2 vector Laplacian 128^2, 132 098
    DOFs, four levels, Jacobi MG + PCG): MG setup 1.86 -> 1.08 s, RSS 2.53 ->
    1.64 GB, 6 iterations both; 3D 16^3 alone: 7.67 -> 1.59 s, 4.03 -> 3.50 GB.
- Second pass, same run (2026-10-12). The "first solve 9.7 s, compilation
  dominated" above was wrong: a warm solve took 8.7-10 s too, i.e. 170 ms per
  MINRES iteration, 136 ms of it in the velocity V-cycle, whose finest product
  was the einsum `eiajb,ejb->eia` at 25 ms (see `cell_products` above). macOS
  RSS also counts freed pages the allocator keeps (a pressure relief call
  drops 1.45 -> 0.80 GB after an assembly), so the physical footprint is
  given too; both are peaks sampled every 5 ms. Five changes: cell products;
  one table component and keyed by mesh (fast_assembly.py); the inverse
  diagonal read off the blocks, not the 27 M-entry triplets
  (transfer/NOTES.md); `pin_affine_operator` + `frozen_component` reading it
  (one velocity block for scheme, solve and cycle). 52 iterations always,
  solutions equal to 1e-15. Phases in s (alternating A/B, one machine shared
  with other runs):

  | 16^3, 112 724 DOFs | hierarchy | MG | velocity inverse | first / warm solve | peak RSS / footprint |
  |---|---|---|---|---|---|
  | before | 2.67 | 1.82 | 3.72 | 10.5 / 10.1 | 5.31 / 1.64 GB |
  | after | 2.38 | 1.01 | 2.85 | 2.6 / 1.27 | 3.73 / 1.10 GB |
  | after, pinned (2.5 s) | 1.79 | 1.07 | 0.27 | 2.0 / 1.2-1.7 | 2.93 / 0.80 GB |

  Pinned with the template multigrid dropped (the examples build it inside a
  function): live JAX arrays 0.72 -> 0.51 GB, one 215 MB velocity block. The
  test keeps its template `mg`, whose finest level holds a second copy.
  At 8^3: warm solve 1.1 -> 0.17 s, footprint 0.43 -> 0.37 GB (0.32 pinned).
  At 24^3 (368 572 DOFs, pinned, template dropped): 54 iterations, warm solve
  3.3 s, setup 11 s, peak footprint 3.6 GB (RSS 7.3 GB); the peak is the
  Galerkin projection of the 726 MB velocity block (`P^T A P` per fine cell
  then scattered), in the template hierarchy and again in the frozen cycle.
  2D Stokes (same script, MINRES block-diagonal): 128^2 warm solve 1.25 ->
  0.36-0.47 s, velocity inverse 2.0 -> 1.6 s, peak RSS 2.30 -> 1.56 GB,
  footprint 0.69 -> 0.70 GB; 64^2 0.33 -> 0.12 s.
- Left: the prolongation of the Galerkin projector is stored per fine cell
  and per component, `(n_cells, o, k_f, k_c)`, 72 MB at 16^3 and 242 MB at
  24^3, for 8 distinct child slots and identical components
  (`transfer/tensor.py`, `galerkin/projection.py`); a float32 cycle
  (`MG(precision="float32")`) cuts the warm solve 1.26 -> 0.97 s at 16^3 but
  keeps its own float32 copy of the velocity block, and the solution moves
  by 1.9e-6 (within the 1e-8 residual tolerance), so it stays an option.
- These are Cartesian cells. On curved cells the
  mixed Poisson pair needs the `L^2` space mapped with `1 / det J` (see the
  basis NOTES, "The 3-D complex"); with `DQ_k` composed with the cell map the
  commuting property, hence the rate of `u`, is not guaranteed. That space is
  now `local_l2_piola_basis` (2026-10-12, an option); on a smooth curved map
  both converge alike (basis NOTES).

## elliptic_fe_scheme_mono_space.py

### Linearisation measurements (one-space scheme)
- `"blocks"` vs `"jvp"` on a complete Laplacian solve (`LinearKrylov`, CG to
  1e-8, CPU, warm, 40 000 DOFs): x4 (Q1) and x11 (Q2) on a Cartesian square,
  x20 (Q1) and x23 (Q2) on an unstructured curved disk. Nonlinear, the blocks
  are reassembled once per Newton step and the gain holds: x8.7 (Q1) and
  x10.4 (Q2) on `-div((1 + 2 u^2) grad u) = 10`.
- Memory: `"jvp"` materialises the quadrature of the whole mesh at each
  product. At 641 601 Q2 DOFs, 2 481 MB of temporaries matrix-free against
  about 1 MB for the CG on the blocks, plus 104 MB of stored blocks.

### Fast assembly vs general path
- `assembly="auto"` computes volume terms by products `B^T N` and `B^T D B`
  against tables of the basis, the weak form read point by point
  (`fast_assembly`), and falls back to the general cell-by-cell path where
  that does not apply, with no action needed. Same solution either way.
  Measured `"auto"` vs `"general"`: fresh 2D Laplace solve x1.5-1.7 (setup
  included), volume assembly x3-x40, reduced MHD current hole x1.33.
  `None` means the class default (`"general"` for a subclass that replaces
  the whole assembly).

### boundary_scale on one space
- The constructor accepts a list/tuple in the model's construction-time
  order, packed into a `BoundaryScale` keyed by boundary name. A 0 releases a
  side (its Dirichlet nodes stay free, its Neumann or Robin face term drops)
  without changing the traced signature, so the patches of a block-structured
  domain carry one model even though not all touch the physical boundary.

### Hooks and block products
- The engine reads `local_variables`, `local_test_basis`, `local_test_field`
  through the `*_for_equation` hooks so that a subclass overriding them is
  honoured (phi-FEM multiplies both slots by its level set).
- `dofsl_is_gathered`: differentiating with respect to the cell's k gathered
  values is what yields an element matrix.
- `_block_apply` is exposed so that a container of patches can `vmap` it over
  stacked patches with their stacked blocks. `_raw_block_apply` is the block
  product of a model with no constrained rows; `_block_apply` completes it
  with the rows' blend.
- `block_row_apply`: a component-wise relaxation visiting component `row`
  needs `(J x)[:, row]` alone, and only the columns where `x` is nonzero.
  Slicing the element matrices before the `einsum` and gathering only the
  requested columns is the same arithmetic minus what is thrown away. The
  multi-space method of the same name reads one equation.

### Galerkin coarsening (`galerkin_projector`, `galerkin_level_scheme`)
- Element by element: the fine matrix of cell `c` is sandwiched by the local
  prolongation of `c` and summed into its parent's.
- Nodal space: standard Galerkin on the stiffness. Fine Dirichlet rows are
  not projected; `_block_apply` re-imposes them on the coarse level from the
  coarse scheme's own boundary nodes. A coarse interior basis function
  vanishes on the boundary, so the free block of `P^T A_h P` is untouched and
  the result is the rediscretised operator (nested spaces, exact
  integration). Measured: same cycle rates to 1 %.
- Vector element (RT, Nedelec, `dof_layout` declared): the whole fine
  operator is projected, blended rows included, `P^T (M K_h + (I - M)) P`,
  and the coarse level must not re-impose anything (`galerkin_level_scheme`
  returns a copy with zero boundary scales; a second imposition would put the
  identity rows back). Measured on H(div) RT_0, 8x8 -> 4x4, Hiptmair V(2,2):
  the full projection contracts at 0.320, the same matrix with its
  constrained rows put back to identity amplifies at 2.687. A coarse boundary
  face's basis function reaches the fine interior faces next to it (`P = 0.25`
  there), so an identity row makes the coarse correction on that DOF sixteen
  times too large.
- In the fine blend, `s` is the scale of the DOF's Dirichlet side (0 on a
  free DOF), so the fine rows are `(1 - s) K + s I`.
- `multiplicity` (the cells sharing each DOF, counted on the scheme's own
  connectivity by default) is an argument because a C0 block container
  counts it over all its patches (conforming_block_fe_scheme.py below).

### as_mono_space
- Used by machinery that reads a scheme through the one-array API (a
  multi-patch container, a time-stepper) when handed an `EllipticFEscheme`
  on one space. No field is added or rebuilt.

## block_structured_fe_scheme.py

### Nitsche is the interior-penalty flux
- Same bilinear form `-{A grad u}.n [v] - [u] {A grad v}.n + sigma/h [u][v]`:
  SIPG between DG cells, Nitsche between CG patches. The class hands
  `SIPGFlux` to the shared container and supplies a scatter through the
  patch `connectivity`.
- The flux is required: a CG patch carries none, and the penalty constant is
  the method's one free parameter with no safe default.
- Continuous inside, discontinuous across: a different space from a
  conforming mesh over the same domain, so there is no sharp test (unlike
  DG), only convergence. That asymmetry is in the plan.

### Dirichlet rows re-imposed last (`_finalise`)
- A node where an interface meets the physical boundary belongs to both; the
  interface term would otherwise be added on top of a constrained row and
  destroy the constraint. Measured on the disk (all four radial interfaces end
  on the circle): with the re-imposition removed the L2 error stops
  converging and stalls near 1e-2. `_assembly_scheme_pure` sets the rows
  before the interface faces are added; setting them again with the same
  value cannot disagree with it.
- It must go through `boundary_scale` like every other Dirichlet site (the
  sixth such place, the only one outside `elliptic_fe_scheme`). Unmasked, the
  centre patch had its interface nodes pinned to the datum and stopped talking
  to its neighbours: L2 error stuck at 4.0e-01 whatever the refinement, CG at
  its iteration cap.
- `boundary_scale` is looked up by name because `pde.boundary_conditions` is
  a pytree child reordered by key at every jit boundary.
- The coupling reads the lifted state (`_interface_dofs`): on a node shared by
  an interface and a Dirichlet side, the neighbour must see the datum instead
  of the solver's iterate.

### Constrained DOFs declared (`_constrained_nodes`, 2026-10-12)
- The patches impose their Dirichlet rows strongly (`_finalise`), so the
  container does constrain DOFs, contrary to what this file said of it below
  ("the Nitsche container constrains no DOF"). Undeclared, `Level.constrained`
  was `None` and the multigrid left those rows in its residuals. On a Galerkin
  hierarchy the coarse operators are then not symmetric (the affine glue is
  re-applied per level, not projected): measured 0.4-0.6 % asymmetry on the
  2D two-patch square, 1-2 % on the 3D two-patch box, the finest level exact.
  Restricted to the free DOFs it is symmetric, which is what the cycle sees
  once the constrained rows are zeroed.
- Measured with MG(V(2,2), damped Jacobi 2/3) + CG to 1e-8, Galerkin coarse
  levels. 2D O-grid disk Q2 at 8 cells per patch: 39 -> 34 iterations; with
  mixed refinement 31 -> 28. 3D two-patch box, cubic cells, Q1, 3 levels:
  300 (cap, residual 4e-3) -> 29 at 16 cells per patch; 2x2x2 box: 86 -> 20
  at 4 cells per patch, 300 -> 45 at 8.
- The nodes are numbered in the container's layout (`start_p + i`, the
  concatenation of the patches), with the same filter as the C0 container's
  (Dirichlet with a nonzero `boundary_scale`). `out_dim` is declared because
  `Level` expands nodes to flat DOFs by the width, and the container's
  `variables.dofsl` view is flat when the patches are refined differently.

### Scatter
- The connectivity is read off one group member instead of the stacked
  pytree: patches of a group share their treedef, and a structured patch's
  connectivity depends only on its cell counts and order. Indexing the stacked
  copy gives the same numbers through an extra gather.

### Vector elements (RT, Nedelec) glued weakly, 2026-10-12
- Nothing in this class changed for them but a guard: the interface term is
  the interior penalty on the trace the element is conforming in
  (`HdivSIPGFlux` on `[u.n]` with the grad-div consistency term,
  `HcurlSIPGFlux` on `[n x u]` with the curl-curl one, dg NOTES), and every
  site already worked unchanged: the test field carries the patch's own face
  signs (`local_test_expansion_pure` multiplies by them), so the face rows are
  already in the patch's unsigned global numbering and the connectivity
  scatter is right; the gathered side (`_cell_dofs`) is unsigned and
  `local_expansion_from_gathered` applies the sign; `_finalise` and
  `_interface_dofs` read the patch's vector Dirichlet like a nodal one; the
  Galerkin hierarchy builds as is. The one shared change was the row width in
  `interface_flux_rows` (dg NOTES).
- Each patch keeps its interface moments, so a Nedelec edge on the inner line
  of the 2x2x2 box has four copies, glued pairwise through the faces around
  it. Patches may be refined differently: a 2:1 interface is localised as for
  Lagrange (2D: rates 2.77 RT_1, 2.60 N_1; glued jump 2.50 / 2.49).
- Refused: a nodal flux (`SIPGFlux`) on a vector element. It penalises every
  component, which also glues the free trace (another space), and failed deep
  in the scatter on the row width instead of saying so.
- Validated (`test_block_structured_nitsche_vector_elements.py`), exact field
  with a homogeneous trace, `u - grad div u = f` / `curl curl u + u = f`,
  `sigma = 10 (k + 1)^2`, one -> two cells per patch, rates:

  | case | L2 error | gap to the C0 container | glued jump (L2 on interfaces) |
  |---|---|---|---|
  | 2D quarter-turned 2x2, RT_0 / RT_1 | 1.88 / 2.84 | 3.53 / 3.01 | 2.81 / 2.50 |
  | same, N_0 / N_1 | 1.65 / 2.66 | 3.45 / 3.04 | 2.75 / 2.53 |
  | 3D warped rotated 2x2x2, RT_0 / RT_1 | 1.77 / 2.73 | 3.40 / 3.17 | 2.69 / 2.67 |
  | same, N_0 / N_1 | 1.61 / 2.71 | 2.64 / 3.46 | 1.93 / 2.94 |

  The gap to the C0 solution is 13 to 85 times below the error. On the
  unwarped rotated box at two cells per patch the errors match the C0
  container's to 2 % (RT_1 2.23e-3 against 2.27e-3, N_1 3.65e-3 against
  3.65e-3), with 11 to 44 % more DOFs (N_0 the most: 432 against 300).
- Cost, M3 CPU, first solve (compilation included, as the tests run it):
  Nitsche 3.6-4.0 s in 2D and 5.5-7.0 s in 3D, the C0 container 2.4-2.9 s and
  3.5-4.9 s; the extra time is the interface faces' trace and compilation.

## conforming_block_fe_scheme.py

### The extraction operator (`self.extraction`, 2026-10-26, plan step S0)
- The container reads `c_p = E_p g` (`basis/extraction.py`, basis NOTES)
  instead of `patch_to_global` / `patch_signs` / `owner`: `split`,
  `gather_global` (the master gather `R`), the residual,
  `element_matrices_and_residual`, `_block_apply` (`extraction.gather` per
  group, `extraction.scatter_add` back) and the Dirichlet sites (a local
  constrained DOF must be a gather row: `_local_to_global`). Without
  `extraction=` it is `from_block_table` of the table built as before, a
  signed permutation whose gathers and scatters are the former expressions:
  same HLO (compared instruction by instruction), same results bit for bit
  on JAX and torch (basis NOTES for the measurements).
- `patch_to_global`, `patch_signs` and `owner` are now read-only views of
  `E` (a `patch_signs` setter rebuilds it, a test unsigns the gluing that
  way). On an `E` with weighted rows they raise `NotImplementedError`, and
  with them every path that still reads the tables (`coo_from_blocks`, the
  nonlocal boundary operators, `ConformingPatchTransfer`, the smoothers and
  Schwarz that test `hasattr(container, "patch_to_global")`): S6 generalises
  them (done 2026-10-28, see the S6 section below).
- Dirichlet on a weighted row (2026-10-28, S4): a slave of a C^1 gluing can
  sit on the boundary (at a boundary vertex, the tangential derivative of the
  second sector is a multiple of the first's when their angular speeds
  differ; a C^1 B-spline's second boundary coefficient is `2 c_n - c_{n-1}`
  of its neighbour's). Such a row is left out of the Dirichlet sites when
  every global DOF it reads is itself constrained by a gather row of a
  Dirichlet site (`_check_redundant`, at construction, on the concrete
  weights): its value then follows from the masters' data of the same datum.
  A weighted Dirichlet row reading an unconstrained global DOF is still
  refused (decision Q6: the affine lifting `c = E g + L d` waits for a case).
  Corrected 2026-11-04: "its value then follows from the masters' data" is
  exact only if the masters' data reproduce the datum; with spline data they
  do not (section "Dirichlet data collocated in the glued space").
  Same solution to 1e-12 when every shared copy of the O-grid disk, boundary
  ones included, is moved to the weighted block (`test_extraction.py`).
- `E` without weights sits in the aux_data boxed in a `StaticRef` (property
  `extraction`, attribute `_extraction`): as a bare `ScimbaPytree` field it
  was re-examined by value at every flatten (`_is_dynamic_value` walks a
  nested pytree), +15 to 50 us on a 600 us container flatten; boxed it is a
  hashable leaf of the aux_data, flatten time unchanged. With weights it is
  a child (its weights are floats).
- A given `extraction` is checked against the patches' DOF counts; parametric
  Hermite-Bezier patches are refused without one (their vertex DOFs are
  derivatives along each patch's own logical axes).

### Solvers through a weighted `E` (2026-10-28, plan step S6)
- What still refuses a weighted `E`: the views `patch_to_global` /
  `patch_signs` / `owner`, the nonlocal boundary operators and the Hiptmair
  smoother (they read the block tables). Everything else reads `extraction`:
  the transfer (transfer NOTES), the colourings, the cell tables of the
  smoothers and of Schwarz, `constant_mode` (solvers NOTES), and
  `coo_from_blocks` below. `galerkin_level_scheme` and the vector-element
  multiplicity of `galerkin_projector` only apply to signed permutations
  (they asked `patch_signs` first and raised on a weighted `E`).
- `coo_from_blocks` on a weighted `E` (`_weighted_triplets`): each local
  triplet `(r, c, v)` spreads to `(j, k, w_rj v w_ck)` over the entries of
  rows `r` and `c` of `E_p` (`ExtractionOperator.row_table`: column 0 the
  gather, the weighted block in full). The triplets are split statically
  into the four (gather / weighted) x (gather / weighted) classes, so only
  pairs touching an interface row pay `k` or `k^2` entries. The weights
  are read as children: the triplets stay traceable (the diagonal of a
  Galerkin level is read in a jit). Measured the operator to 1.5e-16; a
  scipy direct solve of the export equals the Schwarz-CG solve to 1e-9.
- Concrete triplets, one program per padded size (2026-11-01):
  `_weighted_patch_triplets` does the work of `_summed` and
  `_weighted_triplets` in one compiled kernel whose inputs are padded to
  powers of two (`utils/padded_batch.py`), the padded terms summed into one
  extra slot and cut on the host. Op by op, each patch's triplet counts were
  new shapes for about ten programs: 1300 compilations and 22 s for the two
  levels of the JET flux-aligned multigrid (80 patches), now 1.5 s; the
  triplets are identical (CSR difference 0). Positions of the weights are
  topology (`ExtractionOperator.row_table_parts`). A traced call (weights
  or blocks traced) keeps the path above.
- Dirichlet on scaled rows: a weighted row with ONE entry `w g_j` (a
  derivative DOF read through a factor: the betas of a vertex frame, and the
  tangential derivative of the second sector at a boundary vertex of the
  annulus) carries the datum `d / w` of its global DOF (`_local_to_global`
  returns the factor, `1 / w` gathered from the traced weights at static
  positions: `ExtractionOperator.pattern`, the real entries of the weighted
  block, decided once on the concrete weights). Rows of several entries keep
  the S4 rule (left out when every DOF they read is constrained, refused
  otherwise). The S4 annulus tests are unchanged by it.
- An `E` without masters (vertex frames) gets `with_left_inverse()` at
  construction (basis NOTES): `gather_global` and the transfers read the
  global DOFs back through it, so a solve through the frame `E` of S5 works
  (same discrete solution as the generic `E` of the same space, 1e-12 on 3
  x 3 elements). A triangular frame (`B[p, r]`, `r < p`) puts its order-2
  boundary rows on several entries; at `n >= 2` they read the second frame
  vector, which no single-entry row constrains: refused (Q6) until a case
  needs it.
- Dirichlet data of a parametric HB space on a field map (2026-10-28): the
  jets of `g o F` (`hermite_bezier.dirichlet_values`, the map's jets in
  Python Horner loops) were traced at every `_dirichlet_sites` call, three
  per residual (`_keep`, `_lift_sites`, `_impose_sites`) and again in every
  operator product, linearisation and solve: 0.18 s per call, 152 calls and
  70 % of a frame solve. Now one module-level jit
  (`_jitted_pulled_back_derivatives`) with the map and the datum's owner
  (`Dirichlet`, a pytree) as arguments and the datum's function, the
  derivative orders and the width static: JAX reuses the inner jaxpr in
  every outer trace, so the data are traced once per (datum, map structure,
  shapes). Kept traced rather than computed once per container: a learned
  map or datum still differentiates through them. Measured (JAX, no
  persistent cache, one container solve): frame 2 x 1, CG 12.0 -> 3.6 s,
  dense Jacobian 18.1 -> 5.4 s; 3 x 3, 41.8 -> 11.1 s and 65.7 -> 19.0 s.
  The frame test is back to 2 x 2 elements (an interior vertex); 3 x 3 is
  out of CG's reach there (64 iterations, residual 7e-5, the random frame
  scalings), not of time. Torch keeps the direct call (eager has no trace,
  a compiled site inlines a nested jit); `test_the_dirichlet_data_of_a_
  field_map_are_traced_once` counts the traces.


### Known fields on the global DOFs (`known_space`, `_on_patch`, 2026-11-01)
- The residual and block paths (`_assembly_scheme_pure`,
  `_group_blocks_and_residual`) run each patch under `_on_patch`: its slot
  in the group is one more `vmap` argument, and a known field given on
  `known_space` is read as `E_p g` (the group's gather, then the slot).
  Any weak form reading a global vector works this way, the RK stage form
  being the first user (physical_models NOTES, "Known fields on a
  container's global DOFs"; measurements under time_discrete_fe_scheme.py,
  "A conforming container").

### Vector elements (RT, Nedelec), 2026-10-12
- The table comes from `BlockStructuredVectorDofMap` (basis NOTES): a patch
  reads a shared moment as `sign * global`. Every `patch_to_global` site
  multiplies by the patch's signs on the way in and on the way out: `split`,
  `gather_global` (the owner's sign), the residual and `element_matrices_and_
  residual` (gather, then the scatter-add of the parts), `_block_apply`,
  `coo_from_blocks` (`v sign_r sign_c`) and `_dirichlet_sites` (a patch's
  datum is in its own orientation). The sign is a constant multiplier, so the
  global operator is `sum_p S_p^T K_p S_p`, still symmetric. A nodal space
  keeps `patch_signs = None` and its unsigned gathers (no multiply added).
- Galerkin coarse levels: a vector element's patch projector projects the
  blended boundary rows whole (single mesh: `elliptic_fe_scheme_mono_space`
  below), and a constrained DOF's identity row is split between the cells
  holding it. On the container those cells belong to several patches (a
  Nedelec edge where an interface meets a Dirichlet side), so the split counts
  them over all patches (`_vector_multiplicity`), and the coarse container's
  patches are released (`galerkin_level_scheme`), which also turns the global
  lifting and imposition into no-ops (they read the patches' scales).
- Validated: projections and grad-div / curl-curl solves equal to the single
  box (see `test_block_structured_vector_elements.py`), and Hiptmair cycles at
  the structured rates (solvers NOTES).

### Why a C0 container
- The other half of the multi-patch plan, next to the Nitsche container:
  neighbouring patches name the same DOF on their interface, so the space is
  continuous by construction and there is no penalty constant.
- The C0 gluing already existed through `MacroMesh -> UnstructuredMesh` and
  gives the right space (O-grid disk, two cells per patch, Q2: 32 DOFs shared
  out of 89; this class recovers exactly 32 out of 89). But that route derives
  the geometry from the nodes, replacing each block's mapping by its degree
  `order` interpolation: on the unit disk the area departs from pi by 2.5e-3
  at Q2 with two cells, and for a learned mapping freezing it at the nodes
  removes the parameter. It also loses the block structure and the Cartesian
  fast paths. Here each patch stays a structured `Mesh` with its analytic
  mapping: no Nitsche, fast paths, exact mapping per block.
- The class changes only the vector shape: the weak container does "split per
  patch, assemble, concatenate"; this one does "gather per patch, assemble,
  scatter-add", with the unmodified `_assembly_scheme_pure` per patch and the
  parent's grouping. Summing contributions is the usual FEM sub-assembly: an
  interface DOF receives the integral over the cells of its two (or three)
  patches, the row a single conforming mesh would assemble.
- Refused: a non-conforming interface (raised by
  `BlockStructuredNodalDofMap`); the Nitsche container handles it by locating
  the fine face in the coarse cell.

### Dirichlet imposed globally, twice
- A patch imposes Dirichlet at its own nodes before the sum, so its
  constrained row can then receive the integral of a neighbour for which that
  node is an interface: the constraint is destroyed silently (same trap as the
  Nitsche container's `_finalise`, one layer up).
- Lifting before the gather: every patch touching a constrained node reads
  `g`, including one for which the node is not a boundary. Without it the
  Jacobian column at that DOF survives, the matrix stops being symmetric and
  matrix-free CG is wrong as soon as `g != 0` (what `_lift_dirichlet` avoids
  inside a patch, redone because a patch's boundary differs from the domain's).
- Re-imposition after the scatter-add rewrites the constrained rows over
  anything added to them; the row is `u_i - g_i` on the unlifted unknown.
- Both go through `boundary_scale`: on a patch side that is an interface the
  scale is 0 and the pass is an exact no-op, which keeps one traced signature
  for all patches; the passes are idempotent and patch order does not matter.
- `boundary_scale` is looked up by name: `pde.boundary_conditions` is a
  pytree child reordered by key at every jit boundary.
- `_dirichlet_sites` takes indices and positions from the patch
  (`_boundary_nodes`); the container only adds the local to global integer
  translation.
- `_constrained_nodes` feeds `Level.constrained`; without it a multigrid cycle
  writes a full-size coarse correction into unknowns that must keep their
  value (measured elsewhere as 1.13 against 1.18 inside). (The Nitsche
  container declares its own since 2026-10-12, see above.) It must not use a
  patch's `boundary_dofs("boundary")`, which also returns interface nodes;
  only sides carrying a Dirichlet the patch really owns (nonzero
  `boundary_scale`).

### Construction
- A broken space (no `connectivity`) is refused by property, the same
  criterion as `_space_cell_dofs`. Without the check a DG patch fails on
  `'VariablesDG' object has no attribute 'n_nodes_total'`, which does not say
  what to do.
- `patch_to_global` and `owner` are numpy, hence `aux_data` (wrapped
  automatically): the fusion is combinatorial topology, nothing differentiates
  through it, and it must not move while a mapping is learned.

### Vector layout
- `split` is a gather: the only shape difference with the weak container, so
  `_store_dofs`, the `variables.dofsl` setter and `_initial_dofs` work
  untouched.
- `gather_global` takes one representative per shared DOF (`owner`): all
  patches read it from the same vector, so summing would be wrong and
  averaging would suggest they could differ.
- `solve_linear` reads the result through `gather_global`; concatenating the
  patches would count each shared DOF two or three times.
- Group index tables stack because the patches of a group share treedef and
  shapes.

### Blocks
- `element_matrices`: the global lifting and imposition are affine and free
  of quadrature, so `_block_apply` applies them as the `jvp` of the functions
  the residual uses; each patch's element matrices are the only quadrature.
- `element_matrices_and_residual`: same reason as on `BlockStructuredScheme`
  (a hierarchy level holding its residual hands its linearisation to the
  solve, which then traces and assembles nothing).
- `galerkin_projector`: a C0 prolongation is cell-local per patch, so each
  patch's element matrices coarsen as on a single mesh; the coarse container
  applies its own lifting and imposition.
- `coo_from_blocks`: each patch's triplets (already holding its Dirichlet
  blend) mapped through `patch_to_global`, columns scaled by the global
  lifting slope, rows by the global imposition factor, plus the identity
  weight, both read off `_lift_global` / `_impose_global` by `jvp`.

## time_discrete_fe_scheme.py

### A stage is one synthetic weak form
- Every RK stage is itself a stationary CG-FEM problem
  `mass(u, v) + a_ii dt a(u, v) = (known data)`, solved by handing a
  synthesized `AbstractWeakForm` (`_RKStageWeakForm`) to the unmodified
  `EllipticFEschemeMonoSpace` / `Galerkin.solve` Newton machinery. No new
  assembly, Jacobian or JVP code: mesh, basis, Dirichlet lifting and Newton
  solve are those of `elliptic_fe_scheme`. Only this composition is
  FEM-specific (see `galerkin/NOTES.md`, time_discrete_galerkin_scheme.py, for
  why DG differs).
- `_RKStageWeakForm` is an ordinary `AbstractWeakForm` (a scheme only calls
  `bilinear_form`/`linear_form`): the stage machinery lives in
  `TimeDiscreteFEscheme`, the form only composes `mass` with the user's `a`/`l`.
  The stage equation is
  `mass(U_i, v) + a_ii dt a(U_i, v) = mass(u_n, v) + a_ii dt l(v, t_i) - dt sum_j w_j (a(U_j, v) - l(v, t_j))`,
  the sum over already-known stages (`U_0 = u_n` included). Each known `U_j`
  is a concrete solved array, so it enters as a known field, never something
  Newton differentiates. `_known_field` goes through
  `AbstractWeakForm.known_field` (the assembly's cell context read with
  `local_expansion_pure` instead of a point search), shared with every form
  that reads a field it does not solve for.

### Several spaces: `TimeDiscreteFEschemeMultiSpace`
- The stages are solved by the multi-space `EllipticFEscheme` (one basis per
  variable, e.g. Q2 velocity / Q1 height); nothing of the time loop is rewritten.
  `TimeDiscreteFEscheme` reads its space through six hooks (`_STAGE_FORM`,
  `_stage_spaces`, `_make_elliptic`, `_attach_spaces`, `_scheme_dofs`, `_lift`), and
  the static calls go through `type(scheme)` instead of a named class; the
  subclass overrides the hooks. The time loop's state is the flat vector of all
  spaces' DOFs (`_FESpaces`), the layout of `EllipticFEscheme._concat_dofs`.
- Validated by splitting one space in two: Williamson 2 with h and u on two Q2
  spaces gives the one-space result to 6 digits (C12, 2 days, l2 7.595110e-5 vs
  7.595134e-5).
- Not yet: mass lumping, `linear_operator` (each raises).

### Incompressible flow in time: Dirichlet per side, reaction, dt a leaf (2026-11-24)
- `dirichlet` / `dirichlet_factory` take `{side: datum}` (the keys of a model's
  boundary conditions), in the shared `_stage_model`: one space, several spaces
  (`"0/inlet"`) and the container read it alike. A plain datum still means the
  whole boundary. Nothing else was missing for Dirichlet data on several spaces:
  the template, the lift and the stage solve already read the model's conditions.
- `reaction(u, rate, t)` is the stage form with `dt = a_ii = 1` around `u - rate`
  (`M (u - (u - rate)) + A(u) - l`): no new form. The rate is the last stage's
  (`StepRecord.rate`), so the free rows are the stage equations themselves (zero to
  the solver tolerance) and the constrained rows the force that holds them. The
  noise of a stage solve enters as `residual / dt`: with a fixed `||F|| <= 1e-8` the
  C_L of the cylinder moved by 5e-4 at dt = 1/480, hence a tolerance proportional
  to dt in the example.
- `dt` is an array leaf of the Galerkin time schemes, of `_RKStageWeakForm` and of
  `GalerkinStage` (it was a Python float, hence a compile-time constant of the
  loop): another time step on the same scheme compiles nothing. The tableau's
  coefficients stay static.
- `level_form()`: a stage form holds `u_n` and the known stages on the FINE space.
  Handed to a rediscretised coarse level (`with_model_of`), it would read them in
  the coarse cells of the same index, without an error. The coarse level gets the
  operator alone: the sources cancel in a FAS coarse problem, and a linear cycle
  never reads them.
- The known data of an implicit stage (`u_n`, the known stages) is assembled once, as
  `EllipticFEscheme.load` (subtracted before the Dirichlet rows), and the stage scheme
  keeps its operator only (`SEPARATE_LOAD`; not on a container): a residual costs 2.4 ms
  instead of 3.3 to 3.9 on the cylinder.
- `stage_probe` (a stage scheme without known stage) and `stage_coefficients`
  (`a_ii dt` and fields of the spatial form, read off the stage being solved) are
  what a hierarchy and a Schur complement need from outside.
- Orders on a manufactured Navier-Stokes solution in the Q2/Q1 space (velocity /
  pressure, moving Dirichlet data, dt 1/16 to 1/128): implicit Euler 1.0 / 1.0,
  Pareschi-Russo 2.0 / 0.9, Alexander 2.95 / 0.9, Crank-Nicolson 2.0 / 2.0, TR-BDF2
  2.0 / 2.0.

### A conforming container: `TimeDiscreteFEschemeContainer` (2026-11-01)
- Same pattern as several spaces: the stages are solved by a
  `ConformingBlockStructuredFEscheme` (C^0 gluing or any extraction, C^1
  splines included); the time loop is unchanged. Three hooks were added to
  `TimeDiscreteFEscheme` for it: `_stage_model` (the stage's model: one
  space puts the datum on `"boundary"`, a container on the Dirichlet sides
  its patches' shared model names, `boundary_scale` choosing per patch),
  `_solve_scheme` (the container's `solve` is an instance method that
  stores; the loop calls `solve_pure`) and the existing `_elliptic_scheme` /
  `_make_template`.
- The state (`_ContainerState`) is the global vector plus the stage
  container as a pytree child, so the patches' geometry is an argument of
  the compiled loop (a `StaticRef` would bake it into the HLO). That
  container holds no model (`shared_pde = None`); each stage copies it and
  sets its own, so a learned coefficient is held once (the gradient test
  counts one active real).
- Known stages are read through `container.known_space` (physical_models
  NOTES, "Known fields on a container's global DOFs").
- The template is prepared on an IMPLICIT stage when the tableau has one.
  The single-space loop prepares it on the mass-only stage; on a container
  the patches take stable plans whose kept pattern of `D` is probed from the
  form (`prepare_stable_groups`), and a mass-only probe would keep the mass
  entries only.
- The Dirichlet plan of the container (`_DirichletPlan`) is built once on
  the template, from the stage model's conditions; every stage's model has
  the same names and structure, so `_lift` and the stage solve use it.
- `initialize` is one container solve of `(U, v) = (u0, v)` with the
  Dirichlet data: the constrained projection the single-space loop reaches
  in two solves.
- Measured (Q2 Lagrange, two patches against the one `2n x n` mesh, CPU, two
  threads, SDIRK2 stage form with two known stages):
  | n | DOFs | stage residual, single / container | spatial form alone | 10 steps |
  |---|------|------|------|------|
  | 16 | 2145 | 0.44 / 0.86 ms | 0.25 / 0.72 ms | 11.1 / 21.1 ms |
  | 32 | 8385 | 0.82 / 1.97 ms | 0.45 / 1.50 ms | 49.9 / 91.4 ms |
  Reading the known stages adds 0.19 / 0.37 ms on one mesh and 0.14 / 0.47
  ms on the container: the per-group gather costs what one mesh's read
  does. The container's factor of about 2 is the container's own (its
  spatial residual alone is 2.9x / 3.4x the single mesh's), not the known
  fields.
- Not yet: mass lumping, `linear_operator`, `jacobian_steps > 1`, natural
  boundary conditions, a learned geometry (the template's geometry is
  concrete). The weakly glued `BlockStructuredScheme` sets no patch context.

### `_mass_form`: one entry per component
- `ParamFieldFunction` alone has `.dot`; a plain vector basis
  (`basis_type="vec"`) does not. The mass form is built like any coupled-system
  weak form (e.g. the two-scalar test in `test_solve_laplacian_fem.py`):
  componentwise product, one entry per component. A `bilinear_form` /
  `linear_form` must return something shaped like `v` (a `ParamVecFunction` of
  size `out_dim`), because assembly recovers one residual row per component by
  differentiating that value with respect to the test coefficient
  (`EllipticFEschemeMonoSpace._assembly_local_volume_cell_pure`). Summing to a
  scalar collapses that gradient to one shared value and silently cross-wires
  every component's mass into every other's row.
- `mass_weights`: a `0` makes that component's equation algebraic (no
  `du/dt`), which is how a constraint such as `J = Delta psi` in a
  stream-function/vorticity (reduced MHD) system enters a stage: the stage
  solves `a_ii dt a(U, v)_k = ...` with no `(U - u_n, v)_k`. A DAE has no
  explicit stage, so a zero weight is refused on any solved stage with
  `a_ii == 0` (the skipped first stage of Crank-Nicolson is not solved).

### A weak form's own mass (`mass_form`, 2026-10-23)
- In curvilinear coordinates the pairing of `d_t u` with `v` carries the
  volume weight: `int R u v dR dZ dphi` on a torus in `(R, Z, phi)` (the
  section x Fourier modes of scimba-plasma-dev). A constant `mass_weights`
  cannot say that, so the spatial form may define `mass_form(u, v)`
  (`AbstractWeakForm.mass_form`, None by default) and `_RKStageWeakForm._mass`
  uses it, read through the stage accessor like the form's other terms
  (`_inner`), for the stage operator, the right-hand side and the stored
  mass blocks alike: every mass of the time loop goes through `_mass`.
- Measured: torus heat equation at `R0 = 3`, 1.5e-3 with `R u v` against
  1.1e-1 with the L2 mass; 1D `2 d_t u - u_xx = 0`, 6e-3 (test).
- Refused with `mass_lumping` (the lumped diagonal is the L2 one). The DG
  time scheme inverts the local L2 mass and does not read it yet.

### Mass lumping
- `_lumped_mass_diagonal`: `M_lumped[i] = sum_j integral(phi_i phi_j)`, the row
  sum of the never assembled global mass, computed cell by cell like
  `VariablesFE._classical_projector_pure` builds its local mass but scattering
  only the row sum. Basis values are identical across output components
  (`local_lagrange_basis`'s `jnp.repeat`), so one scalar per node, broadcast
  against `dofsl`'s `out_dim`, is enough. Geometry and basis only: computed
  once per scheme and cached (`_before_solve`), like the boundary geometry of
  `_elliptic_scheme`.
- `_solve_lumped_explicit_stage`: with `a_ii == 0` the stage bilinear form is
  the mass, Newton's one exact step is `dofsl = M^-1 rhs` (normally a
  Newton-Krylov CG), and the lump turns it into one division per DOF: no
  Newton, no CG, no matrix. `linear_form` never reads the trial slot (it only
  sums known fields), so zeros are as good as any `dofsl` for its assembly.
  Dirichlet rows are set through the same `_lift_dirichlet` as the scheme's
  residual.
- `mass_lumping` applies to every stage with `a_ii == 0` (explicit tableau or
  explicit first stage of a DIRK). Implicit stages are unaffected: their
  bilinear form is `mass + a_ii dt a`, no diagonal system to exploit. Off by
  default: lumping trades the consistent mass for a diagonal one, a modelling
  choice that changes dispersion and accuracy.

### `stage_scheme`: a public probe of the stage operator
- Anyone acting on the stage operator from outside (building a preconditioner,
  probing its diagonal, estimating its spectrum, handing it to a custom
  `LinearKrylov`) needs it as an object. Before this function the only way was
  to reach into the private `_RKStageWeakForm` and redo what `_solve_stage`
  does; four examples in the repository had copied the same twenty lines.
- It returns a probe: no stage is advanced, no state is read. That is why
  `u_n_dofsl = 0` and `known = []` are legitimate placeholders: they feed only
  the linear form, and a preconditioner is built from the bilinear one. For an
  SDIRK tableau (one fixed `a_ii`) at fixed `dt` the operator is the same for
  the whole integration and one probe is exact; with a diagonal that varies
  across stages, build one per distinct `a_ii`. `a_ii = 0` gives pure
  `mass(u, v)`, the operator an explicit stage inverts.

### Stored operators (`linearization="blocks"`)
- In `"blocks"`, the element matrices are assembled once per Newton step of
  each implicit stage, and stored for the whole simulation where the stage
  operator cannot change: the mass of an explicit stage always (nonlinear or
  not, `t`-dependent or not; the blocks depend on the bilinear form only), and
  `M + a_ii dt A` of an implicit stage when `linear_operator` is declared and
  the weak form is autonomous (one per distinct `a_ii`). A stage with stored
  blocks assembles its residual only: one quadrature pass, then the Krylov
  loop on the stored operator.
- `linear_operator` is a declaration and is never checked: on a nonlinear problem it
  stores a Jacobian taken at the initial state and every implicit stage
  silently solves the wrong linear system.
- Linear autonomous case (`_pin_affine_stage`): the stage residual is affine,
  `F(U) = F(0) + J U` with `J = M + a_ii dt A`, and `F(0)` is products of the
  stored `M` and `A` with known vectors, so the stage solve assembles nothing.
  `M`, `A` and `b` are stored raw (no Dirichlet), the stage applies its own:
  its lifting (offset and slope per node, read off `_lift_dirichlet`) scales
  `J`'s columns and shifts `F(0)`; the constrained rows are blended by name as
  `_assembly_scheme_pure` blends them.
- Sign of the known stages in `F(0)` (fixed 2026-11-01). The stage form is
  `M U_i + a_ii dt A U_i = M u_n + a_ii dt b - dt sum_j w_j (A U_j - b)`, so
  `F = lhs - rhs` carries `+ dt sum_j w_j (A U_j - b)`. `_pin_affine_stage`
  subtracted it: every declared linear operator with a stage that has known
  stages (SDIRK2 from stage 2, every RK4 stage but the first) solved an
  anti-diffusion step, on any space. It stayed unseen because no test compared
  `linear_operator=True` with the assembled residual, and because a
  section x Fourier space defaulted to `linearization="jvp"` until c16b28f2a
  (2026-10-26), which ignores the declaration (the example's documented
  `rho(centre) = 1.40` was the jvp path). With `"blocks"` everywhere the
  declaration became live on those spaces and the JET example gave
  `rho(centre) = 3.9e6` at `T = 1`, `int R rho` still conserved (the wrong
  term is a consistent conservative flux). Tests:
  `test_a_declared_linear_operator_gives_the_same_trajectory` (1D, three
  tableaux) and its tensor twin in `test_fourier_toroidal_fem.py`. A direct
  (LU) stage solve assembles its own matrix and never reads the stored
  operator, so such a test needs an iterative solver (`LinearKrylov`).
- `M + a dt A` is composed once per distinct `a_ii` in `_before_solve` (an
  axpy on the blocks): a `(n_cells, k, o, k, o)` temporary rebuilt inside the
  time loop's body cost 40 ms per step at 14 641 DOFs, more than the solve it
  feeds.
- `_mass_blocks`, `_linear_store`, `_pinned_stage_blocks` are `dynamic()`: a
  field that is `None` at construction and holds arrays later would otherwise
  change class between two flattens, and the treedef with it. Measured as a
  retrace of the whole time loop on the second solve (522 ms) and 5x slower
  steps inside the scan. `_mass_blocks` stays `None` until filled (an empty `{}`
  would break it) for the same reason: an empty container is classified static, a filled one
  dynamic. As a pytree child it travels through the scan as data.

### Template stage scheme (`_elliptic_scheme`, `_bnd_geometry_cache`)
- `EllipticFEschemeMonoSpace.__init__` converts boundary DOF indices and
  positions to concrete numpy arrays: fine eagerly (`_before_solve` warms the
  cache once, before any trace), fatal the first time it runs inside
  `jax.lax.scan`'s trace (forcing a `Tracer` to numpy). That geometry depends
  only on the mesh and the Dirichlet boundary names, identical at every stage
  and step, so it is derived once; every later stage is a copy of the first
  scheme with its own model and variables set by name, no `__init__`.
- The template is boxed out of the pytree (`StaticRef`): its boundary geometry
  was made eagerly and must survive a round trip; rebuilt inside a trace it
  could not be made at all.

- ⚠ **Prepared on an implicit stage (2026-11-06).** The fast-assembly plan
  is read off the form the template is prepared on, and copied to every
  stage. The template used to be the first stage asked for, the mass-only
  `a_ii = 0` one that `__init__` builds: on the 2-level structured mesh of
  the toroidal reduced MHD (scimba-plasma-dev, merging rope) the stage blocks
  then differed from the JVP by 4e-2 to 0.93 relative per row (the rows with
  no mass lost their whole spatial operator), Newton-Krylov gave NaN, and the
  initial projection too. A one-level mesh (no fast plan) was exact, which
  hid it. `_template_stage_pde` builds the template from the first implicit
  stage, as the container's `_make_template` already did; mass-only stages
  (an explicit stage, the initial projection) read a superset plan. Measured
  after: blocks equal the JVP and finite differences to 1e-11 at `a_ii = 0`
  and `0.5`.

### Constructor
- `stage_transforms` is a named parameter: swallowed by `**newton_kwargs` it
  would be forwarded to the Newton solver, which ignores what it does not
  know, so the transforms would never run and nothing would say so.
- `**newton_kwargs` (`max_iter`, `tol`, `matrix_free`, ...) go to every
  implicit stage; lumped explicit stages need no Newton solve and ignore them.

### Constrained initial projection (`initialize`)
- The space the scheme advances in has `u_h = g(t0)` on the Dirichlet DOFs,
  so the projection is the constrained one: boundary DOFs take the datum,
  interior ones solve `M_II u_I = b_I - M_IB g_B`. It is one mass-only stage
  `(U, v) = (u_n, v)` lifted onto `g(t0)`, from the unconstrained projection
  `u_n` (`M u_n = b`). All mass weights are one there: an algebraic component
  is projected like the others, the projection is not a time step.
- The unconstrained projection alone is wrong, beyond being less accurate:
  its boundary DOFs are `O(h^3)` off the datum, the first stage lifts them
  onto it while its right-hand side `(u_n, v)` still reads them, and that
  one-off jolt costs a first-order term `C h^3 dt`. Measured: RK4 on the 1D
  heat equation converged at order 1.00 (successive differences 2.93e-8,
  1.46e-8, 7.32e-9), Heun drifted towards 2 (benchmark
  `heat_time_convergence`).

- The projection pairs with the L2 product (`l2_pairing=True`) even when
  the spatial form has its own `mass_form`: the projection of `u0` is a
  property of the space, and a `mass_form` may be degenerate (zero rows on
  the constraints of a DAE, the toroidal reduced MHD's), which made it
  singular. It is solved without the stage preconditioner (a block Schur
  sweep built for the stage operator is wrong for a mass).

### Lifting a predicted initial guess (`_solve_stage`)
- The starting iterate is lifted onto the Dirichlet data before the stage
  solve. `dofsl_n` already satisfies it (it came out of a lifted solve), so
  this is a no-op by default; a predicted guess (`stage_initial_guess`) does
  not, and the cost is out of proportion to its size. Measured with a trained
  U-Net predicting `u^{n+1}` on the 2D heat problem: 1.1 % of its norm on the
  constrained DOFs took the Krylov count from 38 to 58 over four steps,
  against 42 once lifted. Boundary rows are constraints; a residual living on
  them is badly scaled against the interior.
- It belongs in the scheme rather than in the user's hook: the Dirichlet DOFs
  are known exactly (nothing for a network to predict), and the obvious
  hand-written fix (zeroing the boundary DOFs) is right only for `g = 0`,
  whereas `_lift_dirichlet` substitutes the prescribed value.
- With pinned blocks, the stage assembles its residual only (see
  `EllipticFEschemeMonoSpace._linearize_scheme`) and the preconditioner reads
  the same blocks instead of its own.

### Kept iteration matrix (`jacobian_steps`, `jacobian_tol`, `jacobian_newton`)
- `jacobian_steps`: time steps between two looks at the stage operator, the
  kept iteration matrix of an implicit ODE/DAE code. `1` (default) is exactly
  `AbstractTimeDiscreteLinearSolver.solve`, one `lax.scan` assembling at every
  step. Above 1 the loop is cut into scans of `jacobian_steps` steps, each
  preceded by one eager assembly whose blocks the chunk reuses. All chunks
  share one compiled program (the scan is cached on its length) and the
  pinned blocks travel as pytree data, so a refresh costs an assembly and
  nothing else. Nothing can happen between two looks, so this bounds how stale
  the operator gets; `jacobian_tol` only decides what to do at a look.
- The residual is assembled at every step regardless: Newton converges to the
  same root with the same stopping criterion; what ages is its direction. An
  operator too old costs Newton iterations and, if the budget runs out,
  accuracy. Measured on the current hole (Q2, 27 364 DOFs, chunks of 25):
  111 to 33 ms per step, the same 2-3 BiCGSTAB iterations, energies identical
  to nine digits; the stage Jacobian moves by 3e-5 in norm over 100 steps
  there. On a problem whose Jacobian moves fast it costs Newton iterations
  instead, which is what `jacobian_newton` answers.
- `_refresh_stage_jacobian` assembles one operator per distinct non-zero
  implicit `a_ii` (a single one for an SDIRK), eagerly, outside any trace:
  the work `jacobian_steps` pays once instead of at every step.
- `jacobian_tol` (`_jacobian_drift`): the honest measure of a kept matrix's
  distance to the true one would cost an assembly, the thing being avoided.
  One JVP does not: `jax.jvp` of the residual gives the true operator's action
  without assembling (5.7 ms against 52 ms for the assembly on the current
  hole), and the kept blocks answer by a block product (1.3 ms). The relative
  gap on one fixed pseudo-random direction is returned. With
  `jacobian_tol > 0` a slow phase keeps one operator and pays one product per
  chunk, a fast one reassembles at every chunk, without the user guessing the
  rate.
- One direction is a lower bound on the matrix gap, measured at about half of
  it (1.7e-5 against 3.6e-5 at 25 steps, 3.5e-5 against 9.9e-5 at 400). It
  follows the drift faithfully, which is what a threshold needs, but the
  threshold is not a bound on `||J - J_kept||`.
- `_stage_jvp` takes the scheme as a pytree argument of its `jit`: a closure
  recompiled at every call, measured 1.5 s instead of 5.7 ms.
- `jacobian_newton` (`_solve_stage_with_refresh`): the modified-Newton
  safeguard of implicit ODE/DAE codes. The matrix is kept while it works; when
  the stage is still above tolerance after `jacobian_newton` iterations, it
  continues from where it stopped with the operator assembled at that point.
  The residual was exact throughout, so this changes the path, never the
  root. The second round is a `lax.cond`: traced (part of the compiled step)
  but executed only when the first round came up short.
- A `solver` object owns its iteration settings (`solve` refuses both at
  once), so the shortened first round is a capped copy of it
  (`dataclasses.replace`).
- One progress bar for the whole chunked call, on the host, advancing by
  chunk: `jax_tqdm`'s lives inside the scan and would print a fresh
  "Running for 10 iterations" bar per chunk.

### Reverse mode through the time loop, a learned coefficient (2026-10-23)
Written for `fem/solve/time_dependent/1d_heat_inverse_variable_coefficient.py`
(a diffusivity `softplus(MLP(x))` in the spatial weak form, L-BFGS on a misfit
over the history, the scheme itself the optimised pytree): the first `grad`
through `solve` with a field in the weak form. What stood in the way:
- `VariablesFE.boundary_dof_positions` turns `mapped_points` into numpy. Under
  an outer `jit` the jitted mapping returns a tracer even for a constant mesh;
  it now runs under `scimba.ensure_compile_time_eval()` (the same move as the
  fast-assembly plan).
- `_RKStageWeakForm` called the spatial form without the field accessor the
  `_eval_*` wrappers inject on the stage form only, so `get_fields()` looked
  the approximation space up on the scheme (`no attribute 'k'`). `_inner`
  hands the spatial and known forms the composed accessor
  (`outer -> stage -> spatial_weak_form_i` / `known_spatial_forms[j]`).
- The template stage scheme (`_bnd_geometry_cache`, a `StaticRef`: shared by
  every unflattened copy of the time scheme) was built lazily, at the first
  solve, from the real stage pde. Built inside a trace it (a) kept tracers
  (the learned `k`, `boundary_scale = ones(...)`), handed to the next trace
  (`UnexpectedTracerError` from `make_boundary_scale`), and (b) could not
  prepare its fast plan (traced spaces), so the stage schemes copied from it
  entered the stage solve's `custom_vjp` unprepared and came out of the
  backward prepared, another treedef (`Custom VJP bwd rule must produce an
  output with the same container`). Now `_make_template` builds it from the
  stage pde with its traced leaves replaced by numpy stand-ins (`stand_in`,
  the copies set their own `pde`), under `ensure_compile_time_eval`, prepares
  it at once (`prepared_now`), and `__init__` builds it while everything is
  concrete. The DG time schemes use the same rule for their spatial schemes
  through the common `TimeDiscreteGalerkinScheme._from_template`; a scheme
  constructed inside a trace with traced spaces would still meet (b).
- A learned geometry (2026-10-23, `test_grad_through_a_learned_geometry`):
  the FEM gradient is right as it stands (mass blocks reassembled at each
  `solve`, the fast plan off through `_learned()`), with one limitation: the
  Dirichlet node positions are a numpy table of the starting geometry
  (`boundary_dof_positions`), so a non-zero datum on a moving boundary would
  be read at the old nodes. Not fixed; the test uses `g = 0`.
- Measured on the example: 400 L-BFGS steps in 9.5 s with the fast assembly,
  14.6 s with `assembly="general"` (the earlier workaround); the gradient
  through the 100 implicit steps equals a central finite difference to eight
  digits (`tests/test_jax/linear_approximation/test_time_discrete_inverse.py`).

## Hermite-Bezier spaces in the FE schemes (2026-10-26)

- Nothing new in the assembly: an HB space is a `VariablesFE` with
  `HermiteBezierDofMap`, read through the usual `iv,qiv->qv` contract, so the
  general path, the fast engine (`assembly="auto"`) and the block
  linearisation take it as they are. The only scheme-side change is the
  Dirichlet datum, which the DOF map writes (`dirichlet_values(..., indices=)`,
  variables NOTES): the lifting stays the scheme's.
- `ConformingBlockStructuredFEscheme._nodal_table` builds the C^n table
  (`BlockStructuredHermiteDofMap`: the Q1 vertex gluing of
  `BlockStructuredNodalDofMap`, each vertex with its `(n+1)^dim` derivative
  DOFs) when the patches' bases declare `hermite_order`; the container is
  otherwise unchanged (gather, assemble, scatter-add, global lifting).
- `tensor_assembly.applies_to_space` also accepts the `UnitSquareTensorized`
  that `tensor_mesh` gives two Gauss factors of the same order: it IS the
  product rule, points in the same order (`_same_tensor_rule`). Without it an
  HB (or any) tensor space of two Gauss factors never reached the
  factorised rows. Checked through the HB tensor space: same discrete
  solution as the plain 3D space.
- Measured (3D Laplacian, CPU, JAX, one JVP of the residual, warm):
  tricubic n = 1 on 16^3 cells (39 304 DOFs): fast engine 1.28 ms, factorised
  tensor rows 2.15 ms; quintic n = 2 on 8^3 (19 683 DOFs): 1.73 ms against
  3.45 ms, but the fast engine's preparation took 3.3 s and 4.0 GB of
  resident memory (its reference products, `n_q x nb^2 x k^2`) against 0.6 s
  and 0.46 GB for the factorised path. The stored-block product at 39 304
  tricubic DOFs is 3.5 ms (4096 blocks of 64 x 64). So: the factorised path
  wins on memory and setup from quintic up and on the matrix-free product
  at tricubic against stored blocks, and loses about 2x per JVP against the
  fast engine at these sizes. What limits it: `tensor_assembly` has two
  factors (a 3D space is a dense 2D section times a 1D factor, `phi_a` is
  `(n_qa, nb_a)` dense), and the weak form is evaluated point by point
  (`_point_flux` under `vmap`) where the fast engine contracts precomputed
  reference products as GEMMs. A three-factor product and a pointwise form
  read as a constant tensor are the next steps (done for the plain space,
  next section).

## Multi-space container (`conforming_multi_space_scheme.py`, 2026-11-18)

Plan: `notes/multi_space_container_plan.md` (design (b), phases P0-P5).
- One `ConformingBlockStructuredFEscheme` per space, built on views of the
  patches (`as_space_view`, `elliptic_fe_scheme_mono_space.py`): attribute
  selection (variables, boundary nodes and positions of the space, the whole
  `BoundaryScale`, a model with the Dirichlet conditions on that space only,
  keys unchanged; `space_model` caches it per concrete model so the views of
  one model share it and group). A view carries no fast-assembly plan
  (`_skip_preparation`), so the views add no leaf. `SpaceView._resolve_key`
  accepts `"<s>/<side>"` for its own space only.
- The space containers are held whole in a `StaticRef` (topology by value:
  tables, Dirichlet plans, groups); their float children (weighted
  extraction, pseudo-inverses of collocated Dirichlet data) are copied into
  the multi-space container's own children (`space_extractions`,
  `space_projection_matrices`) and re-attached by `space(s)`, with the views of
  the container's (possibly traced) patches and the space model of its
  (possibly traced) shared model. Nothing in a trace reads a float of the
  templates.
- They take the container's groups (`groups=` of `BlockStructuredScheme`):
  views of one parent group have one structure, but views of two parent
  groups may merge, and the gathers of the residual are per parent group.
- Residual, blocks and products: per space `_dirichlet_data` on the stacked
  views, `_lift_global` / `_keep`, `gather_groups`; one `vmap` per group of
  the multi-space patch (`EllipticFEscheme._assembly_scheme_pure`,
  `element_matrices_and_residual`, `_block_apply` / `block_row_apply`) on the
  concatenated local DOFs, the patch reading its Dirichlet data back from them
  (`_lifted_patch`); per space `scatter_add_groups` and `_impose_global`.
  Blocks `(flat, groups[g][eq][t])`. No sum factorisation on multi-space
  patches, no triplets (`coo_from_blocks` refuses), no pre-computation, no
  known fields on a global space.
- Measured on two patches: build 12 programs (Lagrange Q2/Q1), 23 (spline
  pair) at 4 and 8 cells per patch, 0 on an identical rebuild; residual one
  program, warm 1.3 / 1.5 ms (351 / 1275 DOFs, Lagrange), 0.8 / 2.1 ms
  (446 / 1450, splines); build + solve at a new size 10 programs (guard:
  `test_the_compile_count_of_a_solve_does_not_grow_with_the_cells`).
  Unpreconditioned MINRES 460 / 1113 iterations at 4 / 8 cells per patch.
- The spline pair is checked against an exact polynomial; it has no
  single-box comparison (the glued space is C0 across the interface, the
  single patch C^1 there).

### Face terms on a multi-space container: H(div) x L2 Stokes (2026-11-18)
Plan: `notes/multi_space_container_plan.md`, "H(div) x L2 Stokes".
- `flux=` (per space, `flux.for_space(s)`, `None` for none): the interface
  rows of a space with a flux are added to its patches' local parts before
  the global scatter, with the weak containers' own pieces
  (`BlockStructuredScheme._face_group_rows` on the views of that space, the
  lifted gathered DOFs as coupling, `BlockStructuredFEscheme._scatter`): one
  traced call per face group, nothing per patch. `BlockStructuredScheme`
  builds the traces and face groups when a flux is given, not only for a
  weak gluing.
- The face terms are in the residual and its JVP, not in the element
  blocks: a container with a flux is linearised by its JVP whatever the
  patches' `linearization` (the blocks route dropped the faces: MINRES
  "converged" to a solution off by 4 %). `_block_apply` and the
  `ContainerSpaceLayout` diagonal blocks read the patches only.
- Used by `saddle_container(..., kinds=("hdiv", "l2"))`: the normal trace of
  the velocity glued by `E_hdiv`, its tangential trace by
  `TangentialSIPGFlux`, the boundary tangential trace by `TangentialNitsche`
  (`"0/boundary <side>"`). Tests: `test_divergence_conforming_stokes.py`.
- Measured (two boxes, p = 2, 3 / 6 cells per patch, 108 / 315 DOFs, fresh
  process): build 1.65 / 1.00 s, residual cold 7.7 / 7.8 s (one program,
  XLA 3.2 s), warm 1.5 / 1.8 ms; a new size compiles 8 programs (geometry 2,
  space tables 1, interface sides 3, a conversion and the residual), an
  identical rebuild 0 (0.03 s). O-grid (5 patches, 2 groups) at 2 cells per
  patch: residual cold 5.4 s. Most of the cold residual is the boundary
  Nitsche form: the FEM boundary-face path evaluates the bases at physical
  points (`local_variables_for_equation` without `x_hat`), through the
  inverse of the patch map (4.5 of 6.3 s of trace on the O-grid). Not
  changed here: every FEM boundary weak form on a mapped patch pays it.

## Interface flux in the element blocks: face blocks and triplets (2026-11-18)

- A conforming container takes `flux=` (`ConformingBlockStructuredFEscheme`,
  and per space `ConformingMultiSpaceFEscheme`): its blocks are then
  `(flat, blocks_per_group, face_blocks)` (multi-space: `face_blocks` per
  space, `()` for a space without a flux). The face blocks are the DG
  container's (`_face_group_blocks_and_rows`, `vjp` of the face rows in the
  two cells' lifted local DOFs), so the residual, the JVP, `_block_apply` and
  `coo_from_blocks` read one set of face routines (`add_face_rows`,
  `add_face_products`, `face_triplets` in conforming_block_fe_scheme.py).
  Before, the face rows were in the residual only and a container with a
  flux was linearised by its JVP: no triplets, so no Schwarz, no diagonal,
  no Galerkin level (the H(div) test read its velocity block densely).
- Triplets: a local entry `(patch node, component)` is carried to the
  global numbering by the rows of `E_p` (`row_table`, `k` entries each:
  `stacked_row_tables`, `extracted_triplets`), `m k_r k_c` triplets,
  duplicates allowed. The same routine gives the multi-space container its
  triplets (every `(e, t)` cell block and the face blocks), which it refused
  before. Concrete operands: computed on the host (eager `jnp` gave 18
  programs per call on the velocity container, 85 on the Stokes container;
  now 1 and 0).
- Galerkin coarse level: `ConformingFaceProjector` projects a face block on
  the parents of its two fine cells with the transfers' cell prolongations
  (`local_prolongation`: `theta_f = P_c theta_parent`, exact for nested
  spaces: the fine cell's DOFs read only the parent's). The coarse level keeps
  one face per fine face (its `cells` are the parents), applied by the coarse
  container's own face groups: the two levels group their patches alike.
- Checked: `_block_apply` and the triplets equal the JVP's Jacobian to 2e-15
  (O-grid velocity container, curved interfaces) and 2e-16 (H(div) x L2
  container); the multi-space triplets of the spline Taylor-Hood pair 2e-16.
- Rule 10: blocks with faces 1 program, cold 6.4 / 7.1 s (velocity
  container, 4 / 8 cells per patch), warm 2 ms; triplets cold 1 program
  (velocity) and 0 (Stokes), 9 / 3 ms. Test:
  `test_the_face_blocks_give_the_jacobian_and_its_triplets`
  (test_divergence_conforming_stokes.py).
