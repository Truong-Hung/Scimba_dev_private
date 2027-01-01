# linear_approximation/transfer: Contract, oracle, nested, spline, tensor, modal, vector, patch transfers

Themed part of the design notes of this folder (index: `../NOTES.md`). Sections are verbatim, in chronological order.

## The contract (`base.py`)

- Prolongation and restriction belong to neither the mesh nor the basis: they
  are properties of a pair of spaces, hence this package rather than
  `meshes/` or `basis/`. FEM and DG cycles ask the same three questions, so
  there is one contract; the answers are deliberately many, each as fast as
  its case allows (a tensor-product interpolation on a Cartesian grid has
  nothing in common, mechanically, with four fixed child matrices on a nested
  GMSH hierarchy, and one generic implementation would make both slow). The
  generic path (`oracle.py`) is used only to validate the fast ones.
- Three methods, not two: `prolong` and `restrict_dual` suffice for a linear
  V-cycle; FAS restricts the solution as well as the residual, and those are
  different operators (primal and dual). Splitting them costs nothing; not
  splitting would mean reopening every subclass the day FAS arrived.
- `restrict_dual` is never written by hand: it is the transpose of `prolong`,
  produced exactly and for free by `jax.linear_transpose`. Written by hand it
  is a scatter-add over shared DOFs, which double-counts on an FEM interface
  without raising (the symptom, "multigrid converges slowly", appears three
  days later). Deriving it also guarantees `A_H = P^T A_h P`: a restriction
  that is not exactly the transpose breaks the variational property, and a
  broken V-cycle stagnates silently.
- `prolong` must be linear in its DOF argument. Its parameters may be learned
  (the class is a `ScimbaPytree`), but the map `dofs_coarse -> dofs_fine` may
  not stop being linear, or the transpose and the coarse-grid correction it
  feeds are meaningless.
- `restrict_dual` works in the residual's precision: `prolong` with float64
  weights maps a float32 vector to float64, and the transpose of that refuses a
  float32 cotangent. The cast is linear, so it transposes with the rest.
- A pytree with its two spaces as ordinary children: a transfer (a
  prolongation corrected by a network) or a smoother (a relaxation weight) may
  be learned, and an object that is not a pytree cannot carry a differentiable
  leaf. `coarse`/`fine` used to be `static()` to keep their meshes out of the
  parameters. That is not what `aux_data` does, and it was never needed: a leaf
  is optimised only if its own field declared it `trainable`. What the marker
  did was write these spaces into the HLO as compile-time constants (measured
  on the multigrid tests, a whole `dofsl` vector among them). Keeping the
  geometry out of the optimiser is the role axis, not a storage decision.
- A learned subclass declares its own dynamic field; aim for a correction
  around the exact operator (`P_exact + N`) rather than a replacement: a bare
  learned scalar barely moves, and a purely linear learned operator is
  invisible to a projection loss.
- `local_prolongation`: every transfer of this package is local by cell (the
  DOFs of a fine cell come from one coarse cell, its parent), so `P` is a stack
  of small matrices and `A_H = P^T A_h P` can be taken block by block from
  assembled element matrices without discretising the coarse level.
- `coarse_example` / `fine_example` are hooks rather than fixed expressions:
  a container's DOFs are flat while a single space's are `(n_dofs, out_dim)`,
  a property of the level. Asking a space for its shape is not a substitute: a
  container whose patches carry different degrees cannot stack its DOFs, so
  `variables.dofsl` raises there while the transfer is well defined.

## The reference transfer (`oracle.py`)

- Tests only: it locates every quadrature point of the target space in the
  source mesh and, in FEM, assembles and inverts a dense global mass matrix;
  the slowest thing in the package, never imported by a cycle.
- It makes "write many fast transfer operators" a safe policy: every
  specialised operator (tensor product on a Cartesian grid, child matrices on a
  nested GMSH hierarchy, local mass solves on a modal DG space) is checked
  against it to 1e-14. Without it a wrong stencil does not fail a test; it
  shows up as a disappointing multigrid rate, far more expensive to diagnose.
- The only transfer that does not assume nested spaces: it asks the mesh where
  a point is. The fallback for a hierarchy built by independent remeshing, a
  case the production operators exclude, since nesting and a converging
  boundary are incompatible (see `scimba_jax.mapping.mesh_hierarchy`).
- `expansion_as_function` reuses the framework's two halves (each space reads
  one point of its expansion with explicit DOFs, `local_evaluate_pure`; each
  mesh locates a point its own way), so it reads the same on a Cartesian grid,
  an unstructured mesh or a container.
- Both directions are the same operation (no nesting, child relation or
  stencil); `prolong` is linear (a projection is), so the inherited
  `restrict_dual` applies. On a non-nodal basis the projection is the genuine
  L2 one: block-diagonal and cheap in DG, a dense global solve in FEM, a
  property of the two discretisations.

## Nested GMSH hierarchy (`nested.py`)

- The unstructured case is not the expensive case. A hierarchy built by
  `scimba_jax.mapping.mesh_hierarchy` splits every quad into 4 in reference
  space, exactly (measured: child nodes sit on the parent map to 4e-16), so
  which coarse cell a fine cell belongs to is known (`children_of`), and where
  it sits inside is known a priori (child `2a+b` covers the reference
  sub-square `[a/2,(a+1)/2] x [b/2,(b+1)/2]`). The weights are four small
  matrices, the same for every cell, and nothing calls `locate`. What separates
  this file from `tensor.py` is the indexing (a gather through two
  connectivities instead of index arithmetic) and the impossibility of fusing
  directions, not the kernel cost.
- The scatter is an `add` weighted by multiplicity, not a `set`. A fine node on
  an edge shared by two coarse cells is written by both with the same value, so
  `set` would be numerically right; but `prolong` would then be a map whose
  transpose JAX has no reason to define the way the mathematics needs (the
  cotangent goes to the writer that won). Dividing by the number of writers
  makes it a genuine linear scatter-add: same values, adjoint exactly `P^T`.
  Checked by the adjoint test.
- `child_interpolation_matrices`: interpolating a nodal expansion is reading
  it, so row `i` of the child matrix is the child's DOF. Node ordering is the
  tensor one, `i * (p+1) + j` for reference `(i/p, j/p)`, shared by
  `local_lagrange_basis` and `macro_mesh`; if they disagree every cell reads
  its neighbour's DOFs.
- Injection: a coarse node at reference `k/p` sits at `2k/p` in the child
  frame, so it is child `a = (2k > p)` at local index `2k - a p`, always an
  integer: injection is exact, not an interpolation. Several coarse cells reach
  the same coarse node and designate the same fine node, so the write order
  does not matter.
- The interpolation matrices are floats, hence children: in `aux_data` they
  would become HLO constants, growing with the order and the number of levels.
  The integer connectivity is topology that Python code reads.
- Any dimension (2026-10-12): `child_interpolation_matrices(order, dim)` and
  `_injection_pairs(order, dim)` take the dimension, child `a` being the flat
  index of its half-cell bits (first axis slowest: `2a+b` in 2D, `4a+2b+c` in
  3D), the order `refine_lagrange_cells` emits. `NestedTransfer` and
  `CellwiseTransfer` read it from the mesh (`CellwiseTransfer` from the FINE
  space: a test hands it a coarse space whose basis is a stub without a mesh).
  2D matrices are bit-identical to the old ones. The multiplicity count and
  the injection table became one `bincount` and one fancy assignment instead
  of a loop over children and local nodes. Measured on 3D unstructured
  hexahedra (permuted, warped box, coarse 2^3, V(2,2), MG-preconditioned CG to
  1e-8): Q1 damped Jacobi 6 / 8 iterations at 2 / 3 levels (plain CG 11 / 24),
  Q2 9 / 10 (plain 37 / 79); SIPG Q1 with point Jacobi 28 / 80 (plain 56 /
  77: point Jacobi does not smooth SIPG, as in 2D), with block Jacobi 10 / 13,
  block Gauss-Seidel 6 / 9, face-patch Schwarz 4 / 5.
- `local_prolongation` is exact for the assembled `P`: a fine node shared by
  several children is written by each with the same value, and a node on the
  edge between two parents is interpolated by both from the same shared coarse
  nodes, so the rows of `P` at a cell's nodes involve its parent's nodes only,
  with these entries.

## Splines (`spline.py`)

- Not a branch of `StructuredTransfer`: the tensor apply is the same (one
  matrix per direction, contracted axis by axis), but everything that builds
  the matrices differs. A Lagrange level interpolates (its DOFs are point
  values and the coarse ones are a subset of the fine ones); a spline level's
  DOFs are coefficients of a non-interpolatory basis, and the coarse ones are
  not a subset of the fine ones.
- Refining a knot vector does not change the space it spans, so every coarse
  B-spline is a finite combination of fine ones, and knot insertion gives
  those coefficients exactly: the prolongation is the embedding. Measured
  against pointwise evaluation of both spaces: exact to 2e-16 for `(p, r)` in
  `(1,0), (2,1), (3,2), (2,0), (3,0)`, the low-regularity cases included (what
  the de Rham spaces need).
- `restrict_primal` is not the injection `StructuredTransfer` uses: one fine
  coefficient out of two is not a value at a point, and gives neither the
  coarse function nor anything close. The per-direction pseudo-inverse returns
  the coarse coefficients exactly for anything already in the coarse space
  (what the cycle needs) and the least-squares answer otherwise.
- `local_prolongation`: the `p + 1` functions a fine cell carries along an axis
  are global B-splines; on that cell only its own `p + 1` fine functions are
  non-zero, so the coarse function restricted there is the global column
  restricted to those rows. No extraction matrix to invert, nothing
  approximated (the spaces are nested); the connectivity is read whatever order
  it lists the functions in, as in `StructuredTransfer`. It buys Galerkin
  coarse levels instead of rediscretised ones, which for a spline hierarchy
  meant assembling and compiling the fine blocks once per level: measured
  4 x 2.0 s of the 7.0 s setup of a 100 000-dof B-spline square, and 4 x 1.7 s
  of interface geometry on a 5-patch disk.

## Cartesian grids (`tensor.py`)

- On a structured mesh the prolongation is a tensor product
  `P = P_1 x ... x P_d`, and the point of this file is never to form `P`: the
  DOFs are reshaped onto their node grid and contracted with one small
  `(N_fine, N_coarse)` matrix per direction, linear cost with a constant a
  gather-based implementation cannot reach. The one case where fusing the two
  axes of the design ("where do the (cell, x_hat) pairs come from" and "how do
  values become DOFs") pays, so it is fused deliberately and checked against
  `oracle.py`.
- Lagrange and B-splines share the mechanism; only the 1-D kernel differs
  (nodal interpolation here, knot insertion in `spline.py`).
- The 1-D kernels are built in NumPy at setup, once: nothing runs under
  `vmap`, so the `x ** p` NaN trap (a traced exponent differentiating `0 ** 0`)
  cannot be reached, and the construction is paid before the first cycle.
  Lagrange weights use repeated products rather than powers anyway (the same
  reason the bases avoid exponents, free in NumPy).
- The node grid is the one `LagrangeDofMap` builds: `n_i * order + 1` nodes per
  direction, indexed by `ravel_multi_index`. The reshape is legitimate because
  of that numbering; a DOF map that numbered otherwise would need its own
  transfer. `_check_nodal_grid` checks it by a rule, not a type test: what
  matters is that the DOFs are the tensor node grid (a statement about the DOF
  map); a broken (DG) or spline space has the same Python type and a different
  answer.
- `lagrange_prolong_1d`: prolonging a nodal expansion is interpolating it, so
  the fine DOF is the coarse function read at the fine node; exact for every
  polynomial of the coarse space. The cell lookup is clamped for `x = 1`, which
  floors onto the cell past the last.
- `restrict_primal` is injection: with an integer ratio every coarse node
  coincides with a fine one, the cheapest primal restriction and exact on the
  coarse space. The dual restriction is inherited, hence exactly `P^T`.
- `_cell_weights` is one named jit: written as a loop of eager gathers and
  products it was 36 op-by-op compilations per hierarchy (measured, 4 levels
  in 2D).
- `local_prolongation` reads the connectivity rather than a child-matrix
  convention: a node's grid coordinates come from its index, the entry is the
  product of the 1-D weights, and the local matrix follows whatever order the
  connectivity uses.

## Broken (DG) spaces (`modal.py`)

- A DG cell owns its DOFs, which removes the only difficulty of the continuous
  transfers: no node is written twice, so no multiplicity to divide by and no
  ownership to agree on. What is left is one small matrix per child position
  (the same four matrices as `nested.py`: the geometry of a 1-to-4 split does
  not care whether the space is broken), applied by a gather, a matmul and a
  scatter into disjoint slots. `add` into zeros rather than `set`, although the
  two agree here: it keeps the operator a plain linear scatter, so the
  inherited transpose does not depend on how a duplicate-free `set` happens to
  transpose.
- Nodal or not: for a nodal basis the prolongation is interpolation (the coarse
  expansion is a polynomial of the same degree on the child, so reading it at
  the child's nodes is exact and coincides with the L2 projection). For a modal
  basis (Taylor, Legendre) the answer is the L2 projection, block-diagonal in
  DG, so still local (one `M_K^-1` per cell). `CellwiseTransfer` refuses a
  modal basis (a different DOF count and no nodes to read) rather than
  approximating: a wrong prolongation converges slowly instead of failing,
  which costs far more than the check. The comparison with `ProjectionOracle`
  (the genuine local L2 projection whatever the basis) makes a non-nodal basis
  fail loudly.
- `restrict_primal` of `CellwiseTransfer` is a gather: each coarse node lies in
  exactly one child, at a node of that child. Across a face two children
  disagree (the space is broken); the coarse node belongs to one of them and
  that one answers.
- `structured_children` refuses anything but 2-D (the child matrices are
  written for quads, and a wrong table silently returned would be worse);
  on a Cartesian mesh it is index arithmetic (`np.ravel_multi_index` on the
  refined counts). `structured_children_nd` coexists with it because of the
  order: `CellwiseTransfer`'s child matrices are written for a given child
  position, so `2a+b` is a contract there; `CellwiseL2Transfer` builds a matrix
  per fine cell, so the order means nothing and no dimension is forced.
- 2026-10-12: `structured_children` hands any dimension other than 2 to
  `structured_children_nd`, whose `itertools.product` order is `4a+2b+c` in
  3D, the order `child_interpolation_matrices(order, 3)` is written for (the
  same product). The 2D branch is unchanged. Found by the 3D block-structured
  DG container, whose patch transfers went through the 2D refusal; the DG
  container's multigrid then runs (with Chebyshev: 42 iterations at 4 and at
  8 cells per patch on the 2x2x2 box, 3 levels; Schwarz: 12 and 13; point
  Jacobi does not smooth DG Q1 in 3D, 285 iterations on the single box too).

### `CellwiseL2Transfer`
- What `CellwiseTransfer` announced without writing: on a broken space the L2
  projection is block-diagonal, hence local. Neither `M_c` (the fine cell's
  mass) nor `B_c` assumes anything about the basis (no nodes, no degree, not
  even the coarse space included in the fine one), which makes it usable on a
  learned basis, where nodal interpolation has no meaning.
- One family of matrices serves both directions: prolonging is
  `M_fine^-1 B`, restricting a solution is `M_coarse^-1 B^T` summed over the
  children (which reconstitutes the integral over the whole coarse cell).
  Nothing else is stored; `restrict_dual` stays the exact transpose of
  `prolong`, hence `A_H = P^T A_h P`.
- Exact when the spaces are nested (on a polynomial basis `V_H` is in `V_h`
  and the projection reproduces the coarse function to the digit: the sanity
  test to run first), best approximation otherwise (on a learned basis the
  levels span different spaces).
- The matrices depend on the basis, hence on a learned parameter: built once,
  where the basis is; one training epoch later the transfer is stale and must
  be rebuilt. The transfer-side counterpart of `MG.relinearise`, and it
  contradicts the usual rule that "a prolongation is geometry, it does not
  know `u`", which stops holding once the basis is learned.
- The child table must cover the fine mesh exactly: a fine cell without a
  parent would receive zero, and a cell counted twice would double its
  contribution, both silently.
- The coarse basis is read on the parent cell at the child's quadrature
  points: the child is inside its parent, so no point location is needed. That
  keeps the transfer local, and it is the only thing the nested structure
  brings here.

## Vector elements (`vector_element.py`)

- An RT or Nédélec DOF is not a point value but a moment on a face (normal
  flux for RT, tangential circulation for Nédélec), carried by a global
  orientation and read by the two neighbouring cells with opposite signs.
  Nothing `StructuredTransfer` does makes sense of that: no coarse node to
  recover among the fine ones, and slab injection would take one moment for
  another. The refusal was already there: `tensor.py` compares the DOF count to
  a nodal grid's and raises ("The coarse space carries 12 DOFs, but a nodal
  tensor grid of (3, 3) has 9"); a vector transfer slipping through silently
  would give a poorly converging multigrid, days to diagnose.
- Measured: on a 2:1 refinement the coarse space is exactly contained in the
  fine one (least-squares residual 5.5e-15 for RT_0, 4.4e-15 for Nédélec_0),
  so an exact interpolation exists and nothing is approximated.
- The child matrix is computed, not written down. Measured, the stencil has
  only two values (0.5 on the two fine faces carried by a coarse face, 0.25 on
  the interior faces of the neighbour cells, 4 to 6 entries per coarse DOF),
  but writing it by hand would mean redoing the sign reasoning `FaceDofMap`
  documents as "the price of the two neighbours of a face disagreeing on the
  outward direction". The least squares starts from the real basis functions
  (`local_evaluate_pure` on canonical DOF vectors, through the DOF table and
  its signs): the signs are already in them. Price: a small solve at setup.
  The residual verifies nesting instead of assuming it: a non-nested
  refinement or different orders give a visible residual and an error rather
  than a slow multigrid.
- A shared fine face receives from two coarse cells with the same value (the
  interpolation is exact); accumulating then dividing by the multiplicity is an
  average of equal values. Summing without dividing would double every interior
  face silently.
- Sampling per cell (`sample_points_per_cell`), not a global uniform draw,
  which does not scale and fails silently: on a 32x32 grid a Q1 function's
  support is 4 cells out of 1024, so 3 000 global points give it a dozen and
  some none. Measured: the incidence matrix, whose entries are all `±1` when
  right, came out with a continuum of values (-0.9999, -0.9990, -0.9700,
  -0.9107, ...) and 17 empty columns out of 1 089, while the least-squares
  residual stayed small (a badly sampled system is not a badly solved one).
  Per-cell sampling makes the equation count proportional to the unknowns.
  `per_direction = 3` gives 9 points per cell in 2-D, enough for the 4 DOFs of
  an RT_0 or a Q1. Points are taken on the fine mesh (most DOFs to determine,
  cells inside the coarse ones).
- The matrix is a pytree child, like `SplineTransfer`'s: in `aux_data` it would
  be an HLO constant, the cost the pytreeification of the multigrid removed.
- It is dense, a known limit: the stencil is local (4 to 6 entries per coarse
  DOF), so `P` is more than 99 % sparse as the mesh grows and stored full costs
  `n_fine x n_coarse`. Tenable for the small coarse levels, wrong for the
  finest transfer of a large hierarchy. The replacement on nested GMSH
  hierarchies is `NestedVectorElementTransfer` (below); on Cartesian grids
  this class is still used, and it is the oracle of the local one.
- The primal restriction is the pseudo-inverse (a face moment has no fine DOF
  to copy); the dual one is the transpose, derived by the base class. FAS needs
  both.
- `local_prolongation` is checked local: a fine face DOF inside a coarse cell
  is a moment of the coarse field on that cell (its parent's DOFs); a fine face
  on a coarse face is half that face's moment, and the coarse face belongs to
  both parents' DOF sets. So the rows of `P` at a fine cell's DOFs use only its
  parent's columns: measured at 1e-14 (least-squares noise) for RT_0, RT_1,
  Nedelec_0 and Nedelec_1 on a 2:1 refinement. Asserted, since a family
  reaching beyond the parent would otherwise lose entries silently. The signs
  are inside: `P` was fitted on the real bases, and the element matrices carry
  the same signs (local rows are differentiated with respect to the unsigned
  gathered coefficients), so the sandwich needs no sign of its own.

### `NestedVectorElementTransfer` (nested GMSH hierarchy)
- The per-cell replacement of the dense matrix, on the hierarchies of
  `mesh_hierarchy`. A child `2a+b` is `F_K o A` with `A(y) = ((a+y0)/2,
  (b+y1)/2)` exactly (the refinement resamples the Lagrange geometry), so a
  point of the child has a known unit-cell point in its parent and nothing is
  located. The covariant (or contravariant) Piola composes, so the coarse
  space restricted to a child is in the child's space even on curved cells.
- `P_f` is fitted per fine cell on the SIGNED bases (16 points), i.e. it
  maps the parent's global DOFs to the child's: `diag(s_f) L_f diag(s_K)`
  without writing the signs by hand. The fit residual and the geometric gap
  (child point against its image in the parent) are both checked.
- Measured on the disk in the square (55 -> 220 curved cells, Nedelec_1, two
  fields): prolongation exact to 1.8e-13, `restrict_primal o prolong` the
  identity to 1e-13, 4e-14 from `VectorElementTransfer`; setup 0.33 s against
  12.3 s.
- `P_f` is square and invertible (polynomials restricted to a sub-square stay
  independent), so `restrict_primal` reads the parent's DOFs back from each
  child and averages: exact on coarse fields.
- The dispatcher tested `children_of` before `dof_layout`: a Nedelec space on
  a GMSH hierarchy got the Lagrange `NestedTransfer`. The vector test comes
  first now.

### Any dimension, and the Cartesian default (2026-10-12)
- `children_of` is `(n_coarse, 2**dim)`; the child's corner in its parent is
  the slot's bits, first axis slowest (`2a+b`, `4a+2b+c`), the order of
  `structured_children_nd` and of `refine_lagrange_cells`. In 2D the bit
  arithmetic gives the former `(slot // 2, slot % 2)`.
- The dispatcher sends a vector element on a Cartesian `Mesh` here too, with
  the arithmetic child table, instead of the dense `VectorElementTransfer`
  (kept as the oracle and as the fallback for a mesh that does not count its
  cells per axis). Not a 3D convenience: the dense fit holds `n_dofs` columns
  sampled on the whole mesh, which in 3D is 1728 x 41 472 at 8^3 (RT_0,
  0.57 GB) and grows quadratically. In 2D it is the same matrix (2.7e-15 to
  9e-15 from the dense one, RT_0/RT_1/N_0/N_1, 2x2 -> 4x4, and the same local
  blocks), the same cycle (H(div) RT_0 32x32, three levels: rate
  0.367568176120835 both ways), and the 32x32 hierarchy builds in 1.3-1.5 s
  instead of 8.6-10.1 s.
- 3D measured (`test_multigrid_3d.py`): local against dense below 1e-11 on
  the anisotropic `1 x 2 x 1 -> 2 x 4 x 2` (RT_1, Nedelec_1); prolongation
  exact at random points, `restrict_primal o prolong` the identity.

### `Level.constrained`: the DOF width, not the field dimension (2026-10-12)
- A change made for patch containers (whose `dofsl` view is flat when the
  patches are refined differently) read the width from `scheme.out_dim`. For
  an RT or Nedelec space that is the field dimension (2 or 3) while a node
  carries one DOF: the constrained indices were doubled, the wrong rows
  zeroed, and the 2D H(div) cycle amplified by 4.3 per cycle (it contracts at
  0.31). The width is read off `dofsl` when it is 2-D and the container's
  `out_dim` only otherwise.

## Patch containers and multi-space schemes (`patch.py`)

- The multipatch case is the cheapest: scimba's containers glue their patches
  weakly, by Nitsche or an interior-penalty flux (`BlockStructuredFEscheme`
  refuses to be built without one). A patch owns every DOF it uses, the DOF
  vector is a plain concatenation, and the prolongation is block-diagonal:
  nothing to do at an interface, no DOF lives there.
- What the patches are made of is not this file's business: each brings its own
  transfer (tensor product on a Cartesian mesh, nested from a refined
  macro-mesh), and they may differ between patches.
- `BlockDiagonalTransfer` holds the mechanics common to two situations: a patch
  container (patches own their DOFs because the gluing is weak) and a
  multi-space scheme (spaces own theirs because they are different unknowns).
  What is common is the mechanics, not the justification: for patches it is a
  property of the gluing (it would fall apart under C0 gluing); for the
  multi-space it holds by construction. The DOFs arrive flat, as the
  container's residual speaks them.
- `MultiSpaceTransfer`: two spaces of one scheme never share a DOF, so there is
  no condition on how they are coupled (the coupling lives in the weak form,
  not in the numbering). Each space gets the transfer chosen by the same rule
  as if alone (tensor for a Cartesian nodal space, spline, nested unstructured),
  which is what a multi-space with different meshes and orders wants. For
  Galerkin coarsening the spaces share one mesh, so their parents coincide;
  the basis differs, hence `P`; the `(equation, space)` block is sandwiched
  with the equation's space on the left and the read space on the right.
- `ConformingPatchTransfer` is the strong (C0, shared DOFs) half: an interface
  DOF belongs to two or three patches, the vector is no longer a concatenation,
  and the transfer becomes "gather per patch, patch transfer, scatter". It
  follows the rule settled before it existed: the transfer invents no
  ownership, it reads the one the `DofMap` encodes (`patch_to_global` is all it
  adds to the per-patch transfers, the ones a patch alone would get). Nothing
  above it changed when it arrived: the cycle asks a level for a transfer.
- The scatter is an average, not a sum: primal versus dual. Prolonging
  transports a function: every patch touching a shared fine node computes the
  same value there (a tensor interpolation on an edge reads only that edge's
  DOFs, from the same coarse vector), so summing would count twice what must be
  written once. Restricting a residual sums the contributions, which is what
  `restrict_dual` gets for free: the transpose of "gather then average" is
  "distribute then scatter-add". The index tables are numpy: topology, not
  differentiated, and the same for every model of a batch.
- Vector elements (2026-10-12): a container of RT / Nedelec patches reads a
  shared moment as `sign * global` (`patch_signs`), so the gather multiplies
  by the source patch's signs and the scatter by the target's. The average
  stays exact: the per-patch `NestedVectorElementTransfer` gives a fine moment
  on an interface face (or edge) from the coarse moments of that face only,
  the same in both patches.

## Factor transfer (`factor.py`, 2026-10-23)
- Two `TensorBasis` spaces with the same second factor (a section x Fourier
  space on a coarse and a fine section): `P = P_section (x) I`, the section
  transfer applied to each column of the `(n_nodes, nb_b)` DOFs (one cell in
  the factor). `transfer_between_spaces` picks it first (`_shared_factor`),
  the section spaces read off `TensorDofMap._section_variables`. Exact on
  nested Q2 sections (test_schwarz_modes.py). Used by the section multigrid
  of the mode-block preconditioner.


## Degree transfer on the same cells (`NestedDegreeTransfer`, 2026-11-06)
- Why: the V-cycle factorises its coarsest level dense (`MG._equilibrated_lu`), so the
  coarsest level of a Q2/Q3 hierarchy on an unstructured tokamak mesh was 25 000 / 55 000
  DOFs (JET, 6 000 cells): 93 s and 5 GB for Q2, out of memory for Q3. A Q1 level on the
  same cells is 6 500 DOFs.
- One matrix for every cell (the degree-p shape functions at the degree-q nodes, a
  Kronecker product of the 1D one); continuous spaces scatter with the inverse
  multiplicity like `NestedTransfer` (a conforming coarse field gives equal values on a
  shared node, so the average is the value), broken ones keep the cell's block.
- Dispatched by the children table: a `(n_cells, 1)` identity (a `MeshHierarchy` whose
  step keeps the cells, `cells_hierarchy(coarse_order=...)`) means a p-step. The Galerkin
  projectors read `local_prolongation` (cell = its own parent), unchanged.
- The geometry differs between the degrees (a Q1 cell is straight-sided): the levels are
  nested in the reference cell, which is what the cycle needs.
- Measured (test, Q3 on 2 pieces): CG + MG with the Q1 level 15 iterations, plain CG 118.

## Lagrange weights from `scimba_jax/lagrange.py` (2026-11-18, audit batch G)
- `child_interpolation_matrices`, `degree_interpolation_matrix` and
  `lagrange_prolong_1d` read `lagrange.rows` / `tensor_rows` (one vectorised
  call instead of the per-point double loop of `_lagrange_1d` and of the
  inline products). The core's masked quotient differs from the former
  product of ratios by at most 2.7e-15 (measured p = 1..6, d = 1..3, ratios
  2 and 3); the child points keep `multi_indices(p, d) / p`, the former
  `range/p` points (`linspace` differs in the last bit for p >= 5).
- `lagrange_corner_jets` (`hermite_bezier_cells.py`) reads `rows(p, [0, 1],
  k)` for k = 0, 1 instead of `polyfit`: exact values at the corners, slopes
  by Horner; it moves by up to 1.3e-9 at p = 6, the `polyfit` error.
- The tests of these weights alone (partition of unity) moved to
  `tests/test_jax/test_lagrange.py`; the transfer tests keep what is
  specific to them (child offsets, cell location, polynomial reproduction).

## Near-duplicates unified (2026-11-18)

Root note: `notes/architecture_rationalisation_audit.md`, section
"Near-duplicates: basis, meshes, transfer".

- `structured_children` is `structured_children_nd` (an alias): the 2D table
  was the same C order of the child offsets as the any-dimension one.
- `NestedVectorElementTransfer.prolong` and `restrict_primal` are one
  `_cell_apply` (gather, per-cell matrix, weighted scatter-add) with the roles
  of the two levels swapped; bit-identical outputs.
- Not merged: the `prolong` of `HermiteCellTransfer`, `NestedTransfer`,
  `NestedDegreeTransfer`, `CellwiseTransfer`, `LagrangeToHermiteCellTransfer`
  and `HermiteBezierTransfer` share the gather / einsum / scatter skeleton but
  differ by a loop over children with per-child matrices, in-bounds gathers
  (`rows_in_bounds`), no weight, or scales: a parametrised core would carry
  four switches to save two or three lines each.
