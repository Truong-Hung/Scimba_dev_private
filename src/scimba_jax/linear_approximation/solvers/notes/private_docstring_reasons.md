# solvers: reasons moved from private docstrings

Moved when the docstrings of private functions became one line (architecture
audit, batch 4); the code did not change.

### base.py: `_forward`
- A loop whose test ``||F|| > tol`` meets a NaN stops at once and would hand
  back its warm start; the NaN makes that failure loud.

### multigrid.py: `_refresh_body`
- Only what changes comes out (the levels' blocks, the smoother states,
  the coarse factors): a hierarchy returned whole was written out again,
  its meshes included (solvers NOTES, "Structure and values: the refresh").

### multigrid.py: `_lift_constants`
- DOF ``i`` is component ``i % n_components`` (the ``(n_nodes, n_comp)``
  DOF array, flat); ``(Z Z^T)_ij = [i = j mod n_comp]``. ``s`` is the mean
  diagonal over the node count, so the lifted kernel eigenvalue is about the
  mean diagonal.

### multigrid.py: `_equilibrated_lu`
- The symmetric scaling makes the coarse direct solve independent of the
  scales of the DOFs: the derivative DOFs of a Hermite-Bezier space spread
  the diagonal of a quintic 3D coarse level over 1e15, and partial pivoting
  then lost the solve (NOTES).

### multigrid.py: `_blocked_substitution`
- ``blocks``: per block of rows ``(left, diagonal, right)``, the packed
  factors' parts left of, on and right of the diagonal block. A dense
  triangular solve on one vector runs well below the memory bandwidth on
  the CPU (16.6 ms against 2.5 ms read for the 5436-DOF coarse level of a
  flux-aligned JET hierarchy, a quarter of the V-cycle); by blocks, the
  off-diagonal parts are matrix-vector products and only the diagonal
  blocks are triangular solves (solvers NOTES, "Coarse solve by blocks").
  The same solve to rounding.

### multigrid.py: `_apply_cycle`
- Compiled on its own on torch, where the step around it (which rebuilds
  the multigrid when it relinearises) runs eagerly. The multigrid comes
  flattened once per Newton step: flattening it at every Krylov iteration
  cost ~5 ms a call, far more than the cycle.

### multigrid.py: `_newton_step`
- Returns ``(u + delta, ||F(u)||, n_krylov, mg)``: the norm is that of the
  INPUT iterate, the one the caller tests before keeping the update.

### multigrid.py: `MG._relinearised_hierarchy`
- ``points``: the levels' linearisation points, flat; restricted from
  ``dofsl_fine`` when not given.

### newton.py: `_krylov_site`
- Inline on JAX (inside the solve's jit). On torch in mode ``"on"`` the whole
  loop is one compiled program (the ``while_loop`` operator).

### patch_fast_diagonalisation.py: `_strip_blocks`
- The DOFs of ``rest`` are grouped by the set of patches that read them (an
  interface between two patches, a vertex, the leftovers of one patch);
  a vertex group joins every group whose patches it contains, so the
  strips overlap at the vertices only. A group above :data:`STRIP_CAP`
  DOFs is cut along a breadth-first order of the cell adjacency into
  chunks, each grown by one layer of its neighbours in the group.

### patch_fast_diagonalisation.py: `_masked_fit`
- ``separable_model_from_element_matrices`` with a 0/1 weight per cell in
  place of a list of cells (so that the patches of a group vmap), and the
  coefficients kept positive.

### patch_fast_diagonalisation.py: `_damping`
- Each part is a block Jacobi on its own DOFs: exact blocks give 1, an
  inexact fast diagonalisation (a polar patch: 3.2 measured) or strips
  that overlap at a vertex give more, and a sweep over the parts is only
  a contraction when ``omega lambda_max < 2``.

### preconditioners.py: `_cell_table_factory`
- ``data = (idx, inverses)``: ``idx`` is ``(n_cells, width)``, padded with the
  scratch slot ``n_dofs`` (reads zero, dropped); ``sizes = (n_dofs,)``.

### preconditioners.py: `_traced`
- A block cache keyed on sizes is only valid for concrete values: inside a
  solve the scheme is the solved one (one per batch member), and a block
  cached on another scheme would precondition it with that scheme's values.

### preconditioners.py: `_block_gauss_seidel_factory`
- ``data = (inner data, masks)``; ``sizes = (inner factory, inner sizes)``,
  the factory and sizes of the block-Jacobi action it wraps.

### preconditioners.py: `_patch_cell_dofs`
- On a signed permutation (and a weakly glued container) a cell's local
  DOFs are translated one to one. Through a weighted extraction a local
  DOF reads several global DOFs: a cell holds the union of the columns of
  its rows of ``E_p``, the rows padded with their first DOF (a repeat,
  no new DOF).

### preconditioners.py: `_container_cell_table`
- The patches' cells stacked in patch order (:func:`_patch_cell_dofs`), each
  row padded with the scratch slot ``n_dofs`` up to the widest cell (patches
  of different orders).

### preconditioners.py: `_jacobian_colours`
- A scheme declaring no face coupling (CG-FEM) is coloured on "share a cell",
  built as the pattern of ``C^T C`` (``C`` the cell-DOF incidence) instead of
  the pair list of :func:`coupling_edges`, whose face pairs it does not need:
  3D vector Q2 at 16^3, 102 M pairs and an 11 GB peak against 40 M entries.
  Any valid colouring probes the same diagonal, bit for bit.

### preconditioners.py: `BlockJacobiPreconditioner._build_container`
- One exact block per cell of every patch, over the container's global
  DOF layout (:func:`_container_cell_table`); interface faces included.
  Read from the container's COO triplets when it has blocks, else probed
  with ``jvp_fn`` by a colouring of the cell graph.

### schur.py: `_container_diagonal`
- The triplets are in the global numbering (``E^T A E``, the Dirichlet
  identity rows included); the diagonal sums the entries with equal row and
  column, whose positions are topology (numpy).

### shifted.py: `_matrix_pair`
- ``K`` and ``M`` (scipy) as ``MatrixLevel`` objects on ONE pattern (their union).

- The element blocks of a spline container are per-quadrature-point tables,
  about 10x the matrix's nonzeros, with as many temporaries per product.
  On a shared pattern ``K x + sigma M x`` is one gather and one sorted
  segment sum (:meth:`ShiftedSystem.unconstrained`). The diagonals are
  stored (:func:`operator_diagonal` reads them, nothing probed).

### smoothers.py: `_power_norm`
- The random start is drawn inside: eager, its draw and normalisation were
  three programs per level size at every multigrid set-up.

### smoothers.py: `_patch_faces`
- Patches numbered one after the other; the traces of a container come last.

### smoothers.py: `_has_pole`
- Read on the concrete macro-mesh (``block_singular_points``); a mesh it
  cannot read (a product, a traced geometry) answers False.

### smoothers.py: `HiptmairSmoother._values`
- The fields of a node are relaxed together, on both spaces. An
  impedance wall couples them by i k0 / h on its boundary nodes,
  against -k0^2 on the diagonal; and once k0 h is not small the real
  diagonal of the field operator crosses zero while the complex one
  keeps its shifted imaginary part. A scalar Jacobi inverting the real
  part alone amplifies in both cases (see the NOTES).

### smoothers.py: `ChebyshevSmoother._estimate_lambda_max`
- Inside a trace (a multigrid set up in each solve, ``per_solve``) the
  loop runs in the caller's program; eagerly it is jitted. The bound is
  an array, so the state carries it as a child: a value in the
  ``aux_data`` would make every relinearised cycle a new program.

### spline_auxiliary_space.py: `_factor_rows`
- ``knots`` and ``degree`` are the factor's own (``member_factors``): on a
  reduced axis the knots of degree ``p - 1`` and the D-spline scaling.

### spline_auxiliary_space.py: `_jacobians`
- The points go through ``padded_call`` (a few padded lengths, chunks above
  ``MAXIMUM``) and the map's B-spline fields are padded
  (``padded_fields``): the same programs whatever the patch, level or
  grid. An eager evaluation compiled its primitives once per point count.

### spline_auxiliary_space.py: `_global_tables`
- Boundary DOFs (when ``boundary``) and nothing else get the coefficient 0.

### spline_auxiliary_space.py: `_boundary_points`
- ``uv`` the parameters on the side, ``axis`` the side's tangential axis,
  ``dofs`` the global H1 index (one row per (side, DOF): a vertex DOF
  appears once per side it lies on). Patches without a boundary side: absent.

### spline_auxiliary_space.py: `_power_bound`
- A pytree operator (``BlockMatvec``) travels as an argument, a plain
  closure as a static one.

### spline_hodge.py: `_refreshed_scale`
- A ``ParametricField`` weight is traced (its parameters are leaves); a plain
  function or a number is a compile constant.
