# fem: reasons moved from private docstrings

Moved when the docstrings of private functions became one line (architecture
audit, batch 4); the code did not change.

### block_structured_fe_scheme.py: `BlockStructuredFEscheme._constrained_nodes`
- What a multigrid zeroes in its residuals (``Level.constrained``); the
  patch's node ``i`` is node ``start_p + i`` of the concatenation.

### conforming_block_fe_scheme.py: `_pad_last`
- ``rows`` pads with node 0 and the traces with zeros (no contribution).

### conforming_block_fe_scheme.py: `_summed_pattern`
- ``values -> segment_sum(values, inverse)`` then sums the duplicates of a
  triplet list whose pattern is ``(rows, cols)``; ``n`` bounds the
  indices.

### conforming_block_fe_scheme.py: `_spread_patterns`
- The distinct global pairs of every member from one ``np.unique`` (the
  member first in the key, so each member's pairs come out as its own
  ``_summed_pattern`` gives them).

### conforming_block_fe_scheme.py: `_concrete_scales`
- What the batched :meth:`ConformingBlockStructuredFEscheme._dirichlet_data`
  gives without values, in numpy: an eager ``vmap`` per group compiled
  one program per group and level (5.7 s of the JET wall mesh's
  multigrid set-up, for a table that is structure).

### conforming_block_fe_scheme.py: `_joined_cell_products`
- The cells of all groups laid end to end (blocks of one cell shape): one
  gather, one product and one scatter for the level, where the vmapped
  patch product was one subgraph per group, repeated at every product of
  a solve (meshes/cell_family.py). None when a group's blocks are not
  plain arrays of that shape, or a patch has nonlocal terms.

### conforming_block_fe_scheme.py: `_joined_dirichlet_blend`
- Site by site the blend is ``out <- out + w m (x - out)``, so a node held
  by the scales ``w_k`` ends at ``x - prod_k (1 - w_k) (x - out)``: one
  scatter-multiply for the level instead of a scatter per patch group and
  condition (galerkin NOTES, "One gather for every group").

### conforming_block_fe_scheme.py: `_group_coo`
- A group's patches share the cells' pattern and the Dirichlet rows' nodes
  (one structure); only the blocks and the scales differ. Host blocks of a
  one-space scheme: the values of every member blended in one array, the
  pattern summed once (the per-patch path did both for each of the 1590
  patches of a MAST-U hierarchy). The same products in the same order.

### conforming_block_fe_scheme.py: `_flush_weighted`
- In chunks of about ``TRIPLET_CHUNK`` entries: every patch held at once,
  the finest level of a refined flux-aligned mesh went over 5 GB (fem
  NOTES). Each patch's sums are those of the single call.

### conforming_block_fe_scheme.py: `_weighted_triplets_of_patches`
- The work of ``_summed`` and ``_weighted_triplets`` for every patch in one
  compiled call: the patches' arrays laid end to end (each patch's slots
  offset), padded to a few lengths (``utils/padded_batch.py``). Patch by
  patch it was one program per padded size of a patch (39 programs on the
  JET wall mesh); op by op, about ten per patch.

### conforming_block_fe_scheme.py: `_lifted_patch`
- The container lifts and re-imposes globally; the patch's own lifting
  keeps its structure (the slopes ``1 - s`` of its blocks) and reads the
  data back from ``dofs`` (``given_dirichlet_dofs``) instead of taking the
  datum's jets a second time (fem NOTES, "Container Dirichlet data,
  batched").

### conforming_block_fe_scheme.py: `_member_dirichlet_values`
- Called inside the ``vmap`` over a group's patches.

### conforming_block_fe_scheme.py: `_dirichlet_projection`
- Without it a held global DOF takes the datum of the last unit (or scaled)
  row that reads it, and a weighted row (the slave of a C^1 gluing) takes
  what the extraction makes of its masters, whatever its own datum. With a
  spline map neither is an interpolation: a coefficient set to the datum at
  its Greville abscissa is the Schoenberg quasi-interpolant, and a slave
  extrapolates its masters' values by the gluing's weights (5 to 1 across a
  thin wall cell of scimba-plasma-dev's MAST-U mesh: a trace error of 0.43
  where the datum is 0.16). Here the held DOFs ``g`` solve, in least
  squares, the collocation of the trace of the glued space at every held
  row's point::

-     sum_l N_l(xi_r) (E_p g)_l = d_r    for every held row r (patch p),

- the rows of a map without collocation (nodal, Hermite-Bezier) reading
  ``(E_p g)_r = d_r``. One dense pseudo-inverse per connected block of held
  DOFs (a boundary curve), from the concrete weights at construction (fem
  NOTES, "Dirichlet data collocated in the glued space").

- Built once at construction, where the scales and the weights are
  concrete (a plan is rebuilt inside a trace, this is not).

### conforming_block_fe_scheme.py: `_later_rows`
- A row's datum survives with the weight ``s_r prod (1 - s)`` over the
  *later* rows of its node. Rows are grouped by their node's multiplicity
  ``m``: one ``(n_nodes_m, m)`` table of row indices (increasing along the
  axis) per ``m >= 2``, so that the products are reverse cumulative
  products, and the memory is ``n`` whatever the largest multiplicity (a
  table ``(n, max m)`` of later rows is 100 MB on 49280 rows when a pole
  node holds 256).

### conforming_block_fe_scheme.py: `ConformingBlockStructuredFEscheme._local_to_global`
- ``(kept, global indices, factors or None)`` of the Dirichlet rows of a patch.

- A gather row ``+-g_j`` and a scaled one ``w g_j`` (a weighted row with
  one entry: a derivative DOF read through a factor, the betas of a
  vertex frame) carry the datum of their global DOF, ``d / (+-1)`` or
  ``d / w``. A weighted row of several entries (a slave of a C^1
  gluing) is left out (``kept`` False): its value follows from global
  DOFs, which must be Dirichlet DOFs themselves (:meth:`_check_redundant`
  verifies it at construction). With a spline space its own datum
  still counts: the held DOFs collocate every held row's datum
  (:func:`_dirichlet_projection`).

### conforming_block_fe_scheme.py: `ConformingBlockStructuredFEscheme._global_nonlocal_operators`
- A nonlocal term couples every point of its boundary to every other,
  across the patches: each patch's own operator (which its scheme built,
  on its faces only) is replaced by one on the global numbering. A
  patch's faces count where its ``boundary_scale`` is 1 for that
  condition (a physical side), not where it is 0.

### conforming_block_fe_scheme.py: `ConformingBlockStructuredFEscheme._nonlocal_to_global`
- A local function ``phi_l`` is ``sum_j E_p[l, j] psi_j`` in the global
  basis: each live local function of a face spreads to the entries of
  its row of ``E_p``, its trace and tangential derivative times the
  weights (``T E_p``); on a signed permutation, one entry of weight
  ``+-1``. The weights are read once, at construction (a geometry
  learned through ``E`` would not move this term).

### conforming_block_fe_scheme.py: `ConformingBlockStructuredFEscheme._nodal_table`
- A Hermite-Bezier space (its basis declares ``hermite_order``) is glued
  C^n instead: shared vertices, each with its derivative DOFs.

### conforming_block_fe_scheme.py: `ConformingBlockStructuredFEscheme._on_patch`
- A known field on :attr:`known_space` is read there as ``E_p g``: the
  group's gather of ``g`` (outside the patch ``vmap``, once per group and
  per field), then the patch's slice.

### conforming_block_fe_scheme.py: `ConformingBlockStructuredFEscheme._dirichlet_plan`
- Built once from the aux_data (patch groups, the conditions' names and
  structures, the patches' boundary DOFs, the extraction's tables) and
  handed to the containers a flatten rebuilds (``_scimba_static_caches``).

### conforming_block_fe_scheme.py: `ConformingBlockStructuredFEscheme._dirichlet_data`
- Every Dirichlet row with its scale and data, in one batched call per group.

- The patches of a group are stacked (their maps among them), so the
  data of all of them come from one ``vmap``; inside, the conditions
  whose datum has the same structure are one more ``vmap`` over
  (condition, point) pairs, the jets of a point taken once
  (``dirichlet_point_jets``). The program holds the datum's jets once
  per group and datum structure, whatever the number of patches and
  conditions (fem NOTES, "Container Dirichlet data, batched").

### conforming_block_fe_scheme.py: `ConformingBlockStructuredFEscheme._keep`
- The linear part of :meth:`_lift_global` and :meth:`_impose_global`.
  Site by site, both cost one scatter on the whole vector per patch and
  condition, at every operator product: on JET's wall cut into 112
  patches (224 sites) they were 0.63 ms of a 0.55 ms product (XLA fuses
  some), the finite elements themselves a few percent.

### conforming_block_fe_scheme.py: `ConformingBlockStructuredFEscheme._lift_offset`
- Site by site, the definition rewrites a node ``x <- s d + (1 - s) x``
  in the sites' order, so a row's datum survives with the weight
  ``w_r = s_r prod (1 - s)`` over the later rows of its node
  (``partners``): exactly the last held site's datum for scales 0 / 1.

### conforming_block_fe_scheme.py: `ConformingBlockStructuredFEscheme._lift_global`
- ``keep * values + lift(0)``: the site-by-site definition is affine, its
  linear part the diagonal ``keep``; an operator product reads that part
  only (:meth:`_block_apply`).

### conforming_block_fe_scheme.py: `ConformingBlockStructuredFEscheme._impose_global`
- ``keep * res + (1 - keep) * dofs - lift(0)``, the site-by-site
  definition ``r <- s (u - d) + (1 - s) r`` written by its affine parts.

### conforming_block_fe_scheme.py: `ConformingBlockStructuredFEscheme._vector_multiplicity`
- A vector element's projector splits a constrained DOF's identity row
  between the cells holding it; across patches, so the patches' shares add
  up to one row.

### conforming_block_fe_scheme.py: `ConformingBlockStructuredFEscheme._weighted_triplets`
- A local entry ``(r, c, v)`` spreads to ``(j, k, w_rj v w_ck)`` over
  the entries of rows ``r`` and ``c`` of ``E_p``. Rows that are gathers
  read one entry; only the pairs touching a weighted row (the interface
  strips) pay the ``k`` entries of the weighted block. The spread
  pattern is topology (cached); the duplicates it makes are summed.

### conforming_multi_space_scheme.py: `ConformingMultiSpaceFEscheme._scattered`
- ``per_group[g][s]``: group ``g``'s parts of space ``s``.

### conforming_multi_space_scheme.py: `ConformingMultiSpaceFEscheme._add_faces`
- The face groups of the weak containers (``_face_group_rows``) on the
  views of that space, reading its lifted DOFs; ``per_group[g][s]`` in
  place.

### conforming_multi_space_scheme.py: `ConformingMultiSpaceFEscheme._apply_rows`
- The lifting's linear part on the columns (``keep x``), the patches'
  products per group, the scatter, then the constrained rows (identity).

### elliptic_fe_scheme.py: `_dirichlet_datum`
- The variables decide (``g`` at a node, a moment of ``g.n`` on a face,
  the jets of ``g o F`` at a vertex). A patch of a container that lifts
  globally is handed DOFs that already hold the data
  (``given_dirichlet_dofs``, set by the container on its patches): the
  patch reads them back instead of evaluating the datum again, which keeps
  the lifting's structure (the slopes ``1 - s``) without a second copy of
  the data in the program (fem NOTES, "Container Dirichlet data, batched").

### elliptic_fe_scheme.py: `_side_positions`
- A side's DOFs are among the whole boundary's (``known["boundary"]``):
  their positions are taken there instead of mapped again (four mapped
  batches per patch were 2.4 s of a multigrid set-up on 1032 patch
  schemes, fem NOTES); any other DOF set is mapped.

### elliptic_fe_scheme.py: `EllipticFEscheme._volume_cell_integrals`
- Linear in ``c``: its derivative in ``c`` is the cell's rows.

### elliptic_fe_scheme.py: `EllipticFEscheme._fully_held`
- One space, no nonlocal term, Dirichlet sides fully imposed (a scale
  of 0 or 1); what the fast diagonalisations need. ``blocks`` may be
  one bare block (a stored mass, the explicit stages of a time loop).

### fast_assembly.py: `_x_dim`
- A surface mesh has cells of dimension 2 whose points have 3 coordinates; the
  jets are derivatives with respect to those coordinates.

### fast_assembly.py: `_cell_tables`
- Weights and points of one cell of space ``s``'s mesh, every space's jets there.

- One cell of :func:`_space_tables` (the cell may be traced).

### fast_assembly.py: `_space_tables`
- ``reduce`` (one entry per space, see :func:`_reduced_table`) keeps one
  component of a nodal space's table, cell by cell inside the loop.

### fast_assembly.py: `_full_tables`
- A nodal space's table is its first component and the check of the others
  (``reduce``, see :func:`_reduced_table`). A patch of a family batch
  (:func:`prepare_stable_groups`) reads its share of the batch's tables.

### fast_assembly.py: `_family_tables`
- ``hess`` (``(n, q, D, d, d)``, a Piola family): the map's second
  derivatives, so that the gradient of ``phi(z) J(z)^-1`` (and the other
  Piola maps) differentiates ``J(z) = J + H (z - y)`` too.

### fast_assembly.py: `_table_space`
- By value: a concrete copy of a scheme holds one mesh object per space.

### fast_assembly.py: `_cached_tables`
- The jet tables are per cell (``n_cells x n_q x jet x nb_basis``) and only
  :func:`_cached_blocks_and_maps` reads them, once per space; they are
  returned when just computed and never cached. A nodal space's comes as its
  first component (226 MB for a 3D vector Q2 at 16^3, 679 MB whole).

### fast_assembly.py: `_strategy`
- The products are one table per patch (``n_q nnz`` by ``k_s k_t``), worth
  their memory when the cells of a patch share them: a patch of fewer than
  ``GEMM_MIN_CELLS`` cells (a Hermite-Bezier element, thousands per
  container) contracts point by point instead (900 MB of tables at 3096
  one-cell patches).

### fast_assembly.py: `_outside_any_trace`
- On torch also no ``torch.func`` level: a plan built under a grad would hold
  wrappers that a compiled assembly cannot read once the grad is over.

### fast_assembly.py: `_captures_traced`
- Whether a traced value hides in ``obj`` where its pytree leaves do not show it.

- A basis whose ``local_basis`` closes over a traced value (a prior frozen
  at a vmapped parameter) has concrete leaves only: the traced value sits in
  a closure cell of a static field. The walk follows functions (closure
  cells, defaults), bound methods, partials, containers and object
  attributes, without evaluating anything.

### fast_assembly.py: `_points_differentiated`
- Whether the quadrature points depend on an input differentiated in reverse mode.

- BACKEND DIFFERENCE (torch): the derivative of a jet in its point is a
  second derivative the jet does not carry. JAX meets it when it linearizes
  (the vjp is taken), inside ``_fast_or_general``, which falls back to the
  general assembly; torch meets it in the backward pass, out of reach. On
  torch the general assembly is chosen up front when the geometry is
  differentiated (``requires_grad``; always false for a JAX array), a bit
  more often than JAX would (a form without derivatives could keep the
  jets).

### fast_assembly.py: `_probes_for`
- BACKEND DIFFERENCE (torch): the plain-autodiff probes (see
  ``relaxed_probes``), the order being chosen at preparation; a custom rule
  under vmap is rebuilt at every call on torch, where JAX traces it once.
  Kept strict while the geometry is traced (differentiated, batched, or
  under a forward-mode level): a derivative of a jet in its point is then
  possible, and must raise for the general assembly to take over. While
  torch compiles, every tensor is traced: the geometry is then traced when
  it requires a gradient, the only derivative that reaches a compiled
  function (under an eager torch.func transform, scimba.jit runs inline).

### fast_assembly.py: `_group_plan`
- ``shared``: the memo of the container's shared probe (``plan_for``).

### fast_assembly.py: `_sum_factorisation_plan`
- Keyed by the scheme's structure (the form, the space, the connectivity
  and the mesh's cell counts and rule are in it), the bytes of the meshes'
  mappings (the geometry of a structured mesh) and of the model: a
  multigrid builds one scheme per level and rebuilds them identically. The
  bytes of the whole mesh were its stored geometry too: 2.5 s of hashing on
  a 128^2 square. ``owner``: the scheme being prepared; the plan of its
  group when :func:`prepare_stable_groups` gave one.

### fast_assembly.py: `FastAssembly._preparation_context`
- The model's pre-computed values, and on one space a patch for known
  fields given on a container's global DOFs (ones on this patch, as the
  stand-in of a traced known field).

### sum_factorisation.py: `_upper_pairs`
- Plain Python: torch.compile traces numpy into the graph, an index table
  then becomes data-dependent (``Eq(u0, 1)`` guards).

### sum_factorisation.py: `_tensor_numbering`
- The 1D index of local function ``i_a`` of cell ``c_a`` along axis ``a`` is
  read off the cells of the axis line through the origin (the others' local
  indices at 0), numbered in order of appearance; the map is then checked on
  every cell and must be a bijection onto the DOFs.

### sum_factorisation.py: `_boxes`
- Whether every cell is an axis-aligned box whose extent along ``a`` reads ``c_a``.

- Positive orientation along every axis (a unit-cell coordinate grows with
  its physical one), an affine cell map (the Jacobian at three points
  equal), extents and corners separable per axis.

### sum_factorisation.py: `_local_values`
- A family's local basis, or a product's (``TensorBasis``: the factors'
  outer product).

### sum_factorisation.py: `_basis_at`
- The basis and its gradient at ``x[k]`` in ``cells[k]``, ``(K, q^d, nb, o[, d])``.

- The gradient in forward mode (``d`` tangents): ``basis.derivative`` is a
  reverse-mode Jacobian, ``nb`` pullbacks per point, 5 GB for a quintic
  spline's check cells.

### sum_factorisation.py: `_mapped_basis_at`
- The basis is evaluated as the general path evaluates it: at the physical
  point (through the mesh's inverse map) on a ``Mesh``, at the unit-cell
  point when the mesh asks for unit-cell points (a patch of a block mesh).

### sum_factorisation.py: `_basis_gap`
- Every component of the basis is compared (a vector space repeats one
  scalar basis). On a mapped layout the gradient is compared with
  ``J^-T`` times the reference one: the basis must be the pull-back of the
  tensor product.

### sum_factorisation.py: `_gaps`
- ``values (P, K, q, nb[, o])``, ``grads (P, K, q, nb[, o], d)``, ``jac
  (P, K, q, d, d)`` or None (boxes), the factors' tables ``(P, n_cells_a,
  q, n_a)`` per axis; ``sub`` the multi-indices of the ``K`` cells.

### sum_factorisation.py: `_group_mapped_basis`
- A loop over the members (``lax.map``): the program is the one-patch
  program in a loop, whose compilation costs what a patch's did (a
  ``vmap`` over the members compiled 40 % longer on the flux meshes).

### sum_factorisation.py: `_cell_points`
- Physical on boxes, unit-cell on a mapped layout.

### sum_factorisation.py: `_group_gaps`
- The points are the first space's unit-cell Gauss points.

### sum_factorisation.py: `_known_fields_supported`
- It must live on ``var``'s space, and the form must read jets of order 1:
  the factorised known jets carry the value and the gradient (an order-2
  form reading a known field keeps the existing path).

### sum_factorisation.py: `_host_physical_points`
- Through ``mapped_points`` of the logical points (padded programs shared
  by every mesh and size) for a structured mesh; the jitted kernel, a
  program per mesh, otherwise.

### sum_factorisation.py: `_probe_form`
- Each draw perturbs every float leaf of the model (as the fast engine's
  zero-pattern probe does) and takes random jets; an entry of ``D`` zero in
  every draw is structurally zero. ``D`` is declared constant (Kronecker)
  only when it is the same

- - at one random point of every cell in three draws, then
  - at every quadrature point of every cell (the only points the operator
    reads) in two more draws, when there are at most
    :data:`POINT_CHECK_LIMIT` of them; beyond, only when ``D`` is
    structurally constant (:func:`_structurally_constant`), at a random
    sample of :data:`POINT_CHECK_SAMPLE` points in two draws;
  - and, on a mapped layout, when the geometry (``M`` and ``det J``) is the
    same at every quadrature point (:func:`_geometry_summary`, all points).

- Anything else is ``"points"``: a coefficient that varies where the draws
  do not look gives a slower operator, never a wrong one. On a mapped
  layout the kept entries are those of ``M^T D M``, ``M``'s support taken
  over every quadrature point. A stable plan (a container's patch) is
  ``"points"`` and folds with the structural support of ``M``, so that the
  plan depends on the discretisation and the form only.

### sum_factorisation.py: `_group_kept`
- :func:`_probe_form`'s stable probe on every patch at once: the same three
  draws (model perturbed, a random point per cell and random jets, the
  points and jets of the per-patch probe), all patches in one compiled call
  per draw, the union of their zero patterns folded on the structural
  support of ``M``. A coefficient that vanishes on some patches only keeps
  its entries: the kept entries are those of the patch-by-patch plans
  together.

### sum_factorisation.py: `_shared_kept`
- When the patches share one model and the form reads neither its cell
  (``current_cell_context``: a region, the cell index), nor a known field,
  ``D`` is one function of the point and the jets on every patch: the
  probe evaluates it with the first scheme at a random quadrature point of
  every cell of every patch (their images kept by the cell family,
  ``cell_points``), ``SHARED_PROBE_CHUNK`` points per call. One program for
  the container, where :func:`_group_kept` compiled one per patch
  structure (18 on the JET wall mesh, galerkin NOTES).

### sum_factorisation.py: `_structurally_constant`
- Whether ``D`` reads neither the point, nor the jets, nor a field, nor the cell.

- ``D`` evaluated at every cell with a NaN point, NaN jets and every static
  field (a coefficient ``x -> value``, a region value) read as NaN
  (``static_fields_as_nan``), the model unperturbed: a dependence on the
  point, the jets or a coefficient's value makes it NaN, one on the cell
  makes it differ between cells. A form reading a known field is not
  structural. Not seen: a comparison of the point written in the form
  itself (``where(x < a, ...)`` outside any field), which the sample of
  :func:`_probe_form` looks for.

### sum_factorisation.py: `_point_check`
- Returns ``(max |D - D_0|, max |D|, entries ever non-zero)``, reduced batch
  by batch (the whole ``D`` of a large space is not kept).

### sum_factorisation.py: `_physical_flux`
- Physical point ``x`` and jets ``(k, n_jet)``; ``y`` the unit-cell point,
  handed to the form on a mesh that asks for it (its cell context).

### sum_factorisation.py: `_jet_map`
- ``u(x) = u_hat(F^-1(x))``: ``grad u = J^-T grad u_hat``; at order 2,
  ``H = J^-T (H_hat - sum_m (grad u)_m d^2 F_m) J^-1``, upper triangles.

### sum_factorisation.py: `_reads_curvature`
- On a mesh evaluated at unit-cell points (a block patch) the basis is read
  through ``local_inverse_expansion``: first order by default, affine in
  ``x``, so its Hessian is ``J^-T H_hat J^-1`` without the term of the map's
  second derivatives; ``inverse_expansion_order = 2`` adds it. Elsewhere the
  inverse map is exact.

### sum_factorisation.py: `_geometry`
- At order 2, ``M`` reads the map's second derivatives exactly when the
  general path's Hessians do (:func:`_reads_curvature`), so the two paths
  are the same discretisation on a block patch of either expansion order.

### sum_factorisation.py: `_contract`
- ``t`` is ``(C_0, ..., C_{d-1}, m_0, ..., m_{d-1})`` and ``table``
  ``(C_axis, q, n)``: forward maps ``n -> q`` there, backward ``q -> n``.

### sum_factorisation.py: `_global_fd_data`
- Per axis ``K_a V_a = M_a V_a Lambda_a``, ``V_a^T M_a V_a = I``, the held 1D
  indices (``lines``, identity rows) decoupled; the inverse is ``(x) V_a
  diag(1 / (c_0 + sum_a c_a lambda_a)) (x) V_a^T`` on the free DOFs. With
  ``scaled``, ``S`` with ``S^2 = diag(K) / diag(A)`` makes it ``S K^-1 S``:
  the operator's own diagonal in place of the model's (a varying
  coefficient or geometry).

### sum_factorisation.py: `_generalised_eigh`
- Through the Cholesky factor of ``M`` after a symmetric diagonal scaling
  (a Hermite-Bezier mass spans the powers of ``h`` of its derivative DOFs).

### sum_factorisation.py: `_band_matrices`
- Row ``g``, band ``o``: the entry ``(g, g + o - w_a)``, summed over the 1D
  cells.

### sum_factorisation.py: `_points`
- Physical points on boxes, unit-cell points on a mapped layout.

### sum_factorisation.py: `_all_jets`
- ``theta`` is ``(n_cells, nb, k)``.

### sum_factorisation.py: `_flux_and_tangents`
- ``N`` and ``D`` folded with the geometry on a mapped layout (``M^T N det
  J``, ``M^T D M det J``). ``tangents``: ``"none"``, ``"points"`` (``D``
  at every point, ``(P, k, n, k, n)``) or ``"one"`` (``D`` at the first
  point, a constant form and geometry).

### tensor_assembly.py: `_same_tensor_rule`
- ``tensor_mesh`` gives two Gauss factors one ``UnitSquareTensorized`` of
  the larger order; when both factors have that order and rule, it is the
  product rule, points in the same order (first factor's axes slowest).

### tensor_assembly.py: `_known_fields_of`
- One point of the form evaluated while ``known_field`` records its calls;
  those on another space keep their own (cell-by-cell) path. ``jet`` is
  the trial jet the point is read with (a scalar one of order 1 by
  default).

### tensor_assembly.py: `_same_space`
- By value: a time scheme's known stages live on a copy of the stage space
  (another ``TensorBasis`` object). Compared by identity they took the
  cell-by-cell path, the dense product basis at every point: 35 s a step
  and 13 GB at 33 modes on the JET section, against 0.4 s.

### time_discrete_fe_scheme.py: `_weight_factor`
- A float (or int) is returned as-is (the scaled pairing); a callable
  ``x -> scalar`` is wrapped as a field, giving the field-weighted pairing
  (e.g. a porosity); a constant callable is equivalent to the float.

### time_discrete_fe_scheme.py: `_mass_form`
- A weight may be a float (scaled pairing) or a callable ``x -> scalar``
  (field-weighted pairing, e.g. a porosity); ``None`` is all ones.

### time_discrete_fe_scheme.py: `_RKStageWeakForm._mass`
- The spatial form's own ``mass_form`` when it defines one (read through
  this stage's accessor, like its other terms), else the L2 pairing.

### time_discrete_fe_scheme.py: `_RKStageWeakForm._inner`
- The ``_eval_*`` wrappers inject an accessor on the stage form only; a
  spatial form holding a field (an approximation space, read through
  ``get_fields``) would otherwise look it up on the outer scheme.

### time_discrete_fe_scheme.py: `TimeDiscreteFEscheme._make_template`
- Shared by every copy of this scheme (a ``StaticRef``), so it must hold
  no tracer: built from ``stage_pde`` with its traced leaves replaced by
  numpy stand-ins (the copies set their own ``pde``), under
  ``ensure_compile_time_eval``. Prepared now, while its spaces are
  concrete: a copy made inside the traced time loop could not prepare,
  and would then change structure between a stage solve and its adjoint
  (see the NOTES).

- Prepared on an implicit stage when there is one: the fast plan is
  read off the form it is prepared on, and a mass-only stage (``a_ii =
  0``, the first one asked for) has fewer terms, so a plan prepared on it
  dropped the spatial operator's couplings from every later stage's
  blocks (see the NOTES).

### time_discrete_fe_scheme.py: `TimeDiscreteFEscheme._template_stage_pde`
- Its form reads the mass and the spatial operator, the superset of
  every stage's terms.

### time_discrete_fe_scheme.py: `TimeDiscreteFEschemeContainer._make_template`
- Prepared on an implicit stage when there is one (its form reads the
  mass and the spatial operator: the stable plans keep both patterns),
  then the model is dropped: each stage sets its own.
