# basis: reasons moved from private docstrings

Moved when the docstrings of private functions became one line (architecture
audit, batch 4); the code did not change.

### analytic_bases.py: `_taylor_table`
- One compiled program per ``(order, dim, out_dim)`` and input shape when
  called eagerly (see :func:`scimba_jax.lagrange.tensor_table`); inlined
  inside a trace.

### analytic_bases.py: `_bspline_scalar_from_reference`
- ``d_axes[d]`` selects the D-spline normalisation of the factor of axis
  ``d`` (a reduced direction); ``None`` keeps the B-splines everywhere.
  ``reduced[d]`` marks the density axes (degree one below the H1 degree): it
  only matters on a patch with non-uniform breaks, where those factors carry
  ``phi'`` (basis/spline_patch.py).

- On a reparametrised patch the breaks are dynamic leaves (possibly traced):
  every factor is then Cox-de Boor on the traced knots
  (``splines.cell_rows``, equal to the host rows to 1e-13), so one program
  serves every patch of one knot pattern, whatever its break values.

### analytic_bases.py: `_vector_span_degrees`
- RT_k: ``k+2`` in the component's own direction, ``k+1`` in the others
  (``Q_{k+1,k,k} x ...``). Nedelec_k (first kind, ``dim = 3``): ``k+1`` in its
  own direction, ``k+2`` in the others (``Q_{k,k+1,k+1} x ...``).

### analytic_bases.py: `_vector_span`
- Component blocks end to end, each in C order (first direction slowest).

### analytic_bases.py: `_moment_row`
- The DOF is ``scale * int v_component(x) prod_d P_{degrees[d]}(x_d)``, where
  the coordinates in ``fixed`` are set to 0 or 1 (the entity the moment lives
  on) and the others are integrated over ``[0, 1]`` against shifted Legendre
  polynomials. The products are taken in the order: scale, fixed coordinates,
  integrated ones (the 2D matrix is reproduced bit for bit).

### analytic_bases.py: `rt_moments`
- Faces in the order ``(-x0, +x0, -x1, +x1, ...)`` (local face ``2 a + s``);
  on a face, ``(k+1)^(dim-1)`` moments against ``prod_t P_{j_t}(x_t)`` over the
  tangential axes in increasing order, C order. Interior: component ``c``
  against ``P_{k-1}`` in ``x_c`` and ``P_k`` in the others, component by
  component, C order.

### analytic_bases.py: `nedelec_moments`
- Edges: local edge ``4 a + 2 s_b + s_c`` is parallel to axis ``a``, at
  ``x_b = s_b``, ``x_c = s_c`` (``b < c`` the two other axes), tangent
  ``+e_a``; ``k+1`` moments of ``v_a`` against ``P_j(x_a)``. Faces (local face
  ``2 a + s``, tangential axes ``t1 < t2``): moments of ``v_t1`` against
  ``P_i(x_t1) P_j(x_t2)``, ``i <= k``, ``j <= k-1``, then of ``v_t2`` against
  ``i <= k-1``, ``j <= k``, C order. Interior: ``v_c`` against ``P_k`` in
  ``x_c`` and ``P_{k-1}`` in the others. No normal enters: every DOF is a
  tangential (or interior) moment along increasing axes.

### analytic_bases.py: `_reference_vector_shape_functions`
- The dimension is that of ``x_ref``. Each component's monomials are a tensor
  product of 1D powers, so they are built by outer products (no gather) and
  contracted with that component's block of coefficients only. Compiled as
  one program per ``(order, kind)`` and input shape when called eagerly
  (577 single-operation programs over the test suite before); inlined
  inside a trace.

### analytic_bases.py: `_reference_nedelec_shape_functions`
- 2D: RT rotated by a quarter turn (``R(a, b) = (-b, a)``), glued by
  ``FaceDofMap``. 3D: the hexahedral element of ``nedelec_moments``, glued
  by ``EdgeDofMap``.

### analytic_bases.py: `_check_vector_element`
- On a surface mesh the vectors live in the ambient space (tangent to the surface).

### continuity.py: `_cell_basis_jets`
- ``counts`` ``(m, d)``: the cells per direction of each point's patch, so
  that points of every patch of the family share one call.

### continuity.py: `_many_basis_jets`
- The points of every request whose space has a cell family
  (:class:`VariablesPatchSpace`, ``meshes/cell_family.py``) go through
  :func:`_cell_basis_jets` together, ``JET_CHUNK`` at a time; the others
  through their own ``basis_jets``.

### continuity.py: `_many_map_jets`
- The maps of one padded structure (``padded_fields``, the same static
  function) are stacked, ``MAP_ROWS`` rows of ``MAP_ROW`` points at a time
  (a request split over rows), through :func:`_rows_map_jets`: one shape,
  one program per structure, for every interface of every level. A space
  that overrides ``map_jets``, or a map with traced leaves, keeps its own.

### continuity.py: `_physical_jets`
- ``grad_x = J^{-T} grad_y``; ``H_x = J^{-T} (H_y - sum_c (grad_x)_c H F_c) J^{-1}``.

### continuity.py: `_newton_on_side`
- ``jets`` is ``space.map_jets(y)`` at the returned points; None when the
  images stay farther than ``SAME_CURVE_TOL * scale`` from ``x``.

### continuity.py: `_interface_rows`
- ``y_a``: the sample points of side ``a`` (:func:`_side_points`); ``fit``:
  the interface's affine change of parameter (``InterfaceGluing.fit``), the
  start of the matching of side ``b``'s points; ``known``: ``(jets_a, y_b,
  jets_b, basis_a, basis_b)`` when evaluated already
  (:func:`_batched_interface_rows`).

### continuity.py: `_batched_side_b`
- The two answers :func:`_matched` takes without iterating (the identity
  change of parameter, then the affine one of the gluing data) are tried
  for every interface at once; the others go through :func:`_side_b_points`.

### continuity.py: `_batched_jets`
- Every interface's maps and local functions evaluated together
  (:func:`_many_map_jets`, :func:`_many_basis_jets`): one interface at a
  time it was thousands of compiled calls per level, 7 s of the JET
  multigrid set-up (basis NOTES, "Constraint rows in few calls").

### continuity.py: `_numerical_rank`
- Values above ``threshold * band`` are kept and below ``threshold / band``
  dropped; between the two (the band), the split is at the largest gap
  ``sv[k - 1] / max(sv[k], threshold / band)``: a value below the band
  counts as the band's floor, so that the rounding-level values under it
  (1e-16) never make the band's smallest value look independent. With a
  clean gap about the threshold this is ``count(sv > threshold)``.
  Constraints built from a geometry glued to a finite accuracy (a ratio
  constant to 1e-10, say) have rows that are dependent only to that
  accuracy: their singular values straddle a fixed threshold, and one
  kept at 1.2e-10 against 1e-10 gave weights of 1e16 in ``E``
  (flux-aligned meshes, basis NOTES). The rule leans to dropping a value
  in the band (a constraint then holds to the band's accuracy only); the
  a posteriori check of :func:`continuity_extraction` guards it.

### continuity.py: `_clean_rows`
- The rows a strip implies on its separator act on the strip's two ends
  separately in exact arithmetic, but a basis of their space mixes the
  ends, at rounding level (1e-13) at best, which couples every vertex
  cluster of a mesh into one. So the space is intersected with each
  group's coordinates (``V_g = V n span(e_g)``: the left null space of the
  other columns); when those intersections add up to ``V`` they replace
  it (the cross terms dropped are rounding). Then each block is put in
  reduced form on pivots chosen by column-pivoted QR.

### continuity.py: `_greedy_rows`
- A row counts as independent of those chosen when what is left of it
  after projection is above ``rel`` times the largest row norm.

### continuity.py: `_dense_columns`
- The entries are added into zeros in storage order (as ``toarray``) and
  each block is its own C-ordered array: a block sliced out of one dense
  array is a strided view, and LAPACK and the products then round
  otherwise (31 masters swapped in ``E``, basis NOTES).

### continuity.py: `_rows_of_groups`
- Returns ``(rows of each group, rows of none)``; a row touches at most one
  group (the groups are components, or parts of a dissection).

### continuity.py: `_flat_solve`
- With ``dissect``, a group larger than that is cut by graph bisection
  first (:func:`_reduce_separator`).

### continuity.py: `_split`
- First by interface (the separator is then the local DOFs touched by two
  interfaces or more: the vertex clusters), then along an interface by
  bisection of the sampling position. With a priority, a part's preferred
  DOF (a Dirichlet DOF) that shares a row with the separator joins it:
  the separator is decided first, and would otherwise take as master a
  DOF that the preferred one should have been (measured: the Dirichlet
  DOFs next to a re-entrant corner became slaves of interior masters).

### continuity.py: `_split_by_labels`
- The second half of :func:`_split`, shared with :func:`_graph_split`.

### continuity.py: `_graph_split`
- For a separator that the sampling places cannot cut (its rows are
  implied by the parts, without a place): each row is labelled by the
  half of the order its last DOF falls in, then as :func:`_split`.

### continuity.py: `_reduce_separator`
- The parts first, then the separator of the separator, recursively
  (:func:`_graph_split`); the leaves are appended in that order, so the
  down pass decides each separator before the parts it separates.

### continuity.py: `_snap`
- The weights of a permutation come out of the solves to rounding (up to
  1e-10 on C^2 HB rows, scaled by ``h^2``); snapped, the operator is the
  table it is. The guard keeps a genuine weight close to 1 (a ratio
  ``1 + 1e-11``) from being rounded away: the snap is undone when it
  makes the constraints' residual grow.

### continuity.py: `_given_gluing`
- Gluing data handed to :func:`continuity_extraction`, checked against the specs.

- An interface that is not classified (order 0) keeps the record's affine
  change of parameter only.

### continuity.py: `PatchSpace._stacked_map`
- What :func:`_many_map_jets` stacks with the maps of other patches.

### derham.py: `_derivative_of_jacobian`
- Returns ``(..., 1)`` for ``div`` and the 2-D scalar ``curl``, ``(..., 3)``
  for the 3-D ``curl``.

### derham.py: `_is_vector_element`
- A nodal, broken or scalar spline space (H1, L2 member) is not a vector element.

### derham.py: `_candidate_operators`
- The spaces cannot say which complex they belong to (in 2-D one face map
  serves RT and Nedelec), so every candidate is fitted and the one with a
  zero residual wins.

### derham.py: `_cell_derivatives`
- A nodal source is differentiated as a scalar (``grad``, ``rot``), a vector
  element through its Jacobian (``curl``, ``div``); both signed.

### dof_map.py: `_node_positions`
- ``nodes[idx]``: numpy for a concrete mesh, the array namespace for a traced one.

- A scheme built inside a ``jit`` that takes the mesh as an argument (a
  ``ParametricProblem`` whose ``build`` makes the scheme) sees traced nodes;
  the Dirichlet data are then evaluated at traced positions.

### dof_map.py: `_window_connectivity`
- The sliding windows of a tensor B-spline factor per axis, flat indices in
  the ``per_dir`` grid.

### dof_map.py: `_symmetry_index`
- Rows matching none (a boundary face's unused entry) read 0.

### dof_map.py: `_moment_symmetries`
- The moments of an entity (an edge or a face of a hexahedron, a face of a
  quadrilateral) come in blocks, each in C order on its own grid of Legendre
  indices ``r`` (one index per tangential axis). A block is either a normal
  moment (``component = -1``: RT) or the moment of a tangential component
  (``component = k``, the component along tangential axis ``k``: Nédélec).

- A cell that sees the entity through the symmetry ``(perm, flip)`` (its axis
  ``k`` is the owner's axis ``perm[k]``, reversed if ``flip[k]``; the
  convention of ``UnstructuredMesh.face_unit_cell_points``) reads its moment
  ``r`` of block ``b`` as the owner's moment ``l``, ``l[perm[k]] = r[k]``, of
  the block whose component is ``perm[component_b]``; with the shifted
  Legendre parity ``(-1)^r[k]`` on each reversed axis and a ``-1`` when the
  component's own axis is reversed. Basis NOTES.md, "RT and Nedelec on the
  hexahedron".

### dof_map.py: `_unstructured_face_ids`
- The face DOFs are numbered by face, so the face index is what a face map
  needs (``_boundary_faces_of`` gives ``(cell, local face)`` instead, and
  also serves meshes built without a face table, which a face map cannot).

### dof_map.py: `_unstructured_cell_edges`
- An edge is keyed by its two corner nodes (global ids, sorted), so two cells
  agree on it whatever their local numbering; its global orientation runs
  from the lower node id to the higher (meshes NOTES.md, "Local numbering
  conventions"). Vectorised: one ``dedupe_rows`` over all ``12 n_cells`` local
  edges.

### dof_map.py: `_structured_entity_shapes`
- A face normal to axis ``a`` sits on the node grid in ``a`` and on the cell
  grid elsewhere (the DG face numbering of ``Mesh``); an edge along ``a`` is the
  opposite statement.

### dof_map.py: `_structured_cell_faces`
- ``(-x0, +x0, -x1, +x1, ...)``: the numbering of ``Mesh`` (faces normal to
  axis ``a`` from ``faces_stride[a]``, C order on their grid).

### dof_map.py: `_structured_cell_edges`
- Global edge of the 12 edges of every hexahedron, ordered ``4 a + 2 s_b + s_c``.

- Edge ``4 a + 2 s_b + s_c`` runs along axis ``a`` at ``x_b = s_b``, ``x_c = s_c``
  (``b < c`` the two other axes). Edges along ``a`` are numbered C order on
  their grid (cells along ``a``, nodes elsewhere), from ``offsets[a]``.

### dof_map.py: `_entity_midpoints`
- Physical midpoint of structured faces (normal to ``axis``) or edges (along it).

- The logical domain is the unit hypercube.

### dof_map.py: `_first_of_class`
- Transitive merging (an O-grid corner is shared by three patches, a box
  edge by four, but each appears only in pairwise interfaces), as connected
  components of the graph whose edges are the identified pairs.

### dof_map.py: `_glue_entities`
- An occurrence is one patch's entity, listed by its corners' global vertex
  ids in the patch's own tangential frame. Two occurrences with the same
  corner set are the same entity; the first one (in patch order) owns it and
  gives its frame, the others are matched to it by a symmetry of the entity
  (:func:`~...meshes.unstructured_mesh.match_symmetries`).

### extraction.py: `_stacked_device`
- Stacked inside a trace, the per-patch arrays would enter the program one
  by one (thousands of constants and one stack per call site); stacked
  here, concretely, a group enters it as a single array.

### extraction.py: `_joined_device`
- What :func:`_stacked_device` is for a group, for patches of any sizes;
  ``column``: shaped ``(n, 1)``.

### extraction.py: `_nonzero_pattern`
- ``None`` when the weights are traced (the caller passes ``pattern``).

### extraction.py: `ExtractionOperator._joined_groups`
- ``None`` when the groups go one at a time (a factor, a product layout,
  a single group).

### hermite_bezier.py: `_derivative_tensors`
- Each level differentiates the one below and hands the lower orders on
  as auxiliary outputs (``jacfwd(..., has_aux=True)``), so every order
  comes from a single chain of ``depth`` forward passes. ``D^k fn(x)`` has
  ``fn``'s output shape followed by ``k`` axes of the input.

### hermite_bezier.py: `_derivatives_at`
- Every multi-index ``q <= orders`` (C order) is evaluated at every row and
  each row picks its own by a gather: shapes are uniform and nothing depends
  on the values of ``slots``, which is what torch.compile needs (it traces
  the numpy of the DOF map instead of running it; grouping the rows by
  ``q`` gave data-dependent shapes there). All of them come from one
  nested chain of ``sum(orders)`` forward passes (:func:`_derivative_tensors`).

### hermite_bezier.py: `_taylor_tables`
- Polynomials are coefficient vectors over the multi-indices ``a <= order``
  per axis (C order, ``P = (order + 1)^dim``). Returns ``(product, gammas,
  factorials)``: ``product[i, j, k] = 1`` when ``a_i + a_j = a_k`` (the
  truncated product, an ideal: terms above ``order`` on an axis never come
  back), the multi-indices ``gamma`` of the outer function's derivatives
  (``|gamma| <= dim * order``, over the map's ``dim`` components) and
  ``a!`` per coefficient.

### hermite_bezier.py: `_map_taylor`
- A patch map that is one :class:`~scimba_jax.mapping.field_mapping.FieldPatchMapping`
  gives its jets in closed form (its 1D factors' derivative tables); any
  other map goes through one nested forward chain.

### hermite_bezier.py: `_composed_derivatives`
- Truncated Taylor arithmetic: ``F(y + h) = x + delta(h)``, and
  ``fn(x + delta) = sum_gamma D^gamma fn(x) / gamma! delta^gamma`` with
  the products of :func:`_taylor_tables` (a few static contractions).
  The map's jets come from :func:`_map_taylor`, the datum's derivatives
  from one chain of ``dim * order`` forward passes of ``fn`` alone: the
  map is never differentiated by nested forward mode (its jaxpr grew by a
  factor of about 4.5 per level, NOTES).

### hermite_bezier.py: `_pulled_back_derivatives`
- The derivatives of the composition come from truncated Taylor arithmetic
  (:func:`_composed_derivatives`): the map's jets once, the datum's
  derivatives once, per point.

### hermite_bezier.py: `_composed_at`
- The jets are taken once per distinct point ``y`` (a vertex holds
  ``(n + 1)^(dim - 1)`` Dirichlet rows of one side, and a corner those of
  two sides), and each row reads its point ``rows[r]`` and slot.

### hermite_bezier.py: `_cached_datum`
- The cache needs the datum and the map as jit arguments: a datum that is
  a bound method of a pytree (``Dirichlet.value``) passes its owner as a
  pytree and its function as a static value; a plain function is static
  whole. A map that is not a ``ScimbaPytree`` keeps the direct path.

### singular_points.py: `_row_scale`
- As the interface rows: a derivative row does not dominate.

### singular_points.py: `_directions`
- The sampling places of a pole's rows: the samples all sit at the pole,
  their radial directions tell them apart.

### spline_multipatch.py: `_model`
- ``cache=False`` for a traced weak form: the global cache would hold its
  tracers after the trace. ``out_dim = 2``: a vector H1 member (zero datum
  of two components).

### spline_multipatch.py: `_saddle_model`
- With ``sigma`` (an H(div) velocity) the normal trace is held at zero and
  the tangential one of the datum is Nitsche's, under ``"0/boundary <side>"``.

### tensor_basis.py: `TensorBasis._factor_at`
- Through its preimage when it has a logical evaluator; otherwise at
  the physical point itself, which a physical basis (Taylor) reads
  without inverting the map.

### traced_continuity.py: `_structural`
- A physical row of order ``j`` combines the parametric jets of orders
  ``j`` (value: 0; gradient: 1; Hessian: 1 and 2) with geometry factors,
  so it is zero for every geometry where those jets are (a function that
  vanishes on the side, to rounding).

### vertex_extraction.py: `_sparse_block`
- Dense, the rows of 1929 elements over 8 892 frame DOFs took 2.2 GB, a
  refinement of them 35 GB (a flux-aligned HB mesh, basis NOTES).

### vertex_extraction.py: `_edge_owners`
- A side collapsed onto one vertex (the side of a pole) is no edge.

### vertex_extraction.py: `_one_edge`
- At an end on a pole nothing is checked and ``rho`` is the other end's: the
  pole's rows follow the geometry (``u_t = 0``, ``u_s = b . F_s`` on both
  sides), so the cross derivatives agree there when the geometry is ``G^1``.

### vertex_extraction.py: `_pole_rows`
- ``u`` has ``u_t = 0`` along the collapsed side, ``u_r = b . F_r`` and
  ``u_{rt} = b . F_{rt}`` (``r`` the radial axis, the second derivative of
  ``F`` along the collapsed axis vanishes with ``F_t``): linear in the
  value ``u_0`` (slot 0) and the gradient ``b`` (slots 1, 2).

### vertex_extraction.py: `_one_refinement`
- New vertices carry the frame of one element touching them (the owner):
  its child-scale derivatives along its axes, so its children read them
  with the identity. A child at a coarse vertex reads the coarse frame
  with the factors halved per order (``(1/2)^p B``: the child's axis is
  half the parent's). A child of the other element on an edge reads the
  owner's frame through the edge's factors: ``tau^p`` along the edge
  (``tau = +-1``, the orientation) and ``rho^p`` across it (``rho`` the
  constant normal-factor ratio of a ``C^1`` edge, plan 2.6), the
  directions mapped accordingly.
