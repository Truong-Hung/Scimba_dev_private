# schwarz: reasons moved from private docstrings

Moved when the docstrings of private functions became one line (architecture
audit, batch 4); the code did not change.

### coarse.py: `_galerkin_columns_eager`
- ``chunk`` unit vectors at a time: the set-up holds ``(chunk, n_fine)``
  arrays, not ``(n_coarse, n_fine)``.

### coarse.py: `_smallest_pairs_numpy`
- The full ``eigh`` of every subdomain op by op cost the first GenEO set-up
  1.6 s of compilations at 1 089 DOFs; ``subset_by_index`` computes only
  the pairs kept.

### coarse.py: `_constant_by_gathers`
- Its left inverse reads the frame weights, which are traced inside a solve;
  the constant field is read off the gather rows instead (topology and
  signs, numpy): a vertex point is a gather row of weight 1 in every element
  (``B[0, 0] = 1``), and the frame vectors, which no gather row reads, are
  zero in the constant (its derivatives vanish).

### coarse.py: `_coarse_probes`
- ``E``'s pattern from those of ``Z`` (the blocks) and ``A`` (the
  triplets' rows and columns, else ``coupling_edges``); its columns
  coloured so that no row of ``E`` meets two columns of a colour (a
  distance-2 colouring): ``Z^T A Z 1_c`` then holds column ``j`` of colour
  ``c`` on its pattern.

### coarse.py: `_galerkin_probed_eager`
- The probes go by batches of about :data:`PROBE_BYTES` (``lax.map``): all
  of them at once held ``(n_probes, n_dofs)`` intermediates, 0.5 GB of the
  GDSW set-up at 118k DOFs and 115 probes (schwarz NOTES, "GDSW
  extensions by banded solves").

### coarse.py: `_block_state`
- Concrete values and operator triplets: ``E`` by a sparse product in
  scipy. Otherwise by coloured probes (compiled when the operator is a
  concrete pytree, traced inside a trace).

### coarse.py: `_gdsw_topology`
- Interface: the free DOFs held by the cells of two seeds or more; the
  classes group them by the set of seeds holding them, split into parts
  connected through the cells (vertices and edges in 2D, faces too in 3D).
  Interior of a seed: the free DOFs only its cells hold. Each seed's local
  system is its closure block, the rows outside the interior replaced by
  the identity, so that ``A_II X_I + A_IG Z_G = 0`` and ``X_G = Z_G``.

### coarse.py: `_harmonic_extension`
- The interior systems are read entry by entry off the operator's triplets
  (:func:`.local.coo_lookup` on the closures), symmetric ``[[A_II, 0], [0,
  I]]`` with ``-A_IG Z_G`` moved to the right-hand side, and factored as
  block tridiagonals in reverse Cuthill-McKee order
  (:func:`.local.banded_entry_solve`, a batch of seeds at a time): ``3 n_b
  m^2`` numbers per seed, where the dense closure blocks were ``w^2`` (and
  three copies of them in the set-up). Concrete or traced values (a
  preconditioner built inside the solve), same structure, computed once on
  the host.

### frequencies.py: `_section_operators_body`
- The tangent ``D`` of the pointwise flux in the trial jet (value,
  section gradient, angle derivative) at each section point, averaged over
  the factor's points (or read at its first point), contracted with the
  section's tables.

### frequencies.py: `_refresh_all`
- Each frequency's values are cast to ``precision`` inside the map: the
  double-precision set of every frequency never exists at once.

### frequencies.py: `_shared_slots`
- After the mass normalisation ``A_l = S_00 (x) I + S_11 (x) G_11(l) +
  (first-order terms)``. Rotating the slots by the eigenvectors ``V_l``
  of ``G_11(l)`` (orthogonal: the mass stays ``I``) makes the second term
  ``S_11 (x) diag(lambda)``; the shared cycle of ``S_00`` is then divided
  by ``1 + lambda rho``, ``rho = tr S_11 / tr S_00`` (the angle stiffness
  against the angle-free operator, on the diagonal): the high slots of a
  periodic Lagrange factor (its intra-cell oscillation, ``lambda`` of
  order ``1 / h_phi^2``) are no longer solved as if they were angle-free.

### frequencies.py: `_shared_cycle`
- Along each frequency's slots ``V_l``, divided by the slot's shift
  (:func:`_shared_slots`).

### local.py: `_generated_lookup`
- ``n_patch * width^2`` binary searches, in batches of patches.

### local.py: `_fill_blocks`
- The summed entries as a CSR: a batch of patches reads the rows of its
  DOFs and keeps the columns that fall in the patch (a slot table of the
  batch, ``(batch, n_dofs)``). One gather per stored entry of the rows,
  against ``width^2`` binary searches per patch (2.5 s against 0.3 s for
  the 4096 closures of 100 DOFs of a 3D C^1 spline product).

### local.py: `_inverse`
- Half the cost of LU (0.33 against 0.60 s at 3 311); symmetric to 1e-13
  relative, its lower triangle is read (the difference is rounding).

### local.py: `_non_identity_slots`
- The padding of a stack of patches of different sizes is an identity on
  the padding slots (``_pad_identity``): such a slot is decoupled, its
  inverse is 1, and inverting the block at its full width cost the cube of
  the widest patch for every patch (25 Schwarz blocks padded to 3 351 on
  JET's wall mesh, the median 1 017: solvers NOTES).

### modes.py: `ModeBlocks._entries`
- Entry (row ``(k', j')``, column ``(k, j)``) of a mode is the probe
  ``(colour(k), kind(j))`` read at ``(k', j')``. Where a mode has one
  function, its second slot reads zero.

### neumann.py: `_container_spread`
- ``X_c`` (``(n_cells, size, w)``) maps the cell's local DOFs to the slots
  of its row in the stacked cell table of ``Subdomains`` (the rows of
  ``E_p``, the weights traced with ``E``; repeated slots, the padding,
  carry zeros). Patches in increasing order.

### neumann.py: `_container_cell_blocks`
- A cell of patch ``p`` with element matrix ``A_c`` on its local DOFs
  holds ``X_c^T A_c X_c`` on the global DOFs its rows of ``E_p`` read
  (``X_c`` those rows, in the order of the cell table): a signed
  permutation gives the element matrix itself, a weighted ``E`` (C^1
  gluing, vertex frames) spreads it over the interface DOFs. The table is
  the stacked one of ``Subdomains`` (padded with each row's first DOF,
  whose repeated slots carry zeros).

### neumann.py: `_container_cut_masses`
- A cut face separates a cell of the patch from a cell outside: inside a
  container patch (its mesh's interior faces) or across a patch interface
  (the block mesh's interface traces). Its mass ``int_F phi_i phi_j`` is
  computed on the cell's own patch (its basis at the face's points) and
  spread through the cell's rows of ``E_p``, ``X_c^T M X_c``, so that a
  weighted ``E`` (C^1 traces, derivative DOFs) is read like the cell
  blocks.

### neumann.py: `_face_mass`
- For a vector element (RT, Nedelec) the pairing of its ``trace``: the
  normal one ``(phi_i . n)(phi_j . n)`` (H(div)), the tangential one
  ``(phi_i x n) . (phi_j x n)`` (H(curl)), or the whole vectors (None); the
  local functions carry the cell's orientation signs.

### neumann.py: `_scatter_pairs`
- ``n`` is padded with zero blocks to a coarse ladder of sizes: the calls
  for the successive chunks of patches share their compiled programs.

### patches.py: `_bisection_seeds`
- Computed from the concrete nodes, keyed by the cells and the nodes (a
  rotated mesh is another decomposition), and recorded as the latest one
  of its cell table. Under a trace (a set-up inside a differentiated or
  batched solve) the nodes are tracers: the latest bisection of the same
  cells is read back, the one ``Schwarz.prepare`` computed on the
  concrete scheme before the solve.

### patches.py: `_merged_seeds`
- Each subdomain sits at its first block's position.

### refresh.py: `_slot_of`
- One binary search among the patches' sorted DOFs, offset by patch;
  ``patch`` broadcasts against ``columns``.

### refresh.py: `_rows_plan`
- ``(rowpos, local, over)``: the rows of one patch table (a :class:`LayoutPlan`).

- The rows of the operator at every slot of ``idx``, their first ``k``
  entries padded and the rest spilled by flat slot, in the order of
  :func:`~.local.patch_rows`.

### refresh.py: `_scatter_plan`
- Each entry's place in the flat ``(n w w + 1)`` blocks (the last one a
  dump for the columns outside the patch), and the slots' diagonal places
  (the padding's identity). Read from the plan, not made of iotas in the
  program: XLA folded those into constants as large as the blocks at
  compile time (solvers NOTES, "Structure and values: the refresh").

### refresh.py: `_star_plan`
- A dense inverse (non-symmetric stars): ``("dense", (scatter, padding))``.
  The bordered solver: ``("bordered", (entry, target, eye, eye_border),
  sizes, total)`` (:func:`_banded_plan`). No dense ``w x w`` block is
  made: the storage is the factor's.

### refresh.py: `_banded_plan`
- Every entry is sent to its place among the interior's banded blocks
  (diagonal, lower, upper, ``m x m`` each, in the set-up's order), the
  coupling ``C`` or the border block ``D``, or dropped (outside the patch,
  or ``A_{B,I}``: the solver reads ``C^T``). A plain banded LU is the case
  of an empty border.

### refresh.py: `_blocks`
- The dense ``R_i A R_i^T`` (padding an identity) scattered from the rows
  into a flat buffer at the plan's places (:func:`_scatter_plan`).

### refresh.py: `_banded_factor`
- The entries are sent to the interior's banded blocks (and ``C``, ``D``
  of a border, :func:`_banded_plan`); the interior is equilibrated and
  factored by :func:`~.block_tridiagonal.factor` in the set-up's order.

### refresh.py: `_bordered_factor`
- The interior's banded LU (:func:`_banded_factor`), ``W = B^-1 C`` and
  ``S^-1``.

### schwarz.py: `_apply_patches`
- Two layouts: ``(idx, scale, factor)``, the whole local solves weighted
  by ``scale = D_i w_i``; and ``(idx, rows_idx, scale, rows)`` for a
  restricted combination, only the rows of ``A_i^-1`` the patch owns
  (what the prolongation keeps: the rest of each local solve was computed
  to be multiplied by zero). Padded slots point to the scratch entry
  ``n_dofs``, which reads zero and is dropped.

### schwarz.py: `_owned_rows`
- None when the local solver keeps no rows (an LU) or every slot is owned.
  ``placed``: ``factor`` already holds the owned rows only (selected chunk
  by chunk while the patches were factored).

### schwarz.py: `_colour_groups`
- A colour of more than twice the mean colour size is split into
  consecutive groups of the mean size: the padded data then stay under
  about twice the patches' own (JET cell-list strips: 80 colours, one of
  317 patches for a mean of 34, 3.6 GB padded for 0.4 GB of factors). The
  patches of one colour are uncoupled, so applying them in several groups
  one after the other is the same sweep.

### schwarz.py: `_width_classes`
- A colour is padded to its widest patch. It is cut once, at the width that
  minimises ``n_wide w_wide^2 + n_narrow w_narrow^2``, when that stores at
  most :data:`WIDTH_SPLIT_SHARE` of the padded colour. The sweep applies the
  groups of a colour from the same iterate (:meth:`Schwarz._group_sweep`):
  the same sweep. At most twice the colours, whatever the mesh size
  (Schwarz NOTES, "Width classes").

### schwarz.py: `_group_solve`
- ``inverse`` holds ``D_i A_i^-1`` (:class:`SweepGroups`).

### schwarz.py: `_with_shared_block`
- A vertex of a decomposition into boxes is in ``2^dim`` subdomains; a DOF
  held by more (a pole, an extraordinary vertex) is coupled to all of
  them and smoothed by none in full. They are solved together, as one
  more block (with the scaling of :func:`_multiplicity_scaled`), when it
  is not wider than the widest block (solvers NOTES, "Multiplicity-scaled
  additive Schwarz").

### schwarz.py: `_star_blocks`
- A singular point (a pole, an extraordinary vertex) is a DOF held by more
  than ``2^dim`` subdomains. The subdomains cut the neighbourhood of such a
  point into as many pieces, with ``overlap`` cells between them; where the
  cells are thin around the point (a pole's cells: aspect ratio ``~ 1 / h``)
  that overlap smooths nothing along the ring, and the smoother's rate
  degrades as the mesh is refined (solvers NOTES, "Star blocks"). The star is
  one more subdomain per cluster of such DOFs: every cell holding one, grown
  by the rule's ``overlap``, closure DOFs.

### schwarz.py: `_multiplicity_scaled`
- ``W = diag(m^-1/2)``, ``m`` the number of patches holding a DOF: the
  inverse of the scaled block is ``W_i A_i^-1 W_i`` (the padding slots,
  an identity, keep a weight of one). Dense and sparse blocks alike.

### schwarz.py: `_pad_identity`
- The identity made inside the computation and selected by the
  ``(n_patch, width)`` mask: a numpy ``(n_patch, width, width)`` product is a
  constant of the compiled solve when the blocks are traced (56 MB of the
  76 captured on an 8 x 8 Helmholtz ORAS).

### schwarz.py: `_mesh_fingerprint`
- Two meshes with the same counts are different decompositions (a
  bisection reads the nodes): keyed by the counts alone, the second reused
  the first's patches (an ORAS then raised "needs the closure rule", a RAS
  ran on the other mesh's subdomains). Under a trace the nodes are
  tracers: the cells alone, marked, whose bisection is the latest one
  computed outside (``patches._bisection_seeds``). None for a mesh without
  stored cells (Cartesian: its index boxes depend on the counts only).

### schwarz.py: `_numbering_fingerprint`
- The bytes of a level's DOF tables (cell connectivities, extraction), a cache key.

- Two containers of the same size are different decompositions: keyed by
  the counts alone (a container has no cell count of its own), a spline
  H(div) container of 684 DOFs reused the patches of another layout of 684
  DOFs, and its multigrid took 205 iterations instead of 12 (basis NOTES,
  "Multipatch spline de Rham"). None when the tables are not concrete numpy.

### schwarz.py: `_device`
- Made contiguous first: torch keeps a numpy view's strides (the owned rows
  of ``complex_inverse`` are a ``moveaxis``), and every batched product
  then copied the whole factor (see NOTES.md).

### schwarz.py: `Schwarz._star_group`
- The star blocks ``R_i A R_i^T`` (not scaled by the multiplicity: the
  stacks keep theirs), solved on their own: a banded interior with a
  Schur complement on the border (concrete symmetric blocks), else the
  dense inverse (traced or non-symmetric blocks). The border is the
  singular DOFs, a few per star, so the storage is ``3 w m`` per star
  and not ``w^2``.

### schwarz.py: `Schwarz._extraction`
- Padded slots set to the identity. From the operator's patch blocks or
  its COO triplets the blocks of a range are made on their own (a chunk
  of the set-up never holds every dense block); probing makes all of
  them at once.

### schwarz.py: `Schwarz._fast_diagonalisation`
- ``(patchset, data)`` of the Kronecker local solver, or ``(patchset, None)``.

- Exact patch inverses read off a factorised Kronecker operator, for
  cell-closure patches (``KroneckerInverse``); ``None`` where they do not
  apply.

### schwarz.py: `Schwarz._patch_weights`
- A constrained singleton (an identity row) is solved exactly (1).

### schwarz.py: `Schwarz._placement`
- ``slots[p]`` is the row of the stored array patch ``p`` goes to,
  ``select(factor, first, last)`` keeps the part of a chunk's factors
  that is stored (the owned rows).

### schwarz.py: `Schwarz._groups_plan`
- The plan of :class:`SweepGroups` for this level, or None (stacked colours).

- Dense inverses (no banded LU, Kronecker or LU), Dirichlet local
  problems; with local residuals (:attr:`local_residual`, a linear
  sweep, concrete symmetric triplets) when their rows cost less than an
  operator application per colour, counted in stored entries; without,
  only up to :attr:`UNROLL_COLOURS` colours (every colour then applies
  the operator, unrolled).

### schwarz.py: `Schwarz._sweep_groups`
- ``rows``: the groups' operator rows when already made
  (:meth:`_side_work`).

### schwarz.py: `Schwarz._side_work`
- Neither reads the dense factors: they are made while the patches'
  blocks are factored (concrete set-ups of the sweep by groups only).
  The future gives ``(rows, star)``.

### schwarz.py: `Schwarz._banded`
- The blocks one patch at a time, sparse when the triplets give them
  (``source.sparse``), else dense and made sparse.
  The orders first (one block size for all, the largest
  half-bandwidth); unless ``forced``, kept when the LU stores at most
  ``BANDED_MAX_SHARE`` of an inverse; otherwise (or for traced blocks,
  whose order cannot be found on the host) None and
  ``patchset.solver`` is ``"inverse"``.

### schwarz.py: `Schwarz._try_banded`
- Wide dense inverses only (the restricted layout keeps rows of an
  inverse, which a banded LU does not have).

### schwarz.py: `Schwarz._sweep_colours`
- Only the sweep reads them: an additive or restricted combination skips
  the colouring (5 s of a 7 s setup with the 216-fold overlap of a
  quintic spline's cell closures).

### schwarz.py: `Schwarz._sweep`
- With the stars of the rule (``sizes`` of length 3), one more step:
  after the colours, or first in the adjoint (reverse) sweep.

### schwarz.py: `Schwarz._group_sweep`
- The iterate is carried padded (a zero at ``n_dofs``, which the padded
  slots read and, weighted zero, add nothing to). With local residuals
  each colour reads ``b_i - A_{i,:} u`` from its rows; otherwise it
  applies ``residual`` to the whole iterate, as the stacked sweep does.

### schwarz.py: `Schwarz._apply_config`
- The rule, coupling, transmission, model and coarse space only shape the
  set-up (their results are the state's arrays): kept in the static
  key, they made an ORAS, an ORAS on the shifted operator and a RAS of
  the same shapes three compilations of the same solve.
