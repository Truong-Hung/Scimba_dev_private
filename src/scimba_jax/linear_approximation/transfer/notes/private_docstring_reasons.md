# transfer: reasons moved from private docstrings

Moved when the docstrings of private functions became one line (architecture
audit, batch 4); the code did not change.

### hierarchy.py: `_inverse_diagonal`
- A scheme that reads its diagonal off the blocks (``diagonal_from_blocks``)
  skips the triplets: their index arrays, ``n_cells k^2`` integers, became
  constants of this executable (3D vector Q2 at 16^3: 0.68 s and 0.6 GB on
  the first call, 0.2 GB kept with the executable; NOTES).

### hierarchy.py: `_levels_from`
- ``finest``: the finest level when already made (:func:`_finest_beside`).

### hierarchy.py: `_finest_beside`
- Its blocks are the one assembly program of a Galerkin hierarchy (traced,
  compiled and run: 2.3 s on a flux-aligned JET level, the compilation
  outside the GIL); the transfers do not read them. Concrete JAX
  set-ups only (transfer NOTES, "Finest level beside the transfers").

### patch.py: `_assembled_prolongation`
- The weighted-extraction prolongation of :class:`ConformingPatchTransfer`
  as one sparse matrix, built in numpy from concrete tables: each patch
  transfer's own matrix (``prolongation_matrix``), the coarse ``E`` and
  the fine left inverse (its masters, or its solved rows). ``None`` (the
  patch-by-patch path) when a table is traced, when an operator is a
  product (``n_b``, a factor) or when a patch transfer has no matrix.

### sparse.py: `_barycentric`
- Barycentric coordinates of points ``(..., m, d)`` in simplices ``(..., d+1, d)``.

- Broadcast over the leading axes; returns ``(..., m, d + 1)``.

### tensor.py: `_cell_weights`
- Concrete matrices: on the host (compiled, one program per patch shape
  of a container's transfer, 16 on the JET wall mesh).
