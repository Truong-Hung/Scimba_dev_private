# dg: reasons moved from private docstrings

Moved when the docstrings of private functions became one line (architecture
audit, batch 4); the code did not change.

### elliptic_dg_scheme.py: `_face_length`
- ``h = 2 / (|F|/|K_a| + |F|/|K_b|)``.

- The penalty ``sigma / h`` is the mean of the two cells' inverse heights
  across the face (``|F| / |K|``); ``|K| / |F|`` on a face between two
  equal cells (dg NOTES, "Cell and face geometry").

### elliptic_dg_scheme.py: `_side_tables`
- Every space's trace table ``(n_q, 1 + dim, k)`` in cell ``idx`` at points ``x``.

- Value, then gradient, of component 0 of each basis function, evaluated as
  the general face path does (one ``basis_values`` and its ``jacfwd``).

### elliptic_dg_scheme.py: `EllipticDGscheme._assembly_local_volume_cell_pure`
- With ``test_coeffs``, the integrals against that one test field (linear
  in it) instead: what :meth:`parameter_jacobian` differentiates.

### elliptic_dg_scheme.py: `EllipticDGscheme._assembly_local_interior_flux_face_pure`
- With ``test_coeffs`` (both sides' test coefficients, concatenated), the
  two fluxes against that test field instead (linear in it).

### elliptic_dg_scheme.py: `EllipticDGscheme._assembly_local_boundary_flux_face_pure`
- With ``test_coeffs``, the contribution against that test field instead
  (linear in it).

### time_discrete_dg_scheme.py: `TimeDiscreteDGscheme._mass_scheme`
- A template copy, its space attached at each use: a scheme built once
  would hold the space a second time, the same learned geometry active
  in two places of the pytree, and stale once the optimiser moves it.

### time_discrete_dg_scheme.py: `TimeDiscreteDGscheme._before_solve`
- A template built in the loop requests the mesh's storage there: the
  space, hence the scheme's structure, changes during the first solve
  (JAX compiled the second solve again; torch's compiled loop body
  would take another structure).

### time_discrete_dg_scheme.py: `TimeDiscreteDGscheme._stage_blocks`
- What a block preconditioner reads, where the spatial scheme alone would
  hand it ``A_h`` without the mass (the FEM stage form carries both).
