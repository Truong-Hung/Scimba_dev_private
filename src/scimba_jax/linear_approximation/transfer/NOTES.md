# linear_approximation/transfer: design notes

Docstrings say what the code does; this file says why it is written that way.

## Index (split into `notes/`)

This file is the index of the design notes. The full text lives in themed files under `notes/`; sections are verbatim and in chronological order within each file. New decisions go to the themed file that fits (or a new one), then one line below.

Current state: read the latest dated section of the theme you touch. Open items: search `notes/` for "Not done", "Open" or "TODO".

### [Contract, oracle, nested, spline, tensor, modal, vector, patch transfers](notes/contract_and_basic_transfers.md)

- The contract (`base.py`)
- The reference transfer (`oracle.py`)
- Nested GMSH hierarchy (`nested.py`)
- Splines (`spline.py`)
- Cartesian grids (`tensor.py`)
- Broken (DG) spaces (`modal.py`)
- Vector elements (`vector_element.py`)
- Patch containers and multi-space schemes (`patch.py`)
- Factor transfer (`factor.py`, 2026-10-23)
- Degree transfer on the same cells (`NestedDegreeTransfer`, 2026-11-06)
- Lagrange weights from `scimba_jax/lagrange.py` (2026-11-18)
- Near-duplicates unified: children tables, vector-element cell apply (2026-11-18)

### [Hierarchies and multigrid levels](notes/hierarchies_and_multigrid_levels.md)

- Levels and hierarchies (`hierarchy.py`)
- Multigrid through a vertex-frame extraction (2026-10-30, plan 2.7)
- MG through a vertex-frame E at n = 2 (2026-10-31)
- `_cell_weights` on the host (2026-11-06)
- Levels coarsened by any integer ratio (`build_hierarchy_structured`, 2026-11-06)
- A coarse level from a sparse prolongation (`sparse.py`, 2026-11-15)
- Finest level beside the transfers (`_finest_beside`, 2026-11-07, perf pass 6)
- Levels by break removal (`SplineDerhamTransfer` on nested breaks, `build_hierarchy_levels`, 2026-11-18)
- The P1 coarse level refreshed inside a solve (`SimplexGalerkinProjector`, `SimplexLevel`, 2026-11-27)

### [Hermite-Bezier, weighted extraction, spline de Rham transfers](notes/hermite_bezier_and_spline_transfers.md)

- Hermite-Bezier (`hermite_bezier.py`, 2026-10-26)
- `ConformingPatchTransfer` through a weighted extraction (2026-10-28, plan S6)
- HB cell lists (`hermite_bezier_cells.py`, 2026-11-08)
- Lagrange to HB: Galerkin coarse level (2026-11-09)
- Spline de Rham transfer (`spline_derham.py`, 2026-11-13, phase P2)
- `SplineTransfer` on `SplineDerhamTransfer`, shared axis application and block checks (2026-11-18)
- Toroidal frequency cycles (`spline_toroidal.py`, 2026-11-18, P7): see basis notes `splines_de_rham.md`, "3D toroidal product"

## Unknown continuous element: an error, no longer nodal interpolation (2026-11-13)
- `transfer_between_spaces` ended on `StructuredTransfer` for any continuous
  element with no rule above it. That transfer interpolates at the nodes: for a
  hierarchical or any non-Kronecker basis it moves the function, silently. The
  fallback now requires the tensor Lagrange nodal basis (`_is_tensor_nodal` on
  both levels, the Kronecker test the broken branch already uses) and raises
  `ValueError` naming the element otherwise. Every known path is unchanged.
  Test: `test_the_dispatcher_does_not_know_a_new_element` (fem_dg_basis guide).

## Eager `BlockMatvec` as one compiled program (2026-11-16)

- `BlockMatvec(v)` on concrete operands goes through `concrete_jit`
  (one program per operator structure); inside a smoother or a jitted solve it
  runs as before. See `meshes/notes/unstructured_and_cell_maps.md` for the
  measurement.

### [Reasons moved from private docstrings](notes/private_docstring_reasons.md)

- One section per function, 2026-11-18

## Row-padded products (2026-11-26)

`MatrixLevel` (not `ell`) and `coo_operator` apply their matrix with `RowMatvec`, no longer `CooMatvec`.
The COO product is a scatter-add of every entry: 3.7 ns per entry on the CPU (one thread). Linear MHD
`k = 1`, reduced operator `S` of JET (45 504 rows, 248 entries per row, 550 at most): COO 42 ms, scipy CSR 9.2
ms, full ELL (width 550) 12.5 ms, rows padded to `row_cost`'s width (320, fill 1.29) and the rest scattered
8.0 ms. A Schwarz sweep that reads a full residual per colour (11 per application) and the multigrid levels
spend most of their time there: per time step x6.4 (separatrix), x6.5 (wall), x6 (mode multigrid, circular),
iterations and residuals unchanged, and the wall's footprint during a step 4.2 -> 1.6 GB (the temporaries of
`values * x[cols]` of 11 COO products in the compiled loop).

- The width is `row_cost`'s cost model (gather 1, scatter `OVERFLOW_COST = 4`), moved to `utils.host_graph` and
  shared with the Schwarz local rows: no tuned constant. A width scan on the same `S`: 8.0 to 8.4 ms between
  320 and 368, 10.7 ms at 250, 12.5 ms at full width.
- The index tables are array children, not `aux_data` (as `HybridEllMatvec`'s): a matrix-sized constant in a
  compiled program otherwise, and one program per pattern rather than per matrix.
- `coo()` returns the padded slots as zeros on a column of their own row: the triplets keep the matrix's pattern
  (every reader sums duplicates: `summed_entries`, `csr_from_triplets`, `_dense_from_triplets`). An empty row
  reads its diagonal (one explicit zero).
- `shifted.py` adds `K` and `sigma M` on one COO pattern by its arrays: it asks for `layout="coo"`.
- `symmetric_part(A)` gives `(A + A^T) / 2` (the same float both ways) and the skew: a preconditioner of a nearly
  symmetric operator built on it gets the symmetric paths of the smoothers (local residuals of the sweep need
  `symmetric_rows`), the Krylov method keeps `A`. Linear MHD, skew 2.3e-6 (separatrix) and 8.3e-8 (wall):
  the same iterations for modes 0 and 1 (24 / 23, 50 / 47 and the next steps), the `stars` application
  66 -> 38 ms and 112 -> 64 ms. It is the caller's choice (scimba keeps the matrix it is given).

## Vector elements: the reference frame by default, degree steps (2026-11-26)

`NestedVectorElementTransfer` fitted `P_c` on the physical cells and refused a child whose points are not
their parent's (gap > 1e-8). The JET cell list samples the curved flux geometry at every level: nested in
reference space, 2.8e-5 apart in physical space, so the mode multigrid of linear MHD was refused there while
Poisson's `NestedTransfer` (reference child matrices) ran. `frame="reference"` (default): the Piola maps
compose, so the parent's field read in its child is the child's own Piola map of the reference field mapped by
`r I`; one matrix per slot from the basis's logical evaluator on a stand-in cell (`_ScaledUnitCell`), the cells'
signs around it (doc_math transfer 03, section 3.3).
- Default, because it is the physical fit wherever the geometry is nested (test, 1e-11 relative, RT, Nedelec,
  density DQ, k = 0 and 1, curved Q2 O-grid), it is what `NestedTransfer` already does for Lagrange, and it costs
  `2^dim` small fits instead of one per cell. `frame="physical"` stays: it checks that a hierarchy is
  geometrically nested. A basis without `local_basis_by_logical` is fitted physically.
- A `(n, 1)` table is a degree step (`k` into `k' > k` on the same cells, the dispatcher sends it here for a
  vector element, `NestedDegreeTransfer` for Lagrange): the coarse level of a mesh that has no coarser one.
- JET 4 x 48, linear MHD `k = 1`, `modemg` (stars smoother, two then three levels): 12 / 11 iterations at r2 (two
  levels), 14 / 13 at r4 (three levels), against 18 to 22 for one-level stars at r1.

## `symmetric_part` memory (2026-11-26)

- The JET wall at r2 (S: 306 464 unknowns, 77.6M entries, 0.93 GB per CSR copy): `operator.matrix`
  8.4-9.0 s (linear: 0.19 s at 7k, 2.0 s at 77k; scipy SpGEMM), `symmetric_part` 2.5 s; the run
  reported at > 27 min / 10 GB did not reproduce (scimba `feat/ffi-sparse-direct`, plasma `ecff249`).
  What does grow is the memory: `abs(csr - A^T)` and `0.5 * (csr + A^T)` held four temporaries of the
  matrix's size. Now two at a time (the max of `|data|`, the half in place); S_wall (77k) 0.48 s,
  maxrss 1.3 GB.
