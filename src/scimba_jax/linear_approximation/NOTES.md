# linear_approximation: design notes

Docstrings say what the code does; this file says why (decisions, traps,
measurements). This file covers the modules directly in this folder; each
subfolder keeps its own `NOTES.md`, the most specific one wins.

## Scheme API (`scheme_api.py`)
- `EllipticFEscheme` is a multi-space scheme with one space, but keeps the
  single-array API (DOFs `(n_nodes, width)`, blocks `(n_cells, k, o, k, o)`).
  Every caller that branches on the API asks `is_multi_space` rather than
  `hasattr(scheme, "variables_list")`, which the one-space subclass also
  answers.
- `OneSpaceAccess`: the FE and DG schemes are written for one or several
  spaces, and one space is their usual case (`EllipticFEscheme(pde,
  variables)` then `scheme.variables`). The accessors refuse a scheme with
  several spaces, where "the" space does not exist.
- `one_array_dispatch`: `EllipticFEscheme.element_matrices(scheme, ...)` on a
  one-space scheme (`EllipticFEschemeMonoSpace`) means the one-array blocks,
  as it always did; with a list of spaces it means the blocks per pair. The
  decorated function is the latter, kept as `.core` for the one-space
  subclass to build on.

## Error analysis (`error_analysis.py`, 2026-11-02)
- The errors read the basis at the known reference quadrature points
  (`unit_cell_quad_points`, `stored_volume_geometry`, `basis_values`), as the
  assembly does; the gradient is the derivative in the physical point of the
  basis near that preimage, `J^-T` times the reference gradient. They used to
  call `trial_basis(idx, x)` / `.derivative(idx, x)`, which invert the cell
  map at every quadrature point. The inversion path stays for the meshes with
  a closed-form inverse (Cartesian), local post-processing, and bases without
  `local_basis_by_logical`.
- Cause of the NaN H1 on the JET and MAST-U flux-aligned containers (finite on
  ITER): on thin, strongly curved wall-fill patches the bilinear seed of the
  inverse has a negative discriminant, and its reverse-mode derivative is NaN
  there (see `mapping/NOTES.md`, "The Newton start carries no derivative").
  The L2 error reads values only, so it was finite. Same container, JET 6x64,
  cubic C^1 B-splines, 228 pieces: 1 piece NaN, and on the finite ones the
  inversion also returned wrong gradients (one piece with an H1 contribution
  of 3e4, summed H1 173) where the reference-point gradient gives H1 0.195.
- Regression test: `test_error_analysis_mapped.py` (a curved single patch).

## Removed: `data/` (2026-10-31)
- `data/` held three frozen dataclasses (`SimulationState`,
  `SimulationParameters`, `SpatialParametricData`) that nothing imported in
  this repository (examples, tests, benchmarks, docs) or in the sibling
  repositories (plasma, waves, climate, waves-fwi), and two were broken as
  written: `SimulationState.__init__` assigned a field of a frozen dataclass,
  `simulation_data.py` imported a top-level `lax` and put a field without a
  default after defaulted ones (not importable). Deleted rather than fixed.

## Reasons moved from private docstrings (2026-11-18)

Moved when the docstrings of private functions became one line (architecture
audit, batch 4); the code did not change.

### error_analysis.py: `_known_preimages`
- Quadrature points are images of known reference points. On a mapped mesh
  (no closed-form inverse) the basis is then evaluated at that preimage, as
  the assembly does, instead of inverting the cell map at every point: the
  inversion is a Newton iteration that can stop short or return NaN
  derivatives on curved or nearly degenerate cells.

### error_analysis.py: `_local_field_at_preimages`
- The gradient is the derivative in the physical point of the basis near the
  known preimage, ``J^-T`` times the reference gradient (the mesh's
  first-order inverse is exact in value and first derivative), the same
  tables the assembly reads.

### error_analysis.py: `_squares`
- A block-structured container: over all its patches, by one kernel when
  they form one family of cells (meshes/cell_family.py), else patch by
  patch.

### error_analysis.py: `_family_squares_jit`
- ``vector``: a vector element, ``theta`` ``(n, nb, 1)`` signed coefficients
  of ``(nb, dim)`` shape functions (L2 norm only).

### scheme_api.py: `assembly_scheme` as one program (2026-11-27)
- Outside a trace (JAX) the residual at the stored DOFs goes through one
  module-level `jit` (`_assembly_at_stored`). It ran eagerly before, and the
  one-space FEM scheme does not jit its residual (`_JIT_ASSEMBLY = False`,
  kept for the `JetOrderError` fallback, which still runs: it is a Python
  `try` at trace time, inside the same trace). Measured on the liver example
  (Q2, 200 499 DOFs, three calls with different load leaves): 393 eager
  programs, 7.9 s, against one program, 3.3 s; the whole script 27.1 -> 21.6 s.
  Under a trace and on torch the eager path is unchanged.
