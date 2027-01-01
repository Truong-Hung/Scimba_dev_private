# galerkin: design notes

Decisions, measurements, traps and refuted leads behind the Galerkin code.
Docstrings say what a function does; these files say why. One `NOTES.md` per
folder, the most specific one wins:

- `fem/NOTES.md`: CG-FEM scheme, Dirichlet lifting, blocks, sparse export;
- `dg/NOTES.md`: DG scheme and fluxes;
- `dg/enriched_approach/NOTES.md`: enriched DG bases;
- this file: what FE and DG share (scheme API, multi-patch containers).

Add an entry when a choice cost a debugging session or a measurement, with
the figures and the date when known. Keep docstrings short; put the why here.

## Index (split into `notes/`)

This file is the index of the design notes. The full text lives in themed files under `notes/`; sections are verbatim and in chronological order within each file. New decisions go to the themed file that fits (or a new one), then one line below.

Current state: read the latest dated section of the theme you touch. Open items: search `notes/` for "Not done", "Open" or "TODO".

### [Shared pre-computation, containers, levels, gathers](notes/shared_precompute_and_containers.md)

- The model's pre-computation, shared by every scheme (2026-10-14)
- The C0 container's Dirichlet glue, by its affine parts (2026-10-15)
- A nonlocal boundary term on a multi-patch container (2026-10-14)
- Evaluating a container field (2026-11-02)
- `ConformingProjector._joined`: every patch in one program (2026-11-06)
- Lagrange levels of the wall meshes (2026-11-06, second performance pass)
- One gather for every group (`ExtractionOperator.gather_groups`, 2026-11-07)
- The container solve takes the multigrid's linearisation (2026-11-07, perf pass 5)
- Galerkin levels: constrained columns (2026-11-09, `projection.CellProjector(column_scale)`)

### [One scheme per method and the module-by-module notes](notes/schemes_and_modules.md)

- One scheme per method (2026-10-03)
- nonlocal_boundary.py
- jet_probe.py
- projection.py
- galerkin.py
- __init__.py
- block_structured_scheme.py
- time_discrete_galerkin_scheme.py
- pointwise.py (2026-10-29, ROM phase B1)
- block_structured_scheme.py: hooks for a multi-space container (2026-11-18)

## Subclass hooks of the residual assembly; closures in the gradient (2026-11-13)
- `EllipticFEscheme._assembly_scheme_pure` (and the block linearisation and the
  parameter Jacobian that share its hooks) and `EllipticDGscheme._assembly_scheme_pure`
  called `_finish_residual`, `_scatter_rows`, `_add_face_terms`,
  `_boundary_rows_scaled` and `_volume_rows_eq` through the base class
  (`cls = EllipticFEscheme`), so a subclass override was ignored. They now
  dispatch on `type(scheme_pytree)` (static methods, no compile cost: the class
  was already part of the treedef). The per-cell kernels
  (`_assembly_local_*_pure`) stay on the base class: the mono-space schemes
  override them with another signature. Test: `test_scheme_subclass_hooks.py`.
- `solve_pure` under `grad`: a value captured by a closure of the model
  (`lambda x: a * source(x)`, `a` traced) raised JAX's `CustomVJPException`.
  It is caught and re-raised as `TypeError` pointing to `ParametricField`.

## Eager `element_matrices` go through the jitted block assembly (2026-11-16)

- `element_matrices` called outside any trace (`InnerProduct.energy`, a field's
  set-up, a dense check in a test, `_dense_from_blocks`) ran the whole assembly
  op by op: hundreds of single-primitive programs per call. `compiled_blocks`
  (`galerkin.py`) sends such a call to `_make_element_matrices_fn`, the jitted
  `element_matrices_and_residual` the block linearisation already uses (one
  program per scheme structure, the scheme prepared first). Inside a trace, or
  with an explicit `chunk`, nothing changes. Measured on 9 test files (spline
  Hodge, ASP, block Schur, fields, ROM): 6135 -> 4369 compiled programs,
  99.8 -> 84.1 s of compilation (spline Hodge 964 -> 346). A ROM test whose
  schemes are rebuilt per call compiles a little more (492 -> 581): the eager
  primitives were shared across schemes, the program is shared only across
  equal treedefs.
- FE and DG share their space bookkeeping; single-array schemes as views (2026-11-18)

### [Reasons moved from private docstrings](notes/private_docstring_reasons.md)

- One section per function, 2026-11-18

## Concept unification (2026-11-18, `notes/concept_inventory_audit.md`)
- `Galerkin._jacobian_vector_product` / `_jacobian_scheme` are the defaults
  (`jvp` / dense derivative of `type(scheme)._assembly_scheme_pure`); the
  container, FV and phi-FEM copies went. `_DENSE_JACOBIAN` keeps each class's
  choice (`"jacrev"` for FV and phi-FEM, `"jacfwd"` otherwise). phi-FEM must
  re-point both (its FE parent has its own cell-by-cell routes, which do not see
  `phi`). Bit-identical on the probe set.
- `element_blocks(cls, ...)`: the "compiled once outside traces, else
  `element_matrices_and_residual(...)[0]`" body of the seven `element_matrices`.
- The multi-space `galerkin_projector` takes factorised blocks (projected
  through their element matrices, `MaterialisingProjector`; the multi-space
  Kronecker coarsening does not exist) and vector elements. With a vector
  element every space projects its blended rows `P^T (M K + (I - M)) P`
  (`blended_projector`, the identity only on the diagonal pairs), and
  `EllipticFEscheme.galerkin_level_scheme` releases the coarse boundary
  scales, for one space as for several (the one-space override went). Checked
  against the dense Galerkin operator, RT + Q1 coupled, 2 and 3 levels
  (`test_multigrid_vector_element`). Under `coarse_blocks="auto"` these levels
  are now projected where they were rediscretised.

## Default Krylov method and non-symmetric Jacobians (2026-11-30)
- CG is the `NewtonKrylov` default but needs a symmetric operator.
  `jacobian_symmetric = False` on a weak form (`NLEllipticWeakForm`,
  `AdvectionReactionWeakForm`, `ConservativeWeakForm`) or a flux (`UpwindFlux`,
  `SumFlux` containing one) makes `solve`/`solve_batch` default to
  `cg_solver="gmres"` (`default_solver_for`); an explicit `NewtonKrylov` with
  `"lax"` warns. Static declaration, no runtime probe; `None` = undeclared.
