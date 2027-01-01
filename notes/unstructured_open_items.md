# Open items: unstructured meshes (2026-09-28)

Two chantiers, found while speeding up the free-boundary shape control
(`shape_controlled_picard`, ITER 15MA: 72.8 s → 12.8 s). Neither is started.

---

## 1. ⚠ `F⁻¹` (the inverse-map Newton) where the reference point is already known

**Status of the library.** The assembly no longer inverts the cell map: since
2026-08 the volume terms and the DG faces evaluate the basis at the reference
point they were built from (`local_basis_by_logical`, `basis_values(basis, i, x,
x̂)`). `F⁻¹` — `UnstructuredMesh._cell_to_unit_hypercube`, a Newton — is left
where the question is genuinely asked: evaluating a field at a PHYSICAL point
(`VariablesFE._classical_evaluate_pure`, `CellLocator`).

**What remains avoidable.** Callers that evaluate at physical points whose cell
and reference coordinates they already have, or could have once.

✅ **Done for the shape control (2026-09-29):** the FE evaluation is split into
`mesh.locate` + `VariablesFE._evaluate_located_pure` (points already located),
`fe_critical_points` returns each point's `cell` and `x_hat`, the control
points are located once, the X-point read where it was found. Step graph
11 284 → 7 079 equations, ITER 12.8 → 11.8 s, results identical. ⚠ The
location must stay INSIDE a compiled program: done eagerly it cost 2.5 s of
compilation, more than it saved. Left: the limiter vertices in
`plasma_quantities` (the no-X-point fallback) are still located at every call,
1 248 equations — fixed points too, but the model has no place to keep them
yet.

What it was:

- **free-boundary shape control**: the step's graph is 11 284 jaxpr equations,
  **3 114 of them (28 %) under `_cell_to_unit_hypercube`**, all from
  `_values_at`:
  - the 100 control points are FIXED: locate them once (cell, `x̂`) outside the
    loop, then evaluate through the logical basis — no Newton in the step;
  - the X-point comes out of `fe_critical_points`, which works cell by cell in
    reference coordinates: it already HAS `(cell, x̂)`, and `_values_at`
    re-inverts it.
- anything else that evaluates repeatedly at fixed physical points (probes,
  control points, observation points of an inverse problem) has the same lever.

Measured how: aggregate the jaxpr equations by the scimba frames of
`eqn.source_info.traceback` (`Frame.file_name`, `Frame.function_name`,
`Frame.line_num`), sub-jaxprs included — no `pprof` needed.

---

## 2. ⚠ `Mesh` as a generic `ScimbaPytree` (no hand-written `tree_flatten`)

`Mesh.tree_flatten` (`mesh.py`) is still manual. Almost everything in it is now
expressible with the generic machinery: `dynamic()` for the `_store_*` storage
tables (None or `jnp`, stable arity), `n_cells` WRITTEN as a tuple of ints,
`ValueEquality` / `_scimba_aux_key` for value equality (`ref_quad`, `storage`).

**The one thing no marker expresses: "neither stored nor compared, RECOMPUTED at
unflatten"** — the Cartesian index tables (`cells_idx`, `n_i_faces`,
`faces_stride`, `internal/external_faces_idx`, `boundary_groups`, the face
storage neighbourhoods), rebuilt by `_mesh_index_arrays(dim, n_cells)` (numpy,
~ms, outside the trace) at every unflatten; likewise the lazy caches
(`_locator`).

**Plan:** make them PROPERTIES computed on access, cached in an attribute
prefixed `_scimba_` (a prefix `tree_flatten` already skips — to be documented as
the "cache outside the pytree" convention). Then delete the manual flatten.

**Witness not to exceed while migrating:** 31 212 jaxpr equations / 3.5 s of
compilation on the 5-patch DG container (floats in `aux_data` gave 87 180 /
8.7 s). See CLAUDE.md, "Ce qui s'apprend" and "Pièges connus".
