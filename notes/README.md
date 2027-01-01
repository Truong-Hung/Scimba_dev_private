# Working notes

Battle plans and design notes for chantiers in progress: written for the people
writing the code, not for the published documentation.

They live here rather than under `docs/` for exactly that reason — Sphinx builds
every source file it finds under `docs/`, so a plan left there ends up on the
site whether or not it is in a toctree.

What belongs in `docs/develop/` instead: things a newcomer needs in order to
work on scimba at all — setup, conventions, how to document, how to test.

## Open items

- [`unstructured_open_items.md`](unstructured_open_items.md) — ⚠ `F⁻¹` where the reference point is already known (28 % of the shape-control step), and `Mesh` as a generic `ScimbaPytree` (no manual `tree_flatten`).
- [`pre_computation_contract_plan.md`](pre_computation_contract_plan.md) — one pre-computation hook (global quantities of the solution) called by every scheme, Galerkin and residual: signature, callers, migration, phases.
- [`pytree_generic_plan.md`](pytree_generic_plan.md) — the 19 hand-written `tree_flatten`s through the generic `ScimbaPytree`: audit, decisions, phases.
