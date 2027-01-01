# Plan: every pytree through the generic `ScimbaPytree` (2026-09-29)

CLAUDE.md says "do not write `tree_flatten` by hand, delegate to
`ScimbaPytree`". An audit (4 read-only passes) found **19 hand-written flattens**
and **19 overrides** that call the generic one and then add something. This plan
removes them.

## What the audit found

**Overrides.** Nearly all redundant:
- the 8 PDE residuals (Allen-Cahn, KdV, Burgers, Gray-Scott) copy their
  coefficients into `aux_data`, which the generic flatten already carries — and
  if a coefficient is a `jnp` array (a batched parameter), the `aux` copy
  OVERWRITES the traced value at unflatten;
- 4 optimisers only add scalars / callables to `aux_data`;
- the other optimisers and the projectors exist for a POSITIONAL layout of the
  children, read back by index elsewhere (`children[:-2]`, `children[2..8]`).

**Hand-written flattens** answer six needs:

| need | where | answer |
|---|---|---|
| derived fields, recomputed at unflatten | mesh index tables and faces, `w`, `n_cells`, bound methods stored as attributes | **properties + a `_scimba_` cache** (skipped by the flatten); real methods instead of stored bound methods |
| aliases / shared objects | `test_basis is trial_basis`, `basis`, `mesh = trial_basis.mesh`, duplicated boundary positions | properties, not stored attributes |
| conditional placement | `pde` static when the container owns it | **the owner writes it in a static box**, `pde` a property |
| integer tables in `aux_data` with a persistent hash | `connectivity`, boundary indices | store the wrapped object itself (`StaticTable`, `_HashableArray`), a property to read it |
| numpy forced into children | multi-space boundary positions, unstructured `nodes` | `dynamic()`, or write `jnp` |
| positional access to children | projectors, optimisers | replace a field BY NAME (`copy.copy` + `setattr`) |

## Decisions (Franck, 2026-09-29)

1. Derived fields: **properties + `_scimba_` cache**, no post-unflatten hook.
   Cache only what is computed from STATIC data (numpy / `aux_data`), never from
   children — a cache filled inside a trace would keep a tracer alive. Drop the
   caches when a static field changes (`label_cells`, `request_storage`), as
   `__setattr__` already does for the equality key.
2. A `pde` owned by a container: **a static box written by the owner**, not a
   conditional marker (`static()` is the silent direction).
3. **`dofsl` is never trainable**: residuals are differentiated with respect to
   it, but it is an intermediate variable, solved for, never optimised.
   Location: children (traced). Role: frozen, declared nowhere. Someone who does
   want to fit the DOFs says so on the object:

       trainable(variables, True, field="dofsl")

   — which works only once `VariablesFE` flattens generically (today the class
   form raises and the instance form was silently ignored).
   Checked statically: nothing optimises `dofsl` today (`Projector` defaults to
   `auto_partition`, no field above a variables object declares
   `trainable(True)`).

## Phases

**0. Guards first.**
- A contract test, applied to one representative object per class: every field
  survives a round trip; two objects built identically share a treedef; no leaf
  appears twice in the flatten; `n_theta` equals the declared fields.
- Witnesses to hold: 31 212 jaxpr equations / 3.5 s compilation (5-patch DG
  container), 7 079 equations (ITER shape-control step).
- `n_theta` and the list of active leaves (by path) on the `learnable_approach`
  examples, before and after.
- Latent bugs, each with its test:
  - the instance field form of `trainable` silently ignored on a hand-flattened
    class (must raise);
  - `default_partition`'s docstring cites `assemblers_dofsl_partition`, which no
    longer exists;
  - `Mesh`: equality key stale after `request_storage` / `wants_unit_cell_points`;
  - `MacroMesh`: `_identity_key` ends up in `aux_data`, so the treedef depends on
    whether `_identity()` was called;
  - `UnstructuredMesh`: `ambient_dim`, `_storage_fingerprint` lost at a round
    trip, `build_faces=False` not honoured;
  - `VariablesFE`: `_dof_map` and `mass` lost at a round trip (a "lobatto" mass
    would come back dense);
  - `DSGNAROptimizer.reset_matrix_regularization` would overwrite `weights` /
    `key` (index slicing);
  - multi-space FE: a boundary-position leaf flattened twice.

**1. Plain deletions** (no new machinery): the 8 residuals (Gray-Scott: the
dispatch becomes a method), the 4 redundant optimiser overrides,
`AbstractOptimizer`, the bases (analytic, patchwise, cellwise),
`LocalPostProcessing`, `VariablesFV`, multi-space DG.

**2. By name instead of by index**: `Projector`, `_ShiftedProjector`, ENG,
DSGNAR, MatrixFree ENG, native optimisers, RATATAM-LM.

**3. The big one**: meshes (`Mesh`, `UnstructuredMesh`), variables (FE, DG,
vector elements), schemes (FE, DG, multi-space FE, PhiFEM, FV).

Full test suite at the end of each phase, targeted tests in between.

**Examples too (Franck).** Unit tests are not enough: the examples are the
non-regression runs. A REFERENCE is taken before phase 1 touches anything heavy
(final loss or error, `n_theta`, time), then the same examples are rerun after
each phase:
- learning: the DG `learnable_approach` examples (learned basis, mapping, flux,
  post-processing, inverse coefficient), the neural operators (hybrid NO,
  physic NO, Geo-FNO, GINO), the kernel examples with learned variances/centres;
- standard numerics: FEM / DG / FV solves, multigrid, multi-patch, block-
  structured, time-dependent.

## Progress

- ✅ The instance field form of `trainable` on a hand-flattened class now
  RAISES (it was ignored); `default_partition`'s docstring fixed.
- ✅ `tests/test_jax/utils/test_pytree_contracts.py`: round trip, shared
  treedef, no leaf twice, nothing trainable by accident, on `Mesh` (with and
  without storage), `UnstructuredMesh`, `VariablesFE`, `EllipticFEscheme`.
  It found, and the fixes made pass:
  - `UnstructuredMesh`: fresh identity lambdas per mesh — two identical meshes
    did NOT share a treedef (every rebuild recompiled); `ambient_dim` lost;
  - `Mesh`: `_storage_fingerprint` lost (`refresh_storage` raised) — now a
    `_scimba_` cache, and a missing one means "recompute";
  - `VariablesFE`: `_dof_map`, `mass`, `variable_type` lost — boundary DOFs of
    a round-tripped unstructured / B-spline / discontinuous space were the
    Cartesian nodal ones.
- ✅ More latent bugs, each with a test that fails without its fix:
  - **`ScimbaPytree` itself**: `_scimba_*` attributes were skipped only on the
    flatten path of an object that came out of `tree_unflatten`. An object
    built directly and once compared or hashed carried its own equality cache
    in its aux_data, and no longer shared its treedef with an identical one;
  - `Mesh`: the equality key survived `request_storage` (stale) — now stored
    under the name `ScimbaPytree.__setattr__` drops on every assignment;
  - `MacroMesh`: the identity key was a plain attribute, i.e. in the aux_data
    once compared;
  - `UnstructuredMesh(build_faces=False)` came back WITH faces;
  - ENG / DSGNAR: `reset_matrix_regularization` and the adaptive update sliced
    `children[:-2]` — DSGNAR's `weights` and `key` would be overwritten; now by
    name (`copy.copy` + the field);
  - multi-space FE: the "boundary" positions flattened twice (a numpy leaf the
    first contract missed: it now counts numpy leaves too).

## Witnesses (jaxpr equations of the residual, `scratchpad` `witness.py`)

| case | before (dd0f0110) | after phase 0 |
|---|---|---|
| FE Cartesian Q1 2x2 | 637 | 637 |
| DG container 2x2 | 11 874 | 11 874 |
| FEM container 2x2 | 2 670 | 2 670 |
| ITER shape-control step | 7 079 | — |

Compile TIMES are not comparable while other jobs run (measured 3.1 vs 4.2 s on
the DG container under load); the equation count is the witness.

## Phase 1 — done (2026-09-29)

- The 8 PDE residuals: overrides deleted (pure duplication; a `jnp`
  coefficient was OVERWRITTEN by its aux copy). Gray-Scott's dispatch is a
  method reading `mode` (a stored bound method pointed at the old object).
- **Functional fields only for families** (Franck): `PhysicalResidual` wrapped
  EVERY source in a functional-field class of its own — a class per residual,
  hence two identical residuals never shared a treedef. A single source is now
  a `FixedFunction` (`utils/functional_fields.py`: a leafless pytree, equal when
  it holds the same function — still passable to a jitted function); the zero
  source is one function per size. `f_rhs = dynamic()` removed. Robin's
  `A`/`alpha`/`beta` left as they are (values and functions mixed in one field).
- Bases (analytic, patchwise, cellwise), `LocalPostProcessing`, `VariablesFV`
  (its compiled projector a `_scimba_` cache), multi-space DG: generic.
- Full suite: 2 900 passed.

## Phase 2 — done (2026-09-29)

- `StaticRef` (`utils/scimba_pytree.py`): the one box for "carries arrays but
  is a constant of the program" — equality and hash delegate to the value.
- The whole optimiser chain is generic (`AbstractOptimizer`, gradient descent,
  ENG, DSGNAR, matrix-free ENG, ANaGRAM, RATATAM and LM, native optimisers):
  `space` and `losses` are TEMPLATES, properties over a `StaticRef`; MFENG's
  counters `dynamic()` (ints that become traced); every positional
  `children[...]` rebuild replaced by `copy.copy` + the field.
- `Projector` and `_ShiftedProjector` generic; the four positional rebuilds and
  the up-cast to `_ShiftedProjector` by name.
- `_FrozenPart` kept: a plain data node whose leaves may be Python floats that
  MUST stay leaves — not a `ScimbaPytree`, and its flatten is the right tool.
- Tests that asserted the positional layout rewritten on what they meant
  (traced vs static, by leaf identity; round trip by structure + same arrays).

## Phase 3 — done (2026-09-29)

Nothing in `src` writes `tree_flatten` by hand any more, except `_FrozenPart`
(see phase 2). `src`: +1 504 / −2 565 lines.

- **Variables** (FE, DG, vector elements, FV) and **schemes** (FE, DG,
  multi-space FE/DG, PhiFEM, FV, time-discrete FE): generic. What was
  re-derived at unflatten is a PROPERTY (`test_basis` when it is the trial
  basis, `mesh`, `connectivity`, `n_cells`, `order`, the boundary nodes...);
  what was a compiled function or a map is a `_scimba_` cache. Bound methods
  stored per instance (`evaluate`, `projector`...) became methods that dispatch
  on `post_processing` — after a round trip they pointed at the OLD object.
- A container-owned `pde`/`model` sits in a `StaticRef` (the owner writes it).
- `TimeDiscreteFEscheme`: the stage scheme is a COPY of a template scheme
  (`StaticRef`), not a factory calling `EllipticFEscheme.tree_unflatten`;
  `_Opaque` removed (`_FlattenWrapped` made it unnecessary).
- **`Mesh`**: `mapping` and the 12 float storage tables `dynamic()`; the index
  tables (`_mesh_index_arrays`) and the neighbour tables are derived, cached
  properties; the 1-D / 2-D fast paths are chosen AT THE CALL (class methods)
  instead of bound on the instance by `_setup_dispatch`; `unit_normals` is a
  numpy constant (it was a `jnp.eye` re-traced at every unflatten: −5 jaxpr
  equations per mesh). Beyond 2-D the numpy neighbour path runs under
  `ensure_compile_time_eval`, so it is concrete inside a trace too (it used to
  keep a `jnp` copy for that case). Equality: the generic key (it includes the
  children's STRUCTURE, so the mapping's too — the old key ignored it).
- **`UnstructuredMesh`**: the face tables are DERIVED from `cells` and cached
  (they were rebuilt at every unflatten: a host sort with a Python loop);
  `nodes`/`mapping`/storage `dynamic()`; the locator tables split into floats
  (children) and `counts` (aux: `int()` is taken on it). `label_boundary`
  assigns a new dict (an in-place update kept a stale equality key).
- Instance attributes set from outside (`wants_face_expansion`,
  `model_type`, `variable_bounds`) now survive a round trip — they were lost.

### The generic flatten itself (measured on the hot path)

The first generic version was SLOWER at dispatch than the hand-written one:
`VariablesDG` 14 → 83 µs per jit dispatch. Cause: `_is_dynamic_value` runs
`tree_leaves` on each field, i.e. flattens the whole subtree once per enclosing
level (quadratic in the depth), and the "promotion" scan re-ran it on every
static field at every flatten. Now:
- classified ONCE (first flatten of a fresh object, or `tree_unflatten`);
- re-examined by value: only the fields ASSIGNED since (`__setattr__` records
  them) and the mutable containers (in-place changes);
- the wrappers of static arrays are REUSED across flattens and handed over by
  `tree_unflatten`: JAX finds the aux_data equal by identity instead of
  comparing bytes;
- `ValueEquality` and the flux key ignore the `_scimba_` caches.

| (µs) | hand-written | generic v1 | generic now |
|---|---|---|---|
| dispatch `Mesh` 16×16 | 12.0 | 19.5 | 17.4 |
| dispatch `UnstructuredMesh` | 16.4 | 26.8 | 22.4 |
| dispatch `VariablesDG` (fresh) | 14.3 | 82.9 | 29.2 |
| round trip `Mesh` | 142 | 5.8 | 7.1 |
| round trip `UnstructuredMesh` | 764 | 8.6 | 10.7 |
| round trip `VariablesDG` | 150 | 12.5 | 15.7 |

What remains is the scan of mutable containers (e.g. `Mapping.mappings`, a
list). Witnesses after phase 3: FE 632, DG container 11 794, FEM container
2 590 (the −5/mesh of `unit_normals`).

Full suite: 2 911 passed.

### Regression caught by the examples (not by the suite)

`no_hybride/advection_diffusion_1d_learned_basis_mg.py` and
`neural_operators/laplacian_1d_dg_patchwise_bases.py` raised
`UnexpectedTracerError` from phase 1 on. A mesh without storage and with an
identity mapping has NO array leaf, so the generic flatten of the bases sent it
to the aux_data — and aux_data objects are SHARED by identity between a tree
and its rebuilt copy. A scheme built inside a trace (`DGSolverOperator`'s
factory → `request_storage`) then filled the ORIGINAL mesh with tracers. The
hand-written basis flatten always made the mesh a child. Fixes:
- `mesh = dynamic()` on `GeneralBasis` and `VariablesFV` (a node whatever it
  holds, as before);
- in the generic flatten, a static field that is itself a `ScimbaPytree` is
  re-examined like a mutable container: a mesh filled IN PLACE by
  `request_storage` gains float tables without any assignment on its parent,
  and would otherwise stay in the parent's aux_data as compile-time constants.

⚠ The first "baseline" run of the examples was INVALID: launched with a
relative `PYTHONPATH`, each example (run from its own folder) imported the main
repo's `src`, i.e. the code being migrated. The runner now resolves paths and
refuses to run unless `scimba_jax.__file__` is under the requested `src`.

### Examples: before (dd0f0110) vs after (2026-09-29)

98 examples (the 14 longer than 300 s at baseline set aside), each with its
own empty HOME (models saved in `~` were otherwise RELOADED instead of
trained), baseline import checked from the worktree.
- **Status**: before 96/98 ok, after 98/98. The two baseline failures were
  pre-existing and are fixed: `solve_laplacian_unstructured_2d.py`
  (`TracerArrayConversionError` at dd0f0110, fixed by the migration) and
  `..._basis_conditioned_by_mu.py` (the example called `latent(pde)`).
- **Numbers**: identical on all 96 examples ok on both sides — every
  difference the diff flags is a timing column, a progress bar or a CSV file
  name; `n_theta` unchanged (e.g. Geo-FNO 66 030 / 68 304).
- **Times** (same conditions, 2 in parallel): 60.3 → 58.2 min (−3 %), median
  ratio 0.99; DG lid-driven cavity 147 → 59 s; two apparent slowdowns were noise
  (internal timings identical, final run back to baseline).
- Regressions the examples caught and the suite did not: the mesh shared
  through the aux_data (see above), `VariablesDG._mass_factorisation` read by
  `mesh/tokamak_projection_dg.py` (now the public `mass_factorisation`).
- Stale example paths fixed on the way: the JET mesh cache in
  `mesh/tokamak_mesh.py` and `mesh/point_location.py` (the latter silently
  skipped its JET case).
- Examples deleted (Franck): the three CG-FEM multi-space `general_elliptic`
  examples pairing meshes of different refinements / geometries.

Full suite: 2 913 passed.
