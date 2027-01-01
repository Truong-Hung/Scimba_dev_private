# galerkin: Shared pre-computation, containers, levels, gathers

Themed part of the design notes of this folder (index: `../NOTES.md`). Sections are verbatim, in chronological order.

## The model's pre-computation, shared by every scheme (2026-10-14)

- `galerkin.py` holds the hook (`pre_computed`, `with_pre_computation`,
  `refuse_blocks_with_global_derivative`); FE and DG decorate their entry
  points with it (residual, element matrices, the local Jacobian and JVP).
  Before, only `EllipticFEscheme` called it: a DG model's `pre_computed`
  raised. Phase 1 of `notes/pre_computation_contract_plan.md`.
- On the entry points, not in the `_make_*_fn` factories as the plan first
  said: a differentiated `pre_computation` must run inside the function that
  is differentiated (`jvp`/`jacrev` of the residual), which a context opened
  by the factory around it would not be.
- What the model sees is the scheme's `_pre_computation_dofs`: FEM lifts the
  Dirichlet data (the solution's values), DG passes its DOFs as they are.
- With a differentiated hook, DG's dense Jacobian and JVP go through the
  global residual (`jacrev`/`jvp`), as FEM's do; the local routes would miss
  how the values move. The parameter Jacobians (FE and DG) fall back to the
  forward route as soon as the model pre-computes anything: their cell
  routines run outside any assembly context.
- Not yet: the periodic DG wrap faces (outside the base residual's
  context), the block containers (phase 3).
- Checked by `test_pre_computation.py` on FE, DG and a two-space FE: one
  Newton step with the differentiated hook (dense and matrix-free), a fixed
  point with the frozen one (blocks and jvp), blocks refused. In
  scimba-plasma-dev the exact Grad-Shafranov Newton now runs on DG (JET, 5 to
  6 steps).

### Measured costs of the hook (2026-10-14)
- The fast assembly's preparation traces the forms to build its plan. It ran
  the model's hook on concrete values, out of any `jit`: one XLA compilation
  per operation, about 400 compilations and 10 s on ITER's shape control (a
  topology search per scheme). It now reads zeros shaped by `eval_shape`
  (`placeholder_pre_computation_context`): the plan needs the values'
  structure only. ITER 15MA: 14.6 s (before this work) -> 10.0 s.
- A scheme prepares its assembly at its first solve, which costs as much as a
  small Newton (0.16 s on MAST): callers that rebuild a scheme per call pay
  it every time; keep the scheme.

## The C0 container's Dirichlet glue, by its affine parts (2026-10-15)

- `_lift_global` / `_impose_global` applied every Dirichlet site in turn: one
  scatter on the whole vector per patch and condition, at every operator
  product. Harmless on 5 patches (the `geometries_2d` benchmark's disk,
  container 1.9x the single mesh per DOF), it was the product on many small
  patches: JET's wall cut into 112 patches (224 sites), lifting 0.30 ms and
  re-imposition 0.33 ms of a 0.55 ms product; per DOF the container cost 11x
  the single mesh, 4x at 27 patches.
- Both are affine site by site, so exactly `lift(v) = keep * v + lift(0)` and
  `impose(r, d) = keep * r + (1 - keep) * d + impose(0, 0)`, with `keep` the
  product of `1 - s` over the sites holding a node: one scatter-multiply on
  the concatenated sites (duplicates combine by product). The constants drop
  out of a `jvp`. Product 0.55 -> 0.145 ms, a fixed-point step 160 -> 21 ms
  on the 112 patches, about 2x the single mesh per DOF, as the benchmark.
- Open: compiling that container still takes ~86 s (224 sites traced one by
  one for the constants, 112 patches).

## A nonlocal boundary term on a multi-patch container (2026-10-14)

- The double integral couples every point of its boundary to every other,
  across the patches. Each patch scheme builds its own operator on its own
  faces (`build_nonlocal_operators`); summed over the patches that misses the
  cross-patch pairs (4.6e-3 relative on the test's square). The conforming
  container replaces them with one operator per condition on the global
  numbering (`nonlocal_face_data` per patch, rows mapped by
  `patch_to_global`, concatenated, then `nonlocal_operator`), added to the
  residual, the block product and the COO export.
- A patch's faces count where its `boundary_scale` for the condition is 1 (a
  physical side), not where it is 0; anything between is refused.
- The weakly glued containers (Nitsche FEM, DG) refuse the term: their
  patches would couple their own faces only. DG schemes refuse it anyway, and
  a free boundary in DG would also need the axis condition `psi = 0` imposed
  weakly with `A = I/r`, unbounded there.

## Evaluating a container field (2026-11-02)

- `BlockStructuredVariables.evaluate(points)` used to `vmap` the locator and a
  `lax.switch` / slot read over all the points: a batched slot read copies the
  patch's data once per point. Measured, 8000 points: 4 spline patches 493 MB
  to locate and 540 MB to evaluate, 196 affine Lagrange patches 485 MB. Now
  the points go `chunk` at a time (`lax.map` with `batch_size`, so still
  traceable and differentiable); the default chunk fits 256 MB from the size
  of one patch's mesh and variables (`BlockCellLocator.chunk_size`): 39 MB and
  92 MB, 80 MB on the Lagrange grid, flat from 8000 to 40000 points. The
  corner-plane ranking of the locator already is the bounding prefilter (one
  `(patches, faces)` comparison per point, one or two inverse maps), so no
  separate box test was added.
- `evaluate_on_pieces(logical_points)` reads every patch at reference points
  with no location: cell and cell point by index arithmetic from the logical
  point, `x = F_p(xi)`, one `vmap` per group of patches (stacked data, as the
  assembly does), `piece_chunk` patches at a time. Accepts `(n, dim)` for all
  patches, `(n_patches, n, dim)` or a list of arrays of any lengths
  (`cell_sample_points` builds the per-cell midpoints, patch cell counts being
  free). A logical point on a patch side belongs to the patch asked, so the
  values of a field that is only C^0 across an interface are those of that
  side. Basis without `local_basis_by_logical`: falls back to the patch's
  `local_evaluate_pure` at the mapped points.

## `ConformingProjector._joined`: every patch in one program (2026-11-06)
- The Galerkin projection of a container's blocks ran one `_project_cells`
  per patch (one program per patch shape: 15 on the JET wall mesh), then
  one stack per group (22). When every member is a plain `CellProjector`
  (no Dirichlet blend) and the blocks are plain arrays of one cell shape,
  `_project_all` takes the fine cells of all patches laid end to end, each
  patch's `left` / `right` / parents offset, and splits the coarse cells
  back into the coarse groups: one program per level. Same products and
  sums. Otherwise the per-member path is unchanged.

## Lagrange levels of the wall meshes (2026-11-06, second performance pass)
- `LagrangeCells` (basis/analytic_bases.py): the nodal Lagrange basis by
  logical as a cell family (nothing per cell). The L2 / H1 errors of the
  wall containers in Lagrange went from 39 programs to 12 (JET g1 q2 r2
  warm 5.7 -> 0.45 s), the same values.
- `ConformingBlockStructuredFEscheme.coo_from_blocks`, permutation case
  (nodal numbering, no extraction): the per-patch sum of duplicates and the
  Dirichlet slopes in numpy when concrete, one concatenation on the host
  (and `EllipticFEscheme._block_entries` concatenates host blocks in
  numpy): eager, each patch shape compiled its scatter-add, gather and
  products. JET g1 q2 r2 multigrid set-up 395 -> 139 programs, results
  identical (49477 DOFs, 4 levels, 43 its).

## One gather for every group (`ExtractionOperator.gather_groups`, 2026-11-07)
- The container's operator product (`_block_apply`), its residual and its
  linearisation gathered `E_p g` and scattered `E_p^T` group by group: on
  JET g1 r2 (18 groups) the solve's program held 108 scatter-adds into the
  finest vector and 108 into the middle level's, plus 324 vmapped scatters
  of the weighted rows, per CG iteration body. `gather_groups` /
  `scatter_add_groups` lay every patch of every group end to end (index,
  signs and weighted rows joined once on the host, `_joined_device`): one
  gather, one weighted scatter, one scatter-add (two with weighted rows)
  per product. Same per-patch arithmetic; the accumulation order of the
  global vector changes (rounding).
- Measured (JET g1 r2 B-spline q3, cold, load 4-5): solve XLA compile
  4.9 -> 3.2 s, solve 9.8 -> 8.0 s; the set-up's power iterations and
  linearisation shrink the same way. Iterations and errors unchanged.
- The patches' Dirichlet blend of the joined cell product
  (`_joined_dirichlet_blend`): site by site `out <- out + w m (x - out)`,
  so a node ends at `x - prod_k (1 - w_k) (x - out)`; one scatter-multiply
  of the joined vector instead of a vmapped blend per group and condition
  (exact for scales 0 / 1, rounding otherwise). The scales alone
  (`_dirichlet_data(with_values=False)` with stacks) are a gather of the
  stacked weights, no vmap. Solve XLA 3.2 -> 2.5 s, solve 7.9 -> 7.0 s.

## The container solve takes the multigrid's linearisation (2026-11-07, perf pass 5)
- `BlockStructuredScheme.solve` checks `linearisation_point_ok` as
  `Galerkin.solve` does, so `LinearKrylov(operator_source="preconditioner")`
  is safe on a container: the finest level's blocks and residual, assembled
  at the hierarchy's set-up, are the solve's operator and right-hand side,
  and the solve's program traces no assembly (JET g1 r2 B-spline q3: solve
  compile 4.6 -> 2.3 s, solve 7.1 -> 4.7 s, identical results). The
  scimba-plasma-dev wall example uses it with the multigrid.
- `Level._traced` and the linearisation's jit guard skip their walk of the
  whole tree outside any trace (no tracer can be live there).
- `grouped_by_structure`: a sequence of concrete pytrees as a
  `GroupedSchemes` stacked by structure. A weighted `ConformingPatchTransfer`
  whose global `P` is assembled keeps its per-patch transfers that way (they
  serve the set-up only), and `ConformingProjector` its members per group:
  the multigrid crossed every solve as 10.5k leaves at JET g1 r2 (4128 per
  transfer, 688 per projector at r1), every one an HLO parameter of the
  solve's custom_vjp (the forward reads 239). Now 1142 leaves: solve 4.7 ->
  3.8 s (flatten, trace and dispatch of the arguments).

## Galerkin levels: constrained columns (2026-11-09, `projection.CellProjector(column_scale)`)
- Bug: the nodal branch of `galerkin_projector` projected `P^T K P` over every coarse DOF and let
  the coarse scheme re-impose only the Dirichlet ROWS. A rediscretised level lifts Dirichlet, so its
  constrained COLUMNS are zero; the Galerkin level kept the free rows' coupling `A_fd` to them, a
  non-symmetric operator. Harmless for an exact coarse solve (right-hand side zero on the
  constrained DOFs: two-level Galerkin worked), wrong for a SMOOTHED Galerkin level: the
  multiplicative Schwarz post-sweep applies `A_ii^-T` and writes `-A_fd^T A_ff^-T r_f` into the
  Dirichlet DOFs; the correction then carries boundary values that `P` spreads into free fine DOFs.
- Measured, JET c0 Q2 cell list, Q1 r1 -> Q2 r1 -> Q2 r2: Galerkin 185 CG iterations vs 32
  rediscretised; two-grid cycle on the Galerkin Q2 r1 operator: energy factor 10 per cycle (NaN on
  the first); the global free-free matrix was symmetric and SPD all along, the Schwarz local blocks
  (constrained DOFs included) had asymmetry 22 and 12 were indefinite. HB on the cell list: NaN.
- Fix: `galerkin_column_scale(coarse_scheme, space, parent)` (elliptic_fe_scheme.py), the slopes
  `prod (1 - s)` of each parent's DOFs (exactly what the lifting puts on the rediscretised columns),
  applied to the right prolongation inside one jitted `_project_cells_free`; mono-space nodal,
  `MaterialisingProjector` and multi-space branches. Vector elements (blended rows) and containers
  unchanged. After: 32 = 32 (JET), HB 46 = 46 (jet 4x48 r2). Guard: `test_cell_maps::
  test_galerkin_levels_are_symmetric_and_smooth_like_rediscretised_ones` (asymmetry 0.12 -> 1e-16).
