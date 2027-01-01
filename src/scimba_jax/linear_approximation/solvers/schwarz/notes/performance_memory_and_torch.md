# solvers/schwarz: Performance traps, caches, memory, torch, batching

Themed part of the design notes of this folder (index: `../NOTES.md`). Sections are verbatim, in chronological order.

## Performance traps met (2026-10-23)
- Captured constants: the probing built a dense `(width, n_dofs)` numpy
  probe per colour; inside the solve's trace each one is a constant of the
  compiled program: JAX warned of 2.31 GB captured on the 52k-DOF Helmholtz
  and the RAS / ORAS solves took 8.9 / 11.1 s. Built by a scatter from the
  index table: no warning, 4.4 / 6.0 s.
- Eager first-call setup: grouping the inverses by colour with device ops
  compiled one small XLA program per shape (setup of a multiplicative MG
  smoother 0.26 s against 0.11 s for the code before the framework). The
  inverses stay numpy while concrete and are converted once: 0.10 s, the
  same as before; cycles equal or faster (additive cell patches, 4096 DOFs,
  0.71 -> 0.51 ms).
- Loops of scatters per patch (`local_problems`) or per mode
  (`ModeBlocks.blocks`) unroll, under the trace, into a graph that grows with
  the patches or the modes: one gather / scatter for all of them now.

## Frozen preconditioner and setup cost (`FrozenSchwarz`, 2026-10-23)
- `Schwarz.build` runs inside the solve's trace: a full setup per solve
  (per stage of a time loop) and its tables compiled in. `Schwarz.freeze(
  scheme)` sets up once, outside, and returns `FrozenSchwarz`, a pytree whose
  state (`SmootherState`) and coarse state (`CoarseState`, now a pytree: a
  transfer or a `Z` matrix, and the LU) are children: the solve receives
  them as arguments (a ScimbaPytree preconditioner is split from the static
  solver, `solvers/base.py`), and the time scheme carries it as a dynamic
  field (`_stage_preconditioner`, split from `newton_kwargs`: in the static
  kwargs its arrays were 17.5 MB of constants of the time loop).
- `freeze` with a block-linearised FE scheme reads the element matrices'
  COO triplets (`level_from_scheme(...).matvec`): the blocks by indexing,
  inverted and grouped in numpy, no probing. Without triplets the numeric
  part runs in ONE compiled call (`_frozen_setup`), the topology computed
  eagerly first (it reads the concrete mesh); op by op it compiled 246 small
  programs (3.3 s). The coarse Galerkin product is one compiled call too
  (`_galerkin_columns`, 1 s eager at 66k DOFs).
- `coo_lookup` crosses each triplet's row and column patches (the DOF ->
  (patch, slot) table, multiplicity^2 tests) instead of generating every
  patch's `width^2` keys (2.2 s at 66k DOFs); `constrained_dofs` reads the
  scheme (`hierarchy.constrained_flat_dofs`) instead of building a `Level`,
  which assembled every element matrix (0.6 s); the cell graph is built once
  per decomposition (it was per subdomain).
- Measured (CPU, Q1 Poisson, 16 x 16 subdomains, overlap 1, first / warm):
  freeze 128^2 one level 0.53 / 0.05 s, two levels 0.23 / 0.09 s; 256^2
  (66k DOFs) one level 1.17 / 0.46 s (was 3.97), two levels 0.63 / 0.61 s
  (was 1.46). Solve with the frozen two-level, 256^2: 17 CG iterations,
  0.13 s warm. Heat equation, 20 implicit Euler steps on 64^2 with a
  two-level Schwarz per stage: built per stage 2.68 s first (86
  compilations), 0.16 s warm; frozen 0.63 s first (3), 0.14 s warm; same
  7 iterations per stage.
- Recompilation: none for a new identical `Schwarz` (one level, two levels,
  ORAS), nor for a new scheme on the same mesh (measured with
  `jax_log_compiles`; a fresh closure as the test's source was what
  recompiled). Two freezes of one configuration share a treedef.
- MG smoother path unchanged (setup and cycles as before the framework).

## One layout of the factors, one executable per shape (2026-10-23)
- `setup` built the factors twice, flat (additive, restricted) and grouped
  by colour (the sweep); a combination reads one of them: only that one now.
- `FrozenSchwarz` keeps the configuration its application reads
  (`_apply_config`: combination, damping, coarse mode, local solver); the
  rule, coupling, transmission, model and coarse space only shaped the
  arrays of the state. And the model is a child only where an application
  reads its operator (a sweep, a hybrid coarse correction). RAS, ORAS and
  ORAS on the shifted operator of the same shapes now share one compiled
  solve (Helmholtz example: 0.42 s of compilation each before, 0.00 after
  the first).

## Restricted: only the owned rows of each inverse (2026-10-24)
- RAS / ORAS prolong each local solve by the owner partition: the rows of
  `A_i^-1` a patch does not own were computed to be multiplied by zero.
  `_owned_rows` keeps only the owned rows (`take_rows` of the local solver;
  by nodes for `complex_inverse`), padded to the largest count, with their
  global DOFs (`rows_idx`); the transpose reads the same rows. Not for an LU
  (no rows to select) nor the additive and multiplicative combinations
  (they read every row).
- The weights folded into one `scale = D_i w_i` per slot (the mask
  multiplications were redundant: padded slots read the zero scratch entry
  and scatter into it).
- Measured (Helmholtz k = 160, ORAS 16 x 16, 1050-DOF patches, about 83 %
  of the slots owned): one application 20.3 -> 17.1 ms (real inverses),
  10.6 -> 9.0 ms (complex); warm solve 4.59 -> 4.03 s; the same operator
  bit for bit, the same 188 iterations.

## Built per solve: the operator's triplets, no probing (2026-10-23)
- A `Schwarz` built inside the solve (not frozen) probed the operator with
  coloured JVPs: the mono-space FE scheme wrapped its `BlockMatvec` in a
  lambda (losing `coo()`), and `NewtonKrylov` handed no operator to the
  preconditioner's build. `_linearize_scheme` now returns the `BlockMatvec`
  itself (its output in the input's shape) and `NewtonKrylov` passes the
  initial linearisation to a `wants_operator` preconditioner: the blocks by
  indexing on both Krylov drivers. Measured (Q1 Poisson, 16 x 16
  subdomains): 128^2 first solve 3.15 -> 0.64 s (one level), 2.85 -> 0.33 s
  (two levels); 256^2 warm 1.08 -> 0.66 s, 0.97 -> 0.54 s.
- ORAS freeze: `cell_blocks` called `element_matrices` eagerly (474
  op-by-op compilations); it calls the scheme's compiled block function now.
  8 x 8 Helmholtz ORAS freeze 6.5 -> 2.35 s.

## Cost of an application, and `precision` (2026-10-23)
- Measured (CPU, Q1 Poisson 256^2, 66k DOFs, 16 x 16 subdomains, overlap 1,
  patches padded to 357 slots), one application of the frozen operator
  against one matvec (0.58 ms): AS / RAS with inverses 2.6 ms (4.6
  matvecs), with batched LU 24 ms (42: `lu_solve` under `vmap` is two
  batched triangular solves, slow on CPU, so the inverse stays the default),
  two levels (hybrid) 4.1 ms (7.0), multiplicative 4.3 ms (7.5, overlap or
  coupling colours alike).
- The batched product `(n_patch, w, w) x (n_patch, w)` is 2.4 of the 2.6 ms:
  memory bound. `precision="float32"` stores the factors in single
  precision and casts the patch residuals to it, the Krylov staying in
  double: 2.68 -> 1.41 ms (one level), 4.06 -> 2.87 ms (two levels), 4.32 ->
  3.07 ms (multiplicative); iteration counts unchanged (95 / 98, 17 / 17,
  25 / 25 to 1e-8), warm solve 0.66 -> 0.44 s, 0.21 -> 0.17 s.
- Multiplicative as a preconditioner (BiCGStab, two applications per
  iteration): 25 iterations, 0.84 s warm; the two-level additive with CG
  does 17 in 0.21 s. Its place is the smoother and the stationary solver.
- Size groups (patches grouped by width rather than padded to the widest):
  not worth it on boxes (widths 289 to 357 on 256^2, at most 1.5x in the
  product, less in practice); they would matter on unstructured partitions
  of uneven size.

## Bounded caches (2026-10-24)
- The module caches (`_TOPOLOGY`, `_PROBING`, `_ALGEBRAIC`, `_PROBES`,
  `_COO_LOOKUP`, and `_COLOUR_CACHE` of `preconditioners.py`) were plain
  dicts and kept every mesh of a sweep. They are `utils.BoundedCache` (LRU):
  32 topologies and probings, 16 GDSW topologies and coarse probings, 32 COO
  lookups, 64 colourings. A miss recomputes eagerly; under a trace the
  topology of an unstructured mesh cannot be recomputed (`Subdomains.seeds`
  reads the nodes) nor keyed by its bytes (`_mesh_fingerprint` is None), so a
  per-solve set-up under a jit on such a mesh relies on a warm entry: freeze
  it instead.

## Torch: row-major factors, and the solve as one compiled site (2026-10-24)
- `_device` uploads `np.ascontiguousarray(a)`: torch keeps a numpy view's
  strides, and the owned rows of `complex_inverse` are a `moveaxis`. Every
  batched product then copied the whole factor (einsum on the strided
  `(64, 2, 400, 484)` rows: 28 ms against 7.7 ms contiguous). Helmholtz
  ORAS, BiCGStab, eager torch, one thread, the machine loaded: k = 20 / 40 /
  80, 137 / 1069 / 5428 ms -> 76 / 383 / 2121 ms; with the FE blocks made
  row-major too (fem/NOTES.md) 60 / 298 / 1877 ms. Same values (a JAX
  array is always row-major). Quiet machine, before / after both changes:
  77 / 545 / 4251 -> 58 / 276 / 1606 ms (JAX 5.2 / 35 / 302 ms).
- What is left at k = 80 is the batched product itself: Accelerate's
  `dgemm` with two right-hand sides streams the rows at about 26 GB/s
  (7.6 ms for 198 MB), XLA at 93 GB/s (2.1 ms), and both give the same bits.
  Two batched `gemv` take 5.8 ms but change the rounding: not taken.
- `FrozenSchwarz.builds_from_operator`: its `build` reads itself and the
  operator only, so the Krylov loop and the preconditioner run in one torch
  compile site (`solvers/newton.py`, `krylov_solve`). Mode `"on"`, one
  thread, quiet machine: two-level additive 32^2 12.5 -> 5.9 ms, GDSW
  10.4 -> 5.3 ms, ORAS k = 20 / 40 / 80 44 / 498 / 3940 -> 17 / 143 /
  1116 ms. The compiled ORAS does 46 and 52 iterations at k = 40 and 80, as
  JAX; eager torch does 46 and 51 (before and after): that count is
  rounding-sensitive there. `FrozenModeBlocks` does not declare it: its
  `"mg"` local solver runs a multigrid whose scans do not compile.

## Compiled torch: two failures of `test_schwarz.py` (2026-10-26)
- Mode `on` failed 4 tests that pass on JAX and on eager torch. Neither was a
  wrong value; both stopped the compiled cell assembly.
- RT0 vertex stars and the AFW smoother: `_apply_maps` (fast assembly) took
  `int(np.prod(blocks.shape[2:-1]))` on a one-element shape. Dynamo turns a
  numpy reduction of a one-element constant into a tensor op, and `int()` of
  it is a graph break (an error under `fullgraph`). Minimal reproducer
  (torch 2.14.1):

  ```python
  import numpy as np, torch
  f = lambda x: x.reshape(-1) * int(np.prod(x.shape[1:2]))
  torch.compile(f, fullgraph=True)(torch.ones(2, 3, 4))  # Unsupported
  # x.shape[1:] (two elements) compiles; math.prod always does
  ```

  Fixed by `math.prod` there and at the other shape products reachable
  under a compiled site (`neumann.py`, `time_discrete_fe_scheme.py`, the
  torch hat's `vectorize` and `unravel_index`).
- ORAS beats RAS: the scheme's fast-assembly plan was first prepared inside
  the `torch.func` linearization of the matvec, so its tables were grad
  wrappers, dead once the grad returned (no storage). Reproducer:

  ```python
  import torch
  cache = {}
  def f(x):
      cache["c"] = torch.ones(3, dtype=x.dtype)
      return (x * cache["c"]).sum()
  torch.func.grad(f)(torch.ones(3))
  torch.compile(lambda t: t * 2)(cache["c"])  # no storage
  ```

  Fixed at the cause (`scimba.outside_traces`, see the NOTES of
  `galerkin/fem`) and at the compile site (`scimba.jit` unwraps dead
  wrappers, as eager torch reads through them).

## In a batch of solves (2026-10-29)
- `Schwarz.build` sets the patches, local factors and coarse space up on the
  operator of each solve, traced: inside `solve_pure_batch` each member gets
  its own (tested in `test_per_solve_compliance.py`: RAS, multiplicative on
  vertex stars, ORAS, geometric, GDSW and GenEO coarse spaces; vmap equal
  to the loop, 0 compilations for new parameters). `per_solve(schwarz)`
  returns it (`sets_up_on_solved_scheme`), except with a fixed `model`,
  refused there and inside a batch whose blocks vary.
- A `FrozenSchwarz` refuses a batch whose operator blocks vary (it would
  precondition every member with the operator it was frozen on), unless
  `freeze(..., shared_in_batch=True)`; `per_solve(frozen)` refuses (the
  rule was dropped at freezing: give the Schwarz itself).
- Found on the way: a scheme first built inside a `jit` stored traced
  geometry on the shared mesh (`request_storage`), and the next solve
  outside the trace met an escaped tracer. The mesh tables are now computed
  outside the trace (`scimba.run_outside_traces`).
- `HGenEOCoarse`: its `left`/`right` schemes are fixed, so its coarse basis
  does not follow a batch over media (its `E = Z^T A Z` does).

## Set-up memory: chunks of patches, no copies, release between rows (2026-10-30)
- Measured on `scattering_schwarz_vs_mg.py disk` (k0 = 10 pi, 45 960 DOFs):
  13.4 GB max RSS, 16.4 GB peak footprint. The peak was the set-up of the
  8-subdomain rows: the Robin blocks of ALL patches at once (`(8, 7.9k,
  7.9k)` real, 4 GB), copied by the scatter and the `where` (3 copies), then
  the complex halves, the complex inverses and `(P, Q)` (4 more), then the
  stored factors three times (flat, taken by colour, device copy). Reduced
  case (k0 = 5 pi, 23 328 DOFs, `K0_FACTOR=0.5`), 8 subdomains, width 3 984:
  `local_problems` +2.1 GB, `complex_inverse` +4.5 GB transient for a
  0.5 GB result, then 3 x 0.5 GB. The caches (`_TOPOLOGY`, `_COO_LOOKUP`)
  hold index tables only: no dense array was kept across rows (live arrays
  0.07 GB after each row); what grew was the allocator's retained free
  pages (RSS up, footprint flat).
- `Schwarz(chunk=...)`: when the set-up is concrete the patches are
  assembled (`local_problems(patches=(first, last), shared=...)`,
  `dense_blocks_from_coo(patches=...)`), inverted and written into the final
  array a chunk at a time. Default: as many patches as keep the real blocks
  of a chunk under the budget (512 MB when this was written, now adaptive,
  see "Adaptive chunk budget"; a chunk of one patch is the floor). Under a trace (batches, `build`) nothing changes: one program for
  all the patches. The factors are bit for bit those of the unchunked
  set-up (`test_a_chunked_setup_stores_the_same_factors`).
- The factors are written in their final layout while they are inverted:
  by colour with padding for the sweep (`layout="grouped"`), the owned rows
  only for the restricted combination (`"owned"`): no flat copy, no `take`
  copy. The element matrices and the cut-face Robin masses are computed once
  per set-up (`shared`); `_scatter_pairs` pads to a coarse ladder of sizes
  so successive chunks share compiled programs. `complex_inverse` fills its
  complex block in place (no `a + 1j * b` temporaries). The coarse LU
  factors `E^T` donating its input (2 copies of the dense matrix, not 3).
  `release_freed_memory()` (`utils/memory.py`: `malloc_zone_pressure_relief`
  on macOS, `malloc_trim` on glibc) is called at the end of the set-up.
- Reduced case, fresh process per row (RSS / footprint, GB; set-up s):
  | row | before | after |
  | ORAS 8 additive | 7.63 / 4.36; 9.3 | 5.1 / 1.8; 10.4 |
  | ORAS mult 8 | 7.62 / 4.33; 11.5 | 5.4 / 1.8; 10.5 |
  | ORAS 16 additive | 4.88 / 1.98; 8.0 | 5.1 / 1.6; 8.4 |
  | ORAS mult 32 | 4.48 / 1.74; 9.4 | 4.0 / 1.6; 8.0 |
  | mult 32 + coarse | 4.86 / 1.77; 9.7 | 3.5 / 1.7; 10.3 |
  Solve times and iteration counts (76 / 12 / 485 / 205) unchanged. With
  `chunk=1` the peak RSS of the 8-subdomain rows is 3.4 to 3.8 GB but the
  set-up takes 13 s (the threaded inversion needs several patches): the
  default keeps the time, `chunk` trades it.
- Whole example, reduced, all rows in one process: 8.49 GB RSS / 5.12 GB
  footprint / 110.8 s before, 5.79 / 2.09 / 111.4 s after (gc and the
  allocator release between the rows; `scimba.clear_caches()` between rows
  cost 10 s of recompilation and is not done). Full size (TWO_LEVEL=1): 7.9
  GB RSS / 6.06 GB footprint / 212 s; iterations 558 / > 1500 / 76 / 15 / 51
  / 29, 2.4e-11 from the multigrid, as before. The 8-subdomain set-ups take
  33 to 39 s there (a chunk is one patch of 500 MB of real blocks).
- `precision="float32"` (existing, opt-in) halves the stored factors
  (footprint 1.44 -> 1.23 and 1.70 -> 1.28 GB on the 8-subdomain rows) but
  mult 8 needs 13 iterations instead of 12 and mult 32 does not converge in
  1 500 (reduced case): not a default.
- The compiled solve has a temporary of about the size of the factors
  (XLA buffer assignment): not the factors copied but the matrix-free
  operator's element-level intermediates (`f64[96, 48, 24, 64]`), which
  scale with the mesh, not with the Schwarz data.

## Adaptive chunk budget (2026-11-01, user decision)
- The default `chunk` came from a fixed `CHUNK_BYTES` = 512 MB. It is now
  `chunk_bytes()`: a quarter of the available memory (`psutil` if installed,
  `/proc/meminfo` otherwise, the 512 MB floor if neither can be read) divided
  by 4 for the transients (next point), capped at 2 GB, never below 512 MB;
  `SCIMBA_SCHWARZ_CHUNK_MB` fixes it (no floor, a chunk is one
  patch at least) and `Schwarz(chunk=n)` fixes the number of patches. Read at
  each set-up, so a long process follows the free memory of the moment.
- A chunk's transient is several times its real blocks (the complex halves,
  the inverses; measured below, each extra patch of a chunk adds 0.3 to 0.75
  GB of peak for 0.127 GB of real block, 2 to 6 times), and a budget that
  holds every patch is the old unchunked set-up. On a machine with 17 GB
  available the budget is 4.3 GB: 36 patches of width 3 984 per chunk, i.e.
  all 8 of the reduced Maxwell case, which peaked above 6 GB (run stopped at
  6.4 GB) against 4.9 GB with 4 patches per chunk. A quarter of the memory
  is a ceiling for a machine that has nothing else to do; on a shared one,
  set the variable. Hence the transient factor 4 and the 2 GB cap (user
  decision, same day): with 17 GB available the budget is now 1.07 GB, 2
  patches per chunk on the full-size case.
- Measured on the reduced case of `scattering_schwarz_vs_mg.py disk`
  (`K0_FACTOR=0.5`, 23 328 DOFs, 8 subdomains, width 3 984: 127 MB of real
  block per patch), fresh process per row, two threads, with a 6 GB
  guard. The full size (45 960 DOFs, 500 MB per patch) peaks at 7.9 GB with
  the old default, so the budgets 0.5 / 1 / 2 GB (1 / 2 / 4 patches per
  chunk there) are measured here at a quarter of the memory with the same
  patches per chunk, 128 / 256 / 512 MB; 1 GB and above (all 8 patches)
  exceed the guard on this case, the machine's limit, not the code's:

  | row | budget | patches per chunk | set-up | iterations | peak RSS |
  |---|---|---|---|---|---|
  | ORAS mult 8 | 128 MB (0.5 GB full size) | 1 | 14.3 s | 12 | 3.1 GB |
  | ORAS mult 8 | 256 MB (1 GB) | 2 | 13.1 s | 12 | 3.4 GB |
  | ORAS mult 8 | 512 MB (2 GB) | 4 | 11.5 s | 12 | 4.9 GB |
  | ORAS mult 8 | 1 GB and adaptive (4.3 GB) | 8 | stopped | | > 6.1 GB |
  | ORAS 8, additive | 128 MB | 1 | 14.9 s | 76 | 2.7 GB |
  | ORAS 8, additive | 256 MB | 2 | 13.3 s | 76 | 3.1 GB |
  | ORAS 8, additive | 512 MB | 4 | 11.5 s | 76 | 4.7 GB |

  Iteration counts and solve times (0.4 to 0.5 s) do not move: the factors
  are the same. Doubling the chunk saves 1 to 2 s of set-up (10 to 20 %) and
  costs 0.3 to 1.5 GB; the step from 2 to 4 patches costs 1.5 GB for 1.6 s.
- Advice: when the memory is short, more subdomains with a coarse space rather
  than a bigger chunk. The local block is `8 width^2` bytes and the width
  shrinks with the number of subdomains, so the chunk holds more patches for
  the same memory and the dense inverses cost less. Reduced case, default
  chunk of the time (table above): ORAS mult 32 sets up in 8.0 s at 4.0 GB RSS
  and ORAS mult 32 + coarse in 10.3 s at 3.5 GB, against 10.5 s and 5.4 GB for
  ORAS mult 8. What more subdomains cost is iterations (full size: 15 for 8,
  51 for 32), which the coarse space brings back (29). A bigger chunk only
  buys a few seconds of a threaded inversion.

## Dense blocks from triplets, by rows (2026-10-31)

- `dense_blocks_from_coo` on concrete values: the summed triplets as a CSR
  (keys summed once and cached by their bytes, `_summed_keys`), each batch
  of patches reads the rows of its DOFs and keeps the columns that fall in
  the patch (`_fill_blocks`, a slot table `(batch, n_dofs)`), written
  straight into the output. It replaces the global `coo_lookup` on that
  path: four int32 per present entry of every patch, kept in a cache (650
  MB for the 4096 cell closures of 100 DOFs of the 3D C^1 spline product),
  and `width^2` binary searches per patch. Measured on that level: 5.5 s ->
  1.3 s, the lookup's 1.7 GB gone. Under a trace the sparse `coo_lookup`
  stays (its tables are constants of the program; they hold the present
  entries only).
- Complex values are summed in two passes (`bincount` takes real weights).
- A container's block linearisation hands a `BlockMatvec` (it handed a
  plain function): inside a solve, Schwarz then reads the triplets instead
  of probing. Probing 4 product patches of about 2500 DOFs vmapped the 3D
  matvec over 2500 probes per colour, and the compilation of that program
  passed 13 GB (the spline rate test of `test_gk_products.py`, killed); by
  the triplets the solve peaks at 3.7 GB RSS, same 12 iterations and
  error.

## Compile of the cycle: indices in bounds, rows beside the factors (2026-11-10)
- One V-cycle of the JET Q2 chain r4 (3 smoothed levels, 20-27 sweep groups each) lowered to
  10.9k HLO ops and compiled in 2.3-2.8 s; ~1 400 of the ops were the compare / select / add that
  `x[idx]` and `x.at[idx].add(v)` emit to wrap negative indices, at every gather and scatter of
  every group step. The sweep's gathers and scatters are now bare (`local.gather_in_bounds`,
  `local.scatter_add_in_bounds`), and so are the cell-table reads and writes of the FE block
  apply and of the nested transfers (`utils/indexing.rows_in_bounds`, `rows_add_in_bounds`; a host
  table with a negative entry keeps the plain indexing). 10.9k -> 7.1k ops; one cycle compiles in
  1.8 to 2.3 s against 2.8 (loaded machine) and runs in 151 against 202 ms. Same arithmetic
  (errors equal to 1e-11 relative, the scatter order is XLA's either way).
- A 456k-entry cell table as an HLO constant costs ~0.04 s of compile (measured against the same
  table as an argument): not worth moving out of the static data.
- `Schwarz._side_work`: the groups' operator rows and the star group are made in a thread while
  the dense blocks are factored (neither reads them): JET r4 finest set-up 3.83 -> 3.42 s.
- Tried, not kept: (a) every level set up at once (`MG.setup` runs the finest alone first):
  MAST-U r4 peak 3.0-3.5 -> 3.9 GB for no time gained; (b) the small levels' colours stacked
  and scanned (one compiled step): compile -1.2 s but the warm solve 1.3 -> 3.4 s (a slice and a
  whole operator per colour); only the smallest level: compile -0.6 s, warm +18 %.
- Loaded A/B, committed -> now (JET Q2 r4, 2 interleaved runs): solve program compile 3.90 / 3.67
  -> 3.26 / 3.14 s, first solve 6.71 / 6.18 -> 5.76 / 5.55 s, 7 its both; MAST-U HB r2: set-up
  3.73 -> 3.44 s, solve 3.53 -> 3.01 s, 8 its both, peak +50 MB.
- Interleaved best of 3 in the coordinator's window (load average 7-11 from other processes,
  no other python run; JET Q2 r4 rings off; 186cbfca2 -> 0775a98a0): best cold 19.01 -> 17.39 s,
  mean 19.18 -> 17.82 s; minima per stage: levels 7.43 -> 6.94 s, first solve 6.75 -> 5.47 s;
  solve program compile 4.0 -> 3.3 s (mean); warm and compile counts (57) unchanged, 7 its.
