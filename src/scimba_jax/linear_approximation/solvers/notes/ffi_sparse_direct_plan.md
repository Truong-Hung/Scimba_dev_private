# Sparse direct solver as an XLA FFI call: plan (phase 0, 2026-11-26)

Goal: scimba's own sparse direct solver, applied inside compiled JAX programs by
a typed FFI custom call (`jax.ffi`, api_version 4). SuperLU on the CPU first,
cuDSS on the GPU later behind the same Python interface. It replaces the host
`jax.pure_callback` of `SparseDirect` (`mode_solvers.py`), which the `direct`
preconditioner of the plasma code and `MG(coarse="sparse")` use.

Status: plan plus a feasibility spike (below, section 0). Nothing is wired into
scimba yet. Design reading: diff-soup (BSD-3), klujax, umfpack-jax; no code and
no file structure is taken from them (user rule).

## 0. Spike results (2026-11-26, macOS arm64, jax/jaxlib 0.12.0.1, 12 cores)

Code: `wip_ffi/spike/` (outside the repo): `sparse_direct_ffi.cc` (about 200
lines), `CMakeLists.txt`, `spike.py`, `bench_jet.py`. SuperLU 7.0.1 is cloned to
`wip_ffi/third_party/` and built as a static PIC library against Accelerate in
`wip_ffi/build/` (CMake + Ninja, 30 s, nothing installed system-wide). The
library is loaded with `ctypes`. The FFI handler is registered with
`jax.ffi.register_ffi_target(name, jax.ffi.pycapsule(lib.Symbol))`, with no
nanobind and no Python extension module.

What works:

- Build: SuperLU + Accelerate + jaxlib FFI headers, one shared library, first try.
- `jax.jit` with the solve inside, `fori_loop`, `vmap`, `grad`, `jvp` and
  `hessian`, with a bool attribute (`transpose`). The jaxlib 0.11 failure that
  diff-soup patches around ("No registered implementation for custom call") did
  not appear. jaxlib 0.12.0.1 still parks dictionary configs in
  `mhlo.backend_config` (the code path diff-soup wraps), so the risk stays open
  for large programs (section 10).
- Equality: with the same ordering, the FFI solution equals scipy's `splu`
  bit for bit (`|x - x_splu| = 0`), for `A` and `A^T`.
- No recompilation: a new factor is a new value of the int64 handle leaf (jit
  cache 3 -> 3).
- vmap over right-hand sides (`vmap_method="expand_dims"`): one SuperLU call
  with `nrhs = batch`, equal to the loop to 6e-16. vmap over handles (a batch of
  factors) loops in C++, equal to 2e-15.
- Autodiff by `jax.lax.custom_linear_solve` (matvec from the CSR values, solve
  and transpose solve by the FFI): gradient with respect to the CSR values and
  `b`, `jvp`, Hessian with respect to `b`, all equal to a dense reference to 1e-15.

Timings (best of 5-20, one application inside a jitted program, ms):

| matrix | n | nnz/row | ordering | fill (L+U) | factor | scipy host | jit + callback | jit + FFI | 8 rhs vmap, callback / FFI |
|---|---|---|---|---|---|---|---|---|---|
| synthetic Q2-like, non-symmetric | 19 881 | 25 | COLAMD, pivot 1 (scipy default) | 9.0M | 0.43 s | 4.4-5.0 | 4.6-5.5 | 4.4-4.7 | 35 / 23 |
| same | | | MMD(A^T+A), pivot 0.01, SymmetricMode | 4.6M | 0.10-0.16 s | | | 1.9-2.1 | |
| synthetic Q3-like | 45 369 | 48 | COLAMD, pivot 1 | 38.8M | 4.2 s | 19.4 | 21.0 | 20.9 | 161 / 116 |
| same | | | MMD(A^T+A), 0.01, sym | 24.1M | 0.68 s | | | 9.9 | |
| JET k=1 S, separatrix (`S_sep.npz`) | 45 504 | 248 | COLAMD, pivot 1 | killed over 6.2 GB | | | | | |
| same | | | MMD(A^T+A), 0.01, sym | 105M (scipy count) | 10.2 s | 38.2 | 38.2 | 37.6 | 308 / 218 |
| JET k=1 S, wall (`S_wall.npz`) | 76 816 | 248 | MMD(A^T+A), 0.01, sym | 198M | 22.7 s | 69.4 | 69.5 | 69.7 | 559 / 415 |

`fori_loop` of 20 applications: callback 93 ms, FFI 87 ms (20k); 416 vs 404 ms (45k).

What the numbers say:

1. On the CPU the callback costs at most 0.2-1 ms per application. That is
   5-10 % of a solve at 20k and nothing measurable at 45k-77k. Replacing the
   callback by the FFI does not speed up a single CPU application. The FFI
   brings capabilities: `vmap` (8 right-hand sides in one call: x1.4-1.5),
   autodiff, values refreshed inside `jit`, no GIL (factors applied in parallel
   threads) and the GPU, where a callback means a device-host-device copy and a
   synchronisation per application.
2. The ordering is the large CPU lever, and it is available today in scipy.
   `SparseDirect` uses scipy's defaults (COLAMD, partial pivoting with
   threshold 1). On the FE matrices, MMD on `A^T + A` with a diagonal pivot
   threshold of 0.01 and `SymmetricMode` halves the fill, factors 3-6 times
   faster and solves 2 times faster. On `S_sep` COLAMD was killed above 6.2 GB;
   the MMD ordering fits in 2.6 GB (wall: 4.6 GB). Residuals: 1e-13 on S
   (1e-15 with COLAMD on the synthetic matrices).
3. SuperLU's transposed solve (`TRANS`) runs about 2 times slower than the
   forward one (9.0 vs 4.4 ms at 20k, 44 vs 21 ms at 45k): the forward solve
   uses supernodal BLAS blocks, the transposed one does not. The factor is
   therefore of `A` itself (CSC); a CSR given as the CSC of `A^T` would put
   every forward solve on the slow path.

## 1. Structure and values; the factor across calls

Three objects, following scimba's rule "structure once on the host, values in
one jit":

- `Analysis` (host, once per pattern): `n`, the CSR pattern, the CSR -> CSC
  gather map (scimba's values are in CSR order; SuperLU wants CSC), the column
  ordering `perm_c`, the elimination tree, the options (ordering, pivot
  threshold, symmetric mode). Built by a host call, it owns a C++ object kept
  in a registry under an int64 `analysis_id`.
- `Factor` (numeric): the L and U of one set of values on that pattern, with
  `perm_r` and SuperLU's `GlobalLU_t`. A refactor on the same pattern uses
  SuperLU's `Fact = SamePattern` (ordering reused), or optionally
  `SamePattern_SameRowPerm` (pivots also reused: cheaper, unstable if the
  values move far; guarded by a residual check, see section 9).
- `handle`: an int64 array leaf `(slot, generation)` (two int64 values, or one
  packed int64). It is data, never a static field, so that one compiled program
  serves every factor and every mode (the reason today's `_FACTORS` index is a
  leaf).

The registry (C++): one mutex for the tables; each slot is a
`std::shared_ptr<Factor>` plus a 64-bit generation stamp taken from a global
counter at every factorisation, so `(slot, generation)` names exactly one
factorisation event. A solve copies the shared pointer under the mutex, then
runs without it: concurrent solves on one factor are safe (L and U are read
only, the work arrays are per call), and releasing a factor while a running
program still holds it is safe (freed when the last holder drops it). A
per-slot `std::shared_mutex` orders an in-place refactor against solves.

Two kinds of slots:

- Host-owned (phase 1): made by `Factor.from_host(analysis, values)` outside
  any trace, owned by Python. Lifetime: an owner object in the pytree's
  `aux_data` whose `__eq__`/`__hash__` are those of the analysis (so the jit
  cache does not key on the factor), with a finaliser that releases the slot
  when no pytree holds it any more, plus an explicit `release()` as today.
  Immutable after creation.
- Call-owned (phase 2): made by a `factor` custom call inside a compiled
  program, one per call instance and batch member, attached to the call with
  the FFI instantiate stage (`ffi::State`, present in the jaxlib 0.12
  headers). Freed with the executable (when the jit cache drops it,
  `jax.clear_caches()`). Each execution refactors in place with a new
  generation.

The solve call takes `(handle, values, b)`. Fast path: the slot exists and its
generation matches: solve. Otherwise (a released host factor, a call-owned slot
overwritten by a later iteration, for instance a stored handle read by the
backward pass of a `scan`): refactor `values` into the solve call's own scratch
slot (cached by generation so that it is not repeated) and solve. The result is
then always a function of `(values, b)` only: XLA may CSE, DCE, reorder or
rematerialise the calls, and a stale handle costs time, never correctness. The
values operand is a pointer to an existing buffer (no copy); phase 1 may leave
it out and raise loudly on a stale handle, as today.

Under `jit`, `scan`, `while_loop`: the solve is `has_side_effect=False`. The
in-jit `factor` call is also left without side effect: its output feeds the
solves by data dependence, CSE of two identical factor calls is harmless, and
the generation check covers reuse of its slot. The host-owned path needs no
call-site state at all.

## 2. API in scimba

- `SparseDirect(matrix, keep=None, backend="auto", ordering="auto")` keeps its
  signature and its call `r -> A^-1 r`. `backend="auto"`: FFI when the native
  package imports and the backend is JAX, the current callback otherwise;
  `"ffi"` and `"callback"` force one (an environment variable
  `SCIMBA_SPARSE_DIRECT` does the same for a whole run). Both give the same
  result (equal to round-off with the same ordering; the spike gives bitwise).
- `ordering="auto"`: MMD on `A^T + A`, pivot threshold 0.01, `SymmetricMode`
  when the pattern is structurally symmetric (checked on the host, cheap),
  COLAMD with threshold 1 otherwise. This also applies to the callback backend
  (scipy takes the same options), so it can land before any native code (open
  question Q2).
- `keep` (the augmented matrix of `MassInverse` and the plasma `direct`):
  unchanged; the padding moves into the jnp wrapper (pad, solve, slice).
- `MG(coarse="sparse")` and the plasma `direct` use `SparseDirect` unchanged. In
  phase 2, `MG.refresh_plan` accepts `coarse="sparse"`: the coarse Galerkin
  values are refreshed in the jit as for the dense LU, then refactored on the
  fixed pattern by the in-jit factor call (no recompilation, no host round trip).
- `solve_mode(..., SparseDirect)` stays a direct solve.
- New module (JAX side): `linear_approximation/solvers/sparse_direct.py`
  (Analysis, Factor, solve, the custom_linear_solve wrapper, the callback
  fallback moved from `mode_solvers.py`), re-exported by `mode_solvers`.

## 3. Autodiff

`jax.lax.custom_linear_solve(matvec, b, solve, transpose_solve)`, with
`matvec` the CSR product on the values (scimba's `RowMatvec` / `CooMatvec`),
`solve` the FFI forward solve and `transpose_solve` the FFI `TRANS` solve with
the same factor. JAX then provides the JVP, the VJP (gradient with respect to
`b` and, through `matvec`, to the values on the pattern:
`dvalues_k = -lambda[row_k] x[col_k]`), batching and higher orders, with no
custom rule written by us. Verified in the spike (gradient, jvp, Hessian to
1e-15). The transposed solve is about 2 times slower than the forward one
(section 0); adjoint-heavy uses can keep a factor of `A^T` (an option, not a
default). Gradients with respect to traced values need the factor of those
values: the in-jit factor call of phase 2.

## 4. vmap and batches (rule "every solver batches")

- The custom calls use `vmap_method="expand_dims"`: an unbatched operand gets a
  leading 1, a batched one its batch size. The C++ handler reads the leading
  dimensions:
  - one handle, `B` right-hand sides: one SuperLU call with `nrhs = B` (a
    row-major `(B, n)` array is `n`-long contiguous columns, no copy). Measured
    x1.4-1.5 over 8 sequential solves.
  - `B` handles (a batch of matrices with one pattern): a loop over members,
    phase 3 in parallel on XLA's intra-op thread pool (`ffi::ThreadPool`
    context).
- A batch of matrices inside `jit` (one MG per parameter, per member of a
  `vmap`): the in-jit factor call with batched values `(B, nnz)` returns `B`
  handles (`B` call-owned slots). Phase 2.
- `SparseDirect` stops refusing `vmap`; the test "vmap over two parameters
  equals the loop, no recompilation for new values" becomes possible.

## 5. dtypes and formats

- float64 first (`dgstrf`/`dgstrs`). float32: SuperLU's single precision
  (`sgstrf`), or an f64 factor applied to f32 data (mixed precision, as the
  dense coarse LU "in the factors' precision"); one handler per dtype, chosen
  by the dtype of `b`. complex128 (`zgstrf`) for the Helmholtz complex shifted
  Laplacian: phase 3; the transpose is the plain one (not conjugate), as
  `custom_linear_solve` expects.
- Input: CSR (scimba's host format). The analysis stores the CSR -> CSC gather
  map; the factor is of `A` (fast forward solve). Indices int32 (SuperLU's
  default `int_t`): fill up to 2^31 entries; the wall at k = 1 is 0.2e9.

## 6. Build and packaging

Decision proposed: a separate, optional native distribution in the scimba
repository, `native/scimba-native/` (name open), with its own `pyproject.toml`
on scikit-build-core + CMake. scimba keeps setuptools and stays pure Python.
`pip install scimba` works everywhere and falls back to the callback;
`pip install scimba[native]` or `pip install ./native/scimba-native` adds the
library.

- SuperLU: fetched by CMake `FetchContent` from the pinned release tarball
  (v7.0.1, URL + SHA256), built static and PIC, linked into our shared library
  (no runtime SuperLU, no system install). Offline builds point
  `FETCHCONTENT_SOURCE_DIR_SUPERLU` at a local copy. Sources are not vendored
  in git. Only the double (and later single, complex16) parts are built; no
  Fortran, no tests, no examples.
- BLAS: Accelerate on macOS (system framework, measured in the spike). Linux:
  CMake `FindBLAS` on OpenBLAS (CI image: `libopenblas-dev`); for portable
  manylinux wheels, link the `scipy-openblas32` wheel as numpy and scipy do.
  SuperLU's internal CBLAS only as a last resort (slow supernodal updates).
- Python binding: `ctypes` on a handful of `extern "C"` host functions
  (analysis, factor, release, fill, statistics) and `jax.ffi.pycapsule` for the
  handlers. No Python C API, so one wheel per platform
  (`py3-none-macosx_arm64`, `py3-none-manylinux_x86_64`), independent of the
  Python version. ctypes releases the GIL during the call (host factorisations
  of the MG set-up threads run in parallel). nanobind only if the host API
  grows.
- jaxlib FFI headers: from `jax.ffi.include_dir()` at build time
  (scikit-build-core build requirement `jax`). The FFI C ABI is versioned
  (struct sizes, API version checked at registration), so a wheel built
  against one jaxlib runs on later ones; CI checks the minimum and the latest.
- CI: a Linux x86_64 job builds the wheel and runs the FFI tests; the existing
  test jobs run with and without it (the fallback must stay green). Never Windows.
- Licences: SuperLU BSD-3 (LBNL); the bundled COLAMD is BSD-3; MC64 is used only
  by SuperLU's ILU driver, which we do not build into the solve path. Accelerate
  is a system framework, OpenBLAS BSD-3. A `THIRD_PARTY_NOTICES` file ships in
  the wheel.

## 7. Torch twin

The C library is backend neutral (raw pointers, no XLA type in the host API).
Proposed:

- Phase 1: the torch path of `SparseDirect` keeps the eager host solve (today:
  scipy; with the native package: the same library's host solve, same
  ordering, same results). `jax.ffi` joins `NOT_MIRRORED` in
  `tests/test_common/backend/test_namespaces.py` with the reason "XLA custom
  call; torch applies the same host library eagerly", next to `jax.pure_callback`.
- Phase 4 (on demand): a `torch.autograd.Function` over the same host entry
  points (forward solve, transposed solve for the backward, the values
  gradient `-lambda[row] x[col]`), then `torch.library.custom_op` for
  `torch.compile`, and cuDSS through the same library on CUDA tensors.

## 8. cuDSS later

Same Python interface (`Analysis`, `Factor`, solve, custom_linear_solve,
vmap). What differs:

- Everything is a custom call on the GPU (values live on the device): the
  "host-owned" factor becomes a factor call run once at set-up, its slot owned
  by a Python object as in phase 1.
- cuDSS has the split natively: `ANALYSIS` (reordering, symbolic) on the
  pattern, `FACTORIZATION`, `REFACTORIZATION` (new values, same pattern),
  `SOLVE` with several right-hand sides, and a uniform batch of matrices with
  one pattern. A slot holds a `cudssData_t`; the handle and the generation
  stay.
- The CUDA stream comes from the FFI context (`PlatformStream<cudaStream_t>`);
  no synchronisation with the host in a solve.
- Build: CUDA toolkit and cuDSS from the `nvidia-cudss-cu12` wheels (headers
  and library), a separate CMake target and handler names with a `cuda`
  platform registration.
- Open: cuDSS support on the CI V100 (sm_70) to check before starting.

## 9. Tests and benchmarks

Tests (small, same-run invariants, no recorded values):

- FFI solve equals scipy `splu` with the same ordering to 1e-14 (spike: bitwise),
  for `A` and `A^T`, f64 (then f32, complex).
- `SparseDirect(backend="ffi")` equals `backend="callback"` inside a jitted
  Krylov solve and in `MG(coarse="sparse")`.
- No recompilation: a second factor (new values) runs the same program
  (`_cache_size` unchanged), the second run compiles 0 programs.
- vmap over right-hand sides equals the loop; vmap over two matrices of one
  pattern equals the loop (phase 2).
- grad with respect to `b` and to the values equals the dense `jnp.linalg.solve`
  reference on a 2-cell-sized matrix; jvp; a second derivative.
- Refresh in a jit (phase 2): new values, same program, equals a fresh host factor.
- Stale handle: a released factor with values given refactors and gives the
  same result; without values it raises (no silent wrong result).
- Torch: the eager path equals the JAX one.
- Without the native package: the fallback path still passes (CI job).
- The FFI call inside the largest program we have (Newton, FGMRES, MG with
  `coarse="sparse"`, in a time loop) compiles: the guard for the jaxlib
  `backend_config` risk.

Benchmarks (in `benchmarks/`, out of the pipeline): one application, the
factor and the refactor, callback vs FFI, by ordering, at the JET k = 1 sizes:
the modemg coarse level (12k-20k) and the direct PC (S at 45k and 77k, saved
matrices `wip_jet_mhd/perf_k1/S_{sep,wall}.npz`), plus 8 right-hand sides under
`vmap`. Scripts with options, the user runs comparisons himself.

## 10. Phases, effort, risks

| phase | content | effort |
|---|---|---|
| 0 | this plan, spike (build, jit, vmap, autodiff, timings) | done |
| 1 | native package (scikit-build-core, FetchContent SuperLU, Accelerate/OpenBLAS), host `Analysis` + host factor + FFI solve f64, CSC, orderings, ctypes loader, registry with release, `SparseDirect` backend switch, `custom_linear_solve`, vmap over right-hand sides, Linux CI job, tests, doc_math page (EN/FR) | 3 days |
| 1b | the `ordering="auto"` default on the callback path (scipy options), independent of the native code | 1 hour |
| 2 | in-jit numeric refactor on the fixed pattern (FFI instantiate state, call-owned slots, generations, values fallback), vmap over matrices, gradients with respect to traced values, `MG(coarse="sparse")` refresh | 2-3 days |
| 3 | f32, complex128, parallel batch members on the XLA thread pool, iterative refinement option, METIS ordering option | 1-2 days |
| 4 | torch twin (autograd.Function, custom_op) | 1 day, on demand |
| 5 | cuDSS (same interface, device slots, batch API, GPU CI) | 3-5 days |

Risks:

- jaxlib `backend_config` parking: every typed-FFI call of jaxlib 0.12
  (scimba's and JAX's own LAPACK ones) relies on a rewrite inside XLA that
  diff-soup reports failing in some large programs under jaxlib 0.11. Not seen
  in the spike. Mitigation: the large-program test above; if it fails,
  upgrade jaxlib or report upstream; a monkey-patch of `mlir.custom_call` only
  as a last resort, with the user's agreement.
- Expectation: on the CPU the FFI does not make one application faster
  (section 0). The CPU gains are the ordering (now, independent of the FFI),
  batched right-hand sides and parallel batches; the large gain is the GPU.
- SuperLU is serial and left-looking: 10 s / 23 s to factor S at 45k / 77k.
  For dense FE rows (248 per row) a multifrontal or threaded solver would be
  faster (SuperLU_MT, cuDSS); the interface keeps the backend swappable. KLU is
  a poor fit for FE matrices (no supernodes).
- Memory: 2.6 GB (45k) and 4.6 GB (77k) per factor; call-owned slots live as
  long as their executable; a batch of `B` matrices holds `B` factors.
- `SamePattern_SameRowPerm` refactors can lose stability when values change
  a lot: off by default, with a residual check and a fallback to `SamePattern`.
- Accelerate exports the old Fortran LAPACK/BLAS names SuperLU calls (works in
  the spike); a future macOS that drops them would need the `NEWLAPACK` names.

Open questions for the user:

- Q1 packaging: a separate optional `scimba-native` distribution in the scimba
  repo (proposed), or scikit-build-core for scimba itself (every install then
  needs a compiler or a platform wheel)?
- Q2 change the default ordering of `SparseDirect` now on the callback path
  (MMD on `A^T + A`, pivot 0.01, symmetric mode): COLAMD runs out of memory on
  `S_sep`?
- Q3 the values operand on the solve (always correct, a stale handle costs a
  refactor) from phase 1, or only from phase 2?
- Q4 order of work: since the CPU application is not faster, go from phase 1
  to cuDSS (phase 5) before phases 2-3?
- Q5 torch: `NOT_MIRRORED` plus the eager host path, or the autograd twin now?
- Q6 METIS (Apache-2, a second fetched dependency) as an ordering option?

## 11. Status (2026-11-26, evening)

| phase | state | commits |
|---|---|---|
| 1b ordering | MMD on `A^T + A` (pivot 0.01, symmetric mode) when >= 90 % of the off-diagonal pattern is symmetric (the JET S: 99 %), COLAMD otherwise | `4a83f06ce`, `63381e4c8` |
| 1 native CPU | `native/scimba-native` (SuperLU, FFI solve f64/f32, batched host factor in threads), `SparseDirect` / `MassInverse` take it by default, `scimba[native]`, CI job `native`, doc_math page 13 | `bda9c9529` |
| 5 cuDSS | `libscimba_native_cuda`, same targets on `CUDA`, CI job `native-gpu`; written, compiled against the documented API and linked against stubs, never run on a GPU | `c90847223` |
| matrices | `CsrPlan`, `CsrBlock`, `SparseDirect.refreshed` | `a0e976f9a` |
| 2 | values operand, in-jit factor in slots, batches on XLA's pool, gradient in the values, `SparseLU`, `MG(coarse="sparse")` refreshed in its jit (CPU) | see `git log` |
| 3 | not started (complex, METIS, iterative refinement) | |

Benchmark (`benchmarks/benchmarks_jax/sparse_direct/bench_sparse_direct.py`, MMD, callback / FFI):
`S_sep` (45k) factor 10.6 / 10.3 s, solve 37.7 / 37.4 ms, 8 rhs 302 / 219 ms; `S_wall` (77k)
23.8 / 23.2 s, 69.6 / 69.6 ms, 562 / 419 ms; the two solutions bitwise equal.

## 12. Making the matrix: inventory and plan (user priority 2026-11-26)

What exists (host = numpy/scipy on concrete values; traced = inside a jit):

| piece | where | what it gives | structure / values |
|---|---|---|---|
| `BlockMatvec.coo()` -> scheme `coo_from_blocks` | `transfer/hierarchy.py:58`, `block_structured_scheme.py`, DG schemes | the triplets of an assembled operator from its cell blocks | rows / cols host, values traced or concrete; duplicates |
| `Level.csr()` | `transfer/hierarchy.py:385` | a level's CSR via `csr_from_triplets` | scipy sort and sum on every call |
| `csr_from_triplets` | `transfer/hierarchy.py:1321` | scipy CSR of triplets | host, sort per call |
| `canonical_csr` / `canonical_coo` | `transfer/sparse.py` | canonical form without a sort when already canonical | host |
| `CooMatvec`, `RowMatvec` (`from_matrix`), `HybridEllMatvec` | `transfer/sparse.py` | products from a CSR, `coo()` triplets | layout host once, values children |
| `MatrixLevel`, `galerkin_matrix_level` | `transfer/sparse.py:324, 549` | `P^T A P` with scipy on the host | host, per build |
| `LinearMap.matrix` (`_Composition`, `_Sum`, `_Held`, `ModeOperator.matrix`) | `basis/mode_operator.py` | the CSR of a factored map (`P^T C^T M C P`...) by scipy products | host, products per call |
| `symmetric_part` | `transfer/sparse.py:50` | `(A + A^T)/2`, the skew | host |
| Schwarz `local_blocks` / `_extraction`, `refresh.layout_plan` | `schwarz/schwarz.py:973`, `schwarz/refresh.py:151` | patch blocks `R_i A R_i^T`; the refresh plan maps COO values to the summed entries and the blocks by precomputed scatters | structure host once, values traced: the pattern to copy |
| `schwarz_inverse`, `coo_operator` | `mode_solvers.py` | Schwarz of a scipy matrix | host |

Added now (`sparse_direct.py`): `CsrPlan(rows, cols, shape)` (the summed CSR pattern and each
triplet's entry, once on the host; `values(v)` one segment sum, traced, batched; `matrix(v)` the
scipy CSR, no sort), `CsrPlan.from_operator(op)` (any `coo()` operator), `CsrBlock` (a sub-block
`A[rows][:, cols]` as a gather of the parent's CSR values: Schwarz patches, coarse spaces),
`pattern_of(plan)` (the analysed pattern, factored with `SparsePattern.factor(values)` on new
values), `SparseDirect.refreshed(values)` (a new factor on the same analysis, same programs).

The host build `operator.matrix` at 306k (JET wall r2, k = 1, the case reported at > 27 min and
10 GB): profiled with `wip_ffi/profile_matrix/profile_matrix.py` on scimba `feat/ffi-sparse-direct`
and plasma `feat/jet-core-conforming` `ecff249`: 0.19 s (7k), 2.0 s (77k), 9.0 s (306k), peak 3.8 GB,
time in scipy's SpGEMM (`csr_matmat` 43 %, `csr_matmat_maxnnz` 21 %), sums 13 %, `kron` 8 %: linear in
the size. `symmetric_part` (plasma's `ReducedProblem.matrix` adds it) 2.5 s at r2; the > 27 min
did not reproduce. The cost that grows is memory (0.93 GB per copy of S at r2; `symmetric_part`
held four temporaries, now two: transfer NOTES).

Plan (in order):
1. MG levels and coarse solves: `MG(coarse="sparse")` already goes through `SparseDirect`, hence the
   FFI backend; modemg (`SectionHierarchy.inverse` passes the MG options), the cell-list Poisson MG and
   the spline MG take it the same way. Next: the coarse refresh (`MG.refresh_plan` refuses
   `"sparse"`): the Galerkin values of the coarse level are traced, so it needs the in-jit factor
   (phase 2); outside a jit `SparseDirect.refreshed` with `CsrPlan.values` does it now.
2. Schwarz with sparse local solves: a local solver `"sparse"` beside `DenseInverse` / `DenseLU` /
   `BandedLU` (`schwarz/local.py`): each patch's block a `CsrBlock` of the operator's `CsrPlan`,
   patches grouped by pattern digest, one `SparsePattern` per group, factored as a batch in threads
   (`snx_superlu_factor`, already batched), applied by one FFI call with handles `(n_patch,)` and
   right-hand sides `(n_patch, width)` (the call already broadcasts handles against batch
   dimensions); cuDSS: one uniform batch per group (`CUDSS_CONFIG_UBATCH_SIZE`). For subdomains large
   enough that a dense block is too costly (`Subdomains(parts=...)`), not for stars.
3. Level matrices without scipy sorts: `Level.csr()` and `galerkin_matrix_level` through a
   `CsrPlan` made once per level (the triplets' pattern does not change with the values), so a
   refresh is one segment sum.
4. `LinearMap.matrix` values in a jit: a product `P^T C^T M C P` has a fixed pattern; a plan of the
   SpGEMM (the output pattern and, per output entry, the pairs of input entries) would make the values
   one gather-multiply-segment-sum. To do only if a refresh of S per time step is needed (dt fixed
   today: S is built once).

## 13. Schwarz with sparse local solves: entry points (done 2026-11-26: `9affbba02`, `b601ab656`; see `schwarz/notes/layout_and_subdomains.md`)

A local solver of `schwarz/local.py` (`LOCAL_SOLVERS`: `DenseInverse`, `DenseLU`, `BandedLU`...)
is read at several places of `schwarz.py`: the factor of the patch blocks (`_factors`, lines ~1167-1195,
the banded choice ~1368-1441), `take` / `take_rows` for each stored layout (colour groups
`SweepGroups`, restricted rows, flat additive, colours stacked), the application, and the refresh
plan of `refresh.py` (scatter of COO values into the blocks). A `"sparse"` solver needs all of them:
about a day. Its pieces exist: `CsrPlan` of the operator's triplets, `CsrBlock` per patch (the
gather of its values), patches grouped by the digest of their block pattern, one `SparsePattern`
per group, `factor_traced` with the group's `(n_patch, nnz)` values (one call, XLA's thread pool),
one solve call with handles `(n_patch,)` against right-hand sides `(n_patch, width)` (the call
already broadcasts handles over batch dimensions), the refresh a gather + `factor_traced` (no
scatter into dense blocks). Worth it for subdomains whose dense or banded blocks are too large
(`Subdomains(parts=...)` at JET sizes), not for vertex stars (dense inverses of ~100 unknowns are
faster).

## 14. FFI API version: build against the oldest supported jaxlib (2026-11-30)

XLA registers a typed FFI handler only if the FFI API version it was compiled
against is not newer than the runtime's. The isolated build of scimba-native
pulled the latest jaxlib (0.12, FFI API 0.5) for its headers, while the CI runs
the locked jaxlib 0.10.2 (API 0.3, the V100 cap): every registration failed
with "the handler's API version (0.5) is incompatible with the framework's API
version (0.3)". `native/scimba-native/pyproject.toml` now pins the build
requirements to `jax==jaxlib==0.10.2`, the oldest version scimba supports
(`jax>=0.10`): built that way, `test_sparse_direct.py` and `test_mode_solvers.py`
pass (43) on jax 0.10.2 and on 0.12.0.1. Raise the pin together with scimba's
lower bound on jax, never above it.

## 15. cuDSS from the pip wheels (2026-11-30, first native-gpu runs)

- `nvidia-cudss-cu12` 1.0 (unpinned in the CI job, 1.0.0.35) ships only
  `nvidia/cu12/lib/libcudss.so.1` (0.x: `libcudss.so.0`): `cudss.cmake` looks
  for both names. `cudss_backend.cc` compiles against the 1.0 headers
  (`-fsyntax-only` with the jaxlib 0.10.2 and 0.12 FFI headers).
- The locked `nvidia-cuda-runtime-cu12` (12.6.77) has `cuda_runtime.h` but not
  the `crt/host_config.h` it includes; that header is in the
  `nvidia-cuda-nvcc-cu12` wheel that jax[cuda12] installs next to it
  (`nvidia/cuda_nvcc/include`). `cudss.cmake` finds it from `CUDA_RUNTIME_ROOT`.
- Checked by configuring CMake against the unpacked CI wheels (cuDSS 1.0,
  runtime 12.6.77, nvcc 12.9.86): cuDSS, cudart and crt resolved. Not yet run
  on the V100.
