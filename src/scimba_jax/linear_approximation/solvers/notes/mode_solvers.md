# One solve per mode of a product sequence (2026-11-24)

For the linear MHD (plasma), whose reduced operator holds product projections: it is not a weak
form, so it has no cell matrices, and no level can be rediscretised.

## Matrix and structure apart

- Tested first: one toroidal mode as an ordinary 2D multi-space `EllipticFEscheme`
  (`[RT_k, DQ_k]`, cos / sin as fields, the form holding `n`). It works for a weak form
  (`Schwarz(VertexStars())`, MG after two small fixes), and not for an operator with a projection. So
  the multi-space scheme is kept as the STRUCTURE (`ProductDeRham.carrier`: numbering, cells, essential
  DOFs) and the operator comes as a matrix: `Schwarz.freeze(carrier, matvec=coo_operator(A))` and
  `MatrixLevel(scheme=carrier)` (one new optional argument) use the existing methods unchanged.
- Not available on such an operator: ORAS and GenEO. Both need the Neumann matrices of the subdomains
  (`neumann.local_problems`), that is the operator's cell matrices; `P` averages values of
  several cells, so `P^T A P` has none. They also refuse several spaces today.
- `HiptmairSmoother` reads a single space (`scheme.variables`): the vertex stars (AFW) replace it,
  they hold the kernel of both the curl and the divergence.

## Pieces

- `SparseDirect`: no sparse direct exists in the Krylov API. The factor sits in a host table
  and its index is a leaf: a static factor would give one compiled program per mode. It is applied
  by a callback inside a compiled solve; it does not batch and is not differentiable.
- `FrozenInverse`: a set-up `FrozenSchwarz` / `MG` as a pytree `r -> e`, an argument of one
  compiled Krylov program for all modes. Its field is `symmetrise`: `preconditioner_for` reads an
  attribute `symmetric` as an operator.
- `AdditiveSpaces`: `SplineAuxiliarySpace` is spline-only, `ComposedInverse` is a product of block
  inverses of a scheme; neither is a sum with given maps.
- `SectionHierarchy`: prolongations from the spaces' own nested transfers (`local_prolongation`),
  Galerkin products with the held rows masked on both sides.
- `MassInverse`: an eliminated unknown with a mass (a Lagrange pressure) puts `M^-1` in the reduced
  operator. The product is exact (a factorisation per mode), `matrix` is the lumped inverse, which
  only a preconditioner may read. `SparseDirect(matrix, keep=n)` solves the augmented sparse matrix
  instead, so that the direct solver stays exact.

## Colours, held DOFs, cache (2026-11-25)

- `MatrixCoupling` / `matrix_colours`: a sweep coloured by the patches' overlaps assumes an operator that couples inside its
  cells. `P^T C^T M C P` couples further; the sweep was then a block Jacobi inside each colour and amplified (68 eigenvalues
  of negative real part). The matrix's own couplings give a true Gauss-Seidel, with more colours (4 times the cost on the
  plasma's diagram 1, where the overlaps were enough: an option).
- `carrier(essential=False)`: a structure scheme that declares held DOFs the operator leaves free is wrong in silence: the patch
  rules drop them, a cycle zeroes them. `MatrixLevel` turns an empty held list into `None`.
- `Schwarz._topology` keyed a multi-space scheme by neither its mesh nor its numbering (`scheme.variables` raises there, both
  came out `None`), nor by its held DOFs: two such schemes of one size and one rule shared their patches. Fixed.

## Sparse direct: the ordering by default (2026-11-26, phase 1b of `ffi_sparse_direct_plan.md`)

- `SparseDirect(matrix, ordering="auto")` factors through `sparse_direct.host_lu`: minimum degree on
  `A^T + A`, diagonal pivot threshold 0.01 and SuperLU's symmetric mode for a structurally symmetric
  stored pattern (FE matrices), scipy's COLAMD with partial pivoting otherwise. Measured: fill halved
  (9.0M -> 4.6M at 20k, 38.8M -> 24.1M at 45k), factor 3-6x faster, solve 2x faster; on the JET k = 1
  Schur matrix `S_sep` (45k, 248 entries per row) COLAMD went over 6.2 GB and was killed, MMD takes
  2.6 GB (residual 1e-13). Test operator: fill 1540 against 2117.
- Trap found on the way: `scipy.sparse.csr_matrix(a)` of a CSR shares `indices` / `indptr` with `a`,
  and `sum_duplicates` sorts them in place. A pattern check built on those arrays corrupted the
  caller's non-canonical matrix (`_Held.matrix` returns one): the direct solve stayed exact against
  the corrupted matrix, the residual against the operator was 450. The check copies the index arrays.

## Sparse direct: the native backend, phase 1 (2026-11-26, `ffi_sparse_direct_plan.md`)

- `native/scimba-native`: its own distribution (scikit-build-core + CMake), extra `scimba[native]`
  through a uv path source; scimba stays pure Python. SuperLU 7.0.1 is downloaded by an
  `ExternalProject` (pinned URL, SHA256), built static and PIC with hidden symbols, linked into
  `libscimba_native` (only Accelerate / the system BLAS at run time; on Linux `--exclude-libs,ALL`
  keeps SuperLU private, scipy loads its own in the same process). Wheel `py3-none-<platform>`
  (ctypes, no Python C API): 23 s to build here.
- Host API (ctypes): `analyse` (canonical CSR pattern: CSC map + column ordering), `factor`
  (one or a batch of value arrays on the pattern, threads over the members), `release`, `solve`
  (host, for eager and torch use later), `fill`, `live_factors`. FFI: `scimba_superlu_solve_f64/f32`,
  handles int64 (or int32 without x64) broadcast against the right-hand sides' batch dimensions;
  consecutive right-hand sides of one factor are one SuperLU call.
- `sparse_direct.SparsePattern` / `SparseFactor` / `lu_solve` / `backend_of`;
  `SparseDirect(backend="auto")` and `MassInverse` take the native backend when it imports
  (`SCIMBA_SPARSE_DIRECT=ffi|callback` forces one). `lu_solve` is `custom_linear_solve` with an
  identity product placeholder: the factor is constant, so derivatives flow to `b` only.
- Lifetime: an `_Owner` in the `aux_data` frees the factors with the last pytree copy; all owners
  compare equal (no compile per factor). A jit cache holds the treedef of its first call, hence the
  first owner it saw, until the cache entry goes: one factor per cached program, not a growth.
- Tests: `test_sparse_direct.py` (ffi == callback, no compile for a new factor, vmap == loop, a
  threaded batch == sequential, broadcast, gradient / jvp / Hessian == dense, release and refusal,
  canonical pattern, augmented factor); the solver tests pass with `SCIMBA_SPARSE_DIRECT=ffi` and
  `=callback` (133 each). `jax.ffi` joins `NOT_MIRRORED`.

- (later, same day) "Structurally symmetric" was too strict: the JET Schur matrices store 99 % of
  their transposed entries (126k of 11.3M missing on `S_sep`), the exact check chose COLAMD and the
  factorisation went over 6.6 GB. `pattern_symmetry` (fraction of off-diagonal entries whose
  transpose is stored) >= 0.9 takes the minimum degree. Benchmark
  (`benchmarks/benchmarks_jax/sparse_direct/bench_sparse_direct.py`), callback / FFI: `S_sep` factor
  10.6 / 10.3 s, solve 37.7 / 37.4 ms, 8 rhs 302 / 219 ms; `S_wall` 23.8 / 23.2 s, 69.6 / 69.6 ms,
  562 / 419 ms; the two solutions are bitwise equal; peaks 2.6 and 4.7 GB.

## Sparse direct: the cuDSS backend, phase 5 (2026-11-26, written, not run on a GPU)

- `native/scimba-native/src/cudss_backend.cc`, `cmake/cudss.cmake`: a second library,
  `libscimba_native_cuda` (`-DSCIMBA_NATIVE_CUDA=ON`), so that a CPU install never loads CUDA.
  cuDSS and the CUDA runtime are found from `CUDSS_ROOT` / `CUDA_RUNTIME_ROOT` (the pip wheels) or a
  toolkit; no kernel, no nvcc.
- One target name per dtype (`scimba_sparse_solve_f64`) registered for `cpu` (SuperLU) and `CUDA`
  (cuDSS): a program solves with the factors of its platform. `SparsePattern.factor` on a GPU is an
  FFI call (`scimba_sparse_factor_*`: ANALYSIS then FACTORIZATION, per batch member), refused under a
  trace (each execution would make new factors: the in-jit factor is phase 2). The solve copies the
  handles device -> host (one stream synchronisation per call), then enqueues `cudssExecute(SOLVE)`
  per run of right-hand sides of one factor; transpose by `CUDSS_SOLVE_MODE_TRANSPOSE`.
- cuDSS on the V100: supported (SM 7.0 since cuDSS 0.1.0, SM 5.0 since 0.2.0; no release drops it,
  release notes read 2026-11-26). diff-soup's sm_80 floor is its own choice.
- Checked here without a GPU: both backends compile with `-Wall -Wextra` (cuDSS against headers
  written from the documented prototypes), the CMake path builds and links against stub libraries,
  the CUDA targets register on a CPU jaxlib, the CPU tests run unchanged. Needs the GPU runner: the
  `native-gpu` CI job (build against `nvidia-cudss-cu12`, run the sparse direct and mode solver
  tests on cuDSS).

## Sparse direct: factors of traced values, phase 2 (2026-11-26, night)

- Why slots and not XLA's per-call `State`: the factors of an in-jit call must outlive the call (a
  factor returned by a refresh is applied by other programs), and Python already owns the objects
  that hold them. A `FactorSlot` (int64 leaf, owner in `aux_data`) is where the factor call
  (`scimba_superlu_factor_traced_f64`: analysis id, slot id, values `(..., nnz)`) puts one factor per
  batch member, erasing the previous ones; handles are never reused.
- The solve with values (`scimba_superlu_resolve_f64`: handles, analysis, values, b): a replaced
  (stale) handle refactors its values through an exact-value cache (FNV hash to find, `memcmp` to
  accept, 4 entries). The result depends on `(values, b)` alone, so XLA may CSE, DCE or reorder the
  calls, and a backward pass over a `scan` (each step's handle replaced by the next step) is right:
  tested against the dense solve.
- Owners and jit outputs (found by the MG test): all owners compare equal (no compile per factor or
  slot), so a pytree unflattened from a jit's output carries the owner of that program's first call;
  the true owner of a new slot was collected and its slot released while in use. Two answers: the
  factor call makes a slot named by a program again when it was released (`slots_remade`, correct
  whatever Python's lifetimes), and `SparseLU.with_owners_of` puts the solve's own owners back after
  its jits (set-up and `MG.refreshed`): test `test_a_sparse_coarse_slot_is_freed_with_its_cycle`
  (no slot left, none made again). The same holds for any pytree with an owner that leaves a jit.
- Batches of matrices: the members run on XLA's intra-op thread pool (`ffi::ThreadPool`), the caller
  takes members too and waits for all to be done. Measured (leading 20k block of `S_sep`): host factor
  0.67 s, in a jit 0.67 s, 4 matrices in one call 1.23 s (cpu 3.74 s) against 2.68 s one by one;
  `S_sep`: 9.90 / 9.86 s, 2 matrices 15.0 s against 19.8 s. Trap of the measure: an eager input still
  computing (async dispatch) was counted in the call; block on the inputs first.
- Derivative in the values: `custom_linear_solve` with the CSR product of the values (the
  `DevicePattern` rows and columns): gradient, transposed solve, finite difference, a `scan` of
  factors, all equal to the dense reference to 1e-12 relative. The factor call and the solve take
  `stop_gradient` values (no JVP rule for an FFI call).
- `MG(coarse="sparse")` with scimba-native on the CPU: `sparse_direct.SparseLU.of_operator(level.matvec)`
  (the coarse triplets' `CsrPlan`, the analysed pattern, a slot); `refresh_plan` accepts it and
  `_refresh_body` refactors `levels[0].matvec.coo()[0]` in the refresh's jit. Test: refreshed ==
  fresh to 1e-12, 0 compilations for a refresh with new values and for the refreshed cycle's action,
  in place too. With the callback backend, a GPU or a coarse kernel: `SparseDirect`, refresh refused.
