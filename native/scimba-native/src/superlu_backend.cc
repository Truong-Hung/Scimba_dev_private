// SuperLU backend of scimba's sparse direct solver.
//
// Host side (plain C entry points, called through ctypes):
//   - an Analysis per sparsity pattern: the CSR -> CSC map and the column
//     ordering, computed once;
//   - numeric factorisations of values on that pattern, one or a batch per
//     call (threads over the members of a batch), each stored under a handle.
// Device side (XLA typed FFI, api_version 4): the solve of right-hand sides
// with factors named by an int64 handle operand, broadcast over batch
// dimensions (one SuperLU call per run of right-hand sides sharing a factor).
//
// The factor is LU of A (CSC): SuperLU's forward solve uses supernodal BLAS
// blocks, its transposed solve does not and runs about 2x slower.

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

extern "C" {
#include "slu_ddefs.h"
}

#include "common.h"
#include "handle_table.h"
#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

namespace scimba_native {
namespace {

struct Analysis {
  int n = 0;
  int64_t nnz = 0;
  std::vector<int> col_ptr;           // CSC of A, rows sorted in each column
  std::vector<int> row_ind;
  std::vector<int64_t> from_csr;      // csc_values[k] = csr_values[from_csr[k]]
  std::vector<int> perm_c;            // column ordering
  double pivot_threshold = 1.0;
  bool symmetric_mode = false;
};

struct Factor {
  std::shared_ptr<const Analysis> analysis;
  SuperMatrix L{};
  SuperMatrix U{};
  std::vector<int> perm_c;
  std::vector<int> perm_r;
  bool allocated = false;

  Factor() = default;
  Factor(const Factor&) = delete;
  Factor& operator=(const Factor&) = delete;
  ~Factor() {
    if (allocated) {
      Destroy_SuperNode_Matrix(&L);
      Destroy_CompCol_Matrix(&U);
    }
  }

  int64_t fill() const {
    const auto* l = static_cast<const SCformat*>(L.Store);
    const auto* u = static_cast<const NCformat*>(U.Store);
    return static_cast<int64_t>(l->nnz) + static_cast<int64_t>(u->nnz);
  }
};

HandleTable<Analysis>& analyses() {
  static HandleTable<Analysis> table;
  return table;
}

HandleTable<Factor>& factors() {
  static HandleTable<Factor> table;
  return table;
}

// The CSC pattern of a canonical CSR (sorted, unique columns per row) and the
// position of each CSC entry in the CSR arrays. Returns an empty string or why
// the pattern is refused.
std::string csc_of_csr(int n, int64_t nnz, const int32_t* indptr,
                       const int32_t* indices, Analysis* a) {
  if (indptr[0] != 0 || indptr[n] != nnz) return "indptr does not span the entries";
  a->col_ptr.assign(static_cast<size_t>(n) + 1, 0);
  // columns unique in each row (in any order: the CSC is made by columns)
  std::vector<int> seen(static_cast<size_t>(n), -1);
  for (int i = 0; i < n; ++i) {
    if (indptr[i + 1] < indptr[i]) return "indptr is not increasing";
    for (int64_t k = indptr[i]; k < indptr[i + 1]; ++k) {
      const int j = indices[k];
      if (j < 0 || j >= n) return "a column index is out of range";
      if (seen[j] == i) return "a column appears twice in a row (sum the duplicates)";
      seen[j] = i;
      ++a->col_ptr[static_cast<size_t>(j) + 1];
    }
  }
  for (int j = 0; j < n; ++j) a->col_ptr[j + 1] += a->col_ptr[j];
  a->row_ind.resize(static_cast<size_t>(nnz));
  a->from_csr.resize(static_cast<size_t>(nnz));
  std::vector<int> next(a->col_ptr.begin(), a->col_ptr.end() - 1);
  // Rows visited in order: the rows of each column come out sorted.
  for (int i = 0; i < n; ++i) {
    for (int64_t k = indptr[i]; k < indptr[i + 1]; ++k) {
      const int slot = next[indices[k]]++;
      a->row_ind[slot] = i;
      a->from_csr[slot] = k;
    }
  }
  return "";
}

// LU of the CSR values `csr_values` on the pattern of `a`; info as dgstrf's.
std::shared_ptr<Factor> factor_values(const std::shared_ptr<const Analysis>& a,
                                      const double* csr_values, int* info_out) {
  auto f = std::make_shared<Factor>();
  f->analysis = a;
  f->perm_c = a->perm_c;
  f->perm_r.resize(static_cast<size_t>(a->n));
  std::vector<double> values(static_cast<size_t>(a->nnz));
  for (int64_t k = 0; k < a->nnz; ++k) values[k] = csr_values[a->from_csr[k]];

  SuperMatrix A{};
  dCreate_CompCol_Matrix(&A, a->n, a->n, static_cast<int_t>(a->nnz), values.data(),
                         const_cast<int_t*>(a->row_ind.data()),
                         const_cast<int_t*>(a->col_ptr.data()), SLU_NC, SLU_D,
                         SLU_GE);
  superlu_options_t options;
  set_default_options(&options);
  options.ColPerm = MY_PERMC;  // the analysis' ordering
  options.DiagPivotThresh = a->pivot_threshold;
  options.SymmetricMode = a->symmetric_mode ? YES : NO;
  std::vector<int> etree(static_cast<size_t>(a->n));
  SuperMatrix AC{};
  sp_preorder(&options, &A, f->perm_c.data(), etree.data(), &AC);
  SuperLUStat_t stat;
  StatInit(&stat);
  GlobalLU_t glu{};
  int_t info = 0;
  dgstrf(&options, &AC, sp_ienv(2), sp_ienv(1), etree.data(), nullptr, 0,
         f->perm_c.data(), f->perm_r.data(), &f->L, &f->U, &glu, &stat, &info);
  StatFree(&stat);
  Destroy_CompCol_Permuted(&AC);
  Destroy_SuperMatrix_Store(&A);
  *info_out = static_cast<int>(info);
  // info in [1, n]: U(info, info) is exactly zero, L and U are allocated;
  // info > n: memory allocation failure, nothing is allocated.
  f->allocated = info == 0 || (info > 0 && info <= a->n);
  if (info != 0) return nullptr;  // the destructor frees a partial factor
  return f;
}

// x <- op(A)^-1 x, `nrhs` contiguous columns of length n, in place.
int solve_in_place(const Factor& f, bool transpose, double* x, int nrhs) {
  const int n = f.analysis->n;
  SuperMatrix rhs{};
  dCreate_Dense_Matrix(&rhs, n, nrhs, x, n, SLU_DN, SLU_D, SLU_GE);
  SuperLUStat_t stat;
  StatInit(&stat);
  int info = 0;
  dgstrs(transpose ? TRANS : NOTRANS, const_cast<SuperMatrix*>(&f.L),
         const_cast<SuperMatrix*>(&f.U), f.perm_c.data(), f.perm_r.data(), &rhs,
         &stat, &info);
  StatFree(&stat);
  Destroy_SuperMatrix_Store(&rhs);
  return info;
}

// Solves the right-hand sides x (n_rhs columns of length n) in place,
// right-hand side r with factor handles[handle_of[r]]; consecutive right-hand
// sides of one factor go to SuperLU together.
std::string solve_batch(const int64_t* handles,
                        const std::vector<int64_t>& handle_of, int64_t n,
                        bool transpose, double* x) {
  const int64_t n_rhs = static_cast<int64_t>(handle_of.size());
  int64_t start = 0;
  while (start < n_rhs) {
    int64_t stop = start + 1;
    while (stop < n_rhs && handle_of[stop] == handle_of[start]) ++stop;
    const int64_t handle = handles[handle_of[start]];
    auto f = factors().find(handle);
    if (!f) return "unknown or released factor handle " + std::to_string(handle);
    if (f->analysis->n != n) {
      return "the right-hand side length " + std::to_string(n) +
             " is not the factor's " + std::to_string(f->analysis->n);
    }
    const int info = solve_in_place(*f, transpose, x + start * n,
                                    static_cast<int>(stop - start));
    if (info != 0) return "SuperLU dgstrs info " + std::to_string(info);
    start = stop;
  }
  return "";
}

template <ffi::DataType T>
ffi::Error SolveImpl(ffi::AnyBuffer handles, ffi::Buffer<T> rhs,
                     ffi::ResultBuffer<T> out, bool transpose) {
  const auto dims = rhs.dimensions();
  if (dims.size() == 0) {
    return ffi::Error::InvalidArgument("the right-hand sides must be (..., n)");
  }
  const int64_t n = dims.back();
  std::vector<int64_t> batch(dims.begin(), dims.end() - 1);
  const auto hdims = handles.dimensions();
  std::vector<int64_t> handle_dims(hdims.begin(), hdims.end());
  std::vector<int64_t> handle_of;
  std::string error;
  if (!broadcast_handles(batch, handle_dims, &handle_of, &error)) {
    return ffi::Error::InvalidArgument(error);
  }
  // int64 handles, or int32 when JAX runs without x64
  std::vector<int64_t> wide;
  const int64_t* ids = nullptr;
  if (handles.element_type() == ffi::S64) {
    ids = handles.typed_data<int64_t>();
  } else if (handles.element_type() == ffi::S32) {
    const int32_t* narrow = handles.typed_data<int32_t>();
    wide.assign(narrow, narrow + handles.element_count());
    ids = wide.data();
  } else {
    return ffi::Error::InvalidArgument("factor handles must be int64 or int32");
  }
  const size_t total = static_cast<size_t>(rhs.element_count());
  if constexpr (T == ffi::F64) {
    double* x = out->typed_data();
    std::memcpy(x, rhs.typed_data(), total * sizeof(double));
    error = solve_batch(ids, handle_of, n, transpose, x);
  } else {
    // float32 data, float64 factor: solve in double, round once.
    std::vector<double> x(rhs.typed_data(), rhs.typed_data() + total);
    error = solve_batch(ids, handle_of, n, transpose, x.data());
    std::copy(x.begin(), x.end(), out->typed_data());
  }
  if (!error.empty()) return ffi::Error::InvalidArgument(error);
  return ffi::Error::Success();
}


// ------------------------------------------------------------ phase 2: in-jit factors

// A slot holds the factors one in-jit factor call made, one per batch member;
// the next execution of a call on the slot replaces them (the old handles are
// erased: a solve that still names one refactors from its values operand).
// Slots are made and released by Python, which owns them.
struct Slot {
  std::mutex mutex;
  std::vector<int64_t> handles;
};

HandleTable<Slot>& slots() {
  static HandleTable<Slot> table;
  return table;
}

// The members of a batch on XLA's intra-op thread pool: the caller takes
// members too and waits until every member is done (a task that starts late
// finds none left and touches only the shared state, which it co-owns).
// Member b: the analysis members[b], its values at values + b * stride.
int factor_batch_on_pool(ffi::ThreadPool& pool,
                         const std::vector<std::shared_ptr<const Analysis>>& members,
                         const double* values, int64_t stride,
                         std::vector<std::shared_ptr<Factor>>* out) {
  const int64_t batch = static_cast<int64_t>(members.size());
  struct Shared {
    std::atomic<int64_t> next{0};
    std::mutex mutex;
    std::condition_variable all_done;
    int64_t done = 0;
    std::vector<std::shared_ptr<Factor>> made;
    std::vector<int> info;
  };
  auto shared = std::make_shared<Shared>();
  shared->made.assign(static_cast<size_t>(batch), nullptr);
  shared->info.assign(static_cast<size_t>(batch), 0);
  auto work = [shared, &members, values, stride, batch]() {
    for (int64_t b = shared->next++; b < batch; b = shared->next++) {
      shared->made[b] = factor_values(members[b], values + b * stride, &shared->info[b]);
      std::lock_guard<std::mutex> lock(shared->mutex);
      if (++shared->done == batch) shared->all_done.notify_all();
    }
  };
  const int64_t helpers = std::min<int64_t>(batch - 1, std::max<int64_t>(0, pool.num_threads()));
  for (int64_t t = 0; t < helpers; ++t) {
    auto task = work;
    pool.Schedule(std::move(task));
  }
  work();
  {
    std::unique_lock<std::mutex> lock(shared->mutex);
    shared->all_done.wait(lock, [&] { return shared->done == batch; });
  }
  *out = std::move(shared->made);
  for (int code : shared->info) {
    if (code != 0) return code;
  }
  return 0;
}


// Factors made by a solve whose handle was stale, keyed by the analysis and
// the exact values (a hash to find, a comparison to accept): a backward pass
// over a loop reads each step's values again and finds its factor here.
struct CachedFactor {
  int64_t analysis = 0;
  uint64_t hash = 0;
  std::vector<double> values;
  std::shared_ptr<Factor> factor;
};

struct FallbackCache {
  std::mutex mutex;
  std::vector<CachedFactor> entries;  // most recent last
  size_t capacity = 4;
  int64_t refactors = 0;
};

FallbackCache& fallback() {
  static FallbackCache cache;
  return cache;
}

uint64_t hash_values(const double* values, int64_t count) {
  // FNV-1a over the bytes, 8 at a time
  uint64_t h = 1469598103934665603ULL;
  for (int64_t k = 0; k < count; ++k) {
    uint64_t word;
    std::memcpy(&word, values + k, sizeof(word));
    h = (h ^ word) * 1099511628211ULL;
  }
  return h;
}

std::shared_ptr<Factor> factor_of_values(int64_t analysis_id, const double* values,
                                         std::string* error) {
  auto a = analyses().find(analysis_id);
  if (!a) {
    *error = "unknown analysis " + std::to_string(analysis_id);
    return nullptr;
  }
  const uint64_t h = hash_values(values, a->nnz);
  FallbackCache& cache = fallback();
  {
    std::lock_guard<std::mutex> lock(cache.mutex);
    for (auto it = cache.entries.begin(); it != cache.entries.end(); ++it) {
      if (it->analysis == analysis_id && it->hash == h &&
          std::memcmp(it->values.data(), values, a->nnz * sizeof(double)) == 0) {
        CachedFactor hit = std::move(*it);
        cache.entries.erase(it);
        cache.entries.push_back(std::move(hit));
        return cache.entries.back().factor;
      }
    }
  }
  int info = 0;
  auto f = factor_values(a, values, &info);
  if (!f) {
    *error = "SuperLU dgstrf info " + std::to_string(info);
    return nullptr;
  }
  std::lock_guard<std::mutex> lock(cache.mutex);
  ++cache.refactors;
  cache.entries.push_back({analysis_id, h, std::vector<double>(values, values + a->nnz), f});
  while (cache.entries.size() > cache.capacity) cache.entries.erase(cache.entries.begin());
  return f;
}

int64_t scalar_id(ffi::AnyBuffer buffer) {
  if (buffer.element_type() == ffi::S32) return buffer.typed_data<int32_t>()[0];
  return buffer.typed_data<int64_t>()[0];
}

std::vector<int64_t> dims_of(ffi::Span<const int64_t> d) {
  return std::vector<int64_t>(d.begin(), d.end());
}

// The ids of an int32 / int64 buffer.
std::vector<int64_t> ids_of(ffi::AnyBuffer buffer) {
  const size_t count = static_cast<size_t>(buffer.element_count());
  if (buffer.element_type() == ffi::S32) {
    const int32_t* p = buffer.typed_data<int32_t>();
    return std::vector<int64_t>(p, p + count);
  }
  const int64_t* p = buffer.typed_data<int64_t>();
  return std::vector<int64_t>(p, p + count);
}

// Values (..., stride): one member per leading index; analyses broadcast
// against the members (one for all, or one per member: the patches of a
// Schwarz method, each its own pattern, the values padded to the widest).
ffi::Error FactorImpl(ffi::ThreadPool pool, ffi::AnyBuffer analysis, ffi::AnyBuffer slot,
                      ffi::Buffer<ffi::F64> values, ffi::ResultBuffer<ffi::S64> handles) {
  // A slot released while a program still names it (its Python owner was
  // collected, a copy of the pytree lives on) comes back under its id: the
  // results never depend on Python's lifetimes (NOTES, "slots").
  auto owner = slots().find_or_make(scalar_id(slot), [] { return std::make_shared<Slot>(); });
  auto vdims = dims_of(values.dimensions());
  if (vdims.empty()) return ffi::Error::InvalidArgument("the values must be (..., nnz)");
  const int64_t stride = vdims.back();
  vdims.pop_back();
  std::vector<int64_t> analysis_of;
  std::string error;
  if (!broadcast_handles(vdims, dims_of(analysis.dimensions()), &analysis_of, &error)) {
    return ffi::Error::InvalidArgument("analyses: " + error);
  }
  const std::vector<int64_t> ids = ids_of(analysis);
  const int64_t batch = static_cast<int64_t>(analysis_of.size());
  std::vector<std::shared_ptr<const Analysis>> members(static_cast<size_t>(batch));
  for (int64_t b = 0; b < batch; ++b) {
    members[b] = analyses().find(ids[analysis_of[b]]);
    if (!members[b]) return ffi::Error::InvalidArgument("unknown analysis");
    if (members[b]->nnz > stride) {
      return ffi::Error::InvalidArgument("the values are shorter than the analysis' pattern");
    }
  }
  std::vector<std::shared_ptr<Factor>> made;
  const int code = factor_batch_on_pool(pool, members, values.typed_data(), stride, &made);
  if (code != 0) return ffi::Error::Internal("SuperLU dgstrf info " + std::to_string(code));
  std::vector<int64_t> fresh(static_cast<size_t>(batch));
  for (int64_t b = 0; b < batch; ++b) fresh[b] = factors().insert(std::move(made[b]));
  std::vector<int64_t> old;
  {
    std::lock_guard<std::mutex> lock(owner->mutex);
    old.swap(owner->handles);
    owner->handles = fresh;
  }
  for (int64_t h : old) factors().erase(h);
  std::memcpy(handles->typed_data(), fresh.data(), fresh.size() * sizeof(int64_t));
  return ffi::Error::Success();
}


// x = op(A)^-1 b with the factor of each handle, or, for a stale handle, the
// factor of the matching values (made again, then cached).
// Runs [first, last) of right-hand sides, the work of `run(k)`, on XLA's
// pool; the caller takes runs too and waits for all of them.
template <class Run>
void on_pool(ffi::ThreadPool& pool, int64_t count, Run run) {
  struct Shared {
    std::atomic<int64_t> next{0};
    std::mutex mutex;
    std::condition_variable all_done;
    int64_t done = 0;
  };
  auto shared = std::make_shared<Shared>();
  auto work = [shared, count, run]() {
    for (int64_t k = shared->next++; k < count; k = shared->next++) {
      run(k);
      std::lock_guard<std::mutex> lock(shared->mutex);
      if (++shared->done == count) shared->all_done.notify_all();
    }
  };
  const int64_t helpers = std::min<int64_t>(count - 1, std::max<int64_t>(0, pool.num_threads()));
  for (int64_t t = 0; t < helpers; ++t) {
    auto task = work;
    pool.Schedule(std::move(task));
  }
  work();
  std::unique_lock<std::mutex> lock(shared->mutex);
  shared->all_done.wait(lock, [&] { return shared->done == count; });
}

// x = op(A)^-1 b with the factor of each handle, or, for a stale handle, the
// factor of the matching values (made again, then cached). The runs of
// right-hand sides of one factor are solved in parallel (the patches of a
// Schwarz method, a batch of matrices).
ffi::Error ResolveImpl(ffi::ThreadPool pool, ffi::Buffer<ffi::S64> handles,
                       ffi::AnyBuffer analysis, ffi::Buffer<ffi::F64> values,
                       ffi::Buffer<ffi::F64> rhs, ffi::ResultBuffer<ffi::F64> out,
                       bool transpose) {
  const auto dims = rhs.dimensions();
  if (dims.size() == 0) return ffi::Error::InvalidArgument("the right-hand sides must be (..., n)");
  const int64_t n = dims.back();
  std::vector<int64_t> batch(dims.begin(), dims.end() - 1);
  std::vector<int64_t> handle_of, values_of, analysis_of;
  std::string error;
  if (!broadcast_handles(batch, dims_of(handles.dimensions()), &handle_of, &error)) {
    return ffi::Error::InvalidArgument(error);
  }
  auto vdims = dims_of(values.dimensions());
  const int64_t nnz = vdims.empty() ? 0 : vdims.back();
  vdims.pop_back();
  if (!broadcast_handles(batch, vdims, &values_of, &error)) {
    return ffi::Error::InvalidArgument("values: " + error);
  }
  if (!broadcast_handles(batch, dims_of(analysis.dimensions()), &analysis_of, &error)) {
    return ffi::Error::InvalidArgument("analyses: " + error);
  }
  const std::vector<int64_t> analysis_ids = ids_of(analysis);
  double* x = out->typed_data();
  std::memcpy(x, rhs.typed_data(), static_cast<size_t>(rhs.element_count()) * sizeof(double));
  const int64_t n_rhs = static_cast<int64_t>(handle_of.size());
  std::vector<std::pair<int64_t, int64_t>> runs;
  for (int64_t start = 0; start < n_rhs;) {
    int64_t stop = start + 1;
    while (stop < n_rhs && handle_of[stop] == handle_of[start] &&
           values_of[stop] == values_of[start] && analysis_of[stop] == analysis_of[start]) {
      ++stop;
    }
    runs.emplace_back(start, stop);
    start = stop;
  }
  std::vector<std::string> errors(runs.size());
  const int64_t* ids = handles.typed_data();
  const double* vals = values.typed_data();
  on_pool(pool, static_cast<int64_t>(runs.size()), [&](int64_t k) {
    const auto [start, stop] = runs[k];
    std::shared_ptr<Factor> f = factors().find(ids[handle_of[start]]);
    if (!f) {
      f = factor_of_values(analysis_ids[analysis_of[start]], vals + values_of[start] * nnz,
                           &errors[k]);
      if (!f) return;
    }
    if (f->analysis->n != n) {
      errors[k] = "size mismatch";
      return;
    }
    const int info = solve_in_place(*f, transpose, x + start * n, static_cast<int>(stop - start));
    if (info != 0) errors[k] = "SuperLU dgstrs info " + std::to_string(info);
  });
  for (const auto& e : errors) {
    if (!e.empty()) return ffi::Error::Internal(e);
  }
  return ffi::Error::Success();
}

}  // namespace
}  // namespace scimba_native

using namespace scimba_native;

// ------------------------------------------------------------------ host API
extern "C" {

SCIMBA_EXPORT const char* snx_last_error() { return last_error(); }

SCIMBA_EXPORT int32_t snx_api_version() { return 2; }

// Pattern of a canonical CSR, ordering (SuperLU colperm_t: 0 natural,
// 1 MMD(A^T A), 2 MMD(A^T + A), 3 COLAMD). Returns the analysis id, 0 on error.
SCIMBA_EXPORT int64_t snx_superlu_analysis(int32_t n, int64_t nnz,
                                           const int32_t* indptr,
                                           const int32_t* indices,
                                           int32_t ordering,
                                           double pivot_threshold,
                                           int32_t symmetric_mode) {
  if (n <= 0) {
    set_error("the matrix must have at least one row");
    return 0;
  }
  if (ordering < 0 || ordering > 3) {
    set_error("unknown ordering " + std::to_string(ordering));
    return 0;
  }
  auto a = std::make_shared<Analysis>();
  a->n = n;
  a->nnz = nnz;
  a->pivot_threshold = pivot_threshold;
  a->symmetric_mode = symmetric_mode != 0;
  const std::string why = csc_of_csr(n, nnz, indptr, indices, a.get());
  if (!why.empty()) {
    set_error(why);
    return 0;
  }
  // The ordering reads the pattern only.
  SuperMatrix A{};
  dCreate_CompCol_Matrix(&A, n, n, static_cast<int_t>(nnz), nullptr,
                         a->row_ind.data(), a->col_ptr.data(), SLU_NC, SLU_D,
                         SLU_GE);
  a->perm_c.resize(static_cast<size_t>(n));
  get_perm_c(ordering, &A, a->perm_c.data());
  Destroy_SuperMatrix_Store(&A);
  return analyses().insert(std::move(a));
}

SCIMBA_EXPORT void snx_superlu_analysis_release(int64_t id) { analyses().erase(id); }

// Factors `batch` value arrays (batch x nnz, CSR order) on an analysis with up
// to `n_threads` threads; handles[b] and info[b] per member. Returns 0, or the
// number of members that failed (their handle is 0, their info dgstrf's, or
// -1 for an unknown analysis).
SCIMBA_EXPORT int32_t snx_superlu_factor(int64_t analysis_id, const double* values,
                                         int64_t batch, int32_t n_threads,
                                         int64_t* handles, int32_t* info) {
  std::shared_ptr<const Analysis> a = analyses().find(analysis_id);
  if (!a) {
    set_error("unknown analysis " + std::to_string(analysis_id));
    for (int64_t b = 0; b < batch; ++b) handles[b] = 0, info[b] = -1;
    return static_cast<int32_t>(batch);
  }
  std::atomic<int64_t> next{0};
  auto work = [&]() {
    for (int64_t b = next++; b < batch; b = next++) {
      int code = 0;
      auto f = factor_values(a, values + b * a->nnz, &code);
      info[b] = code;
      handles[b] = f ? factors().insert(std::move(f)) : 0;
    }
  };
  const int64_t threads = std::max<int64_t>(1, std::min<int64_t>(n_threads, batch));
  std::vector<std::thread> pool;
  for (int64_t t = 1; t < threads; ++t) pool.emplace_back(work);
  work();
  for (auto& t : pool) t.join();
  int32_t failed = 0;
  for (int64_t b = 0; b < batch; ++b) failed += handles[b] == 0;
  if (failed) set_error(std::to_string(failed) + " factorisation(s) failed");
  return failed;
}

SCIMBA_EXPORT void snx_superlu_release(const int64_t* handles, int64_t count) {
  for (int64_t b = 0; b < count; ++b) factors().erase(handles[b]);
}

// x (nrhs columns of length n) <- op(A)^-1 x with the factor `handle`.
SCIMBA_EXPORT int32_t snx_superlu_solve(int64_t handle, double* x, int64_t n,
                                        int64_t nrhs, int32_t transpose) {
  std::vector<int64_t> handle_of(static_cast<size_t>(nrhs), 0);
  const std::string error = solve_batch(&handle, handle_of, n, transpose != 0, x);
  if (!error.empty()) {
    set_error(error);
    return 1;
  }
  return 0;
}

SCIMBA_EXPORT int64_t snx_superlu_fill(int64_t handle) {
  auto f = factors().find(handle);
  return f ? f->fill() : -1;
}

SCIMBA_EXPORT int64_t snx_superlu_live_factors() { return factors().size(); }

SCIMBA_EXPORT int64_t snx_superlu_live_entries() {
  return factors().total([](const Factor& f) { return f.fill(); });
}

SCIMBA_EXPORT int64_t snx_superlu_slot_create() {
  return slots().insert(std::make_shared<Slot>());
}

// Drops a slot and the factors it holds.
SCIMBA_EXPORT void snx_superlu_slot_release(int64_t id) {
  auto slot = slots().find(id);
  if (!slot) return;
  slots().erase(id);
  std::lock_guard<std::mutex> lock(slot->mutex);
  for (int64_t h : slot->handles) factors().erase(h);
  slot->handles.clear();
}

// Slots made again by a factor call after their release (an orphan holds its
// last factors until the process ends or snx_superlu_slot_release).
SCIMBA_EXPORT int64_t snx_superlu_slots_remade() { return slots().remade(); }

SCIMBA_EXPORT int64_t snx_superlu_live_slots() { return slots().size(); }

// Factorisations a stale handle cost (the fallback of the solve with values).
SCIMBA_EXPORT int64_t snx_superlu_refactors() {
  std::lock_guard<std::mutex> lock(fallback().mutex);
  return fallback().refactors;
}

// The factors kept for stale handles (0 empties the cache).
SCIMBA_EXPORT void snx_superlu_fallback_capacity(int64_t capacity) {
  std::lock_guard<std::mutex> lock(fallback().mutex);
  fallback().capacity = static_cast<size_t>(std::max<int64_t>(0, capacity));
  while (fallback().entries.size() > fallback().capacity) {
    fallback().entries.erase(fallback().entries.begin());
  }
}

}  // extern "C"

// ------------------------------------------------------------------ FFI handlers
extern "C" SCIMBA_EXPORT XLA_FFI_Error* snx_superlu_solve_f64(XLA_FFI_CallFrame*);
extern "C" SCIMBA_EXPORT XLA_FFI_Error* snx_superlu_solve_f32(XLA_FFI_CallFrame*);

XLA_FFI_DEFINE_HANDLER_SYMBOL(snx_superlu_solve_f64, SolveImpl<ffi::F64>,
                              ffi::Ffi::Bind()
                                  .Arg<ffi::AnyBuffer>()  // handles (int64 or int32)
                                  .Arg<ffi::Buffer<ffi::F64>>()  // right-hand sides
                                  .Ret<ffi::Buffer<ffi::F64>>()  // solutions
                                  .Attr<bool>("transpose"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(snx_superlu_solve_f32, SolveImpl<ffi::F32>,
                              ffi::Ffi::Bind()
                                  .Arg<ffi::AnyBuffer>()
                                  .Arg<ffi::Buffer<ffi::F32>>()
                                  .Ret<ffi::Buffer<ffi::F32>>()
                                  .Attr<bool>("transpose"));

extern "C" SCIMBA_EXPORT XLA_FFI_Error* snx_superlu_factor_ffi_f64(XLA_FFI_CallFrame*);
extern "C" SCIMBA_EXPORT XLA_FFI_Error* snx_superlu_resolve_f64(XLA_FFI_CallFrame*);

XLA_FFI_DEFINE_HANDLER_SYMBOL(snx_superlu_factor_ffi_f64, FactorImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::ThreadPool>()        // XLA's intra-op pool
                                  .Arg<ffi::AnyBuffer>()         // analysis id
                                  .Arg<ffi::AnyBuffer>()         // slot id
                                  .Arg<ffi::Buffer<ffi::F64>>()  // values (..., nnz)
                                  .Ret<ffi::Buffer<ffi::S64>>()); // handles (...)

XLA_FFI_DEFINE_HANDLER_SYMBOL(snx_superlu_resolve_f64, ResolveImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::ThreadPool>()        // XLA's intra-op pool
                                  .Arg<ffi::Buffer<ffi::S64>>()  // handles
                                  .Arg<ffi::AnyBuffer>()         // analysis id
                                  .Arg<ffi::Buffer<ffi::F64>>()  // values (..., nnz)
                                  .Arg<ffi::Buffer<ffi::F64>>()  // right-hand sides
                                  .Ret<ffi::Buffer<ffi::F64>>()  // solutions
                                  .Attr<bool>("transpose"));
