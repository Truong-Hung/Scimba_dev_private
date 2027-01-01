// cuDSS backend of scimba's sparse direct solver (GPU), same interface as the
// SuperLU one: a factor named by an int64 handle, solves as XLA FFI calls.
//
// Differences with the CPU backend:
//   - the values live on the device: the factorisation is itself an FFI call
//     (scimba_sparse_factor_*), run once at set-up from Python (not inside a
//     compiled loop: each execution makes new factors, which Python owns and
//     releases with snx_cudss_release);
//   - cuDSS keeps the CSR pattern; the factor holds device copies of the
//     pattern and of the values (XLA buffers do not outlive the call);
//   - the handles are a device buffer: a solve copies them to the host (8 bytes
//     per factor, one stream synchronisation), then enqueues cuDSS solves on
//     the call's stream;
//   - the transposed solve is cuDSS's CUDSS_SOLVE_MODE_TRANSPOSE.
// Built into libscimba_native_cuda only with -DSCIMBA_NATIVE_CUDA=ON.

#include <cuda_runtime.h>
#include <cudss.h>

#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "common.h"
#include "handle_table.h"
#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

namespace scimba_native {
namespace {

std::string cuda_message(const char* what, cudaError_t status) {
  return std::string(what) + ": " + cudaGetErrorString(status);
}

std::string cudss_message(const char* what, cudssStatus_t status) {
  return std::string(what) + ": cuDSS status " + std::to_string(static_cast<int>(status));
}

// One cuDSS library handle per device, used under its mutex (a handle is not
// thread safe; its stream is set on every call).
struct DeviceContext {
  std::mutex mutex;
  cudssHandle_t handle = nullptr;
};

DeviceContext* context_of(int device, std::string* error) {
  static std::mutex mutex;
  static std::map<int, std::unique_ptr<DeviceContext>> contexts;
  std::lock_guard<std::mutex> lock(mutex);
  auto& slot = contexts[device];
  if (!slot) {
    auto context = std::make_unique<DeviceContext>();
    cudaError_t cuda = cudaSetDevice(device);
    if (cuda != cudaSuccess) {
      *error = cuda_message("cudaSetDevice", cuda);
      return nullptr;
    }
    cudssStatus_t status = cudssCreate(&context->handle);
    if (status != CUDSS_STATUS_SUCCESS) {
      *error = cudss_message("cudssCreate", status);
      return nullptr;
    }
    slot = std::move(context);
  }
  return slot.get();
}

struct GpuFactor {
  int device = 0;
  DeviceContext* context = nullptr;
  int64_t n = 0;
  int64_t nnz = 0;
  cudaDataType_t value_type = CUDA_R_64F;
  void* row_ptr = nullptr;  // device copies, owned
  void* col_ind = nullptr;
  void* values = nullptr;
  cudssMatrix_t matrix = nullptr;
  cudssConfig_t config = nullptr;
  cudssData_t data = nullptr;
  std::mutex mutex;  // the config's solve mode is set per call

  GpuFactor() = default;
  GpuFactor(const GpuFactor&) = delete;
  GpuFactor& operator=(const GpuFactor&) = delete;
  ~GpuFactor() {
    cudaSetDevice(device);
    if (data) cudssDataDestroy(context->handle, data);
    if (config) cudssConfigDestroy(config);
    if (matrix) cudssMatrixDestroy(matrix);
    cudaFree(row_ptr);
    cudaFree(col_ind);
    cudaFree(values);
  }
};

HandleTable<GpuFactor>& gpu_factors() {
  static HandleTable<GpuFactor> table;
  return table;
}

// Analysis and numeric factorisation of one value array (device pointers of
// the call), on `stream`; the factor keeps its own copies.
std::string factor_one(DeviceContext* context, int device, cudaStream_t stream,
                       int64_t n, int64_t nnz, const int32_t* row_ptr,
                       const int32_t* col_ind, const void* values,
                       cudaDataType_t value_type, size_t value_size,
                       double pivot_threshold, std::shared_ptr<GpuFactor>* out) {
  auto f = std::make_shared<GpuFactor>();
  f->device = device;
  f->context = context;
  f->n = n;
  f->nnz = nnz;
  f->value_type = value_type;
  const size_t index_bytes = sizeof(int32_t);
  cudaError_t cuda = cudaMalloc(&f->row_ptr, (n + 1) * index_bytes);
  if (cuda == cudaSuccess) cuda = cudaMalloc(&f->col_ind, nnz * index_bytes);
  if (cuda == cudaSuccess) cuda = cudaMalloc(&f->values, nnz * value_size);
  if (cuda != cudaSuccess) return cuda_message("cudaMalloc", cuda);
  cudaMemcpyAsync(f->row_ptr, row_ptr, (n + 1) * index_bytes, cudaMemcpyDeviceToDevice, stream);
  cudaMemcpyAsync(f->col_ind, col_ind, nnz * index_bytes, cudaMemcpyDeviceToDevice, stream);
  cudaMemcpyAsync(f->values, values, nnz * value_size, cudaMemcpyDeviceToDevice, stream);

  cudssStatus_t status = cudssMatrixCreateCsr(
      &f->matrix, n, n, nnz, f->row_ptr, nullptr, f->col_ind, f->values, CUDA_R_32I,
      CUDA_R_32I, value_type, CUDSS_MTYPE_GENERAL, CUDSS_MVIEW_FULL, CUDSS_BASE_ZERO);
  if (status != CUDSS_STATUS_SUCCESS) return cudss_message("cudssMatrixCreateCsr", status);
  status = cudssConfigCreate(&f->config);
  if (status != CUDSS_STATUS_SUCCESS) return cudss_message("cudssConfigCreate", status);
  status = cudssConfigSet(f->config, CUDSS_CONFIG_PIVOT_THRESHOLD, &pivot_threshold,
                          sizeof(pivot_threshold));
  if (status != CUDSS_STATUS_SUCCESS) return cudss_message("cudssConfigSet", status);
  status = cudssDataCreate(context->handle, &f->data);
  if (status != CUDSS_STATUS_SUCCESS) return cudss_message("cudssDataCreate", status);

  // Dense placeholders for the analysis and factorisation phases (read by no
  // phase but required as arguments): one scratch column.
  void* scratch = nullptr;
  cuda = cudaMalloc(&scratch, n * value_size);
  if (cuda != cudaSuccess) return cuda_message("cudaMalloc", cuda);
  cudssMatrix_t x = nullptr, b = nullptr;
  cudssMatrixCreateDn(&x, n, 1, n, scratch, value_type, CUDSS_LAYOUT_COL_MAJOR);
  cudssMatrixCreateDn(&b, n, 1, n, scratch, value_type, CUDSS_LAYOUT_COL_MAJOR);
  cudssSetStream(context->handle, stream);
  status = cudssExecute(context->handle, CUDSS_PHASE_ANALYSIS, f->config, f->data,
                        f->matrix, x, b);
  if (status == CUDSS_STATUS_SUCCESS) {
    status = cudssExecute(context->handle, CUDSS_PHASE_FACTORIZATION, f->config,
                          f->data, f->matrix, x, b);
  }
  cudssMatrixDestroy(x);
  cudssMatrixDestroy(b);
  cuda = cudaStreamSynchronize(stream);
  cudaFree(scratch);
  if (status != CUDSS_STATUS_SUCCESS) return cudss_message("cudssExecute (factor)", status);
  if (cuda != cudaSuccess) return cuda_message("factorisation", cuda);
  int info = 0;
  size_t written = 0;
  cudssDataGet(context->handle, f->data, CUDSS_DATA_INFO, &info, sizeof(info), &written);
  if (info != 0) return "cuDSS factorisation info " + std::to_string(info);
  *out = std::move(f);
  return "";
}

template <ffi::DataType T>
ffi::Error FactorImpl(cudaStream_t stream, int32_t device, ffi::Buffer<ffi::S32> row_ptr,
                      ffi::Buffer<ffi::S32> col_ind, ffi::Buffer<T> values,
                      ffi::ResultBuffer<ffi::S64> handles, double pivot_threshold) {
  const int64_t n = static_cast<int64_t>(row_ptr.element_count()) - 1;
  const int64_t nnz = static_cast<int64_t>(col_ind.element_count());
  const int64_t batch = nnz == 0 ? 0 : static_cast<int64_t>(values.element_count()) / nnz;
  std::string error;
  DeviceContext* context = context_of(device, &error);
  if (!context) return ffi::Error::Internal(error);
  constexpr size_t value_size = T == ffi::F64 ? sizeof(double) : sizeof(float);
  const cudaDataType_t value_type = T == ffi::F64 ? CUDA_R_64F : CUDA_R_32F;
  std::vector<int64_t> host(static_cast<size_t>(batch), 0);
  {
    std::lock_guard<std::mutex> lock(context->mutex);
    for (int64_t m = 0; m < batch; ++m) {
      std::shared_ptr<GpuFactor> f;
      const char* member = reinterpret_cast<const char*>(values.untyped_data()) +
                           m * nnz * static_cast<int64_t>(value_size);
      error = factor_one(context, device, stream, n, nnz, row_ptr.typed_data(),
                         col_ind.typed_data(), member, value_type, value_size,
                         pivot_threshold, &f);
      if (!error.empty()) {
        for (int64_t k = 0; k < m; ++k) gpu_factors().erase(host[k]);
        return ffi::Error::Internal(error);
      }
      host[m] = gpu_factors().insert(std::move(f));
    }
  }
  cudaError_t cuda = cudaMemcpyAsync(handles->typed_data(), host.data(),
                                     batch * sizeof(int64_t), cudaMemcpyHostToDevice, stream);
  if (cuda == cudaSuccess) cuda = cudaStreamSynchronize(stream);  // `host` dies here
  if (cuda != cudaSuccess) return ffi::Error::Internal(cuda_message("handles", cuda));
  return ffi::Error::Success();
}

template <ffi::DataType T>
ffi::Error SolveImpl(cudaStream_t stream, ffi::Buffer<ffi::S64> handles, ffi::Buffer<T> rhs,
                     ffi::ResultBuffer<T> out, bool transpose) {
  const auto dims = rhs.dimensions();
  if (dims.size() == 0) return ffi::Error::InvalidArgument("the right-hand sides must be (..., n)");
  const int64_t n = dims.back();
  std::vector<int64_t> batch(dims.begin(), dims.end() - 1);
  const auto hdims = handles.dimensions();
  std::vector<int64_t> handle_dims(hdims.begin(), hdims.end());
  std::vector<int64_t> handle_of;
  std::string error;
  if (!broadcast_handles(batch, handle_dims, &handle_of, &error)) {
    return ffi::Error::InvalidArgument(error);
  }
  std::vector<int64_t> ids(static_cast<size_t>(handles.element_count()));
  cudaError_t cuda = cudaMemcpyAsync(ids.data(), handles.typed_data(),
                                     ids.size() * sizeof(int64_t), cudaMemcpyDeviceToHost, stream);
  if (cuda == cudaSuccess) cuda = cudaStreamSynchronize(stream);
  if (cuda != cudaSuccess) return ffi::Error::Internal(cuda_message("handles", cuda));
  constexpr size_t value_size = T == ffi::F64 ? sizeof(double) : sizeof(float);
  const cudaDataType_t value_type = T == ffi::F64 ? CUDA_R_64F : CUDA_R_32F;
  const char* b_base = reinterpret_cast<const char*>(rhs.untyped_data());
  char* x_base = reinterpret_cast<char*>(out->untyped_data());
  const int64_t n_rhs = static_cast<int64_t>(handle_of.size());
  int64_t start = 0;
  while (start < n_rhs) {
    int64_t stop = start + 1;
    while (stop < n_rhs && handle_of[stop] == handle_of[start]) ++stop;
    auto f = gpu_factors().find(ids[handle_of[start]]);
    if (!f) {
      return ffi::Error::InvalidArgument("unknown or released factor handle " +
                                         std::to_string(ids[handle_of[start]]));
    }
    if (f->n != n || f->value_type != value_type) {
      return ffi::Error::InvalidArgument("the right-hand sides do not match the factor");
    }
    const int64_t width = stop - start;
    const size_t offset = static_cast<size_t>(start * n) * value_size;
    cudssMatrix_t b = nullptr, x = nullptr;
    // row-major (width, n) right-hand sides are n-long columns: column-major (n, width)
    cudssMatrixCreateDn(&b, n, width, n, const_cast<char*>(b_base + offset), value_type,
                        CUDSS_LAYOUT_COL_MAJOR);
    cudssMatrixCreateDn(&x, n, width, n, x_base + offset, value_type, CUDSS_LAYOUT_COL_MAJOR);
    cudssStatus_t status;
    {
      std::lock_guard<std::mutex> factor_lock(f->mutex);
      std::lock_guard<std::mutex> lock(f->context->mutex);
      cudssSolveMode_t mode = transpose ? CUDSS_SOLVE_MODE_TRANSPOSE : CUDSS_SOLVE_MODE_NORMAL;
      cudssConfigSet(f->config, CUDSS_CONFIG_SOLVE_MODE, &mode, sizeof(mode));
      cudssSetStream(f->context->handle, stream);
      status = cudssExecute(f->context->handle, CUDSS_PHASE_SOLVE, f->config, f->data,
                            f->matrix, x, b);
    }
    cudssMatrixDestroy(b);
    cudssMatrixDestroy(x);
    if (status != CUDSS_STATUS_SUCCESS) {
      return ffi::Error::Internal(cudss_message("cudssExecute (solve)", status));
    }
    start = stop;
  }
  return ffi::Error::Success();
}

}  // namespace
}  // namespace scimba_native

using namespace scimba_native;

extern "C" {

SCIMBA_EXPORT int32_t snx_cudss_api_version() { return 1; }

SCIMBA_EXPORT void snx_cudss_release(const int64_t* handles, int64_t count) {
  for (int64_t b = 0; b < count; ++b) gpu_factors().erase(handles[b]);
}

SCIMBA_EXPORT int64_t snx_cudss_live_factors() { return gpu_factors().size(); }

}  // extern "C"

extern "C" SCIMBA_EXPORT XLA_FFI_Error* snx_cudss_factor_f64(XLA_FFI_CallFrame*);
extern "C" SCIMBA_EXPORT XLA_FFI_Error* snx_cudss_factor_f32(XLA_FFI_CallFrame*);
extern "C" SCIMBA_EXPORT XLA_FFI_Error* snx_cudss_solve_f64(XLA_FFI_CallFrame*);
extern "C" SCIMBA_EXPORT XLA_FFI_Error* snx_cudss_solve_f32(XLA_FFI_CallFrame*);

#define SCIMBA_CUDSS_HANDLERS(NAME, TYPE)                                            \
  XLA_FFI_DEFINE_HANDLER_SYMBOL(snx_cudss_factor_##NAME, FactorImpl<TYPE>,           \
                                ffi::Ffi::Bind()                                     \
                                    .Ctx<ffi::PlatformStream<cudaStream_t>>()        \
                                    .Ctx<ffi::DeviceOrdinal>()                       \
                                    .Arg<ffi::Buffer<ffi::S32>>() /* row pointers */ \
                                    .Arg<ffi::Buffer<ffi::S32>>() /* columns */      \
                                    .Arg<ffi::Buffer<TYPE>>()     /* (batch, nnz) */ \
                                    .Ret<ffi::Buffer<ffi::S64>>() /* handles */      \
                                    .Attr<double>("pivot_threshold"));               \
  XLA_FFI_DEFINE_HANDLER_SYMBOL(snx_cudss_solve_##NAME, SolveImpl<TYPE>,             \
                                ffi::Ffi::Bind()                                     \
                                    .Ctx<ffi::PlatformStream<cudaStream_t>>()        \
                                    .Arg<ffi::Buffer<ffi::S64>>() /* handles */      \
                                    .Arg<ffi::Buffer<TYPE>>()     /* rhs */          \
                                    .Ret<ffi::Buffer<TYPE>>()     /* solutions */    \
                                    .Attr<bool>("transpose"));

SCIMBA_CUDSS_HANDLERS(f64, ffi::F64)
SCIMBA_CUDSS_HANDLERS(f32, ffi::F32)
