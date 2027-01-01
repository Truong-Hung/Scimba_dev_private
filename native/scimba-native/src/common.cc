#include "common.h"

namespace scimba_native {

namespace {
thread_local std::string error_message;
}  // namespace

void set_error(const std::string& message) { error_message = message; }

const char* last_error() { return error_message.c_str(); }

bool broadcast_handles(const std::vector<int64_t>& rhs_batch_dims,
                       const std::vector<int64_t>& handle_dims,
                       std::vector<int64_t>* handle_of, std::string* error) {
  const size_t k = rhs_batch_dims.size();
  // A single handle serves every right-hand side, whatever the ranks.
  int64_t n_handles = 1;
  for (int64_t d : handle_dims) n_handles *= d;
  int64_t n_rhs = 1;
  for (int64_t d : rhs_batch_dims) n_rhs *= d;
  handle_of->assign(static_cast<size_t>(n_rhs), 0);
  if (n_handles == 1) return true;
  if (handle_dims.size() != k) {
    *error = "the handles must have one dimension less than the right-hand sides";
    return false;
  }
  for (size_t i = 0; i < k; ++i) {
    if (handle_dims[i] != 1 && handle_dims[i] != rhs_batch_dims[i]) {
      *error = "the handle and right-hand side batch dimensions do not broadcast";
      return false;
    }
  }
  // Strides of the handle array, zero along a broadcast dimension.
  std::vector<int64_t> stride(k, 0);
  int64_t s = 1;
  for (size_t i = k; i-- > 0;) {
    stride[i] = handle_dims[i] == 1 ? 0 : s;
    s *= handle_dims[i];
  }
  std::vector<int64_t> index(k, 0);
  for (int64_t r = 0; r < n_rhs; ++r) {
    int64_t h = 0;
    for (size_t i = 0; i < k; ++i) h += index[i] * stride[i];
    (*handle_of)[static_cast<size_t>(r)] = h;
    for (size_t i = k; i-- > 0;) {
      if (++index[i] < rhs_batch_dims[i]) break;
      index[i] = 0;
    }
  }
  return true;
}

}  // namespace scimba_native
