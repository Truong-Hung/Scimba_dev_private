// Shared helpers of the scimba native library: symbol export, the host API's
// error reporting, and the rule that maps right-hand sides to factor handles.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#if defined(__GNUC__) || defined(__clang__)
#define SCIMBA_EXPORT __attribute__((visibility("default")))
#else
#define SCIMBA_EXPORT
#endif

namespace scimba_native {

// The message of the last failed host call on this thread (snx_last_error).
void set_error(const std::string& message);
const char* last_error();

// Right-hand sides of shape (d_1, ..., d_k, n) against handles of shape
// (h_1, ..., h_k), each h_i equal to d_i or 1 (broadcast). handle_of[r] is the
// flat handle index of right-hand side r (row-major). Returns false and sets the
// error when the shapes do not broadcast.
bool broadcast_handles(const std::vector<int64_t>& rhs_batch_dims,
                       const std::vector<int64_t>& handle_dims,
                       std::vector<int64_t>* handle_of, std::string* error);

}  // namespace scimba_native
