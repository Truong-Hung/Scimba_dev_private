// A process-wide table of objects addressed by 64-bit handles.
//
// Handles are never reused: a released or unknown handle is detected (find
// returns nullptr), never confused with a newer object. Lookups copy the
// shared_ptr under the mutex and the caller works on its copy without the lock,
// so an object released while a compiled program still applies it lives until
// that application returns.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <utility>

namespace scimba_native {

template <class T>
class HandleTable {
 public:
  int64_t insert(std::shared_ptr<T> object) {
    std::lock_guard<std::mutex> lock(mutex_);
    const int64_t handle = next_++;
    objects_.emplace(handle, std::move(object));
    return handle;
  }

  std::shared_ptr<T> find(int64_t handle) const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = objects_.find(handle);
    return it == objects_.end() ? nullptr : it->second;
  }

  // The object of `handle`, made with `make()` under that handle when absent
  // (a handle released while a program still names it comes back).
  std::shared_ptr<T> find_or_make(int64_t handle,
                                  const std::function<std::shared_ptr<T>()>& make) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = objects_.find(handle);
    if (it != objects_.end()) return it->second;
    auto object = make();
    objects_.emplace(handle, object);
    if (handle >= next_) next_ = handle + 1;
    ++remade_;
    return object;
  }

  int64_t remade() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return remade_;
  }

  bool erase(int64_t handle) {
    std::lock_guard<std::mutex> lock(mutex_);
    return objects_.erase(handle) > 0;
  }

  int64_t size() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return static_cast<int64_t>(objects_.size());
  }

  // Sum of `measure(object)` over the live objects.
  int64_t total(const std::function<int64_t(const T&)>& measure) const {
    std::lock_guard<std::mutex> lock(mutex_);
    int64_t sum = 0;
    for (const auto& entry : objects_) sum += measure(*entry.second);
    return sum;
  }

 private:
  mutable std::mutex mutex_;
  std::unordered_map<int64_t, std::shared_ptr<T>> objects_;
  int64_t next_ = 1;
  int64_t remade_ = 0;
};

}  // namespace scimba_native
