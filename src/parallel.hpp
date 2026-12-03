#pragma once

#include <cstdint>
#include <type_traits>

namespace ncm {

// Arithmetic below this stays on the caller. A thread team costs more than a short loop,
// and the tiny tests then follow the same path as a single thread.
constexpr int64_t kParallelMinWork = 32768;

// Hardware threads the pool will use, or 1 when the machine reports none.
int host_threads();

// True when count * work_per_index is large enough to leave the caller.
inline bool parallel_worth(int count, int64_t work_per_index) {
  if (count < 2 || work_per_index < 1) return false;
  if (work_per_index >= kParallelMinWork) return true;
  return static_cast<int64_t>(count) >= (kParallelMinWork + work_per_index - 1) / work_per_index;
}

// Calls fn(i) for i in [0, count). A call from inside a running fn stays inline,
// so a worker cannot wait on the same pool. fn writes disjoint indexes.
template <class Fn>
void parallel_for(int count, int64_t work_per_index, Fn&& fn);

namespace detail {

using IndexRangeFn = void (*)(void* ctx, int begin, int end);

void parallel_for_impl(int count, int64_t work_per_index, void* ctx, IndexRangeFn fn);

}  // namespace detail

template <class Fn>
void parallel_for(int count, int64_t work_per_index, Fn&& fn) {
  using FnType = std::remove_reference_t<Fn>;
  FnType* ctx = &fn;
  detail::parallel_for_impl(count, work_per_index, ctx, [](void* p, int begin, int end) {
    FnType& call = *static_cast<FnType*>(p);
    for (int i = begin; i < end; ++i) call(i);
  });
}

}  // namespace ncm
