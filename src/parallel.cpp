#include "parallel.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

namespace ncm {
namespace {

thread_local int depth = 0;

struct DepthGuard {
  DepthGuard() { ++depth; }
  ~DepthGuard() { --depth; }
};

struct Job {
  std::atomic<int64_t> next{0};
  int count = 0;
  int chunk = 1;
  void* ctx = nullptr;
  detail::IndexRangeFn fn = nullptr;
  std::atomic<int> remaining{0};
  std::mutex error_mu;
  std::exception_ptr error;
};

class Pool {
 public:
  Pool() {
    const int extra = host_threads() - 1;
    if (extra < 1) return;
    workers_.reserve(static_cast<size_t>(extra));
    try {
      for (int i = 0; i < extra; ++i) workers_.emplace_back([this] { loop(); });
    } catch (...) {
      shutdown();
      throw;
    }
  }

  ~Pool() { shutdown(); }

  void run(int count, int64_t work_per_index, void* ctx, detail::IndexRangeFn fn) {
    // Serialize external callers; if the pool is already busy, run inline to avoid blocking or races.
    std::unique_lock<std::mutex> run_lock(run_mu_, std::try_to_lock);
    if (!run_lock.owns_lock()) {
      DepthGuard guard;
      fn(ctx, 0, count);
      return;
    }
    DepthGuard guard;
    Job job;
    job.count = count;
    job.chunk = chunk_for(count, work_per_index, host_threads());
    job.ctx = ctx;
    job.fn = fn;
    job.remaining.store(static_cast<int>(workers_.size()) + 1, std::memory_order_relaxed);
    {
      std::lock_guard<std::mutex> lock(mu_);
      current_ = &job;
      ++epoch_;
    }
    cv_.notify_all();
    execute(job);
    {
      std::unique_lock<std::mutex> lock(mu_);
      done_.wait(lock, [&] { return job.remaining.load(std::memory_order_acquire) == 0; });
    }
    std::exception_ptr error;
    {
      std::lock_guard<std::mutex> lock(job.error_mu);
      error = job.error;
    }
    if (error) std::rethrow_exception(error);
  }

 private:
  static int chunk_for(int count, int64_t work_per_index, int threads) {
    const int parts = std::max(1, threads * 4);
    int chunk = std::max(1, (count + parts - 1) / parts);
    if (work_per_index < 64) {
      const int64_t grain = std::max<int64_t>(work_per_index, 1);
      const int min_chunk = static_cast<int>(std::min<int64_t>(count, (4096 + grain - 1) / grain));
      chunk = std::max(chunk, min_chunk);
    }
    return std::min(chunk, count);
  }

  void execute(Job& job) {
    try {
      for (;;) {
        const int64_t start = job.next.fetch_add(job.chunk, std::memory_order_relaxed);
        if (start >= job.count) break;
        const int end = static_cast<int>(std::min<int64_t>(job.count, start + job.chunk));
        job.fn(job.ctx, static_cast<int>(start), end);
      }
    } catch (...) {
      std::lock_guard<std::mutex> lock(job.error_mu);
      if (!job.error) job.error = std::current_exception();
      job.next.store(job.count, std::memory_order_relaxed);
    }
    if (job.remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
      std::lock_guard<std::mutex> lock(mu_);
      done_.notify_one();
    }
  }

  void loop() {
    // Stay inside parallel_for so a task that calls it again runs inline.
    depth = 1;
    uint64_t seen = 0;
    for (;;) {
      Job* job = nullptr;
      {
        std::unique_lock<std::mutex> lock(mu_);
        cv_.wait(lock, [&] { return stop_ || epoch_ != seen; });
        if (stop_) return;
        seen = epoch_;
        job = current_;
      }
      execute(*job);
    }
  }

  void shutdown() {
    {
      std::lock_guard<std::mutex> lock(mu_);
      stop_ = true;
    }
    cv_.notify_all();
    for (std::thread& worker : workers_) {
      if (worker.joinable()) worker.join();
    }
    workers_.clear();
  }

  std::mutex run_mu_;
  std::mutex mu_;
  std::condition_variable cv_;
  std::condition_variable done_;
  std::vector<std::thread> workers_;
  Job* current_ = nullptr;
  uint64_t epoch_ = 0;
  bool stop_ = false;
};

Pool& pool() {
  static Pool instance;
  return instance;
}

}  // namespace

int host_threads() {
  static const int n = [] {
    const unsigned hw = std::thread::hardware_concurrency();
    return hw == 0 ? 1 : static_cast<int>(hw);
  }();
  return n;
}

namespace detail {

void parallel_for_impl(int count, int64_t work_per_index, void* ctx, IndexRangeFn fn) {
  if (count <= 0) return;
  if (depth > 0 || host_threads() < 2 || !parallel_worth(count, work_per_index)) {
    fn(ctx, 0, count);
    return;
  }
  pool().run(count, work_per_index, ctx, fn);
}

}  // namespace detail
}  // namespace ncm
