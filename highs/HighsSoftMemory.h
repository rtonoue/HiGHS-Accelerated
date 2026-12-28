// Opt-in MIP memory budget for the single-model HiGHS CLI.
// The CLI installs one budget before starting its workers and removes it
// after joining them. A sub-MIP must never reset the parent's stop request.
#ifndef HIGHS_MIP_SOFT_MEMORY_H_
#define HIGHS_MIP_SOFT_MEMORY_H_
#include <atomic>
#include <chrono>
#include <cstdint>
#include <mutex>

namespace highs_memory {
using Bytes = std::uint64_t;
constexpr Bytes MiB = 1ULL << 20;
enum Stage { normal, no_recursion, no_children, stop };
class Budget;
inline Budget*& active() {
  static Budget* cli = nullptr;
  return cli;
}
class Budget {
  using Clock = std::chrono::steady_clock;
  using Meter = Bytes (*)();
  const Meter read_;
  const Bytes recurse_, child_, stop_;
  std::mutex mutex_;
  Clock::time_point next_ = Clock::time_point::min();
  Stage current_ = normal;
  // Ceil without multiplying two large numbers.
  static Bytes fraction(Bytes n, unsigned p) {
    return (n / 100) * p + ((n % 100) * p + 99) / 100;
  }

 public:
  const Bytes limit;
  // Read from main after solve only. No per-sample logging.
  Bytes peak = 0;
  unsigned samples = 0;
  bool failed = false;
  std::atomic<unsigned> nested_skips{0}, child_skips{0};
  explicit Budget(int mib, Meter read)
      : read_(read), recurse_(fraction(MiB * mib, 80)),
        child_(fraction(MiB * mib, 90)), stop_(fraction(MiB * mib, 95)),
        limit(MiB * mib) {}
  Stage sample(bool force) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (current_ == stop) return stop;
    const auto now = Clock::now();
    if (!force && now < next_) return current_;
    next_ = now + std::chrono::milliseconds(10);
    const Bytes bytes = read_();
    ++samples;
    if (bytes > peak) peak = bytes;
    failed = bytes == 0;
    current_ = failed || bytes >= stop_ ? stop
               : bytes >= child_       ? no_children
               : bytes >= recurse_     ? no_recursion : normal;
    return current_;
  }
  bool skip(bool nested) {
    const Stage stage = sample(true);
    if (stage >= no_children) {
      ++child_skips;
      return true;
    }
    if (nested && stage == no_recursion) {
      ++nested_skips;
      return true;
    }
    return false;
  }
  bool stopped() const { return current_ == stop; }  // after solve
};

inline bool skipChild(bool nested) {
  Budget* b = active();
  return b && b->skip(nested);
}
inline bool stopping(bool force = true) {
  Budget* b = active();
  return b && b->sample(force) == stop;
}
}  // namespace highs_memory
#endif
