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
inline Bytes addBytes(Bytes a, Bytes b) {
  return a > UINT64_MAX - b ? UINT64_MAX : a + b;
}
inline Bytes multiplyBytes(Bytes count, Bytes width) {
  return width && count > UINT64_MAX / width ? UINT64_MAX : count * width;
}
// The seven arrays grow one at a time, in the order used by addRow.
// Each step temporarily owns old + new, then releases the old allocation.
class Growth {
  Bytes retained_ = 0;
  Bytes peak_ = 0;
 public:
  void append(Bytes size, Bytes capacity, Bytes count, Bytes width) {
    const Bytes end = addBytes(size, count);
    if (end <= capacity) return;
    const Bytes next = addBytes(size, size > count ? size : count);
    const Bytes transient = addBytes(retained_, multiplyBytes(next, width));
    if (transient > peak_) peak_ = transient;
    retained_ = addBytes(retained_, multiplyBytes(next - capacity, width));
  }
  template<class V>
  void append(const V& vec, Bytes count) {
    append(vec.size(), vec.capacity(), count, sizeof(typename V::value_type));
  }
  Bytes peakIncrease() const { return peak_; }
};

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
  unsigned denied_cuts = 0;
  Bytes forecast = 0;  // Additional bytes triggering a predictive stop.
  unsigned samples = 0;
  bool failed = false;
  std::atomic<unsigned> nested_skips{0}, child_skips{0};
  explicit Budget(int mib, Meter read)
      : read_(read), recurse_(fraction(MiB * mib, 80)),
        child_(fraction(MiB * mib, 90)), stop_(fraction(MiB * mib, 95)),
        limit(MiB * mib) {}
  Stage sample(bool force, Bytes request = 0, bool* deny = nullptr) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (current_ == stop) return stop;
    const auto now = Clock::now();
    if (!force && !request && now < next_) return current_;
    next_ = now + std::chrono::milliseconds(10);
    const Bytes bytes = read_();
    ++samples;
    if (bytes > peak) peak = bytes;
    failed = bytes == 0;
    if (!failed && bytes < stop_ && request >= stop_ - bytes) {
      // Unlike mandatory storage, optional cut growth can be declined
      // locally. A real 95% observation still stops the entire solve.
      if (deny) {
        *deny = true;
        ++denied_cuts;
      } else {
        forecast = request;
      }
    }
    current_ = failed || bytes >= stop_ || forecast ? stop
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
inline bool wouldStop(Bytes request) {
  return request && active() && active()->sample(true, request) == stop;
}
inline bool stopping(bool force = true) {
  Budget* b = active();
  return b && b->sample(force) == stop;
}
}  // namespace highs_memory
#endif
