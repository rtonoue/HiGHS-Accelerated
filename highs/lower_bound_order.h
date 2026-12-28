// R538. One owner prepares the order before spawning the batch. The tasks
// only read it, and must be joined before it is reused or destroyed.
#pragma once
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>

namespace earlymip {
template <typename Index>
class LowerBoundOrder {
  std::vector<std::pair<double, Index>> queue_;
  std::atomic<std::size_t> next_{0};

 public:
  template <typename Bound>
  bool prepare(const std::vector<Index>& ids, Bound lower_bound) {
    queue_.clear();
    queue_.reserve(ids.size());
    for (Index id : ids) {
      const double lb = lower_bound(id);
      // Never pass a NaN to std::sort. Let the normal path handle this batch.
      if (std::isnan(lb)) return false;
      queue_.emplace_back(lb, id);
    }
    // The original worker ID breaks exact ties, including +/-0.
    std::sort(queue_.begin(), queue_.end());
    next_.store(0, std::memory_order_relaxed);
    return true;
  }

  // runTask spawns exactly one call per input ID. Its spawn/join barriers
  // publish the immutable queue. This counter only allocates unique slots.
  Index take() {
    const auto slot = next_.fetch_add(1, std::memory_order_relaxed);
    return queue_[slot].second;
  }
};
}  // namespace earlymip
