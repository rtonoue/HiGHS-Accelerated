// Temporary independent incumbent improvement for parallel branch and cut.
// Available as open-source under the MIT License.
#ifndef HIGHS_PRIMAL_HELPER_H_
#define HIGHS_PRIMAL_HELPER_H_

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <thread>

#include "HighsSoftMemory.h"
#include "mip/HighsMipSolver.h"
#include "mip/HighsPrimalWalk.h"

// The coordinator supplies incumbents and consumes proposals in original
// model space. The worker has no reference to the solver, its LPs or its RNG.
class HighsPrimalHelper {
  using Clock = std::chrono::steady_clock;
  using Point = highs_primal_walk::Point;
  using Vec = highs_primal_walk::Vec;

 public:
  static bool eligible(const HighsMipSolver& mip) {
    const auto& opt = *mip.options_mip_;
    if (mip.submip || opt.mip_search_simulate_concurrency ||
        opt.mip_heuristic_effort <= 0 || opt.objective_bound != kHighsInf ||
        highs_memory::active() || mip.getMaxNumWorkers() <= 1 ||
        mip.callback_->callbackActive(kCallbackMipUserSolution) ||
        mip.callback_->callbackActive(kCallbackMipDefineLazyConstraints))
      return false;
    // Only eight workers were covered by the adoption benchmark.
    const char* mode = std::getenv("EARLYMIP_PRIMAL");
    if (mode ? std::strcmp(mode, "1") != 0 : mip.getMaxNumWorkers() != 8)
      return false;
    const HighsLp& lp = *mip.orig_model_;
    if (!highs_primal_walk::supported(lp) || lp.num_row_ == 0) return false;
    for (auto t : lp.integrality_)
      if (t != HighsVarType::kInteger && t != HighsVarType::kContinuous)
        return false;
    return mip.timer_.read() < opt.time_limit;
  }

  explicit HighsPrimalHelper(const HighsMipSolver& mip)
      : start_(Clock::now()),
        limit_(std::min(std::numeric_limits<double>::max(),
                        mip.options_mip_->time_limit - mip.timer_.read())),
        seed_(static_cast<unsigned>(mip.options_mip_->random_seed) + 66u),
        tolerance_(std::min(mip.options_mip_->primal_feasibility_tolerance,
                            mip.options_mip_->mip_feasibility_tolerance)),
        model_(new HighsLp(*mip.orig_model_)),
        resource_(highs_primal_walk::resourceModel(*model_)) {
    worker_ = std::thread(&HighsPrimalHelper::run, this);
  }
  HighsPrimalHelper(const HighsPrimalHelper&) = delete;
  HighsPrimalHelper& operator=(const HighsPrimalHelper&) = delete;
  ~HighsPrimalHelper() { finish(); }

  void submit(const Vec& x) {
    using namespace highs_primal_walk;
    if (stop_ || now() >= limit_) return;
    try {
      const double value = objective(*model_, x);
      if (!std::isfinite(value) || !feasible(*model_, x)) return;
      {
        std::lock_guard<std::mutex> lock(mutex_);
        if (value >= std::min(incoming_.cost, ready_.cost) - tol) return;
        incoming_.x = x;
        incoming_.cost = value;
        ready_ = Point();
        ++generation_;
      }
      wake_.notify_one();
    } catch (const std::exception&) {
      failed_ = true;
      finish();
    }
  }

  Vec take(bool dive) {
    // Before the first dive, the solver still needs to pop the root node.
    const bool defer = dive && !previous_dive_;
    previous_dive_ = dive;
    if (defer || now() >= limit_) return {};
    std::lock_guard<std::mutex> lock(mutex_);
    Vec result;
    result.swap(ready_.x);
    // Keep the cost to avoid feeding our own solution back to the worker.
    return result;
  }

  void finish() {
    if (!worker_.joinable()) return;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stop_ = true;
    }
    wake_.notify_one();
    worker_.join();
    model_.reset();
    incoming_ = Point();
  }

  // Only used by the coordinator after join.
  bool pending() const { return !ready_.x.empty(); }
  void report(const HighsLogOptions& log) const {
    if (failed_)
      highsLogUser(log, HighsLogType::kWarning,
                   "Temporary primal search stopped early\n");
    highsLogUser(log, HighsLogType::kInfo,
                 "Temporary primal search: %lld accepted improvements\n",
                 static_cast<long long>(accepted));
  }
  std::int64_t accepted = 0;

 private:
  const Clock::time_point start_;
  const double limit_;
  const unsigned seed_;
  const double tolerance_;
  std::unique_ptr<HighsLp> model_;
  const bool resource_;
  bool previous_dive_ = false;
  std::atomic<bool> stop_{false}, failed_{false};
  std::atomic<std::uint64_t> generation_{0};
  std::mutex mutex_;
  std::condition_variable wake_;
  Point incoming_, ready_;
  std::thread worker_;

  double now() const {
    return std::chrono::duration<double>(Clock::now() - start_).count();
  }

  void run() {
    try {
      std::uint64_t current = 0;
      for (;;) {
        Point best;
        {
          std::unique_lock<std::mutex> lock(mutex_);
          wake_.wait(lock, [&] { return stop_ || generation_ != current; });
          if (stop_ || now() >= limit_) break;
          current = generation_;
          best = incoming_;
        }
        search(current, best);
        if (stop_ || now() >= limit_) break;
      }
    } catch (...) {
      // An auxiliary LP or allocation failure must not abort the main solve.
      failed_ = true;
      stop_ = true;
    }
    // Only the private LP scheduler of this dedicated thread is affected.
    Highs::resetThreadScheduler(true);
  }

  void search(std::uint64_t current, Point& best) {
    using namespace highs_primal_walk;
    bool attempted = false;
    bool rest = false;
    const auto cancelled = [&] { return stop_ || generation_ != current; };
    const auto elapsed = [&] { return rest || cancelled() ? limit_ : now(); };
    auto publish = [&](const Point& raw) {
      if (elapsed() >= limit_) return;
      Point fixed;
      const Point* candidate = &raw;
      if (!feasible(*model_, raw.x, tolerance_)) {
        if (attempted || elapsed() >= limit_) return;
        attempted = true;
        fixed = repairPattern(*model_, raw.x, limit_, elapsed);
        if (fixed.x.empty() || !feasible(*model_, fixed.x, tolerance_)) return;
        // One successful repair per incumbent. Sleep until the next one.
        rest = true;
        candidate = &fixed;
      }
      std::lock_guard<std::mutex> lock(mutex_);
      if (!cancelled() && now() < limit_ &&
          candidate->cost < std::min(incoming_.cost, ready_.cost) - tol)
        ready_ = *candidate;
    };
    if (!resource_ ||
        !resourceSearch(*model_, best, seed_, limit_, elapsed, publish))
      localWalk(*model_, best, seed_, limit_, elapsed, publish);
  }
};

#endif  // HIGHS_PRIMAL_HELPER_H_
