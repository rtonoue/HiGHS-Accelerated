// R510: enabled for eligible parallel solves by default.
// The auxiliary search never writes HiGHS state or provides a dual bound.
#pragma once
#include "async_stage.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <future>
#include "defaults.h"

namespace {
HighsModelStatus runWithConflictSearch(HighsMipSolver& solver, bool& ran, cds_async::Guard& guard) {
  auto& d = *solver.mipdata_;
  auto fj = [&]() { return d.feasibilityJump(); };
  if (solver.submip || d.numRestarts != 0) return fj();
  const auto mode = cds_async::selectMode(solver, std::getenv("EARLYMIP_CDS"));
  if (mode == cds_async::Mode::off) return fj();
  const auto& opt = *solver.options_mip_;
  auto skip = [&](const char* why) {
    highsLogUser(opt.log_options, HighsLogType::kInfo, "CDS500 skip=%s\n", why);
    return fj();
  };
#ifdef HIGHSINT64
  return skip("index64");
#else
  // Do not bypass an explicit soft budget. This experimental adapter
  // cannot charge the third party's allocations against that budget.
  // A synchronous CDS pass cannot service user callbacks.
  if (solver.callback_->user_callback) return skip("callback");
  if (highs_memory::active()) return skip("soft_memory");
  if (!(opt.mip_heuristic_effort > 0)) return skip("effort");
  const HighsLp& m = *solver.model_;
  if (!m.a_matrix_.isColwise() || !m.num_col_ || !m.num_row_)
    return skip("shape");
  for (const HighsLp* lp : {solver.orig_model_, solver.model_}) {
    if (lp->integrality_.size() != size_t(lp->num_col_) ||
        !std::all_of(lp->integrality_.begin(), lp->integrality_.end(),
                     [](HighsVarType t) { return t == HighsVarType::kInteger; }))
      return skip("mixed");
  }
  for (HighsInt j = 0; j < m.num_col_; ++j) {
    double l = m.col_lower_[j], u = m.col_upper_[j];
    if (!(l >= -1e9 && u <= 1e9 && l <= u) || l != std::trunc(l) ||
        u != std::trunc(u)) return skip("bounds");
  }
  // FJ reads this same immutable reduced model. Its writes go to the
  // incumbent/domain, neither of which the auxiliary thread can access.
  using Clock = std::chrono::steady_clock;
  const auto t0 = Clock::now();
  const double remaining = opt.time_limit - solver.timer_.read();
  const double budget = std::min(remaining, opt.time_limit * opt.mip_heuristic_effort);
  if (!(budget > 0)) return skip("time");
  const auto seed = static_cast<unsigned>(opt.random_seed);
  if (mode == cds_async::Mode::concurrent)
    return guard.run(solver, ran, budget, remaining, seed);
  std::atomic<bool> stop{false};
  // POPSO 0.19.0 branch_and_bound.cpp:14047 and :14106 (default work units).
  const long long firstWork = 1000000000LL, retryWork = 5000000000LL;
  double elapsed = 0, retryElapsed = 0;
  auto run = [&m, &stop, t0, remaining](double allowance, unsigned randomSeed,
                                       long long work, double& duration) {
    const auto start = Clock::now();
    const double left = std::min(allowance, remaining -
        std::chrono::duration<double>(start - t0).count());
    earlycds::Result answer;
    if (left > 0) {
      const auto& a = m.a_matrix_;
      answer = earlycds::search(m.num_col_, m.num_row_, a.start_.data(),
          a.index_.data(), a.value_.data(), m.row_lower_.data(), m.row_upper_.data(),
          m.col_lower_.data(), m.col_upper_.data(), m.col_cost_.data(), kHighsInf,
          randomSeed, left, &stop, work);
    }
    duration = std::chrono::duration<double>(Clock::now() - start).count();
    return answer;
  };

  auto search = [&]() { return run(budget, seed, firstWork, elapsed); };
  // One CPU: pay for a serial pass. Two or more: overlap only the existing
  // FJ stage. Join before LP setup, so even a long first LP has the point.
  const bool parallel = false;
  std::future<earlycds::Result> worker;
  if (parallel) {
    try {
      worker = std::async(std::launch::async, search);
    } catch (const std::exception&) {
      return skip("launch");
    }
  }
  ran = true;
  const auto status = fj();
  const bool proceed = status == HighsModelStatus::kNotset &&
      solver.modelstatus_ == HighsModelStatus::kNotset && !d.getDomain().infeasible()
      && !d.checkLimits();
  if (!proceed) stop.store(true);
  earlycds::Result result;
  try {
    if (worker.valid()) result = worker.get();
    else if (proceed) result = search();
  } catch (const std::exception&) {
    highsLogUser(opt.log_options, HighsLogType::kInfo, "CDS500 skip=exception\n");
    if (proceed) d.checkLimits();
    return status;
  }
  auto valid = [&m](const earlycds::Result& r) {
    return r.x.size() == size_t(m.num_col_) &&
           std::all_of(r.x.begin(), r.x.end(), [](double v) { return std::isfinite(v); });
  };
  const double before = d.upper_bound;
  const bool firstFound = valid(result);
  bool retry = false, retryFound = false;
  earlycds::Result second;
  // Do not bypass the host deadline when no candidate was found.
  if (proceed && !d.checkLimits()) {
    if (firstFound) {
      d.trySolution(result.x, kSolutionSourceHeuristic);
    } else if (result.effort >= firstWork && solver.solution_objective_ == kHighsInf &&
               budget > elapsed) {
      // Use only the remaining part of the same auxiliary time budget.
      retry = true;
      try {
        second = run(budget - elapsed, seed + 1u, retryWork, retryElapsed);
      } catch (const std::exception&) {
        highsLogUser(opt.log_options, HighsLogType::kInfo, "CDS retry failed\n");
      }
      retryFound = valid(second);
      if (!d.checkLimits() && retryFound)
        d.trySolution(second.x, kSolutionSourceHeuristic);
    }
    if (solver.modelstatus_ == HighsModelStatus::kNotset && (firstFound || retryFound))
      d.checkLimits();
  }
  highsLogUser(opt.log_options, HighsLogType::kInfo,
      "CDS500 mode=%s found=%d accepted=%d effort=%lld conflicts=%lld elapsed=%.9f at=%.9f incumbent=%.15g "
      "retry=%d retry_found=%d retry_effort=%lld retry_elapsed=%.9f retry_conflicts=%lld\n",
      parallel ? "overlap" : "serial", int(firstFound || retryFound), int(d.upper_bound < before),
      result.effort, result.conflicts, elapsed, solver.timer_.read(), solver.solution_objective_,
      int(retry), int(retryFound), second.effort, retryElapsed, second.conflicts);
  return status;
#endif
}
}  // namespace
