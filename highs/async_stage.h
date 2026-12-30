// R507. Only the owner thread may use HiGHS. The helper owns its entire input.
#pragma once
#include "cds/cds.h"
#include "cds_async.h"
#include "mip/HighsMipSolverData.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <future>
#include <memory>
#include <vector>

namespace cds_async {
#ifdef HIGHSINT64
// runWithConflictSearch falls back to Feasibility Jump for wide indices.
// Do not instantiate the CDS snapshot or narrow the matrix indices to int.
struct Guard {};
void poll(HighsMipSolver&, const char*) {}
void beforeLp(HighsMipSolver&) {}
void finish(HighsMipSolver&, const char*) {}
#else
using Clock = std::chrono::steady_clock;
struct Job;
static thread_local Job* active = nullptr;

struct Input {
  int n, m;
  std::vector<int> start, index;
  std::vector<double> value, rl, ru, cl, cu, cost;
  explicit Input(const HighsLp& p)
      : n(p.num_col_), m(p.num_row_), start(p.a_matrix_.start_),
        index(p.a_matrix_.index_), value(p.a_matrix_.value_),
        rl(p.row_lower_), ru(p.row_upper_), cl(p.col_lower_),
        cu(p.col_upper_), cost(p.col_cost_) {}
};

struct Job {
  HighsMipSolver& owner;
  const Clock::time_point start;
  const double origin, budget, remaining;
  const unsigned seed;
  std::unique_ptr<Input> copy;
  std::atomic<bool> stop{false}, stopRetry{false};
  std::promise<bool> permission;
  std::future<bool> allowed;
  std::future<void> task;
  bool signalled = false;
  double root = -1, lp = -1, snapshot = 0;
  // Written exclusively by the helper, read only after the future is ready.
  earlycds::Result first, second;
  bool retry = false, error = false;
  double elapsed = 0, retryElapsed = 0, ready = -1, retryAt = -1;

  double sinceStart() const {
    return std::chrono::duration<double>(Clock::now() - start).count();
  }
  Job(HighsMipSolver& s, double budget_, double remaining_, unsigned seed_)
      : owner(s), start(Clock::now()), origin(s.timer_.read()), budget(budget_), remaining(remaining_),
        seed(seed_), copy(new Input(*s.model_)),
        allowed(permission.get_future()) {
    snapshot = sinceStart();
  }
  void launch() {
    task = std::async(std::launch::async, &Job::run, this);
    active = this;
  }
  void pass(earlycds::Result& result, unsigned r, long long work, double seconds,
            double& duration, const std::atomic<bool>& cancel) {
    const auto& p = *copy;
    const double begin = sinceStart();
    seconds = std::min(seconds, remaining - begin);
    if (seconds > 0 && !cancel.load()) {
      result = earlycds::search(p.n, p.m, p.start.data(), p.index.data(),
          p.value.data(), p.rl.data(), p.ru.data(), p.cl.data(), p.cu.data(),
          p.cost.data(), kHighsInf, r, seconds, &cancel, work);
    }
    duration = sinceStart() - begin;
  }
  void run() noexcept {
    try {
      const long long firstWork = 1000000000LL, retryWork = 5000000000LL;
      pass(first, seed, firstWork, budget - snapshot, elapsed, stop);
      // Only this worker may wait for FJ. Its decision is sent once, including
      // on exception/exit. An incumbent found later can also cancel the retry.
      if (first.x.empty() && first.effort >= firstWork &&
          budget > snapshot + elapsed && !stop.load() && allowed.get() &&
          !stopRetry.load() && sinceStart() < remaining) {
        retry = true;
        retryAt = origin + sinceStart();
        pass(second, seed + 1u, retryWork, budget - snapshot - elapsed,
             retryElapsed, stopRetry);
      }
    } catch (...) { error = true; }
    ready = origin + sinceStart();
    copy.reset();
  }
  void signal(bool allow) {
    if (!signalled) {
      permission.set_value(allow);
      signalled = true;
    }
  }
  void cancel() {
    stop.store(true);
    stopRetry.store(true);
    signal(false);
  }
  ~Job() {
    if (active == this) active = nullptr;
    if (task.valid()) {
      cancel();
      task.wait();
    }
  }

  // Owner only. Commit an independently validated point without running a
  // repair LP or changing domains. The LP adapter handles active search.
  bool publish(std::vector<double>& x) {
    auto& d = *owner.mipdata_;
    if (!d.checkSolution(x)) return false;
    HighsSolution sol;
    sol.col_value = x;
    sol.value_valid = true;
    d.postSolveStack.undoPrimal(*owner.options_mip_, sol);
    const auto* orig = owner.orig_model_;
    auto finite = [](double v) { return std::isfinite(v); };
    if (sol.col_value.size() != size_t(orig->num_col_) ||
        !std::all_of(sol.col_value.begin(), sol.col_value.end(), finite) ||
        calculateRowValuesQuad(*orig, sol) != HighsStatus::kOk ||
        sol.row_value.size() != size_t(orig->num_row_) ||
        !std::all_of(sol.row_value.begin(), sol.row_value.end(), finite))
      return false;
    MipViolation violation;
    HighsCDouble obj = 0;
    if (!owner.solutionFeasible(orig, sol.col_value, &sol.row_value, violation,
                                obj)) return false;
    const HighsInt sense = static_cast<HighsInt>(orig->sense_);
    const double upper = double(sense * obj - owner.model_->offset_);
    const double prev = d.upper_bound;
    if (!finite(double(obj)) || !finite(upper) || !(upper < prev) ||
        upper < d.lower_bound || highs_memory::stopping()) return false;
    const double new_limit = d.computeNewUpperLimit(upper, 0., 0.);
    violation.copy(owner.bound_violation_, owner.row_violation_,
                   owner.integrality_violation_);
    owner.solution_ = std::move(sol.col_value);
    owner.solution_objective_ = double(obj);
    d.incumbent = std::move(x);
    d.upper_bound = upper;
    d.updatePrimalDualIntegral(d.lower_bound, d.lower_bound, prev, upper);
    d.saveReportMipSolution(new_limit);
    return true;
  }

  bool poll(const char* where, bool finish, bool canUse, bool live = false) {
    if (!task.valid()) return false;
    auto& d = *owner.mipdata_;
    const bool pending = task.wait_for(std::chrono::seconds(0)) != std::future_status::ready;
    if (pending && owner.solution_objective_ != kHighsInf) stopRetry.store(true);
    if (pending && !finish) return false;
    if (pending) cancel();
    // A ready future synchronizes the worker's writes, including ready.
    // Keep that future until cleanup if an earlier poll encounters timeout.
    if (pending) task.wait();
    auto& candidate = retry ? second.x : first.x;
    const bool found = !error && candidate.size() == size_t(owner.model_->num_col_) &&
        std::all_of(candidate.begin(), candidate.end(), [](double v) { return std::isfinite(v); });
    const bool eligible = found && ready >= origin && ready < owner.options_mip_->time_limit &&
        d.numRestarts == 0 && !d.parallelLockActive() && !d.getDomain().infeasible() &&
        !highs_memory::stopping();
    const bool normal = eligible && canUse && !pending &&
        owner.modelstatus_ == HighsModelStatus::kNotset && !d.checkLimits();
    const bool timeout = eligible && owner.modelstatus_ == HighsModelStatus::kTimeLimit;
    if (timeout && (canUse || std::strcmp(where, "fj_exit") == 0)) return false;
    task.get();
    active = nullptr;
    const double before = d.upper_bound;
    bool saved = false;
    bool shared = false;
    if (normal && live) {
      shared = publish(candidate);
    } else if (normal) {
      d.trySolution(candidate, kSolutionSourceHeuristic);
    } else if (timeout && finish && std::strcmp(where, "exit") == 0) {
      saved = publish(candidate);
    }
    const double at = owner.timer_.read();
    highsLogUser(owner.options_mip_->log_options, HighsLogType::kInfo,
        "CDS507 mode=async found=%d accepted=%d effort=%lld conflicts=%lld elapsed=%.9f at=%.9f incumbent=%.15g "
        "retry=%d retry_found=%d retry_effort=%lld retry_elapsed=%.9f retry_conflicts=%lld "
        "ready=%.9f root=%.9f stage=%s cancelled=%d error=%d origin=%.9f snapshot=%.9f lp=%.9f retry_at=%.9f saved=%d shared=%d shared_at=%.9f\n",
        int(found), int(d.upper_bound < before), first.effort, first.conflicts, elapsed,
        at, owner.solution_objective_, int(retry), int(retry && found),
        second.effort, retryElapsed, second.conflicts, ready, root, where,
        int(pending || (retry && stopRetry.load() && !found)), int(error), origin,
        snapshot, lp, retryAt, int(saved), int(shared), shared ? at : -1.0);
    return shared;
  }
};

void poll(HighsMipSolver& solver, const char* stage) {
  if (active && &active->owner == &solver) active->poll(stage, false, true);
}
void beforeLp(HighsMipSolver& solver) {
  if (active && &active->owner == &solver) {
    if (active->lp < 0) active->lp = solver.timer_.read();
    active->poll("lp_begin", false, true);
  }
}
void finish(HighsMipSolver& solver, const char* stage) {
  if (active && &active->owner == &solver) active->poll(stage, true, false);
}

struct Guard {
  std::unique_ptr<Job> job;
  HighsModelStatus run(HighsMipSolver& solver, bool& ran, double budget,
                       double remaining, unsigned seed) {
    auto& d = *solver.mipdata_;
    try {
      job.reset(new Job(solver, budget, remaining, seed));
      job->launch();
    } catch (const std::exception&) {
      job.reset();
      highsLogUser(solver.options_mip_->log_options, HighsLogType::kInfo,
                   "CDS507 skip=launch\n");
      return d.feasibilityJump();
    }
    ran = true;
    const auto status = d.feasibilityJump();
    job->root = solver.timer_.read();
    if (status != HighsModelStatus::kNotset ||
        solver.modelstatus_ != HighsModelStatus::kNotset || d.getDomain().infeasible() ||
        d.checkLimits() || highs_memory::stopping()) {
      finish(solver,"fj_exit");
    } else {
      job->signal(solver.solution_objective_ == kHighsInf);
      poll(solver, "fj");
      if (solver.modelstatus_ == HighsModelStatus::kNotset) d.checkLimits();
    }
    return status;
  }
};
#endif  // HIGHSINT64
}  // namespace cds_async
