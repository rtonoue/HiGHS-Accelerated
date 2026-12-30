// Only compiled into HighsMipSolver.cpp. Scoped to the owning root LP.
// No global lock, callback, or polling inside the simplex pivot loop.
#pragma once
#include "activation507.h"
#include "cds_async.h"
#include "cds_checkpoint.h"

namespace cds_async {
#ifdef HIGHSINT64
// There is no auxiliary job to publish an incumbent during the LP solve.
void checkpoint(const HighsOptions*, bool, HighsInt) {}

HighsLpRelaxation::Status resolve(HighsMipSolver& mip) {
  auto& d = *mip.mipdata_;
  return d.getLp().resolveLp(&d.getDomain());
}
#else
struct RootSolve;
static thread_local RootSolve* current = nullptr;

struct RootSolve {
  HighsMipSolver& owner;
  const HighsOptions* options;
  bool shared = false, tightened = false, liveCutoff = false;
  double acceptedBound = kHighsInf;

  explicit RootSolve(HighsMipSolver& mip)
      : owner(mip), options(&mip.mipdata_->getLp().getLpSolver().getOptions()) {
    current = this;
  }
  RootSolve(const RootSolve&) = delete;
  ~RootSolve() { current = nullptr; }

  void check(bool original, HighsInt iteration) {
    auto& d = *owner.mipdata_;
    if (!shared) {
      if (!active || &active->owner != &owner ||
          !active->poll("lp_rebuild", false, true, true)) return;
      shared = true;
      acceptedBound = d.upper_bound;
      for (HighsMipWorker& w : d.workers) w.upper_bound = acceptedBound;
      tightened = tighten(d, d.computeNewUpperLimit(acceptedBound, 0., 0.));
      highsLogUser(owner.options_mip_->log_options, HighsLogType::kInfo,
          "CDSLP event=published iter=%lld upper=%.15g limit=%.15g tightened=%d original=%d\n",
          (long long)iteration, acceptedBound, d.upper_limit, int(tightened), int(original));
    }
    if (!tightened || liveCutoff || !original) return;
    auto& lp = d.getLp();
    auto& engine = lp.getLpSolver();
    // Strict LP presolve intentionally disables dual cutoffs in Highs.cpp.
    // Only the original model can be moved into this simplex instance.
    if (!engine.getLp().is_moved_ ||
        engine.getModelPresolveStatus() == HighsPresolveStatus::kReduced)
      return;
    const double previous = options->objective_bound;
    lp.setObjectiveLimit(d.upper_limit);  // HiGHS' integral / real safety margin
    liveCutoff = options->objective_bound < previous;
    highsLogUser(owner.options_mip_->log_options, HighsLogType::kInfo,
        "CDSLP event=cutoff iter=%lld previous=%.15g applied=%.15g at=%.9f\n",
        (long long)iteration, previous, options->objective_bound, owner.timer_.read());
  }
};

// Called by the dual simplex solver only at existing basis rebuilds.
void checkpoint(const HighsOptions* options, bool original, HighsInt iteration) {
  if (current && current->options == options && !current->liveCutoff)
    current->check(original, iteration);
}

HighsLpRelaxation::Status resolve(HighsMipSolver& mip) {
  auto& d = *mip.mipdata_;
  auto& lp = d.getLp();
  if (!active || &active->owner != &mip || current || mip.submip ||
      d.numRestarts || d.parallelLockActive())
    return lp.resolveLp(&d.getDomain());

  using Status = HighsLpRelaxation::Status;
  RootSolve scope(mip);
  const auto status = lp.resolveLp(&d.getDomain());
  current = nullptr;
  if (!scope.shared) return status;

  const auto modelStatus = lp.getLpSolver().getModelStatus();
  const bool cutoffReached = modelStatus == HighsModelStatus::kObjectiveBound;
  const auto before = d.getDomain().getChangedCols().size();
  // A better point from the LP may already have triggered full propagation.
  const bool apply = scope.tightened && d.upper_bound == scope.acceptedBound &&
      status == Status::kOptimal && !lp.getFractionalIntegers().empty() &&
      mip.modelstatus_ == HighsModelStatus::kNotset && !d.checkLimits() &&
      !highs_memory::stopping() && !d.getDomain().infeasible();
  if (apply) {
    lp.setObjectiveLimit(d.upper_limit);
    propagate(d, kSolutionSourceHeuristic, true);
  }
  highsLogUser(mip.options_mip_->log_options, HighsLogType::kInfo,
      "CDSLP event=return at=%.9f live_cutoff=%d cutoff_reached=%d propagated=%d "
      "changed_before=%lld changed_after=%lld infeasible=%d\n",
      mip.timer_.read(), int(scope.liveCutoff), int(cutoffReached), int(apply),
      (long long)before, (long long)d.getDomain().getChangedCols().size(),
      int(d.getDomain().infeasible()));
  return apply && d.getDomain().infeasible() ? Status::kInfeasible : status;
}
#endif  // HIGHSINT64
}  // namespace cds_async
