// Regression checks for the independent primal worker and its private LP.
#include "mip/HighsPrimalHelper.h"

namespace {
HighsLp makeModel() {
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 1;
  lp.col_cost_ = {-2, -1};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {1, 1};
  lp.row_lower_ = {-kHighsInf};
  lp.row_upper_ = {1};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.num_col_ = 2;
  lp.a_matrix_.num_row_ = 1;
  lp.a_matrix_.start_ = {0, 1, 2};
  lp.a_matrix_.index_ = {0, 0};
  lp.a_matrix_.value_ = {1, 1};
  lp.integrality_.assign(2, HighsVarType::kInteger);
  return lp;
}
}  // namespace

int main() {
  using namespace highs_primal_walk;
  auto lp = makeModel();
  if (!resourceModel(lp) || feasible(lp, {1, 1}) || feasible(lp, {0.5, 0.5}) ||
      feasible(lp, {0}))
    return 1;

  Highs highs;
  HighsCallback callback(&highs);
  HighsMipSolver owner(callback, highs.getOptions(), lp, HighsSolution());
  owner.timer_.start();
  {
    HighsPrimalHelper worker(owner);
    worker.submit({0, 1});
    // The first dive still needs the queued root.
    if (!worker.take(true).empty()) return 2;
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(5);
    Vec better;
    while (better.empty() && std::chrono::steady_clock::now() < deadline) {
      better = worker.take(true);
      if (better.empty()) std::this_thread::yield();
    }
    if (better != Vec{1, 0} || !feasible(lp, better)) return 3;
    worker.finish();
    worker.submit({0, 0});
    if (!worker.take(false).empty()) return 4;
  }

  // Exercise both cancellation during a search and waking a sleeping worker.
  for (int i = 0; i < 8; ++i) {
    HighsPrimalHelper worker(owner);
    if (i % 2) worker.submit({0, 0});
  }

  lp.integrality_[1] = HighsVarType::kContinuous;
  if (resourceModel(lp)) return 5;
  const auto cancelled = [] { return 1.; };
  if (!repairPattern(lp, {1, 1}, 1., cancelled).x.empty()) return 6;
  const auto fixed = repairPattern(lp, {1, 1}, 5., [] { return 0.; });
  Highs::resetThreadScheduler(true);
  if (fixed.x != Vec{1, 0} || !feasible(lp, fixed.x)) return 7;
  return 0;
}
