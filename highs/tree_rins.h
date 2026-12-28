// Included after HighsMipSolver.h. Keep the root and sub-MIP policies intact.
#pragma once
#include <cstdlib>
#include <cstring>

namespace earlymip {
inline bool skipBinaryTreeRins(const HighsMipSolver& solver,
                               const char* restore) {
  const auto& options = *solver.options_mip_;
  if (solver.submip || !options.mip_heuristic_run_rins ||
      (restore && std::strcmp(restore, "1") == 0))
    return false;

  // Use the original columns. Presolve can remove a continuous variable
  // or turn a general integer into a binary. Match HiGHS' model statistics.
  const HighsLp& lp = *solver.orig_model_;
  if (lp.num_col_ <= 0 || lp.hasMods() ||
      lp.integrality_.size() != static_cast<size_t>(lp.num_col_))
    return false;
  for (HighsInt j = 0; j < lp.num_col_; ++j)
    if (lp.integrality_[j] != HighsVarType::kInteger ||
        lp.col_lower_[j] != 0 || lp.col_upper_[j] != 1)
      return false;
  return true;
}
}  // namespace earlymip
