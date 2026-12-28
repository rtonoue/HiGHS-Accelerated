// Default for eligible parallel solves. Leave HiGHS' search policy alone.
// "choose" can have a multi-thread scheduler but only one tree worker.
#pragma once
namespace cds_async {
enum class Mode { off, serial, concurrent };

inline Mode selectMode(const HighsMipSolver& solver, const char* setting) {
  const auto& opt = *solver.options_mip_;
  // Unknown explicit overrides are treated as off, as in the original switch.
  if (setting && std::strcmp(setting, "1") != 0) return Mode::off;
  // A supplied objective cutoff may be stricter than the incumbent.
  if (opt.objective_bound != kHighsInf) return Mode::off;
  if (!opt.mip_search_simulate_concurrency &&
      (solver.getMaxNumWorkers() > 1 ||
       (opt.parallel == kHighsChooseString && highs::parallel::num_threads() > 1)))
    return Mode::concurrent;
  // Explicit opt-in preserves the single-threaded experiment.
  return setting ? Mode::serial : Mode::off;
}
}  // namespace cds_async
