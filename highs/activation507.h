// R507. Split HiGHS addIncumbent's standard bound changes from its domain
// and queue changes. The latter cannot run inside a simplex iteration.
#pragma once
#include "mip/HighsMipSolverData.h"

namespace cds_async {
inline bool tighten(HighsMipSolverData& d, double new_limit) {
  if (!(new_limit < d.upper_limit)) return false;
  ++d.numImprovingSols;
  d.upper_limit = new_limit;
  const auto& options = *d.mipsolver.options_mip_;
  d.optimality_limit = d.computeNewUpperLimit(
      d.upper_bound, options.mip_abs_gap, options.mip_rel_gap);
  d.nodequeue.setOptimalityLimit(d.optimality_limit);
  for (HighsMipWorker& w : d.workers) {
    w.upper_limit = d.upper_limit;
    w.optimality_limit = d.optimality_limit;
  }
  return true;
}

inline void propagate(HighsMipSolverData& d, int source, bool display) {
  d.debugSolution.newIncumbentFound();
  d.getDomain().propagate();
  if (!d.getDomain().infeasible())
    d.redcostfixing.propagateRootRedcost(d.mipsolver);
  if (!d.getDomain().infeasible())
    d.cliquetable.extractObjCliques(d.mipsolver);
  if (d.getDomain().infeasible()) {
    d.pruned_treeweight = 1.0;
    d.nodequeue.clear();
    if (display) d.printDisplayLine(source);
    return;
  }
  d.pruned_treeweight += d.nodequeue.performBounding(d.upper_limit);
  d.printDisplayLine(source);
}
}  // namespace cds_async
