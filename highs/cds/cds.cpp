#include "cds.h"

#include <chrono>
#include <cmath>
#include <limits>
#include <new>
#include <stdexcept>
#include <type_traits>

#include "milp/heuristics/cdsearch.hpp"

namespace earlycds {

Result search(int n, int m, const int* start, const int* index,
              const double* value, const double* rl, const double* ru,
              const double* cl, const double* cu, const double* cost,
              double inf, unsigned seed, double seconds,
              const std::atomic<bool>* stop, long long work) {
  static_assert(std::is_same<milp::Index, int>::value, "CSC index width");
  using Clock = std::chrono::steady_clock;
  const auto begin = Clock::now();
  auto remaining = [&]() {
    return seconds - std::chrono::duration<double>(Clock::now() - begin).count();
  };
  auto cancelled = [&]() {
    return (stop && stop->load(std::memory_order_relaxed)) || !(remaining() > 0);
  };
  if (cancelled() || n <= 0 || m < 0 || !start || !cl || !cu || !cost ||
      !(inf > 0) || (m && (!rl || !ru)) || start[0] != 0 ||
      start[n] < 0 || (start[n] && (!index || !value)) ||
      n > std::numeric_limits<int>::max() / 2)
    return {};

  try {
    // Preserve the input ordering. Do not round model bounds or relax rows.
    // The applicability limit is the one in cdsearch.cpp.
    for (int j = 0; j < n; ++j) {
      if (!(cl[j] >= -1e9 && cl[j] > -inf && cu[j] <= 1e9 && cu[j] < inf &&
            cl[j] <= cu[j]) || std::trunc(cl[j]) != cl[j] ||
          std::trunc(cu[j]) != cu[j] || !std::isfinite(cost[j]) ||
          start[j] > start[j+1] || start[j+1] > start[n])
        return {};
    }
    milp::MipProblem p;
    p.A.num_major = n;
    p.A.num_minor = m;
    p.A.start.assign(start, start + static_cast<size_t>(n) + 1);
    p.row_lb.resize(m);
    p.row_ub.resize(m);
    for (int i = 0; i < m; ++i) {
      if (!(rl[i] <= ru[i] && rl[i] < inf && ru[i] > -inf)) return {};
      p.row_lb[i] = rl[i] <= -inf ? -milp::kInf : rl[i];
      p.row_ub[i] = ru[i] >= inf ? milp::kInf : ru[i];
    }
    if (start[n]) {
      // One coefficient per (row, column) is required for bound propagation.
      std::vector<int> seen(m, -1);
      for (int j = 0; j < n; ++j) {
        for (int k = start[j]; k < start[j+1]; ++k) {
          const int i = index[k];
          if (i < 0 || i >= m || seen[i] == j ||
              !std::isfinite(value[k]) || value[k] == 0.0) return {};
          seen[i] = j;
        }
      }
      if (cancelled()) return {};
      p.A.index.assign(index, index + start[n]);
      p.A.value.assign(value, value + start[n]);
    }
    p.col_lb.assign(cl, cl + n);
    p.col_ub.assign(cu, cu + n);
    p.cost.assign(cost, cost + n);
    p.is_int.assign(n, 1);

    if (cancelled()) return {};
    milp::CdsLimits limits;
    limits.stop = stop;
    limits.seed = seed;
    limits.effort = work;
    limits.time_limit = remaining();
    milp::CdsStats stats;
    Result result;
    const bool found = milp::conflict_search(p, limits, result.x, &stats);
    result.effort = stats.effort;
    result.conflicts = stats.conflicts;
    if (!found || stats.check_failed || cancelled() ||
        result.x.size() != static_cast<size_t>(n)) result.x.clear();
    return result;
  } catch (const std::bad_alloc&) {
    return {};
  } catch (const std::length_error&) {
    return {};
  }
}

}  // namespace earlycds
