/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
#ifndef HIGHS_PRIMAL_WALK_H_
#define HIGHS_PRIMAL_WALK_H_

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "Highs.h"
#include "util/HighsCDouble.h"

// All moves use the original colwise model. The helper works on its own
// incumbent, random stream and LP instances. No relaxation bound is reported
// to the main search.
namespace highs_primal_walk {

using std::size_t;
using std::uint64_t;
using Vec = std::vector<double>;
using Index = HighsInt;
// Local search tolerance only. The owner checks each proposal against
// the configured tolerances before it can affect branch and bound.
constexpr double tol = 1e-6;

inline bool supported(const HighsLp& model) {
  return model.num_col_ > 0 && model.num_row_ >= 0 &&
         model.sense_ == ObjSense::kMinimize && model.a_matrix_.isColwise() &&
         model.integrality_.size() == size_t(model.num_col_);
}

struct Point {
  Vec x;
  double cost = kHighsInf;
};

inline double objective(const HighsLp& model, const Vec& x) {
  if (x.size() != size_t(model.num_col_)) return kHighsInf;
  HighsCDouble sum = model.offset_;
  for (Index j = 0; j < model.num_col_; ++j)
    sum += HighsCDouble(model.col_cost_[j]) * x[j];
  return double(sum);
}

inline bool feasible(const HighsLp& model, const Vec& x,
                     double tolerance = tol) {
  if (!supported(model) || x.size() != size_t(model.num_col_)) return false;
  const auto& a = model.a_matrix_;
  std::vector<HighsCDouble> row(model.num_row_, HighsCDouble(0.));
  for (Index j = 0; j < model.num_col_; ++j) {
    if (!std::isfinite(x[j]) || model.col_lower_[j] - x[j] > tolerance ||
        x[j] - model.col_upper_[j] > tolerance)
      return false;
    if (model.integrality_[j] != HighsVarType::kContinuous &&
        model.integrality_[j] != HighsVarType::kInteger)
      return false;
    if (model.integrality_[j] == HighsVarType::kInteger &&
        std::abs(x[j] - std::round(x[j])) > tolerance)
      return false;
    for (Index k = a.start_[j]; k < a.start_[j + 1]; ++k)
      row[a.index_[k]] += HighsCDouble(a.value_[k]) * x[j];
  }
  for (Index i = 0; i < model.num_row_; ++i) {
    double v = double(row[i]);
    if (!std::isfinite(v) || model.row_lower_[i] - v > tolerance ||
        v - model.row_upper_[i] > tolerance)
      return false;
  }
  return true;
}

// Hold the discrete assignment fixed and restore continuous feasibility
// when the local search produced a point outside the LP tolerance.
template <class Elapsed>
Point repairPattern(const HighsLp& model, const Vec& candidate, double budget,
                    Elapsed elapsed) {
  if (!supported(model) || candidate.size() != size_t(model.num_col_) ||
      elapsed() >= budget || Highs::getThreadSchedulerNumThreads() > 1)
    return {};
  // Only mixed models admit an LP repair. Check before copying the matrix.
  if (std::find(model.integrality_.begin(), model.integrality_.end(),
                HighsVarType::kContinuous) == model.integrality_.end())
    return {};
  auto lp = model;
  size_t fixed = 0;
  for (Index j = 0; j < lp.num_col_; ++j) {
    if (lp.integrality_[j] == HighsVarType::kContinuous) continue;
    if (lp.integrality_[j] != HighsVarType::kInteger) return {};
    const auto value = std::round(candidate[j]);
    if (!std::isfinite(value) || value < lp.col_lower_[j] ||
        value > lp.col_upper_[j])
      return {};
    lp.col_lower_[j] = lp.col_upper_[j] = value;
    ++fixed;
  }
  if (!fixed || elapsed() >= budget) return {};
  lp.integrality_.clear();
  Highs sub;
  const auto good = HighsStatus::kOk;
  if (sub.setOptionValue("output_flag", false) != good ||
      sub.setOptionValue("threads", HighsInt(1)) != good ||
      sub.setOptionValue("small_matrix_value", 1e-12) != good ||
      sub.setOptionValue("parallel", "off") != good ||
      sub.setOptionValue("solver", "simplex") != good ||
      sub.passModel(std::move(lp)) != good)
    return {};
  if (sub.setCallback(
          [&](int type, const std::string&, const HighsCallbackOutput*,
              HighsCallbackInput* input, void*) {
            if (type == kCallbackSimplexInterrupt && elapsed() >= budget)
              input->user_interrupt = true;
          },
          nullptr) != good ||
      sub.startCallback(kCallbackSimplexInterrupt) != good)
    return {};
  sub.zeroAllClocks();
  const double used = elapsed();
  if (!(used < budget) ||
      sub.setOptionValue("time_limit", budget - used) != good ||
      sub.run() != good || sub.getModelStatus() != HighsModelStatus::kOptimal ||
      !sub.getSolution().value_valid || !sub.getSolution().dual_valid ||
      elapsed() >= budget)
    return {};
  Point restored;
  restored.x = sub.getSolution().col_value;
  if (restored.x.size() != candidate.size() || !feasible(model, restored.x))
    return {};
  for (Index j = 0; j < model.num_col_; ++j)
    if (model.integrality_[j] == HighsVarType::kInteger &&
        restored.x[j] != std::round(candidate[j]))
      return {};
  restored.cost = objective(model, restored.x);
  if (!std::isfinite(restored.cost)) return {};
  return restored;
}

// The sign of a row's change under an objective-improving step must
// consume slack at every finite side. Fixed columns contribute no step.
inline bool resourceModel(const HighsLp& lp) {
  if (!supported(lp)) return false;
  const auto& a = lp.a_matrix_;
  bool constrained = false;
  for (Index j = 0; j < lp.num_col_; ++j) {
    if (lp.integrality_[j] != HighsVarType::kInteger) return false;
    if (std::ceil(lp.col_lower_[j]) >= std::floor(lp.col_upper_[j])) continue;
    const double c = lp.col_cost_[j];
    if (c == 0 || !std::isfinite(c)) return false;
    for (Index k = a.start_[j]; k < a.start_[j + 1]; ++k) {
      if (a.value_[k] == 0) continue;
      const Index i = a.index_[k];
      const bool up = std::isfinite(lp.row_upper_[i]),
                 lo = std::isfinite(lp.row_lower_[i]);
      const bool increasing = (a.value_[k] > 0) != (c > 0);
      if ((up && !increasing) || (lo && increasing)) return false;
      constrained |= lo || up;
    }
  }
  return constrained;
}

struct Arc {
  Index col;
  double coef;
};
struct WalkMove {
  Index col = -1;
  double delta = 0, score = 0, cost = 0;
  int priority = 0;
  uint64_t last = 0;
};

// Penalized local search may temporarily violate rows or increase cost.
// Search lengths vary across restarts. Only feasible improvements reach
// publish(), which may signal an early stop through elapsed().
template <class Elapsed, class Emit>
void localWalk(const HighsLp& model, Point& best, unsigned seed, double limit,
               Elapsed elapsed, Emit publish) {
  const Index n = model.num_col_, m = model.num_row_;
  if (!supported(model) || best.x.size() != size_t(n) ||
      !std::isfinite(best.cost) || elapsed() >= limit)
    return;
  std::vector<char> discrete(n);
  std::mt19937 rng(seed);
  auto draw = [&](size_t count) {
    return std::uniform_int_distribution<size_t>(0, count - 1)(rng);
  };
  const auto& a = model.a_matrix_;
  const auto& cost = model.col_cost_;
  Vec l(n), u(n), den(m), lhs(m), weight(m), x(n);
  std::vector<std::vector<Arc>> rows(m);
  std::vector<Index> priced;
  size_t freeCount = 0;
  double costNorm = 0, smallest = kHighsInf;
  for (Index j = 0; j < n; ++j) {
    discrete[j] = model.integrality_[j] == HighsVarType::kInteger;
    if (!discrete[j] && model.integrality_[j] != HighsVarType::kContinuous)
      return;
    l[j] = discrete[j] ? std::ceil(model.col_lower_[j]) : model.col_lower_[j];
    u[j] = discrete[j] ? std::floor(model.col_upper_[j]) : model.col_upper_[j];
    if (l[j] > u[j] || !std::isfinite(cost[j]) || !std::isfinite(best.x[j]))
      return;
    if (l[j] == u[j]) continue;
    ++freeCount;
    if (cost[j] != 0) {
      priced.push_back(j);
      costNorm += std::abs(cost[j]);
      smallest = std::min(smallest, std::abs(cost[j]));
    }
    for (Index k = a.start_[j]; k < a.start_[j + 1]; ++k) {
      const Index i = a.index_[k];
      if (a.value_[k] == 0) continue;
      rows[i].push_back({j, a.value_[k]});
      den[i] = std::max(den[i], std::abs(a.value_[k]));
    }
  }
  if (priced.empty() || !std::isfinite(costNorm)) return;
  costNorm /= double(priced.size());
  if (costNorm <= 0 || !std::isfinite(1. / costNorm)) return;
  // Use the distance to the allowed interval. Only nonzero violation is stored.
  auto violation = [&](Index i, double v) {
    const double z = std::max(model.row_lower_[i] - v, v - model.row_upper_[i]);
    return z > tol ? z : 0.;
  };
  std::vector<Index> broken, pos(m, -1);
  Vec error(m);
  auto refresh = [&](Index i) {
    error[i] = violation(i, lhs[i]);
    if (error[i] > 0 && pos[i] < 0) {
      pos[i] = Index(broken.size());
      broken.push_back(i);
    } else if (error[i] == 0 && pos[i] >= 0) {
      pos[broken.back()] = pos[i];
      broken[pos[i]] = broken.back();
      broken.pop_back();
      pos[i] = -1;
    }
  };
  std::vector<uint64_t> last(n, 0), blocked(n, 0);
  uint64_t steps = 0;
  uint64_t episodes = 0;
  const size_t scale = size_t(std::ceil(std::sqrt(double(freeCount))));
  // Diversify the search length on powers of two. No family-dependent budget.
  while (elapsed() < limit) {
    ++episodes;
    const uint64_t length = scale * (episodes & (uint64_t(0) - episodes));
    const size_t tenure = 1 + draw(scale);
    std::fill(blocked.begin(), blocked.end(), 0);
    std::fill(last.begin(), last.end(), 0);
    std::fill(pos.begin(), pos.end(), -1);
    std::fill(lhs.begin(), lhs.end(), 0.);
    broken.clear();
    for (Index j = 0; j < n; ++j) {
      x[j] = discrete[j] ? std::round(best.x[j]) : best.x[j];
      if (x[j] != 0)
        for (Index k = a.start_[j]; k < a.start_[j + 1]; ++k)
          lhs[a.index_[k]] += x[j] * a.value_[k];
    }
    for (Index i = 0; i < m; ++i) {
      weight[i] = den[i] > 0 ? 1. / den[i] : 0.;
      refresh(i);
    }
    double current = objective(model, x);
    double objectiveWeight = 1. / costNorm;
    for (uint64_t iter = 0; iter < length && elapsed() < limit; ++iter) {
      const Index focus = broken.empty() ? -1 : broken[draw(broken.size())];
      // The aspiration level only shapes the score. Every strict, verified
      // improvement may be published, even if it misses this soft target.
      const double target = best.cost - smallest;
      if (!std::isfinite(current) || !std::isfinite(target)) return;
      const double excess = std::max(0., current - target);
      WalkMove winner;
      size_t ties = 0;
      auto test = [&](Index j, double delta) {
        double y = std::max(l[j], std::min(u[j], x[j] + delta));
        delta = y - x[j];
        if (!std::isfinite(y) || delta == 0 || !std::isfinite(delta) ||
            (discrete[j] && std::round(y) != y))
          return;
        const double dc = cost[j] * delta;
        double score =
            objectiveWeight * (std::max(0., current + dc - target) - excess);
        Index change = 0;
        for (Index k = a.start_[j]; k < a.start_[j + 1]; ++k) {
          const Index i = a.index_[k];
          const double e = violation(i, lhs[i] + delta * a.value_[k]);
          score += (e - error[i]) * weight[i];
          change += int(e > 0) - int(error[i] > 0);
        }
        if (!std::isfinite(score) || !std::isfinite(dc)) return;
        // Favor an immediate improvement, then non-tabu moves. If every
        // repair is tabu, release the best one instead of ending the walk.
        int tier = (Index(broken.size()) + change == 0 &&
                    current + dc < best.cost - tol)
                       ? 0
                       : (blocked[j] > steps ? 2 : 1);
        const auto rank = std::make_tuple(tier, score, dc, last[j]);
        const auto incumbent = std::make_tuple(winner.priority, winner.score,
                                               winner.cost, winner.last);
        if (winner.col < 0 || rank < incumbent)
          ties = 1;
        else if (rank != incumbent || draw(++ties) != 0)
          return;
        winner.col = j;
        winner.delta = delta;
        winner.score = score;
        winner.cost = dc;
        winner.priority = tier;
        winner.last = last[j];
      };
      // A single variable may jump to a row breakpoint. The direction is
      // obtained from the signed residual; no assumption on coefficient signs.
      auto propose = [&](Index j, double want) {
        if (want == 0 || !std::isfinite(want)) return;
        const double step = want > 0 ? 1. : -1.;
        if (!discrete[j]) {
          // Include the precise repair. A step to the nearest new bound
          // can move through slack without creating another violated row.
          test(j, want);
          if (std::abs(want) > 1.) test(j, step);
          double first = kHighsInf;
          for (Index k = a.start_[j]; k < a.start_[j + 1]; ++k) {
            Index i = a.index_[k];
            const double v = step * a.value_[k];
            if (v == 0) continue;
            const double boundary =
                v > 0 ? model.row_upper_[i] : model.row_lower_[i];
            const double distance = (boundary - lhs[i]) / v;
            if (distance > 0 && distance < first) first = distance;
          }
          if (std::isfinite(first) && first != std::abs(want) && first != 1.)
            test(j, step * first);
          return;
        }
        test(j, step);
        if ((step > 0 ? u[j] - x[j] : x[j] - l[j]) <= 1 || std::abs(want) <= 1)
          return;
        double integral = std::trunc(want);
        if (integral != step) test(j, integral);
        if (want != integral) test(j, integral + step);
      };
      // Poll during long scans without reading the clock for every move.
      size_t untilPoll = scale;
      auto expired = [&]() {
        if (--untilPoll) return false;
        untilPoll = scale;
        return elapsed() >= limit;
      };
      if (focus >= 0) {
        const double residual =
            (lhs[focus] < model.row_lower_[focus] ? model.row_lower_[focus]
                                                  : model.row_upper_[focus]) -
            lhs[focus];
        for (const Arc& e : rows[focus]) {
          if (expired()) return;
          propose(e.col, residual / e.coef);
        }
      } else {
        // Sample the first move on restarts. Feasible states subsequently
        // select the least damaging way of improving the objective.
        const bool kick = episodes > 1 && iter == 0;
        size_t possibilities = 0;
        Index selected = -1;
        for (Index j : priced) {
          if (expired()) return;
          if (cost[j] > 0 ? x[j] <= l[j] : x[j] >= u[j]) continue;
          if (kick) {
            if (draw(++possibilities) == 0) selected = j;
          } else
            propose(j, -std::max(smallest, excess) / cost[j]);
        }
        if (selected >= 0)
          propose(selected, -std::max(smallest, excess) / cost[selected]);
      }
      if (winner.col < 0 || elapsed() >= limit) break;
      if (winner.score >= 0) {
        if (focus < 0)
          objectiveWeight += 1. / costNorm;
        else if (den[focus] > 0)
          weight[focus] += 1. / den[focus];
      }
      const Index j = winner.col;
      ++steps;
      last[j] = steps;
      blocked[j] = steps + tenure;
      x[j] += winner.delta;
      current += winner.cost;
      for (Index k = a.start_[j]; k < a.start_[j + 1]; ++k) {
        Index i = a.index_[k];
        lhs[i] += winner.delta * a.value_[k];
        refresh(i);
      }
      if (!broken.empty() || !(current < best.cost - tol)) continue;
      const double exact = objective(model, x);
      if (!std::isfinite(exact) || !(exact < best.cost - tol) ||
          !feasible(model, x))
        break;
      if (elapsed() >= limit) break;
      best.x = x;
      best.cost = exact;
      current = exact;
      publish(best);
    }
  }
}

// Descend by the best feasible single step or pair of unit steps.
template <class Time, class Offer>
void exchangeSearch(const HighsLp& model, const std::vector<Index>& ints,
                    Vec start, std::mt19937& rng, Time remaining, Offer offer) {
  const auto& a = model.a_matrix_;
  if (ints.empty() || remaining() <= 0 || !a.isColwise() ||
      model.sense_ != ObjSense::kMinimize)
    return;
  struct Move {
    Index j;
    int dir;
    double cost;
  };
  std::vector<Move> moves;
  bool canDescend = false;
  for (Index j : ints) {
    start[j] = std::round(start[j]);
    if (std::ceil(model.col_lower_[j]) >= std::floor(model.col_upper_[j]))
      continue;
    for (int dir : {-1, 1}) {
      double cost = dir * model.col_cost_[j];
      moves.push_back({j, dir, cost});
      if (cost < 0 && start[j] + dir >= model.col_lower_[j] &&
          start[j] + dir <= model.col_upper_[j])
        canDescend = true;
    }
  }
  if (!canDescend || remaining() <= 0 || !feasible(model, start)) return;
  std::shuffle(moves.begin(), moves.end(), rng);
  std::stable_sort(
      moves.begin(), moves.end(),
      [](const Move& p, const Move& q) { return p.cost < q.cost; });
  const size_t none = moves.size(), m = model.num_row_;
  // For each row, two cost-ordered lists: moves lowering/raising its value.
  if (m > std::vector<std::vector<size_t>>().max_size() / 2) return;
  std::vector<std::vector<size_t>> row(2 * m);
  for (size_t k = 0; k < none; ++k) {
    if (remaining() <= 0) return;
    const Move& p = moves[k];
    for (Index t = a.start_[p.j]; t < a.start_[p.j + 1]; ++t)
      row[2 * size_t(a.index_[t]) + (p.dir * a.value_[t] > 0)].push_back(k);
  }
  double best = objective(model, start);
  Vec& x = start;
  std::vector<HighsCDouble> activity(m, HighsCDouble(0.));
  for (Index j = 0; j < model.num_col_; ++j) {
    if (x[j] == 0) continue;
    for (Index t = a.start_[j]; t < a.start_[j + 1]; ++t)
      activity[a.index_[t]] += HighsCDouble(a.value_[t]) * x[j];
  }
  auto valid = [&](const Move& p) {
    const double z = x[p.j] + p.dir;
    return z != x[p.j] && z >= model.col_lower_[p.j] &&
           z <= model.col_upper_[p.j];
  };
  auto apply = [&](size_t k) {
    if (k == none) return;
    const Move& p = moves[k];
    x[p.j] += p.dir;
    for (Index t = a.start_[p.j]; t < a.start_[p.j + 1]; ++t)
      activity[a.index_[t]] += HighsCDouble(p.dir * a.value_[t]);
  };
  auto violation = [&](Index i, double z) {
    if (z < model.row_lower_[i] - tol) return 1;
    if (z > model.row_upper_[i] + tol) return -1;
    return 0;
  };
  Vec delta(m, 0.);
  std::vector<unsigned char> broken(m, 0);
  auto step = [&]() {
    double change = -tol;
    size_t first = none, second = none;
    for (size_t k = 0; k < none; ++k) {
      if (remaining() <= 0) return false;
      const Move& p = moves[k];
      // The cheaper move in an improving pair must have negative cost.
      if (p.cost >= 0 || 2 * p.cost >= change) break;
      if (!valid(p)) continue;
      size_t count = 0;
      const std::vector<size_t>* list = nullptr;
      for (Index t = a.start_[p.j]; t < a.start_[p.j + 1]; ++t) {
        Index i = a.index_[t];
        delta[i] = p.dir * a.value_[t];
        int dir = violation(i, double(activity[i]) + delta[i]);
        if (!dir) continue;
        broken[i] = 1;
        ++count;
        const auto& pool = row[2 * size_t(i) + (dir > 0)];
        if (!list || pool.size() < list->size()) list = &pool;
      }
      if (!list && p.cost < change) {
        first = k;
        second = none;
        change = p.cost;
      }
      // Any feasible partner must help on every row broken by p. If p
      // alone is feasible, only a second negative-cost move could help.
      const size_t size = list ? list->size() : none - k - 1;
      for (size_t l = 0; l < size; ++l) {
        const size_t b = list ? (*list)[l] : k + 1 + l;
        const Move& q = moves[b];
        if (p.cost + q.cost >= change) break;
        if (b <= k || q.j == p.j || !valid(q)) continue;
        size_t healed = 0;
        bool okMove = true;
        for (Index t = a.start_[q.j]; t < a.start_[q.j + 1]; ++t) {
          Index i = a.index_[t];
          if (violation(i,
                        double(activity[i]) + delta[i] + q.dir * a.value_[t])) {
            okMove = false;
            break;
          }
          healed += broken[i];
        }
        if (!okMove || healed != count) continue;
        first = k;
        second = b;
        change = p.cost + q.cost;
        break;  // first feasible partner is cheapest in the ordered list
      }
      for (Index t = a.start_[p.j]; t < a.start_[p.j + 1]; ++t) {
        delta[a.index_[t]] = 0.;
        broken[a.index_[t]] = 0;
      }
    }
    if (first == none || remaining() <= 0) return false;
    apply(first);
    apply(second);
    return true;
  };
  while (remaining() > 0 && step()) {
    double cost = objective(model, x);
    if (cost < best - tol) {
      if (!offer(x)) return;
      best = cost;
    }
  }
}

// Two disjoint sets of integer columns, with a small Cartesian product
// of displacements on each side. A bit in a left state's row denotes a
// right state compatible with every restriction processed so far.
template <class Time, class Offer>
void partnerSearch(const HighsLp& model, const std::vector<Index>& ints,
                   Vec start, const Vec& priority, std::mt19937& rng,
                   Time remaining, Offer offer, const Vec& root, double lpBound,
                   size_t parts) {
  using Word = std::uint64_t;
  const auto& a = model.a_matrix_;
  const size_t n = model.num_col_, m = model.num_row_;
  if (remaining() <= 0 || !a.isColwise() ||
      model.sense_ != ObjSense::kMinimize || n == 0 || n != ints.size() ||
      n != start.size() || n != priority.size() || n != root.size())
    return;
  std::vector<Index> cols;
  std::vector<char> seen(n, 0);
  double scale = kHighsInf;
  for (Index j : ints) {
    if (j < 0 || size_t(j) >= n || seen[j] ||
        model.integrality_[j] != HighsVarType::kInteger ||
        !std::isfinite(priority[j]))
      return;
    seen[j] = 1;
    start[j] = std::round(start[j]);
    if (std::ceil(model.col_lower_[j]) >= std::floor(model.col_upper_[j]))
      continue;
    cols.push_back(j);
    if (priority[j] > tol) scale = std::min(scale, priority[j]);
  }
  if (cols.empty() || !feasible(model, start)) return;
  if (!std::isfinite(scale)) scale = 1.;
  // Bound the join matrix by a linear number of words in the input
  // size. Also reserve at most 16 MiB apiece for the matrix and for
  // each side's row activities, independent of the model dimensions.
  const size_t bytes = 16u * 1024 * 1024;
  const size_t words = std::min(
      size_t(std::sqrt(double(bytes / sizeof(Word) / 64))),
      size_t(std::ceil(std::sqrt(double(n) + double(a.value_.size())))));
  const size_t cap = std::min(words * 64, bytes / sizeof(double) / (m + 1));
  if (cap < 2) return;
  struct Digit {
    Index j;
    int lo;
    size_t radix, stride;
    int delta(size_t s) const { return lo + int((s / stride) % radix); }
  };
  struct Side {
    std::vector<Digit> digits;
    size_t size = 1;
    Vec val;
    void add(Vec& x, size_t s) const {
      for (const auto& d : digits) x[d.j] += d.delta(s);
    }
  };
  double best = objective(model, start);
  if (!std::isfinite(best)) return;
  Vec incumbent = start, rounded = start;
  for (Index j : ints)
    rounded[j] = std::max(
        std::ceil(model.col_lower_[j]),
        std::min(std::floor(model.col_upper_[j]), std::round(root[j])));
  Vec key(n);
  std::exponential_distribution<double> noise;
  size_t attempt = 0;
  // Counting sort is linear when the integer range fits the input length.
  // It orders the same sums; non-integral and wide ranges use comparisons.
  std::vector<size_t> count;
  auto ordered = [&](std::vector<size_t>& order, const double* vals,
                     double sign) {
    double lo = kHighsInf, hi = -kHighsInf;
    bool integral = true;
    for (size_t i = 0; i < order.size(); ++i) {
      const double x = sign * vals[i];
      lo = std::min(lo, x);
      hi = std::max(hi, x);
      if (x != std::floor(x)) {
        integral = false;
        break;
      }
    }
    if (integral && hi - lo < double(order.size())) {
      count.assign(size_t(hi - lo) + 1, 0);
      for (size_t i = 0; i < order.size(); ++i)
        ++count[size_t(sign * vals[i] - lo)];
      size_t offset = 0;
      for (auto& value : count) {
        size_t old = value;
        value = offset;
        offset += old;
      }
      for (size_t i = 0; i < order.size(); ++i)
        order[count[size_t(sign * vals[i] - lo)]++] = i;
      return;
    }
    std::sort(order.begin(), order.end(), [&](size_t i, size_t j) {
      return sign * vals[i] < sign * vals[j];
    });
  };
  while (remaining() > 0) {
    // The rounded relaxation may be infeasible. Only a checked point
    // is sent back to the incumbent; alternate anchors independently.
    const bool useLP = attempt % 2 == 0;
    start = useLP ? rounded : incumbent;
    // First take the cheapest LP columns. Later draw without replacement
    // using inverse reduced-cost weights, including columns at a bound.
    std::shuffle(cols.begin(), cols.end(), rng);
    // Divide the remaining LP gap over fractional columns and priced
    // rows. Sample without replacement with rates exp(-price / share),
    // in logarithmic form.
    const double share = parts ? (best - lpBound) / double(parts) : 0;
    for (Index j : cols) {
      key[j] = !attempt
                   ? priority[j]
                   : (share > tol
                          ? priority[j] +
                                share * std::log(std::max(
                                            noise(rng),
                                            std::numeric_limits<double>::min()))
                          : (scale + priority[j]) * noise(rng));
    }
    for (Index j : cols)
      if (!std::isfinite(key[j])) return;
    if (remaining() <= 0) return;
    std::stable_sort(cols.begin(), cols.end(),
                     [&](Index j, Index k) { return key[j] < key[k]; });
    const double radius = (attempt / 2) % 2 == 0 ? 1. : 2.;
    Side left, right;
    bool complete = true;
    for (Index j : cols) {
      const double l = std::ceil(model.col_lower_[j]) - start[j];
      const double u = std::floor(model.col_upper_[j]) - start[j];
      // A rounded near-feasible anchor can lie strictly outside a
      // non-integral bound. Never cast such a displacement to int.
      if (!(l <= 0 && u >= 0)) return;
      int lo = int(std::max(-radius, l)), hi = int(std::min(radius, u));
      if (l < lo || u > hi) complete = false;
      const size_t radix = size_t(hi - lo + 1);
      Side& s = left.size <= right.size ? left : right;
      if (s.size > cap / radix) {
        complete = false;
        if (s.size > cap / 2) break;
        continue;
      }
      s.digits.push_back({j, lo, radix, s.size});
      s.size *= radix;
    }
    if (left.digits.empty()) return;
    for (Side* s : {&left, &right}) {
      if (remaining() <= 0) return;
      const size_t len = s->size;
      s->val.assign(len * (m + 1), 0.);
      Vec diff(len);
      for (const auto& d : s->digits) {
        for (size_t i = 0; i < len; ++i) {
          diff[i] = d.delta(i);
          s->val[m * len + i] += model.col_cost_[d.j] * diff[i];
        }
        for (Index t = a.start_[d.j]; t < a.start_[d.j + 1]; ++t) {
          if (remaining() <= 0) return;
          double* row = s->val.data() + size_t(a.index_[t]) * len;
          for (size_t i = 0; i < len; ++i) row[i] += a.value_[t] * diff[i];
        }
      }
      for (double v : s->val)
        if (!std::isfinite(v)) return;
    }
    std::vector<HighsCDouble> activity(m, HighsCDouble(0.));
    for (Index j : ints)
      if (start[j] != 0.) {
        if (remaining() <= 0) return;
        for (Index k = a.start_[j]; k < a.start_[j + 1]; ++k)
          activity[a.index_[k]] += HighsCDouble(a.value_[k]) * start[j];
      }
    const size_t L = left.size, R = right.size, W = (R + 63) / 64;
    std::vector<size_t> orderL(L), orderR(R), byCost(R), bit(R);
    std::iota(orderL.begin(), orderL.end(), 0);
    std::iota(orderR.begin(), orderR.end(), 0);
    std::iota(byCost.begin(), byCost.end(), 0);
    std::sort(byCost.begin(), byCost.end(), [&](size_t x, size_t y) {
      return right.val[m * R + x] < right.val[m * R + y];
    });
    for (size_t k = 0; k < R; ++k) bit[byCost[k]] = k;
    std::vector<Word> possible(L * W, ~Word(0)), mask(W);
    // For a single bound, visit left states in decreasing order of
    // restriction. Compatible right states enter the mask only once.
    auto filter = [&](size_t row, double sign, double slack) {
      if (remaining() <= 0) return false;
      const double* x = left.val.data() + row * L;
      const double* y = right.val.data() + row * R;
      ordered(orderL, x, -sign);
      ordered(orderR, y, sign);
      std::fill(mask.begin(), mask.end(), 0);
      size_t k = 0;
      for (size_t i : orderL) {
        if (remaining() <= 0) return false;
        while (k < R && sign * (x[i] + y[orderR[k]]) <= slack) {
          const size_t b = bit[orderR[k++]];
          mask[b / 64] |= Word(1) << (b % 64);
        }
        Word* dst = possible.data() + i * W;
        for (size_t w = 0; w < W; ++w) dst[w] &= mask[w];
      }
      return true;
    };
    // A rounded LP anchor need not be feasible or have the same objective
    // as the incumbent. Even a cost-increasing repair can beat the latter.
    const double cutoff = best - objective(model, start) - tol;
    if (!std::isfinite(cutoff) || !filter(m, 1., cutoff)) return;
    for (size_t i = 0; i < m; ++i) {
      double v = double(activity[i]);
      if (std::isfinite(model.row_upper_[i]) &&
          !filter(i, 1., model.row_upper_[i] - v + tol))
        return;
      if (std::isfinite(model.row_lower_[i]) &&
          !filter(i, -1., v - model.row_lower_[i] + tol))
        return;
    }
    // Each mask's first set bit is its least-cost compatible right state.
    double lowest = cutoff;
    size_t li = L, ri = R;
    for (size_t i = 0; i < L; ++i) {
      if (remaining() <= 0) return;
      for (size_t w = 0; w < W; ++w) {
        Word word = possible[i * W + w];
        if (!word) continue;
        size_t b = 64 * w;
        while (!(word & 1)) {
          ++b;
          word >>= 1;
        }
        const size_t j = byCost[b];
        double cost = left.val[m * L + i] + right.val[m * R + j];
        if (cost < lowest) {
          lowest = cost;
          li = i;
          ri = j;
        }
        break;
      }
    }
    ++attempt;
    if (li < L) {
      Vec x = start;
      left.add(x, li);
      right.add(x, ri);
      const double value = objective(model, x);
      if (std::isfinite(value) && value < best - tol && feasible(model, x)) {
        if (remaining() <= 0 || !offer(x)) return;
        incumbent.swap(x);
        best = value;
      }
    }
    if (complete) return;
  }
}

// Start with feasible exchanges on a pure-integer resource model. Use
// reduced costs from an independent LP to guide the meet-in-the-middle
// search. Return false if the caller should switch to localWalk, retaining
// any improvements found by the exchange phase.
template <class Elapsed, class Emit>
bool resourceSearch(const HighsLp& model, Point& best, unsigned seed,
                    double limit, Elapsed elapsed, Emit publish) {
  const Index n = model.num_col_;
  if (!supported(model) || elapsed() >= limit || best.x.size() != size_t(n) ||
      !std::isfinite(best.cost))
    return false;
  std::vector<Index> ints;
  ints.reserve(n);
  for (Index j = 0; j < n; ++j) {
    if (model.integrality_[j] != HighsVarType::kInteger ||
        !std::isfinite(model.col_cost_[j]) || !std::isfinite(best.x[j]))
      return false;
    ints.push_back(j);
  }
  auto left = [&]() {
    const double used = elapsed();
    // Both can be infinite if an unlimited run has been cancelled.
    return used < limit ? limit - used : 0.;
  };
  auto offer = [&](const Vec& x) {
    const double value = objective(model, x);
    if (!std::isfinite(value) || value >= best.cost - tol ||
        !feasible(model, x))
      return false;
    if (elapsed() >= limit) return false;
    best.x = x;
    best.cost = value;
    publish(best);
    return true;
  };
  std::mt19937 paired(seed);
  exchangeSearch(model, ints, best.x, paired, left, offer);
  if (left() <= 0) return true;

  // Use only the helper's thread-local scheduler for this relaxation.
  if (Highs::getThreadSchedulerNumThreads() > 1) return false;
  Highs lp;
  const auto good = HighsStatus::kOk;
  if (lp.setOptionValue("output_flag", false) != good ||
      lp.setOptionValue("threads", HighsInt(1)) != good ||
      lp.setOptionValue("parallel", "off") != good ||
      lp.setOptionValue("solver", "simplex") != good ||
      lp.setOptionValue("presolve", "off") != good)
    return false;
  HighsLp relax = model;
  relax.integrality_.clear();
  if (lp.passModel(std::move(relax)) != good) return false;
  // React to cancellation or a superseding incumbent during simplex too.
  if (lp.setCallback(
          [&](int type, const std::string&, const HighsCallbackOutput*,
              HighsCallbackInput* input, void*) {
            if (type == kCallbackSimplexInterrupt && left() <= 0)
              input->user_interrupt = true;
          },
          nullptr) != good ||
      lp.startCallback(kCallbackSimplexInterrupt) != good)
    return false;
  lp.zeroAllClocks();
  const double remaining = left();
  if (remaining <= 0) return true;
  if (lp.setOptionValue("time_limit", remaining) != good ||
      lp.run() == HighsStatus::kError)
    return false;
  const auto status = lp.getModelStatus();
  if (left() <= 0 || status == HighsModelStatus::kTimeLimit ||
      status == HighsModelStatus::kInterrupt)
    return true;
  const auto& sol = lp.getSolution();
  const double bound = lp.getObjectiveValue();
  if (status != HighsModelStatus::kOptimal || !sol.value_valid ||
      !sol.dual_valid || !std::isfinite(bound) ||
      sol.col_value.size() != size_t(n) || sol.col_dual.size() != size_t(n) ||
      sol.row_dual.size() != size_t(model.num_row_))
    return false;
  Vec price = sol.col_dual;
  size_t parts = 0;
  for (Index j : ints) {
    const double x = sol.col_value[j];
    if (!std::isfinite(x) || !std::isfinite(price[j])) return false;
    price[j] = std::abs(x - best.x[j]) > tol ? 0. : std::abs(price[j]);
    parts += std::abs(x - std::round(x)) > tol;
  }
  for (double y : sol.row_dual) {
    if (!std::isfinite(y)) return false;
    parts += std::abs(y) > tol;
  }
  partnerSearch(model, ints, best.x, price, paired, left, offer, sol.col_value,
                bound, parts);
  return true;
}

}  // namespace highs_primal_walk

#endif  // HIGHS_PRIMAL_WALK_H_
