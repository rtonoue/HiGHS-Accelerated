/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
#if defined(__SSE2__) && !defined(EARLYMIP_DISABLE_SIMD)
#include <emmintrin.h>
#endif
#include <algorithm>
#include <cassert>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

#include "io/HighsIO.h"
#include "lp_data/HConst.h"

#define FJ_LOG_PREFIX "Feasibility Jump: "

// TIP: clang-format the reference feasibilityjump.hh before diffing with this
namespace external_feasibilityjump {

enum RowType {
  Equal,
  Lte,
  Gte,
};

enum VarType { Continuous, Integer };

enum CallbackControlFlow {
  Terminate,
  Continue,
};

struct FJStatus {
  size_t totalEffort;
  size_t effortSinceLastImprovement;
  int numVars;
  double solutionObjectiveValue;
  double* solution;
};

// Measures if two doubles are equal within a tolerance
static bool eq(double a, double b, double tol) { return fabs(a - b) < tol; }

struct IdxCoeff {
  uint32_t idx;
  double coeff;

  IdxCoeff(uint32_t idx, double coeff) : idx(idx), coeff(coeff) {}
};

struct Var {
  VarType vartype;
  bool uniqueRows = true;
  double lb;
  double ub;
  double objectiveCoeff;
  std::vector<IdxCoeff> coeffs;
};

struct Constraint {
  // Jump selection and scoring visit these fields by column. Keep
  // the coefficient vector for row traversal after the hot scalars.
  RowType sense;
  uint32_t lastRefresh = 0;
  double rhs;
  double incumbentLhs;
  double weight;
  double maxStep = 0;
  int32_t violatedIdx;
  std::vector<IdxCoeff> coeffs;

  // Bound the change in activity from any currently stored single move.
  // Only resetMoves changes a move's destination. A historical maximum
  // stays conservative even when one of the destinations is replaced.
  void noteStep(double step) {
    if (!(std::abs(step) <= maxStep))
      maxStep = std::isfinite(step) ? std::abs(step)
                                    : std::numeric_limits<double>::infinity();
  }

  bool unchangedScore(double oldLhs, uint32_t generation) const {
    if (lastRefresh != generation || !std::isfinite(maxStep) ||
        !std::isfinite(weight) || !std::isfinite(rhs) ||
        !std::isfinite(oldLhs) || !std::isfinite(incumbentLhs))
      return false;
    if (sense == RowType::Lte)
      return std::max(oldLhs, incumbentLhs) + maxStep <= rhs;
    if (sense == RowType::Gte)
      return std::min(oldLhs, incumbentLhs) - maxStep >= rhs;
    return false;
  }

  // Computes the constraint's contribution to the feasibility score:
  // If the constraint is satisfied by the given LHS value, returns 0.
  // If the constraint is violated by the given LHS value, returns -|lhs-rhs|.
  template <RowType Sense>
  double scoreFor(double lhs) const {
    if (Sense == RowType::Equal)
      return -fabs(lhs - rhs);
    else if (Sense == RowType::Lte)
      return -(std::max(0., lhs - rhs));
    else
      return -(std::max(0., rhs - lhs));
  }

  double score(double lhs) {
    if (sense == RowType::Equal) return scoreFor<RowType::Equal>(lhs);
    if (sense == RowType::Lte) return scoreFor<RowType::Lte>(lhs);
    return scoreFor<RowType::Gte>(lhs);
  }
};

// A potential new value for a variable, including its score.
struct Move {
  double value;
  double score;
  // Only the moving variable changes its incumbent. Its move is
  // refreshed before any other variable needs this displacement.
  double shift;

  static Move undef() {
    Move move;
    move.value = NAN;
    move.shift = NAN;
    move.score = -std::numeric_limits<double>::infinity();
    return move;
  }
};

// Stores the MIP problem, an incumbent assignment, and the set of constraints
// that are violated in the current incumbent assignment. This set is maintained
// when changes are given to the incumbent assignment using `setValue`.
class Problem {
  const double equalityTolerance;
  const double violationTolerance;

 public:
  Problem(double equalityTolerance, double violationTolerance)
      : equalityTolerance(equalityTolerance),
        violationTolerance(violationTolerance) {}
  std::vector<Var> vars;
  std::vector<Constraint> constraints;
  std::vector<double> incumbentAssignment;
  std::vector<uint32_t> violatedConstraints;
  bool usedRelaxContinuous = false;

  size_t nNonzeros = 0;
  double incumbentObjective = NAN;

  int addVar(VarType vartype, double lb, double ub, double objCoeff) {
    auto idx = vars.size();
    Var var;
    var.vartype = vartype;
    var.lb = lb;
    var.ub = ub;
    var.objectiveCoeff = objCoeff;
    vars.push_back(var);
    incumbentAssignment.push_back(lb);
    return idx;
  }

  int addConstraint(RowType sense, double rhs, int numCoeffs, int* rowVarIdxs,
                    double* rowCoeffs, int relax_continuous) {
    if (relax_continuous) usedRelaxContinuous = true;

    // If we are relaxing continuous variables, an equality needs to be split
    // into Gte and Lte.
    if (relax_continuous > 0 && sense == RowType::Equal)
      if (std::any_of(rowVarIdxs, rowVarIdxs + numCoeffs, [&](double varIdx) {
            return vars[varIdx].vartype == VarType::Continuous;
          })) {
        addConstraint(RowType::Gte, rhs, numCoeffs, rowVarIdxs, rowCoeffs,
                      relax_continuous);
        addConstraint(RowType::Lte, rhs, numCoeffs, rowVarIdxs, rowCoeffs,
                      relax_continuous);
        return INT_MAX;
      }

    std::vector<IdxCoeff> coeffs;
    if (!relax_continuous && numCoeffs > 0) coeffs.reserve(numCoeffs);
    for (int i = 0; i < numCoeffs; i += 1) {
      if (relax_continuous > 0 &&
          vars[rowVarIdxs[i]].vartype == VarType::Continuous) {
        if (sense == RowType::Lte) {
          if (rowCoeffs[i] >= 0.)
            rhs -= rowCoeffs[i] * vars[rowVarIdxs[i]].lb;
          else
            rhs -= rowCoeffs[i] * vars[rowVarIdxs[i]].ub;
        } else if (sense == RowType::Gte) {
          if (rowCoeffs[i] >= 0.)
            rhs -= rowCoeffs[i] * vars[rowVarIdxs[i]].ub;
          else
            rhs -= rowCoeffs[i] * vars[rowVarIdxs[i]].lb;
        } else
          return INT_MIN;
      } else
        coeffs.emplace_back(rowVarIdxs[i], rowCoeffs[i]);
    }

    if (coeffs.empty()) {
      bool ok;
      if (sense == RowType::Lte)
        ok = 0 <= rhs + equalityTolerance;
      else if (sense == RowType::Gte)
        ok = 0 + equalityTolerance >= rhs;
      else
        ok = eq(0, rhs, equalityTolerance);

      return ok ? INT_MAX : INT_MIN;
    }

    int newConstraintIdx = constraints.size();
    for (auto& c : coeffs) {
      auto& var = vars[c.idx];
      if (!var.coeffs.empty() && var.coeffs.back().idx == uint32_t(newConstraintIdx))
        var.uniqueRows = false;
      var.coeffs.emplace_back(newConstraintIdx, c.coeff);
    }

    nNonzeros += coeffs.size();
    Constraint newConstraint;
    newConstraint.coeffs = std::move(coeffs);
    newConstraint.incumbentLhs = NAN;
    newConstraint.violatedIdx = -1;
    newConstraint.rhs = rhs;
    newConstraint.sense = sense;
    newConstraint.weight = 1.0;

    constraints.push_back(std::move(newConstraint));
    return newConstraintIdx;
  }

  void resetIncumbent(double* initialValues) {
    // Set the initial values, if given.

    if (initialValues)
      for (size_t i = 0; i < vars.size(); i += 1)
        incumbentAssignment[i] = initialValues[i];
    // std::copy(initialValues, initialValues + vars.size(),
    // incumbentAssignment);

    // Reset the incumbent objective.
    incumbentObjective = 0;
    for (size_t i = 0; i < vars.size(); i += 1)
      incumbentObjective += vars[i].objectiveCoeff * incumbentAssignment[i];

    // Reset the constraint LHSs and the violatedConstraints list.
    violatedConstraints.clear();
    for (size_t cIdx = 0; cIdx < constraints.size(); cIdx += 1) {
      Constraint& cstr = constraints[cIdx];

      cstr.incumbentLhs = 0.0;
      for (auto& vc : cstr.coeffs)
        cstr.incumbentLhs += vc.coeff * incumbentAssignment[vc.idx];

      if (cstr.score(cstr.incumbentLhs) < -violationTolerance) {
        cstr.violatedIdx = violatedConstraints.size();
        violatedConstraints.push_back(cIdx);
      } else
        cstr.violatedIdx = -1;
    }
  }

  // Updates a variable assignment for `varIdx` to `newValue`.
  // Report each affected row with its previous activity and new score.
  template <typename F>
  size_t setValue(uint32_t varIdx, double newValue, F f) {
    return setValueWithCoeff(varIdx, newValue,
                             [&](Constraint& row, double oldLhs, double cost,
                                 double) { f(row, oldLhs, cost); });
  }

  template <typename F>
  size_t setValueWithCoeff(uint32_t varIdx, double newValue, F f) {
    size_t dt = 0;
    double oldValue = incumbentAssignment[varIdx];
    double delta = (newValue - oldValue);
    incumbentAssignment[varIdx] = newValue;
    incumbentObjective += vars[varIdx].objectiveCoeff * delta;
    // printf("Setting v%d to from %g to value %g\n", varIdx, oldValue,
    // newValue);

    // Update the LHSs of all involved constraints.
    for (auto& cstrCoeff : vars[varIdx].coeffs) {
      double oldLhs = constraints[cstrCoeff.idx].incumbentLhs;
      double newLhs = oldLhs + cstrCoeff.coeff * delta;
      constraints[cstrCoeff.idx].incumbentLhs = newLhs;
      double newCost = constraints[cstrCoeff.idx].score(newLhs);

      // Add/remove from the violatedConstraints list.
      if (newCost < -violationTolerance &&
          constraints[cstrCoeff.idx].violatedIdx == -1) {
        // Became violated.
        constraints[cstrCoeff.idx].violatedIdx = violatedConstraints.size();
        violatedConstraints.push_back(cstrCoeff.idx);
      }
      if (newCost >= -violationTolerance &&
          constraints[cstrCoeff.idx].violatedIdx != -1) {
        // Became satisfied.
        auto lastViolatedIdx = violatedConstraints.size() - 1;
        auto lastConstraintIdx = violatedConstraints[lastViolatedIdx];
        auto thisViolatedIdx = constraints[cstrCoeff.idx].violatedIdx;
        std::swap(violatedConstraints[thisViolatedIdx],
                  violatedConstraints[lastViolatedIdx]);
        constraints[lastConstraintIdx].violatedIdx = thisViolatedIdx;
        constraints[cstrCoeff.idx].violatedIdx = -1;
        violatedConstraints.pop_back();
      }

      Constraint& row = constraints[cstrCoeff.idx];
      dt += row.coeffs.size();
      f(row, oldLhs, newCost, cstrCoeff.coeff);
    }

    return dt;
  }
};

// Stores current moves and computes updated jump values for
// the "Jump" move type.
class JumpMove {
  const double equalityTolerance;
  std::vector<Move> moves;
  std::vector<std::pair<double, double>> bestShiftBuffer;

 public:
  JumpMove(double equalityTolerance) : equalityTolerance(equalityTolerance) {}
  void init(Problem& problem) { moves.resize(problem.vars.size()); }

  template <typename F>
  void forEachVarMove(int32_t varIdx, F f) {
    f(moves[varIdx]);
  }

  bool endpoint(const Problem& problem, uint32_t varIdx,
                double varIncumbentValue, double& target) {
    const double lower = problem.vars[varIdx].lb;
    const double upper = problem.vars[varIdx].ub;
    // With consecutive integers the only move from an endpoint is
    // to the opposite endpoint. No interior breakpoint can qualify.
    if (problem.vars[varIdx].vartype == VarType::Integer &&
        equalityTolerance > 0.0 && equalityTolerance <= 1.0 &&
        (varIncumbentValue == lower || varIncumbentValue == upper) &&
        std::isfinite(lower) && std::isfinite(upper) && upper - lower == 1.0 &&
        std::trunc(lower) == lower && std::trunc(upper) == upper) {
      bestShiftBuffer.clear();
      target = varIncumbentValue == lower ? upper : lower;
      return true;
    }
    return false;
  }

  void updateValue(Problem& problem, uint32_t varIdx) {
    auto varIncumbentValue = problem.incumbentAssignment[varIdx];
    if (endpoint(problem, varIdx, varIncumbentValue, moves[varIdx].value))
      return;
    bestShiftBuffer.clear();
    double lower = problem.vars[varIdx].lb;
    double upper = problem.vars[varIdx].ub;

    double currentValue = lower;  // can be -inf!

    double currentSlope = 0.0;

    // printf(" updatevalue lb %g ub %g numcells %d\n",
    //        lower,
    //        upper, problem.vars[varIdx].coeffs.size());

const bool integer = problem.vars[varIdx].vartype == VarType::Integer;
    const double inf = std::numeric_limits<double>::infinity();
    for (const auto& cell : problem.vars[varIdx].coeffs) {
      const auto& constraint = problem.constraints[cell.idx];
      const double residual =
          constraint.incumbentLhs - cell.coeff * varIncumbentValue;
      const double inv = 1.0 / cell.coeff;
      const double endpoint = inv * (constraint.rhs - residual);
      const auto addInterval = [&](double first, double second) {
        if (first > second) return;
        if (first > currentValue) {
          currentSlope -= constraint.weight;
          if (first < upper)
            bestShiftBuffer.emplace_back(first, constraint.weight);
        }
        if (second <= currentValue) {
          currentSlope += constraint.weight;
        } else if (second < upper) {
          bestShiftBuffer.emplace_back(second, constraint.weight);
        }
      };

      // With a finite residual and finite nonzero reciprocal, the
      // unbounded endpoint stays infinite, including after rounding.
      // Preserve the original endpoint order for negative coefficients.
      if (constraint.sense != RowType::Equal && std::isfinite(residual) &&
          std::isfinite(inv) && inv != 0.0 && std::isfinite(equalityTolerance)) {
        const double unbounded = std::copysign(inf, inv);
        if (constraint.sense == RowType::Lte)
          addInterval(-unbounded, integer ? std::floor(endpoint + equalityTolerance)
                                          : endpoint);
        else
          addInterval(integer ? std::ceil(endpoint - equalityTolerance)
                              : endpoint, unbounded);
        continue;
      }

      // Equalities contribute three intervals in this order.
      const auto fullInterval = [&](double lb, double ub) {
        double first = inv * (lb - residual);
        double second = inv * (ub - residual);
        if (integer) {
          first = std::ceil(first - equalityTolerance);
          second = std::floor(second + equalityTolerance);
        }
        addInterval(first, second);
      };
      if (constraint.sense != RowType::Gte) fullInterval(-inf, constraint.rhs);
      if (constraint.sense == RowType::Equal)
        fullInterval(constraint.rhs, constraint.rhs);
      if (constraint.sense != RowType::Lte) fullInterval(constraint.rhs, inf);
    }

    if (std::isfinite(lower)) {
      bestShiftBuffer.emplace_back(lower, 0);
    }
    if (std::isfinite(upper)) {
      bestShiftBuffer.emplace_back(upper, 0);
    }
    std::sort(bestShiftBuffer.begin(), bestShiftBuffer.end());

    // We only care about relative scores, so can pick an arbitrary start level
    double currentScore = 0.0;
    currentValue =
        bestShiftBuffer.empty() ? varIncumbentValue : bestShiftBuffer[0].first;

    double bestScore = currentScore;
    double bestValue = currentValue;

    // printf("evaluating best shift buffer size %d \n",
    // bestShiftBuffer.size());
    for (auto& item : bestShiftBuffer) {
      currentScore += (item.first - currentValue) * currentSlope;
      currentSlope += item.second;
      currentValue = item.first;

      // printf("bestshift cscore %g cslope %g cval %g bestval %g bestscore
      // %g\n", currentScore,currentSlope, currentValue, bestScore, bestValue
      // );

      if (eq(bestValue, varIncumbentValue, equalityTolerance) ||
          (!eq(currentValue, varIncumbentValue, equalityTolerance) &&
           currentScore < bestScore)) {
        bestScore = currentScore;
        bestValue = currentValue;
      }

      // Slope is always increasing, so if we have a valid value, we can quit
      // as soon as the slope turns nonnegative, since we must already have
      // visited the minimum.
      if (!eq(bestValue, varIncumbentValue, equalityTolerance) &&
          currentSlope >= 0.)
        break;
    }

    // printf("Setting jump for %d to from %g to %g\n", varIdx,
    // varIncumbentValue, moves[varIdx].value);
    moves[varIdx].value = bestValue;
  }
};

class FeasibilityJumpSolver {
  Problem problem;
  JumpMove jumpMove;

  std::vector<uint32_t> goodVarsSet;
  std::vector<int32_t> goodVarsSetIdx;

  std::mt19937 rng;

  double bestObjective = std::numeric_limits<double>::infinity();
  double objectiveWeight = 0.0;
  size_t bestViolationScore = SIZE_MAX;
  size_t effortAtLastCallback = 0;
  size_t effortAtLastImprovement = 0;
  size_t effortAtLastLogging = 0;
  size_t totalEffort = 0;

  double weightUpdateDecay;
  double weightUpdateIncrement = 1.0;

  size_t nBumps = 0;
  uint32_t objectiveGeneration = 0;

  bool need_logging_header = true;

  // The probability of choosing a random positive-score variable.
  const double randomVarProbability = 0.001;

  // The probability of choosing a variable using a random constraint's
  // non-zero coefficient after updating weights.

  const double randomCellProbability = 0.01;

  // The number of moves to evaluate, if there are many positive-score
  // variables available.
  const size_t maxMovesToEvaluate = 25;

  const int kLoggingFrequency = 100000;  // Originally 100000
  const int kLoggingHeaderFrequency = 50;
  const size_t kMinEffortToLogging = 500 * kLoggingFrequency;
  const double kMinRelativeObjectiveImprovement = 1e-4;

  const HighsLogOptions& logOptions;

 public:
  FeasibilityJumpSolver(const HighsLogOptions& _logOptions, int seed = 0,
                        double equalityTolerance = 1e-5,
                        double violationTolerance = 1e-5,
                        double _weightUpdateDecay = 1.0)
      : problem(equalityTolerance, violationTolerance),
        jumpMove(equalityTolerance),
        logOptions(_logOptions) {
    weightUpdateDecay = _weightUpdateDecay;
    rng = std::mt19937(seed);
  }

  void reserveVariables(size_t n) {
    problem.vars.reserve(n);
    problem.incumbentAssignment.reserve(n);
    goodVarsSetIdx.reserve(n);
  }

  void reserveColumn(size_t col, size_t count) {
    problem.vars[col].coeffs.reserve(count);
  }

  int addVar(VarType vartype, double lb, double ub, double objCoeff) {
    goodVarsSetIdx.push_back(-1);
    return problem.addVar(vartype, lb, ub, objCoeff);
  }

  int addConstraint(RowType sense, double rhs, int numCoeffs, int* rowVarIdxs,
                    double* rowCoeffs, int relax_continuous) {
    return problem.addConstraint(sense, rhs, numCoeffs, rowVarIdxs, rowCoeffs,
                                 relax_continuous);
  }

  int solve(double* initialValues,
            std::function<CallbackControlFlow(FJStatus)> callback) {
    assert(callback);
    highsLogDev(logOptions, HighsLogType::kInfo,
                FJ_LOG_PREFIX
                "starting solve. weightUpdateDecay=%g, relaxContinuous=%d  \n",
                weightUpdateDecay, problem.usedRelaxContinuous);

    init(initialValues);

    effortAtLastLogging = -kMinEffortToLogging;  // Enabling step=0 logging
    int num_logging_lines_since_header = 0;
    for (int step = 0; step < INT_MAX; step += 1) {
      if (user_terminate(callback, nullptr)) break;

      if (step % kLoggingFrequency == 0 &&
          totalEffort > effortAtLastLogging + kMinEffortToLogging) {
        if (need_logging_header) {
          logging(0, true);
          num_logging_lines_since_header = 0;
        }
        logging(step);
        num_logging_lines_since_header++;
        need_logging_header =
            num_logging_lines_since_header == kLoggingHeaderFrequency;
      }

      if (problem.violatedConstraints.size() < bestViolationScore) {
        effortAtLastImprovement = totalEffort;
        bestViolationScore = problem.violatedConstraints.size();
      }

      if (problem.violatedConstraints.empty() &&
          problem.incumbentObjective < bestObjective) {
        double relative_objective_improvement =
            (bestObjective - problem.incumbentObjective) /
            std::max(1.0, std::fabs(problem.incumbentObjective));
        if (relative_objective_improvement > kMinRelativeObjectiveImprovement) {
          effortAtLastImprovement = totalEffort;
          bestObjective = problem.incumbentObjective;
          if (user_terminate(callback, problem.incumbentAssignment.data()))
            break;
          // Repeat the header in case user callback logs new solution
          need_logging_header = true;
        }
      }

      if (problem.vars.size() == 0) break;

      uint32_t var = selectVariable();
      doVariableMove(var);
    }

    return 0;
  }

 private:
  void logging(const int step, const bool header = false) {
    const HighsLogType logType = HighsLogType::kDetailed;
    if (header) {
      highsLogDev(logOptions, logType,
                  FJ_LOG_PREFIX
                  "       step  violations     good    bumps       effort (per "
                  "step)          Objective\n");
    } else {
      highsLogDev(logOptions, logType,
                  " %10d    %8zd   %6zd %8zd %12zd    %6zd          %10.4g\n",
                  step, problem.violatedConstraints.size(), goodVarsSet.size(),
                  nBumps, totalEffort, step > 0 ? totalEffort / step : 0,
                  problem.incumbentObjective);
      effortAtLastLogging = totalEffort;
    }
  }

  void init(double* initialValues) {
    problem.resetIncumbent(initialValues);
    jumpMove.init(problem);
    totalEffort += problem.nNonzeros;

    // Reset the variable scores.
    goodVarsSet.clear();
    for (size_t i = 0; i < problem.vars.size(); i += 1) resetMoves(i);
  }

  uint32_t selectVariable() {
    if (!goodVarsSet.empty()) {
      if (std::uniform_real_distribution<double>(0., 1.)(rng) <
          randomVarProbability)
        return goodVarsSet[rng() % goodVarsSet.size()];

      auto sampleSize = std::min(maxMovesToEvaluate, goodVarsSet.size());
      totalEffort += sampleSize;

      double bestScore = -std::numeric_limits<double>::infinity();
      uint32_t bestVar = UINT_MAX;
      for (size_t i = 0; i < sampleSize; i++) {
        auto setidx = rng() % goodVarsSet.size();
        auto varIdx = goodVarsSet[setidx];
        Move move = bestMove(varIdx);
        if (move.score > bestScore) {
          bestScore = move.score;
          bestVar = varIdx;
        }
      }
      assert(bestVar != UINT_MAX);
      return bestVar;
    }

    // Local minimum, update weights.
    updateWeights();

    if (!problem.violatedConstraints.empty()) {
      size_t cstrIdx =
          problem
              .violatedConstraints[rng() % problem.violatedConstraints.size()];
      auto& constraint = problem.constraints[cstrIdx];

      if (std::uniform_real_distribution<double>(0., 1.)(rng) <
          randomCellProbability)
        return constraint.coeffs[rng() % constraint.coeffs.size()].idx;

      double bestScore = -std::numeric_limits<double>::infinity();
      uint32_t bestVarIdx = UINT_MAX;

      for (auto& cell : constraint.coeffs) {
        Move move = bestMove(cell.idx);
        if (move.score > bestScore) {
          bestScore = move.score;
          bestVarIdx = cell.idx;
        }
      }
      return bestVarIdx;
    }

    // Fallback to random choice.
    return rng() % problem.vars.size();
  }

  void updateWeights() {
    highsLogDev(logOptions, HighsLogType::kVerbose,
                FJ_LOG_PREFIX "Reached a local minimum.\n");
    nBumps += 1;
    bool rescaleAllWeights = false;
    size_t dt = 0;

    if (problem.violatedConstraints.empty()) {
      // Called at a local minimum, with an empty good-variable list.
      // A weight bump only makes that list stale if a move becomes good.
      bool needsRefresh = !goodVarsSet.empty();
      objectiveWeight += weightUpdateIncrement;
      if (objectiveWeight > 1.0e20) rescaleAllWeights = true;

      dt += problem.vars.size();
      for (size_t varIdx = 0; varIdx < problem.vars.size(); varIdx += 1)
        forEachMove(varIdx, [&](Move& move) {
          move.score += weightUpdateIncrement *
                        problem.vars[varIdx].objectiveCoeff *
                        move.shift;
          needsRefresh |= !(move.score <= 0.);
        });
      // Keep the usual row feasibility and step checks in either case.
      if (needsRefresh) ++objectiveGeneration;
    } else {
      for (auto& cIdx : problem.violatedConstraints) {
        auto& constraint = problem.constraints[cIdx];
        constraint.weight += weightUpdateIncrement;
        if (constraint.weight > 1.0e20) rescaleAllWeights = true;

        dt += constraint.coeffs.size();
        for (auto& cell : constraint.coeffs) {
          forEachMove(cell.idx, [&](Move& move) {
            double candidateLhs =
                constraint.incumbentLhs +
                cell.coeff *
                    move.shift;
            double diff = weightUpdateIncrement *
                          (constraint.score(candidateLhs) -
                           constraint.score(constraint.incumbentLhs));
            move.score += diff;
          });

          updateGoodMoves(cell.idx);
        }
      }
    }

    weightUpdateIncrement /= weightUpdateDecay;
    if (rescaleAllWeights) {
      weightUpdateIncrement *= 1.0e-20;
      objectiveWeight *= 1.0e-20;

      for (auto& c : problem.constraints) c.weight *= 1.0e-20;
      dt += problem.constraints.size();

      for (size_t i = 0; i < problem.vars.size(); i += 1) resetMoves(i);
    }

    totalEffort += dt;
  }

  Move bestMove(uint32_t varIdx) {
    Move best = Move::undef();
    forEachMove(varIdx, [&](Move& move) {
      if (move.score > best.score) best = move;
    });

    return best;
  }

  // The row's weight and baseline scores are shared by all its neighbours.
  // Keep the coefficient order since it also determines the good-variable set.
  template <RowType Sense>
  void updateNeighbours(uint32_t varIdx, const Constraint& row, double oldLhs,
                        double newCost) {
    const double oldCost = row.scoreFor<Sense>(oldLhs);
    const double newLhs = row.incumbentLhs;
    const double weight = row.weight;
#if defined(__SSE2__) && !defined(EARLYMIP_DISABLE_SIMD)
    const __m128d activities = _mm_set_pd(newLhs, oldLhs);
    const __m128d rhs = _mm_set1_pd(row.rhs);
    const __m128d costs = _mm_set_pd(newCost, oldCost);
    const __m128d weights = _mm_set1_pd(weight);
#endif
    for (const auto& cell : row.coeffs) {
      if (cell.idx == varIdx) continue;
      bool anyGood = false;
      forEachMove(cell.idx, [&](Move& move) {
#if defined(__SSE2__) && !defined(EARLYMIP_DISABLE_SIMD)
        // Keep old and new activities in separate lanes. The reduction is
        // still a single scalar subtraction, in the original order.
        const double step = cell.coeff * move.shift;
        const __m128d modified = _mm_add_pd(activities, _mm_set1_pd(step));
        __m128d violation = Sense == RowType::Gte ? _mm_sub_pd(rhs, modified)
                                                 : _mm_sub_pd(modified, rhs);
        // The second operand wins on a tie or NaN, like max(0., x).
        if (Sense != RowType::Equal)
          violation = _mm_max_pd(violation, _mm_setzero_pd());
        const __m128d scores = _mm_or_pd(violation, _mm_set1_pd(-0.0));
        const __m128d terms =
            _mm_mul_pd(weights, _mm_sub_pd(scores, costs));
        const double oldTerm = _mm_cvtsd_f64(terms);
        const double newTerm = _mm_cvtsd_f64(_mm_unpackhi_pd(terms, terms));
#else
        const double oldModified =
            oldLhs + cell.coeff * move.shift;
        const double oldTerm =
            weight * (row.scoreFor<Sense>(oldModified) - oldCost);
        const double newModified =
            newLhs + cell.coeff * move.shift;
        const double newTerm =
            weight * (row.scoreFor<Sense>(newModified) - newCost);
#endif
        move.score += newTerm - oldTerm;
        anyGood |= move.score > 0.;
      });
      setGoodMembership(cell.idx, anyGood);
    }
  }

  void doVariableMove(uint32_t varIdx) {
    // First, we get the best move for the variable;
    auto m = bestMove(varIdx);
    auto newValue = m.value;
    // assert(!isnan(newValue));

    // Update the incumbent solution.
    // printf("Setting var %d from %g to %g for a score of %g\n", varIdx,
    // oldValue, newValue, m.score);

    auto refresh = [&](Constraint& row, double oldLhs, double newCost) {
      if (row.coeffs.size() <= 1) return;
      if (row.unchangedScore(oldLhs, objectiveGeneration)) {
        return;
      }
      row.lastRefresh = objectiveGeneration;
      if (row.sense == RowType::Equal)
        updateNeighbours<RowType::Equal>(varIdx, row, oldLhs, newCost);
      else if (row.sense == RowType::Lte)
        updateNeighbours<RowType::Lte>(varIdx, row, oldLhs, newCost);
      else
        updateNeighbours<RowType::Gte>(varIdx, row, oldLhs, newCost);
    };

    // Each affected row reaches its final activity on its first visit
    // only when this column contains no repeated row indices.
    const auto& var = problem.vars[varIdx];
    Move next;
    if (var.uniqueRows && jumpMove.endpoint(problem, varIdx, newValue, next.value)) {
      next.shift = next.value - newValue;
      next.score = 0.0;
      next.score += objectiveWeight * var.objectiveCoeff * next.shift;
      totalEffort += problem.setValueWithCoeff(
          varIdx, newValue,
          [&](Constraint& row, double oldLhs, double newCost, double coeff) {
            refresh(row, oldLhs, newCost);
            // Use the old step bound for the neighbours before replacing it.
            const double step = coeff * next.shift;
            row.noteStep(step);
            const double lhs = row.incumbentLhs + step;
            next.score += row.weight * (row.score(lhs) - newCost);
          });
      totalEffort += var.coeffs.size();
      jumpMove.forEachVarMove(varIdx, [&](Move& move) { move = next; });
      updateGoodMoves(varIdx);
      return;
    }

    totalEffort += problem.setValue(varIdx, newValue, refresh);
    resetMoves(varIdx);
  }

  void updateGoodMoves(int32_t varIdx) {
    setGoodMembership(varIdx, bestMove(varIdx).score > 0.);
  }

  void setGoodMembership(int32_t varIdx, bool anyGoodMoves) {
    // The objective weight can change without refreshing the set.
    // Compare against actual membership, not the previous score.
    if (anyGoodMoves == (goodVarsSetIdx[varIdx] != -1)) return;
    if (anyGoodMoves) {
      // Became good, add to good set.
      goodVarsSetIdx[varIdx] = goodVarsSet.size();
      goodVarsSet.push_back(varIdx);
    } else {
      // Became bad, remove from good set.
      auto lastSetIdx = goodVarsSet.size() - 1;
      auto lastVarIdx = goodVarsSet[lastSetIdx];
      auto thisSetIdx = goodVarsSetIdx[varIdx];
      std::swap(goodVarsSet[thisSetIdx], goodVarsSet[lastSetIdx]);
      goodVarsSetIdx[lastVarIdx] = thisSetIdx;
      goodVarsSetIdx[varIdx] = -1;
      goodVarsSet.pop_back();
    }
  }

  template <typename F>
  void forEachMove(int32_t varIdx, F f) {
    jumpMove.forEachVarMove(varIdx, f);

    // TODO: here, we can add more move types.
    // upDownMove.forEachVarMove(varIdx, f);
  }

  void resetMoves(uint32_t varIdx) {
    totalEffort += problem.vars[varIdx].coeffs.size();
    jumpMove.updateValue(problem, varIdx);

    forEachMove(varIdx, [&](Move& move) {
      move.shift = move.value - problem.incumbentAssignment[varIdx];
      move.score = 0.0;
      move.score += objectiveWeight * problem.vars[varIdx].objectiveCoeff *
                    move.shift;

      for (auto& cell : problem.vars[varIdx].coeffs) {
        auto& constraint = problem.constraints[cell.idx];
        const double step =
            cell.coeff * move.shift;
        constraint.noteStep(step);
        auto candidateLhs = constraint.incumbentLhs + step;
        move.score +=
            constraint.weight * (constraint.score(candidateLhs) -
                                 constraint.score(constraint.incumbentLhs));
      }
    });

    updateGoodMoves(varIdx);
  }

  bool user_terminate(std::function<CallbackControlFlow(FJStatus)> callback,
                      double* solution) {
    const int CALLBACK_EFFORT = 500000;  // Originally 500000
    if (solution != nullptr ||
        totalEffort - effortAtLastCallback > CALLBACK_EFFORT) {
      highsLogDev(logOptions, HighsLogType::kVerbose,
                  FJ_LOG_PREFIX "calling user termination.\n");
      effortAtLastCallback = totalEffort;

      FJStatus status;
      status.totalEffort = totalEffort;
      status.effortSinceLastImprovement = totalEffort - effortAtLastImprovement;

      status.solution = solution;
      status.numVars = problem.vars.size();
      status.solutionObjectiveValue = problem.incumbentObjective;

      auto result = callback(status);
      if (result == CallbackControlFlow::Terminate) {
        highsLogDev(logOptions, HighsLogType::kVerbose,
                    FJ_LOG_PREFIX "quitting.\n");
        return true;
      }
    }
    return false;
  }
};

}  // namespace external_feasibilityjump
