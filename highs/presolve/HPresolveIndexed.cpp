/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
#include "presolve/HPresolve.h"

#include <algorithm>
#include <atomic>
#include <type_traits>
#include <cmath>
#include <limits>

#include "../extern/pdqsort/pdqsort.h"
#include "Highs.h"
#include "io/HighsIO.h"
#include "lp_data/HConst.h"
#include "lp_data/HStruct.h"
#include "lp_data/HighsLpUtils.h"
#include "lp_data/HighsSolution.h"
#include "mip/HighsCliqueTable.h"
#include "mip/HighsImplications.h"
#include "mip/HighsMipSolverData.h"
#include "mip/HighsObjectiveFunction.h"
#include "mip/MipTimer.h"
#include "presolve/HighsPostsolveStack.h"
#include "test_kkt/DevKkt.h"
#include "util/HFactor.h"
#include "util/HighsCDouble.h"
#include "util/HighsIntegers.h"
#include "util/HighsLinearSumBounds.h"
#include "util/HighsMemoryAllocation.h"
#include "util/HighsSplay.h"
#include "util/HighsUtils.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include "util/HighsHash.h"

#define ENABLE_SPARSIFY_FOR_LP 0

#define HPRESOLVE_CHECKED_CALL(presolveCall)                           \
  do {                                                                 \
    HPresolve::Result __result = presolveCall;                         \
    if (__result != presolve::HPresolve::Result::kOk) return __result; \
  } while (0)

namespace presolve {
struct DominanceItem {
  uint64_t bits;
  double magnitude;
  HighsInt col;
  HighsVarType type;

  static uint64_t pack(uint32_t lo, uint32_t hi) {
    return uint64_t(lo) | (uint64_t(hi) << 32);
  }

  static DominanceItem make(HighsInt k, HighsVarType type, double a,
                            bool negate, bool deleted, double lower,
                            double upper, std::pair<uint32_t,uint32_t> sig) {
    const bool positive = (a > 0) != negate;
    const bool finite = positive ? lower != -kHighsInf : upper != kHighsInf;
    uint64_t bits = 0;
    if (finite && !deleted && std::isfinite(a))
      bits = positive ? pack(sig.first, ~sig.second)
                      : pack(sig.second, ~sig.first);
    return {bits, std::abs(a), k, type};
  }

  // Only used with a finite normalized anchor strictly larger than tol.
  // The opposite sign cannot pass: -magnitude + tol <= tol < anchor.
  // For a ranged row, abs(anchor - (-magnitude)) >= anchor > tol.
  bool skip(uint64_t mask, HighsInt j, HighsVarType jtype, bool ranged,
            double anchor, double tol, bool predictiveOnly, size_t& checks,
            size_t& predictive) const {
    if (!(bits & mask) || col == j || type != jtype) return false;
    if (ranged ? std::abs(anchor - magnitude) > tol : anchor > magnitude + tol)
      return true;
    // Same type and finite oriented bound: exactly one failed check.
    ++checks;
    predictive += predictiveOnly;
    return true;
  }
};


namespace {
// The original signature test is purely necessary. A hit still needs the
// complete check, including exact coefficients and any splay-tree rotations.
struct DominanceScreen {
  uint32_t missing;
  uint32_t forbidden;

  DominanceScreen(const std::pair<uint32_t, uint32_t>& anchor, HighsInt direction)
      : missing(~(direction == 1 ? anchor.first : anchor.second)),
        forbidden(direction == 1 ? anchor.second : anchor.first) {}

  bool reject(const std::pair<uint32_t, uint32_t>& other, HighsInt directionK) const {
    const uint32_t minus = directionK == 1 ? other.first : other.second;
    const uint32_t plus = directionK == 1 ? other.second : other.first;
    return ((missing & minus) | (forbidden & ~plus)) != 0;
  }

  // Even failed checks can consume the budget for predictive bound analysis.
  // Read bound finiteness at the time of the check, not when entering the row.
  static void account(bool fixable, bool sameType, bool finiteJ, bool finiteK,
                      size_t& checks, size_t& predictive) {
    if (fixable && finiteK) {
      ++checks;
    } else if (sameType && (finiteJ || finiteK)) {
      ++checks;
      ++predictive;
    }
  }
};

}  // namespace

constexpr HighsInt kDominanceFilterCapacity = 262144;

static bool useDominanceIndex(HighsInt liveCols) {
  return liveCols > kDominanceFilterCapacity;
}

struct DominanceCursor {
  const uint32_t* list = nullptr;
  uint32_t head = 0;
  size_t next(size_t p, size_t count) {
    assert(head >= p && head <= count);
    const uint32_t result = head;
    if (head < count) head = list[head];
    return result;
  }
};

struct NoDominanceIndex {
  bool valid() const { return false; }
  void disable(std::vector<HighsInt>&) {}
  template <typename... Args>
  DominanceCursor select(Args&&...) { return {}; }
};

// All items have the anchor's type, absolute coefficient and finite
// oriented bound. The opposite sign fails the coefficient test. For the
// matching sign, a missing required plus bit always costs one failed check.
// Group rows whose oriented plus signatures differ from their common
// intersection by at most one bit. Each position belongs to at most one list.
class DominanceIndex {
  struct Group {
    uint32_t common, first[32];
    size_t start;
  };
  std::vector<int> slots;
  std::vector<Group> groups;
  std::vector<uint32_t> links;
  std::vector<HighsInt> retired;
  bool enabled = true;

  // A permutation of 32 one-hot values. The inverse is never needed.
  static unsigned bucket(uint32_t bit) {
    return uint32_t(bit * 0x077cb531U) >> 27;
  }

 public:
  bool valid() const { return enabled; }
  void disable(std::vector<HighsInt>& positions) {
    // The current scan may still be borrowing its positions. Keep those
    // alive on the first invalidation, even through cascading fixings.
    if (enabled) retired.swap(positions);
    enabled = false;
  }

  template <typename Make>
  DominanceCursor select(size_t start, size_t count, Make make,
                         uint32_t required, HighsVarType type, double anchor) {
    constexpr size_t maxLinks = (8u << 20) / sizeof(uint32_t);
    if (!enabled || !required || count < 32 || start >= maxLinks ||
        count > maxLinks - start) return {};
    // Rows eligible for grouping start at least 32 entries apart.
    const size_t key = start / 32;
    if (key >= slots.size()) slots.resize(key + 1, -1);
    int& slot = slots[key];
    if (slot == -2) return {};
    if (slot < 0) {
      slot = -2;
      uint32_t common = ~uint32_t(0);
      for (size_t i = 0; i < count; ++i) {
        const DominanceItem item = make(i);
        if (!item.bits || item.type != type || item.magnitude != anchor)
          return {};
        common &= ~uint32_t(item.bits >> 32);
      }
      Group group;
      group.common = common;
      group.start = links.size();
      assert(count <= maxLinks - group.start);
      for (auto& first : group.first) first = uint32_t(count);
      links.resize(group.start + count);
      // Prepend from the end, preserving the original scan order.
      for (size_t i = count; i-- > 0;) {
        const uint32_t bit = ~uint32_t(make(i).bits >> 32) & ~common;
        if (!bit) continue;
        if (bit & (bit - 1)) {
          links.resize(group.start);
          return {};
        }
        uint32_t& first = group.first[bucket(bit)];
        links[group.start + i] = first;
        first = uint32_t(i);
      }
      slot = int(groups.size());
      groups.push_back(group);
    }

    const Group& group = groups[slot];
    const uint32_t bit = required & ~group.common;
    if (!bit || (bit & (bit - 1))) return {};
    DominanceCursor cursor;
    cursor.list = links.data() + group.start;
    cursor.head = group.first[bucket(bit)];
    return cursor;
  }
};


// While checking dominance, findNonzero may rotate a row tree, but its
// in-order positions are unchanged. Store the positions first. On repeated scans also keep
// oriented filters. Discard both before any fixing or bound change.
template <typename Index>
class IndexedDominanceRows : public Index {
  struct Entry {
    HighsInt start = -1;
    HighsInt size = 0;
    int filter = -1;
  };
  std::vector<Entry> entries;
  std::vector<HighsInt> touched;
  std::vector<HighsInt> positions;

 public:
  std::vector<DominanceItem> filters;

  template <typename Make>
  int prepare(HighsInt row, size_t count, Make make) {
    // Only on a hit in the position cache. Bound auxiliary storage even
    // when a model contains many different long rows.
    auto& entry = entries[row];
    if (entry.filter >= 0) return entry.filter;
    if (count < 32 || count > kDominanceFilterCapacity - filters.size()) return -1;
    entry.filter = static_cast<int>(filters.size());
    for (size_t i = 0; i < count; ++i) filters.push_back(make(i));
    return entry.filter;
  }

  explicit IndexedDominanceRows(HighsInt numRows) : entries(numRows) {}

  bool load(HighsInt row, HighsInt size, std::vector<HighsInt>& dest) {
    const HighsInt pos = entries[row].start;
    if (pos < 0) return false;
    if (entries[row].size != size) {
      invalidate();
      return false;
    }
    const auto first = positions.begin() + pos;
    dest.assign(first, first + size);
    return true;
  }

  void remember(HighsInt row, const std::vector<HighsInt>& src) {
    // A one-off visit should not duplicate the row. Record the snapshot
    // only when the second visit confirms reuse in the same matrix.
    if (entries[row].start == -1) {
      entries[row].start = -2;
      touched.push_back(row);
      return;
    }
    entries[row].start = static_cast<HighsInt>(positions.size());
    entries[row].size = static_cast<HighsInt>(src.size());
    positions.insert(positions.end(), src.begin(), src.end());
  }

  const HighsInt* borrow(HighsInt row, HighsInt size) const {
    const auto& item = entries[row];
    if (!Index::valid() || item.start < 0 || item.size != size || size < 32)
      return nullptr;
    return positions.data() + item.start;
  }

  HighsInt start(HighsInt row) const { return entries[row].start; }

  void invalidate() {
    // A fixing or bound change ends index use for this entire pass.
    Index::disable(positions);
    for (HighsInt row : touched) {
      entries[row].start = -1;
      entries[row].filter = -1;
    }
    filters.clear();
    touched.clear();
    positions.clear();
  }
};

HPresolve::Result HPresolve::presolve(HighsPostsolveStack& postsolve_stack) {
  auto largeDominance = [this](HighsPostsolveStack& postsolve_stack) -> Result {
  constexpr bool indexed = true;
  // See section 6.4 "Dominated columns", Achterberg et al., Presolve Reductions
  // in Mixed Integer Programming, INFORMS Journal on Computing 32(2):473-506.
  // See also Gamrath, G., Koch, T., Martin, A. et al., Progress in presolving
  // for mixed integer programming, Math. Prog. Comp. 7, 367–398 (2015).

  // non-zero signatures for comparing columns
  std::vector<std::pair<uint32_t, uint32_t>> signatures(model->num_col_);

  // count overall number of domination checks and number of checks performed
  // for predictive bound analysis
  size_t numDomChecks = 0;
  size_t numDomChecksPredBndAnalysis = 0;

  auto isBinary = [&](HighsInt i) {
    return model->integrality_[i] == HighsVarType::kInteger &&
           model->col_lower_[i] == 0.0 && model->col_upper_[i] == 1.0;
  };

  auto addSignature = [&](HighsInt row, HighsInt col, uint32_t rowLowerFinite,
                          uint32_t rowUpperFinite) {
    HighsInt rowHashedPos = (HighsHashHelpers::hash(row) >> 59);
    assert(rowHashedPos < 32);
    signatures[col].first |= rowLowerFinite << rowHashedPos;
    signatures[col].second |= rowUpperFinite << rowHashedPos;
  };

  auto checkDominationNonZero = [&](HighsInt row, double aj, double ak) {
    if (isRanged(row)) {
      // the row is an equality or ranged row, therefore the coefficients must
      // be parallel, otherwise one of the inequalities given by the row rules
      // out domination
      if (std::abs(aj - ak) > options->small_matrix_value) return false;
      return true;
    }

    // normalize row to a <= constraint
    if (model->row_upper_[row] == kHighsInf) {
      aj = -aj;
      ak = -ak;
    }

    // the coefficient of the dominating column needs to be smaller than or
    // equal to the coefficient of the dominated column
    if (aj > ak + options->small_matrix_value) return false;
    return true;
  };

  auto checkDomination = [&](HighsInt scalj, HighsInt j, HighsInt scalk,
                             HighsInt k) {
    // increment counter
    numDomChecks++;

    // rule out domination from integers to continuous variables
    if (model->integrality_[j] == HighsVarType::kInteger &&
        model->integrality_[k] == HighsVarType::kContinuous)
      return false;

    // checkRow screened this pair before entering checkCols.
    assert(!DominanceScreen(signatures[j], scalj).reject(signatures[k], scalk));

    // the dominating columns cost must be smaller or equal to the dominated
    // columns cost
    if (scalj * model->col_cost_[j] >
        scalk * model->col_cost_[k] + options->small_matrix_value)
      return false;

    // finally check the column vectors
    for (const HighsSliceNonzero& nonz : getColumnVector(j)) {
      HighsInt row = nonz.index();
      HighsInt akPos = findNonzero(row, k);
      if (!checkDominationNonZero(row, scalj * nonz.value(),
                                  scalk * (akPos == -1 ? 0.0 : Avalue[akPos])))
        return false;
    }

    // check row only occurring in the column vector of k
    for (const HighsSliceNonzero& nonz : getColumnVector(k)) {
      HighsInt row = nonz.index();
      HighsInt ajPos = findNonzero(row, j);
      // only rows in which aj does not occur are left to check
      if (ajPos != -1) continue;
      if (!checkDominationNonZero(row, 0.0, scalk * nonz.value())) return false;
    }

    return true;
  };

  for (size_t i = 0; i != Avalue.size(); ++i) {
    if (Avalue[i] == 0) continue;

    HighsInt row = Arow[i];
    HighsInt col = Acol[i];
    bool rowLowerFinite = model->row_lower_[row] != -kHighsInf;
    bool rowUpperFinite = model->row_upper_[row] != kHighsInf;

    if (Avalue[i] > 0)
      addSignature(row, col, rowLowerFinite, rowUpperFinite);
    else
      addSignature(row, col, rowUpperFinite, rowLowerFinite);
  }

  // count number of fixed columns and modified bounds
  HighsInt numCols = 0;
  HighsInt numFixedCols = 0;
  HighsInt numFixedColsPredBndAnalysis = 0;
  HighsInt numModifiedBndsPredBndAnalysis = 0;

  // parameters for predictive bound analysis
  const size_t maxAverageNumDomChecksPredBndAnalysis = 10000;
  const double minAverageNumRedsPredBndAnalysis = 1e-2;

  // perform predictive bound analysis?
  bool allowPredBndAnalysis = true;
  using Index = typename std::conditional<indexed, DominanceIndex,
                                           NoDominanceIndex>::type;
  IndexedDominanceRows<Index> snapshots(model->num_row_);

  // A fixing can remove another row via removeDoubletonEquations.
  // removeRow reuses rowpositions, so do not iterate over that buffer.
  std::vector<HighsInt> scanPositions;
  for (HighsInt j = 0; j < model->num_col_; ++j) {
    // skip deleted columns
    if (colDeleted[j]) continue;

    // increment counter for number of columns
    numCols++;

    // initialise
    HighsInt bestRowPlus = -1;
    HighsInt bestRowPlusLen = kHighsIInf;
    double ajBestRowPlus = 0.0;
    HighsInt bestRowMinus = -1;
    HighsInt bestRowMinusLen = kHighsIInf;
    double ajBestRowMinus = 0.0;

    for (const HighsSliceNonzero& nonz : getColumnVector(j)) {
      HighsInt row = nonz.index();
      HighsInt scale = model->row_upper_[row] != kHighsInf ? 1 : -1;

      double val = scale * nonz.value();
      if (val > 0.0 && rowsize[row] < bestRowPlusLen) {
        bestRowPlus = row;
        bestRowPlusLen = rowsize[row];
        ajBestRowPlus = nonz.value();
      }

      if (val < 0.0 && rowsize[row] < bestRowMinusLen) {
        bestRowMinus = row;
        bestRowMinusLen = rowsize[row];
        ajBestRowMinus = nonz.value();
      }
    }

    // lambda for fixing variables
    auto fixCol = [&](HighsInt col, HighsInt direction) {
      // A fixing and its singleton/doubleton cascades can delete or
      // replace positions in any row. Also discard the oriented filters.
      snapshots.invalidate();
      numFixedCols++;
      if (direction > 0) {
        HPRESOLVE_CHECKED_CALL(fixColToUpper(postsolve_stack, col));
      } else {
        HPRESOLVE_CHECKED_CALL(fixColToLower(postsolve_stack, col));
      }
      // remove row singletons and doubleton equations
      HPRESOLVE_CHECKED_CALL(removeRowSingletons(postsolve_stack));
      HPRESOLVE_CHECKED_CALL(removeDoubletonEquations(postsolve_stack));
      return Result::kOk;
    };

    // lambda for tightening bounds
    auto tightenBounds = [&](HighsInt col, double colBound, bool colIsAtUpper,
                             HighsInt otherCol, double otherColBound,
                             HighsInt otherColCoeffPattern) {
      // bound should be finite
      assert(std::abs(otherColBound) != kHighsInf);
      // return if variable is already fixed
      if (model->col_lower_[col] == model->col_upper_[col]) return Result::kOk;
      // initialise bounds
      double lowerBound = -kHighsInf;
      double upperBound = kHighsInf;
      // predictive bound analysis, see Theorem 3 from Gamrath et al.'s paper
      if (colIsAtUpper) {
        // (i) x_j <= MINL^k_j(otherColBound)
        upperBound = computeImpliedUpperBound(col, otherCol, otherColBound,
                                              otherColCoeffPattern);
        // (iii) x_j >= min{colBound, MAXL^k_j(otherColBound)}
        lowerBound = std::min(
            colBound, computeImpliedLowerBound(col, otherCol, otherColBound,
                                               otherColCoeffPattern));
        if (model->col_cost_[col] <= 0) {
          // (v) if c_j <= 0, then x_j >= min{colBound,
          //                                  MINU^k_j(otherColBound)}
          double worstCaseUpper = computeWorstCaseUpperBound(
              col, otherCol, otherColBound, otherColCoeffPattern);
          if (model->integrality_[col] != HighsVarType::kContinuous)
            worstCaseUpper = std::floor(worstCaseUpper + primal_feastol);
          lowerBound = std::max(lowerBound, std::min(colBound, worstCaseUpper));
        }
      } else {
        // (ii) x_k >= MAXL^j_k(otherColBound)
        lowerBound = computeImpliedLowerBound(col, otherCol, otherColBound,
                                              otherColCoeffPattern);
        // (iv) x_k <= max{colBound, MINL^j_k(otherColBound)}
        upperBound = std::max(
            colBound, computeImpliedUpperBound(col, otherCol, otherColBound,
                                               otherColCoeffPattern));
        if (model->col_cost_[col] >= 0) {
          // (vi) if c_k >= 0, then x_k <= max{colBound,
          //                                   MAXU^j_k(otherColBound)}
          double worstCaseLower = computeWorstCaseLowerBound(
              col, otherCol, otherColBound, otherColCoeffPattern);
          if (model->integrality_[col] != HighsVarType::kContinuous)
            worstCaseLower = std::ceil(worstCaseLower - primal_feastol);
          upperBound = std::min(upperBound, std::max(colBound, worstCaseLower));
        }
      }
      // update bounds
      if (lowerBound > model->col_lower_[col] + primal_feastol) {
        if (model->integrality_[col] != HighsVarType::kContinuous)
          lowerBound = std::ceil(lowerBound - primal_feastol);
        if (lowerBound == model->col_upper_[col]) {
          numFixedColsPredBndAnalysis++;
          HPRESOLVE_CHECKED_CALL(fixCol(col, HighsInt{1}));
        } else if (model->integrality_[col] != HighsVarType::kContinuous) {
          numModifiedBndsPredBndAnalysis++;
          snapshots.invalidate();
          HPRESOLVE_CHECKED_CALL(changeColLower(col, lowerBound));
        }
      }
      if (upperBound < model->col_upper_[col] - primal_feastol) {
        if (model->integrality_[col] != HighsVarType::kContinuous)
          upperBound = std::floor(upperBound + primal_feastol);
        if (upperBound == model->col_lower_[col]) {
          numFixedColsPredBndAnalysis++;
          HPRESOLVE_CHECKED_CALL(fixCol(col, HighsInt{-1}));
        } else if (model->integrality_[col] != HighsVarType::kContinuous) {
          numModifiedBndsPredBndAnalysis++;
          snapshots.invalidate();
          HPRESOLVE_CHECKED_CALL(changeColUpper(col, upperBound));
        }
      }
      return Result::kOk;
    };

    // lambda for checking whether two variables have the same type
    auto varsHaveSameType = [&](HighsInt col1, HighsInt col2) {
      return ((model->integrality_[col1] != HighsVarType::kContinuous &&
               model->integrality_[col2] != HighsVarType::kContinuous) ||
              (model->integrality_[col1] != HighsVarType::kInteger &&
               model->integrality_[col2] != HighsVarType::kInteger));
    };

    // lambda for (1) checking whether one of the two columns is dominated by
    // the other one and (2) fixing variables or strengthening bounds
    auto checkCols = [&](HighsInt row, HighsInt col, HighsInt k,
                         HighsInt direction, HighsInt multiplier,
                         bool boundImplied, bool hasCliques, bool sameVarType) {
      // compute direction for dominated variable
      // (1: lower bound; -1: upper bound)
      HighsInt direction_k = multiplier * direction;
      // get bounds
      double dominatingBound =
          direction > 0 ? model->col_upper_[col] : model->col_lower_[col];
      double dominatedBound =
          direction_k > 0 ? model->col_lower_[k] : model->col_upper_[k];
      // check if bounds are finite
      bool isDominatingBoundFinite = direction * dominatingBound != kHighsInf;
      bool isDominatedBoundFinite = direction_k * dominatedBound != -kHighsInf;
      // check whether variable 'k' can potentially be fixed. check if there are
      // cliques in advance instead of directly searching for a common clique.
      bool tryToFix = isDominatedBoundFinite && (boundImplied || hasCliques);
      // check whether predictive bound analysis can be performed. both
      // variables need to have the same type.
      bool tryToStrengthenBounds =
          (isDominatingBoundFinite || isDominatedBoundFinite) && sameVarType;
      if (tryToFix || tryToStrengthenBounds) {
        // increment counter for number of domination checks due to predictive
        // bound analysis
        if (!tryToFix) numDomChecksPredBndAnalysis++;
        // check for domination
        if (checkDomination(direction, col, direction_k, k)) {
          // Re-check the implied bound condition since earlier fixings in
          // this dominatedColumns call may have changed the model state
          bool currentBoundImplied =
              direction > 0 ? isUpperImplied(col) : isLowerImplied(col);
          if (tryToFix &&
              (currentBoundImplied ||
               mipsolver->mipdata_->cliquetable.haveCommonClique(
                   HighsCliqueTable::CliqueVar(col, direction > 0 ? 1 : 0),
                   HighsCliqueTable::CliqueVar(k, direction_k > 0 ? 1 : 0)))) {
            // direction =  1, multiplier =  1:
            // case (i)   ub(x_j) =  inf,  x_j >  x_k: set x_k = lb(x_k)
            // direction =  1, multiplier = -1:
            // case (ii)  ub(x_j) =  inf,  x_j > -x_k: set x_k = ub(x_k)
            // direction = -1, multiplier =  1:
            // case (iii) lb(x_j) = -inf, -x_j > -x_k: set x_k = ub(x_k)
            // direction = -1, multiplier = -1:
            // case (iv)  lb(x_j) = -inf, -x_j >  x_k: set x_k = lb(x_k)
            HPRESOLVE_CHECKED_CALL(fixCol(k, -direction_k));
          } else if (tryToStrengthenBounds) {
            // tighten bounds via predictive bound analysis, see Theorem 3
            // from Gamrath et al.'s paper
            if (isDominatedBoundFinite)
              HPRESOLVE_CHECKED_CALL(
                  tightenBounds(col, dominatingBound, direction > 0, k,
                                dominatedBound, direction * direction_k));
            if (!colDeleted[col] && isDominatingBoundFinite)
              HPRESOLVE_CHECKED_CALL(
                  tightenBounds(k, dominatedBound, direction_k < 0, col,
                                dominatingBound, direction * direction_k));
          }
        }
      }
      return Result::kOk;
    };

    // lambda for finding a domination relationship in the given row
    auto checkRow = [&](HighsInt row, HighsInt col, HighsInt direction,
                        double bestVal, bool boundImplied, bool hasCliques) {
      const HighsInt* borrowed =
          indexed ? snapshots.borrow(row, rowsize[row]) : nullptr;
      const bool reused = borrowed || snapshots.load(row, rowsize[row], scanPositions);
      if (!reused) {
        getRowPositions(row, scanPositions);
        snapshots.remember(row, scanPositions);
      }
      bool onlyPredBndAnalysis = !boundImplied && !hasCliques;
      const DominanceScreen screen(signatures[col], direction);
      // A rejected pair must leave the same two counters as checkCols.
      // Nothing here searches or rotates a sparse row tree.
      auto reject = [&](HighsInt k, HighsInt directionK, bool sameType) {
        if (!screen.reject(signatures[k], directionK)) return false;
        const bool finiteK = directionK > 0 ? model->col_lower_[k] != -kHighsInf
                                           : model->col_upper_[k] != kHighsInf;
        const bool finiteJ = direction > 0 ? model->col_upper_[col] != kHighsInf
                                           : model->col_lower_[col] != -kHighsInf;
        DominanceScreen::account(!onlyPredBndAnalysis, sameType, finiteJ,
                                 finiteK, numDomChecks,
                                 numDomChecksPredBndAnalysis);
        return true;
      };
      const bool negate = model->row_upper_[row] == kHighsInf;
      const double anchor = (negate ? -direction : direction) * bestVal;
      const double tol = options->small_matrix_value;
      const bool ranged = isRanged(row);
      const auto jtype = model->integrality_[col];
      const uint64_t mask = DominanceItem::pack(screen.missing, screen.forbidden);
      int filter = -1;
      const size_t count = borrowed ? size_t(rowsize[row]) : scanPositions.size();
      const HighsInt* scan = borrowed ? borrowed : scanPositions.data();
      DominanceCursor cursor;
      if (reused && anchor > tol && std::isfinite(anchor)) {
        auto make = [&](size_t i) {
          const HighsInt pos = scan[i];
          const HighsInt k = Acol[pos];
          return DominanceItem::make(k, model->integrality_[k], Avalue[pos],
                                     negate, colDeleted[k], model->col_lower_[k],
                                     model->col_upper_[k], signatures[k]);
        };
        if (indexed && borrowed)
          cursor = snapshots.select(snapshots.start(row), count, make,
                                    screen.forbidden, jtype, anchor);
        if (!cursor.list) filter = snapshots.prepare(row, count, make);
      }
      for (size_t at = 0; at < count; ++at) {
        // The anchor is always in the selected group. Excluded positions
        // cannot include the column itself. Resume in the same snapshot
        // immediately after the first detailed check that changes a bound.
        if (indexed && cursor.list && snapshots.valid()) {
          const size_t next = cursor.next(at, count);
          const size_t omitted = next - at;
          numDomChecks += omitted;
          if (onlyPredBndAnalysis) numDomChecksPredBndAnalysis += omitted;
          if (next == count) break;
          at = next;
        }
        const HighsInt pos = scan[at];
        // A previous detailed check might have changed the model. No
        // filters can be rebuilt until the next call to checkRow.
        if (filter >= 0 && !snapshots.filters.empty() &&
            snapshots.filters[filter++].skip(mask, col, jtype, ranged, anchor,
                                             tol, onlyPredBndAnalysis,
                                             numDomChecks,
                                             numDomChecksPredBndAnalysis))
          continue;
        // get column index
        // A fixing may have removed the entry or reused its slot.
        if (Arow[pos] != row || Avalue[pos] == 0) continue;
        HighsInt k = Acol[pos];

        // skip column 'col' and deleted columns
        if (k == col || colDeleted[k]) continue;

        // get coefficient
        double ak = Avalue[pos];

        // check if variables have the same type
        bool sameVarType = varsHaveSameType(col, k);

        // skip checks if nothing to do
        if (onlyPredBndAnalysis && !sameVarType) continue;

        // try to fix variables or strengthen bounds
        // check already known non-zeros in respective columns in advance to
        // avoid (potentially slow) element-wise comparison if possible.
        if (checkDominationNonZero(row, direction * bestVal, direction * ak) &&
            !reject(k, direction, sameVarType)) {
          HPRESOLVE_CHECKED_CALL(checkCols(row, col, k, direction, HighsInt{1},
                                           boundImplied, hasCliques,
                                           sameVarType));
          if (colDeleted[col] || rowDeleted[row]) break;
        }

        if (!colDeleted[k] &&
            checkDominationNonZero(row, direction * bestVal, -direction * ak) &&
            !reject(k, -direction, sameVarType)) {
          HPRESOLVE_CHECKED_CALL(checkCols(row, col, k, direction, HighsInt{-1},
                                           boundImplied, hasCliques,
                                           sameVarType));
          if (colDeleted[col] || rowDeleted[row]) break;
        }
      }
      return Result::kOk;
    };

    // check if bounds are implied or there are cliques
    bool lowerImplied = isLowerImplied(j);
    bool upperImplied = isUpperImplied(j);
    bool hasNegCliques =
        isBinary(j) && mipsolver->mipdata_->cliquetable.numCliques(j, 0) > 0;
    bool hasPosCliques =
        isBinary(j) && mipsolver->mipdata_->cliquetable.numCliques(j, 1) > 0;

    // use row 'bestRowMinus'
    if (bestRowMinus != -1 &&
        (allowPredBndAnalysis || lowerImplied || hasNegCliques))
      HPRESOLVE_CHECKED_CALL(checkRow(bestRowMinus, j, HighsInt{-1},
                                      ajBestRowMinus, lowerImplied,
                                      hasNegCliques));

    // use row 'bestRowPlus'
    if (!colDeleted[j] && bestRowPlus != -1 &&
        (allowPredBndAnalysis || upperImplied || hasPosCliques))
      HPRESOLVE_CHECKED_CALL(checkRow(bestRowPlus, j, HighsInt{1},
                                      ajBestRowPlus, upperImplied,
                                      hasPosCliques));

    // do not use predictive bound analysis if it requires many domination
    // checks and only yields few fixings or improved bounds on average
    size_t averageNumDomChecksPredBndAnalysis =
        numDomChecksPredBndAnalysis / static_cast<size_t>(numCols);
    double averageNumRedsPredBndAnalysis =
        (numFixedColsPredBndAnalysis + numModifiedBndsPredBndAnalysis) /
        static_cast<double>(numCols);
    allowPredBndAnalysis =
        allowPredBndAnalysis &&
        (numDomChecksPredBndAnalysis <=
             30 * maxAverageNumDomChecksPredBndAnalysis ||
         (averageNumDomChecksPredBndAnalysis <=
              maxAverageNumDomChecksPredBndAnalysis &&
          averageNumRedsPredBndAnalysis >= minAverageNumRedsPredBndAnalysis));
  }

  if (numFixedCols > 0 || numModifiedBndsPredBndAnalysis > 0)
    highsLogDev(options->log_options, HighsLogType::kInfo,
                "Fixed %d dominated columns and strengthened %d bounds\n",
                static_cast<int>(numFixedCols),
                static_cast<int>(numModifiedBndsPredBndAnalysis));

  return Result::kOk;
};
  auto runDominance = [&]() -> Result {
    if (useDominanceIndex(model->num_col_ - numDeletedCols))
      return largeDominance(postsolve_stack);
    return dominatedColumns(postsolve_stack);
  };

  // for the inner most loop we take the order roughly from the old presolve
  // but we nest the rounds with a new outer loop which layers the newer
  // presolvers
  //    fast presolve loop
  //        - empty, forcing and dominated rows and row singletons immediately
  //        after each forcing row
  //        - doubleton equations and row singletons immediately after each
  //        successful substitution
  //        - col singletons (can this introduce row singletons? If yes then
  //        immediately remove)
  //        - empty, dominated and weakly dominated columns
  //        - row singletons
  //        - if( !has enough changes ) stop
  // main loop
  //    - fast presolve loop
  //    - parallel rows and columns
  //    - if (changes found) fast presolve loop
  //    - aggregator // add limit that catches many substitutions but stops when
  //    many failures, do not run exhaustively as now
  //    - if (changes found) start main loop from beginning
  //    - primal and dual matrix sparsification
  //    - if (changes found) fast presolve loop
  //    - stop
  //

  auto presolveReturn = [&]() {
    if (mipsolver != nullptr) HPRESOLVE_CHECKED_CALL(scaleMIP(postsolve_stack));

    // analysePresolveRuleLog() should return true - no errors
    assert(analysis_.analysePresolveRuleLog());
    // Possibly report presolve log
    analysis_.analysePresolveRuleLog(true);
    return Result::kOk;
  };

  // convert model to minimization problem
  if (model->sense_ == ObjSense::kMaximize) {
    for (HighsInt i = 0; i != model->num_col_; ++i)
      model->col_cost_[i] = -model->col_cost_[i];

    model->offset_ = -model->offset_;
    assert(std::isfinite(model->offset_));
    model->sense_ = ObjSense::kMinimize;
  }

  const bool silent = silentLog();
  if (options->presolve != kHighsOffString) {
    if (!silent)
      highsLogUser(options->log_options, HighsLogType::kInfo,
                   "Presolving model\n");
  }
  // Set up the logic to allow presolve rules, and logging for their
  // effectiveness
  analysis_.setup(this->model, this->options, this->numDeletedRows,
                  this->numDeletedCols, silent);

  if (options->presolve != kHighsOffString) {
    if (mipsolver) mipsolver->mipdata_->cliquetable.setPresolveFlag(true);

    auto report = [&]() {
      if (!silent) {
        HighsInt numCol = model->num_col_ - numDeletedCols;
        HighsInt numRow = model->num_row_ - numDeletedRows;
        HighsInt numNonz =
            static_cast<HighsInt>(Avalue.size() - freeslots.size());
        // Only read the run time if it's to be printed
        const double run_time = options->output_flag ? this->timer->read() : 0;
        std::string time_str = highsTimeSecondToString(run_time);
        if (options->timeless_log) time_str = "";
        highsLogUser(options->log_options, HighsLogType::kInfo,
                     "%" HIGHSINT_FORMAT " rows, %" HIGHSINT_FORMAT
                     " cols, %" HIGHSINT_FORMAT " nonzeros %s\n",
                     numRow, numCol, numNonz, time_str.c_str());
      }
    };

    // Need to check for time-out in checkLimits, so make sure that
    // the timer is well defined, and that its total time clock is
    // running
    assert(this->timer);
    assert(this->timer->running());

    if (options->presolve_rule_test) {
      HPRESOLVE_CHECKED_CALL(presolveRuleTest(postsolve_stack));
      return presolveReturn();
    }
    HPRESOLVE_CHECKED_CALL(initialRowAndColPresolve(postsolve_stack));

    HighsInt numParallelRowColCalls = 0;
    // ReductionType::kEqualityRowAddition(s) has no basis postsolve,
    // so can only be used when basis postsolve is not required - when
    // the problem is a MIP, IPM is run without crossover, or when
    // PDLP is used. However, if the LP is reduced to empty, the basis
    // must not be formed in the case of IPM without crossover or PDLP
    //
    // HighsOptions::lp_presolve_requires_basis_postsolve is true by
    // default, and only switched to false if the solver is IPM
    // without crossover or PDLP
#if ENABLE_SPARSIFY_FOR_LP
    bool trySparsify = true;  // mipsolver != nullptr;
#else
    bool trySparsify =
        mipsolver != nullptr || !options->lp_presolve_requires_basis_postsolve;
#endif
    bool tryProbing = mipsolver != nullptr;
    HighsInt numCliquesBeforeProbing = -1;
    bool domcolAfterProbingCalled = false;
    bool dependentEquationsCalled = mipsolver != nullptr;
    HighsInt lastPrintSize = kHighsIInf;

    // Start of main presolve loop
    //
    while (true) {
      HighsInt currSize =
          model->num_col_ - numDeletedCols + model->num_row_ - numDeletedRows;
      if (currSize < 0.85 * lastPrintSize) {
        lastPrintSize = currSize;
        report();
      }

      HPRESOLVE_CHECKED_CALL(fastPresolveLoop(postsolve_stack));

      storeCurrentProblemSize();

      // when presolving after a restart the clique table and implication
      // structure may contain substitutions which we apply directly before
      // running the aggregator as they might lose validity otherwise
      if (mipsolver != nullptr) {
        HighsInt numDelCol = 0;
        HPRESOLVE_CHECKED_CALL(
            applyConflictGraphSubstitutions(postsolve_stack, numDelCol));
      }

      if (analysis_.allow_rule_[kPresolveRuleAggregator])
        HPRESOLVE_CHECKED_CALL(aggregator(postsolve_stack));

      if (problemSizeReduction() > 0.05) continue;

      if (trySparsify && analysis_.allow_rule_[kPresolveRuleSparsify]) {
        HighsInt numNz = numNonzeros();
        HPRESOLVE_CHECKED_CALL(sparsify(postsolve_stack));
        double nzReduction =
            100.0 * (1.0 - (numNonzeros() / static_cast<double>(numNz)));

        if (nzReduction > 0) {
          highsLogDev(options->log_options, HighsLogType::kInfo,
                      "Sparsify removed %.1f%% of nonzeros\n", nzReduction);

          // #1710 exposes that this should not be
          //
          // fastPresolveLoop(postsolve_stack);
          //
          // but
          HPRESOLVE_CHECKED_CALL(fastPresolveLoop(postsolve_stack));
        }
        trySparsify = false;
      }

      if (analysis_.allow_rule_[kPresolveRuleParallelRowsAndCols] &&
          numParallelRowColCalls < 5) {
        if (shrinkProblemEnabled && (numDeletedCols >= model->num_col_ / 2 ||
                                     numDeletedRows >= model->num_row_ / 2)) {
          shrinkProblem(postsolve_stack);

          toCSC(model->a_matrix_.value_, model->a_matrix_.index_,
                model->a_matrix_.start_);
          okFromCSC(model->a_matrix_.value_, model->a_matrix_.index_,
                    model->a_matrix_.start_);
        }
        storeCurrentProblemSize();
        HPRESOLVE_CHECKED_CALL(detectParallelRowsAndCols(postsolve_stack));
        ++numParallelRowColCalls;
        if (problemSizeReduction() > 0.05) continue;
      }

      HPRESOLVE_CHECKED_CALL(fastPresolveLoop(postsolve_stack));

      if (mipsolver != nullptr) {
        HighsInt num_strengthened = -1;
        HPRESOLVE_CHECKED_CALL(
            strengthenInequalities(postsolve_stack, num_strengthened));
        assert(num_strengthened >= 0);
        if (num_strengthened > 0)
          highsLogDev(options->log_options, HighsLogType::kInfo,
                      "Strengthened %" HIGHSINT_FORMAT " coefficients\n",
                      num_strengthened);
      }

      HPRESOLVE_CHECKED_CALL(fastPresolveLoop(postsolve_stack));

      if (mipsolver != nullptr && numCliquesBeforeProbing == -1) {
        numCliquesBeforeProbing = mipsolver->mipdata_->cliquetable.numCliques();
        storeCurrentProblemSize();
        HPRESOLVE_CHECKED_CALL(runDominance());
        if (problemSizeReduction() > 0.0)
          HPRESOLVE_CHECKED_CALL(fastPresolveLoop(postsolve_stack));
        if (problemSizeReduction() > 0.05) continue;
      }

      // enumerate solutions
      if (mipsolver != nullptr &&
          analysis_.allow_rule_[kPresolveRuleEnumeration]) {
        storeCurrentProblemSize();
        HPRESOLVE_CHECKED_CALL(enumerateSolutions(postsolve_stack));
        if (problemSizeReduction() > 0.05) continue;
      }

      if (tryProbing && analysis_.allow_rule_[kPresolveRuleProbing]) {
        HPRESOLVE_CHECKED_CALL(detectImpliedIntegers());
        storeCurrentProblemSize();
        HPRESOLVE_CHECKED_CALL(runProbing(postsolve_stack));
        tryProbing = probingContingent > numProbed &&
                     (problemSizeReduction() > 1.0 || probingEarlyAbort);
        trySparsify = true;
        if (problemSizeReduction() > 0.05 || tryProbing) continue;
        HPRESOLVE_CHECKED_CALL(fastPresolveLoop(postsolve_stack));
      }

      if (!dependentEquationsCalled) {
        if (shrinkProblemEnabled && (numDeletedCols >= model->num_col_ / 2 ||
                                     numDeletedRows >= model->num_row_ / 2)) {
          shrinkProblem(postsolve_stack);

          toCSC(model->a_matrix_.value_, model->a_matrix_.index_,
                model->a_matrix_.start_);
          okFromCSC(model->a_matrix_.value_, model->a_matrix_.index_,
                    model->a_matrix_.start_);
        }
        storeCurrentProblemSize();
        if (analysis_.allow_rule_[kPresolveRuleDependentEquations]) {
          HPRESOLVE_CHECKED_CALL(removeDependentEquations(postsolve_stack));
          dependentEquationsCalled = true;
        }
        if (analysis_.allow_rule_[kPresolveRuleDependentFreeCols])
          HPRESOLVE_CHECKED_CALL(removeDependentFreeCols(postsolve_stack));
        if (problemSizeReduction() > 0.05) continue;
      }

      if (mipsolver != nullptr &&
          mipsolver->mipdata_->cliquetable.numCliques() >
              numCliquesBeforeProbing &&
          !domcolAfterProbingCalled) {
        domcolAfterProbingCalled = true;
        storeCurrentProblemSize();
        HPRESOLVE_CHECKED_CALL(runDominance());
        if (problemSizeReduction() > 0.0)
          HPRESOLVE_CHECKED_CALL(fastPresolveLoop(postsolve_stack));
        if (problemSizeReduction() > 0.05) continue;
      }

      break;
    }

    // Now consider removing slacks
    if (options->presolve_remove_slacks)
      HPRESOLVE_CHECKED_CALL(removeSlacks(postsolve_stack));

    report();
  } else {
    highsLogUser(options->log_options, HighsLogType::kInfo,
                 "\nPresolve is switched off\n");
  }

  return presolveReturn();
}

}  // namespace presolve
