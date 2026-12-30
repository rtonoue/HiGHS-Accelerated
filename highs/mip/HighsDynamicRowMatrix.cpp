#include "HighsSoftMemory.h"
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
#include <algorithm>
#include <cassert>
#include <cstddef>
#include <numeric>

#include "mip/HighsDynamicRowMatrix.h"

HighsDynamicRowMatrix::HighsDynamicRowMatrix(HighsInt ncols) {
  AheadPos_.resize(ncols, -1);
  AheadNeg_.resize(ncols, -1);
}
/// adds a row to the matrix with the given values and returns its index
HighsInt HighsDynamicRowMatrix::addRow(HighsInt* Rindex, double* Rvalue,
                                       HighsInt Rlen, bool linkCols) {
  // Keep row storage contiguous. Column links are needed only as far as
  // the last linked entry, even if a longer unlinked row was added first.
  auto it = freespaces_.empty()
                ? freespaces_.end()
                : freespaces_.lower_bound(std::make_pair(Rlen, HighsInt{-1}));
  const bool append = it == freespaces_.end();
  const HighsInt start = append ? HighsInt(ARindex_.size()) : it->second;
  const HighsInt end = start + Rlen;
  const HighsInt oldLinkEnd = HighsInt(ARrowindex_.size());
  const bool growLinks = linkCols && Rlen && end > oldLinkEnd;

  // Even reusing a hole can now require growing the links. Check before
  // touching any data, including the free-space and deleted-row lists.
  if (highs_memory::active() && (append || growLinks)) {
    highs_memory::Growth growth;
    if (append) {
      growth.append(ARindex_, Rlen);
      growth.append(ARvalue_, Rlen);
    }
    if (growLinks) {
      const size_t count = size_t(end) - ARrowindex_.size();
      growth.append(ARrowindex_, count);
      growth.append(AprevPos_, count);
      growth.append(AnextPos_, count);
      growth.append(AnextNeg_, count);
    }
    const auto additional = growth.peakIncrease();
    if (additional) {
      bool deny = false;
      if (highs_memory::active()->sample(true, additional, &deny) ==
              highs_memory::stop ||
          deny)
        return -1;
    }
  }

  const HighsInt rowindex =
      deletedrows_.empty() ? HighsInt(ARrange_.size()) : deletedrows_.back();
  if (append) {
    if (Rlen) {
      ARindex_.insert(ARindex_.end(), Rindex, Rindex + Rlen);
      ARvalue_.insert(ARvalue_.end(), Rvalue, Rvalue + Rlen);
    }
  } else {
    const HighsInt available = it->first;
    freespaces_.erase(it);
    if (available > Rlen) freespaces_.emplace(available - Rlen, end);
    if (Rlen) {
      std::copy_n(Rindex, Rlen, ARindex_.begin() + start);
      std::copy_n(Rvalue, Rlen, ARvalue_.begin() + start);
    }
  }

  if (growLinks) {
    ARrowindex_.resize(end, rowindex);
    // Each entry belongs to exactly one sign list. Share the predecessor
    // array across signs. The two forward arrays remain visible to the
    // existing inline column iterators. AprevNeg_ stays empty for ABI parity.
    AprevPos_.resize(end, -1);
    AnextPos_.resize(end, -1);
    AnextNeg_.resize(end, -1);
  }
  if (deletedrows_.empty()) {
    ARrange_.emplace_back(start, end);
    colsLinked.push_back(linkCols);
  } else {
    deletedrows_.pop_back();
    ARrange_[rowindex] = std::make_pair(start, end);
    colsLinked[rowindex] = linkCols;
  }
  if (!linkCols) return rowindex;

  // resize already initialized the new suffix. Reset just the reused part.
  if (start < oldLinkEnd) {
    const HighsInt stop = std::min(end, oldLinkEnd);
    std::fill(ARrowindex_.begin() + start, ARrowindex_.begin() + stop,
              rowindex);
    std::fill(AprevPos_.begin() + start, AprevPos_.begin() + stop, -1);
  }
  for (HighsInt i = start; i != end; ++i) {
    const HighsInt col = ARindex_[i];
    const bool positive = ARvalue_[i] > 0;
    HighsInt& head = positive ? AheadPos_[col] : AheadNeg_[col];
    HighsInt& next = positive ? AnextPos_[i] : AnextNeg_[i];
    next = head;
    if (head != -1) AprevPos_[head] = i;
    head = i;
  }
  return rowindex;
}

void HighsDynamicRowMatrix::unlinkColumns(HighsInt rowindex) {
  if (!colsLinked[rowindex]) return;

  colsLinked[rowindex] = false;
  HighsInt start = ARrange_[rowindex].first;
  HighsInt end = ARrange_[rowindex].second;
  for (HighsInt i = start; i != end; ++i) {
    HighsInt col = ARindex_[i];

    if (ARvalue_[i] > 0) {
      HighsInt prev = AprevPos_[i];
      HighsInt next = AnextPos_[i];

      if (next != -1) {
        assert(AprevPos_[next] == i);
        AprevPos_[next] = prev;
      }

      if (prev != -1) {
        assert(AnextPos_[prev] == i);
        AnextPos_[prev] = next;
      } else {
        assert(AheadPos_[col] == i);
        AheadPos_[col] = next;
      }
    } else {
      HighsInt prev = AprevPos_[i];
      HighsInt next = AnextNeg_[i];

      if (next != -1) {
        assert(AprevPos_[next] == i);
        AprevPos_[next] = prev;
      }

      if (prev != -1) {
        assert(AnextNeg_[prev] == i);
        AnextNeg_[prev] = next;
      } else {
        assert(AheadNeg_[col] == i);
        AheadNeg_[col] = next;
      }
    }
  }
}

/// removes the row with the given index from the matrix, afterwards the index
/// can be reused for new rows
void HighsDynamicRowMatrix::removeRow(HighsInt rowindex) {
  HighsInt start = ARrange_[rowindex].first;
  HighsInt end = ARrange_[rowindex].second;

  if (colsLinked[rowindex]) {
    for (HighsInt i = start; i != end; ++i) {
      HighsInt col = ARindex_[i];

      if (ARvalue_[i] > 0) {
        HighsInt prev = AprevPos_[i];
        HighsInt next = AnextPos_[i];

        if (next != -1) {
          assert(AprevPos_[next] == i);
          AprevPos_[next] = prev;
        }

        if (prev != -1) {
          assert(AnextPos_[prev] == i);
          AnextPos_[prev] = next;
        } else {
          assert(AheadPos_[col] == i);
          AheadPos_[col] = next;
        }
      } else {
        HighsInt prev = AprevPos_[i];
        HighsInt next = AnextNeg_[i];

        if (next != -1) {
          assert(AprevPos_[next] == i);
          AprevPos_[next] = prev;
        }

        if (prev != -1) {
          assert(AnextNeg_[prev] == i);
          AnextNeg_[prev] = next;
        } else {
          assert(AheadNeg_[col] == i);
          AheadNeg_[col] = next;
        }
      }
    }
  }

  // register the space of the deleted row and the index so that it can be
  // reused
  deletedrows_.push_back(rowindex);
  freespaces_.emplace(end - start, start);

  // set the range to -1,-1 to indicate a deleted row
  ARrange_[rowindex].first = -1;
  ARrange_[rowindex].second = -1;
}
