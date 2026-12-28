/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */

#include "mip/HighsLpAggregator.h"

#include "mip/HighsLpRelaxation.h"

HighsLpAggregator::HighsLpAggregator(const HighsLpRelaxation& lprelaxation)
    : lprelaxation(lprelaxation) {
  vectorsum.setDimension(lprelaxation.getLp().num_row_ +
                         lprelaxation.getLp().num_col_);
}

void HighsLpAggregator::addRow(HighsInt row, double weight) {
  HighsInt len;
  const double* vals;
  const HighsInt* inds;
  lprelaxation.getRow(row, len, inds, vals);

  for (HighsInt i = 0; i != len; ++i) vectorsum.add(inds[i], weight * vals[i]);

  vectorsum.add(lprelaxation.getLp().num_col_ + row, -weight);
}

void HighsLpAggregator::getCurrentAggregation(std::vector<HighsInt>& inds,
                                              std::vector<double>& vals,
                                              bool negate) {
  const double droptol =
      lprelaxation.getMipSolver().options_mip_->small_matrix_value;
  const HighsInt numCol = lprelaxation.numCols();
  // The reverse cleanup has already processed the tail. Whenever a
  // retained column moves into a hole, move its converted value as well.
  auto& columns = vectorsum.nonzeroinds;
  HighsInt end = static_cast<HighsInt>(columns.size());
  vals.resize(end);
  for (HighsInt i = end; i-- > 0;) {
    const HighsInt col = columns[i];
    const double value = vectorsum.getValue(col);
    if (col < numCol && std::fabs(value) <= droptol) {
      vectorsum.values[col] = 0.0;
      --end;
      if (i != end) {
        std::swap(columns[i], columns[end]);
        vals[i] = vals[end];
      }
    } else {
      vals[i] = negate ? -value : value;
    }
  }
  columns.resize(end);
  vals.resize(end);
  inds = columns;
}

void HighsLpAggregator::clear() { vectorsum.clear(); }
