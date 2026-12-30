/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */

#include "mip/HighsLpAggregator.h"

#include "mip/HighsLpRelaxation.h"
#include "mip/HighsMipSolverData.h"

HighsLpAggregator::HighsLpAggregator(const HighsLpRelaxation& lprelaxation)
    : lprelaxation(lprelaxation) {
  vectorsum.setDimension(lprelaxation.getLp().num_row_ +
                         lprelaxation.getLp().num_col_);
}

#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__) && \
    !defined(EARLYMIP_DISABLE_SIMD) && !defined(HIGHSINT64) &&          \
    !defined(__FAST_MATH__) && !defined(__FMA__)
#include <immintrin.h>

#include <cstring>
#include <type_traits>
#define EARLYMIP_ADDROW_AVX2

namespace {
// Each table entry lists the active lanes from low to high, followed by
// unused offsets. Writes to the unused slots stay within the resized vector.
__attribute__((target("avx2,popcnt"))) static HighsInt addRowAvx2(
    HighsSparseVectorSum& sum, const HighsInt* inds, const double* vals,
    HighsInt len, double weight) {
  static_assert(std::is_trivially_copyable<HighsCDouble>::value &&
                    std::is_standard_layout<HighsCDouble>::value &&
                    sizeof(HighsCDouble) == 2 * sizeof(double) &&
                    sizeof(HighsInt) == 4,
                "HighsCDouble stores two consecutive doubles, hi then lo");
  static const unsigned char order[16][4] = {
      {0},    {0},       {1},       {0, 1},      {2},    {0, 2},
      {1, 2}, {0, 1, 2}, {3},       {0, 3},      {1, 3}, {0, 1, 3},
      {2, 3}, {0, 2, 3}, {1, 2, 3}, {0, 1, 2, 3}};
  static const unsigned char count[] = {0, 1, 1, 2, 1, 2, 2, 3,
                                        1, 2, 2, 3, 2, 3, 3, 4};
  auto& nz = sum.nonzeroinds;
  size_t used = nz.size();
  const HighsInt n = len - len % 4;
  // No reallocation. If the aggregate is close to full, keep the scalar
  // path, which only needs space for the columns actually added.
  if (nz.capacity() - used < static_cast<size_t>(n)) return 0;
  nz.resize(used + n);
  HighsCDouble* a = sum.values.data();
  const __m256d zero = _mm256_setzero_pd();
  const __m256d marker = _mm256_set1_pd((std::numeric_limits<double>::min)());
  const __m256d w = _mm256_set1_pd(weight);
  HighsInt i = 0;
  for (; i < n; i += 4) {
    __m128i cols;
    std::memcpy(&cols, inds + i, sizeof(cols));
    // Compare all adjacent (including wrap-around) and opposite pairs.
    // Resume sequentially at the first group that has a dependency.
    const __m128i adj = _mm_shuffle_epi32(cols, _MM_SHUFFLE(0, 3, 2, 1));
    const __m128i opp = _mm_shuffle_epi32(cols, _MM_SHUFFLE(1, 0, 3, 2));
    const __m128i dup =
        _mm_or_si128(_mm_cmpeq_epi32(cols, adj), _mm_cmpeq_epi32(cols, opp));
    if (_mm_movemask_epi8(dup)) break;

    const double* v = vals + i;
    const __m256d x = _mm256_mul_pd(w, _mm256_loadu_pd(v));
    HighsCDouble* p0 = a + inds[i];
    HighsCDouble* p1 = a + inds[i + 1];
    HighsCDouble* p2 = a + inds[i + 2];
    HighsCDouble* p3 = a + inds[i + 3];
    __m128d r0, r1, r2, r3;
    std::memcpy(&r0, p0, sizeof(r0));
    std::memcpy(&r1, p1, sizeof(r1));
    std::memcpy(&r2, p2, sizeof(r2));
    std::memcpy(&r3, p3, sizeof(r3));
    const __m256d even = _mm256_set_m128d(r2, r0);
    const __m256d odd = _mm256_set_m128d(r3, r1);
    const __m256d hi = _mm256_unpacklo_pd(even, odd);
    const __m256d lo = _mm256_unpackhi_pd(even, odd);
    const __m256d fresh =
        _mm256_cmp_pd(_mm256_add_pd(hi, lo), zero, _CMP_EQ_OQ);

    // Exact operand order of HighsCDouble::operator+=(double) and two_sum.
    // New columns use assignment, including positive zero in the low part.
    const __m256d h = _mm256_add_pd(x, hi);
    const __m256d z = _mm256_sub_pd(h, x);
    const __m256d err = _mm256_add_pd(_mm256_sub_pd(x, _mm256_sub_pd(h, z)),
                                      _mm256_sub_pd(hi, z));
    __m256d high = _mm256_blendv_pd(h, x, fresh);
    __m256d low = _mm256_andnot_pd(fresh, _mm256_add_pd(lo, err));
    const __m256d cancel =
        _mm256_cmp_pd(_mm256_add_pd(high, low), zero, _CMP_EQ_OQ);
    high = _mm256_blendv_pd(high, marker, cancel);
    low = _mm256_andnot_pd(cancel, low);
    const __m256d out02 = _mm256_unpacklo_pd(high, low);
    const __m256d out13 = _mm256_unpackhi_pd(high, low);
    r0 = _mm256_castpd256_pd128(out02);
    r1 = _mm256_castpd256_pd128(out13);
    r2 = _mm256_extractf128_pd(out02, 1);
    r3 = _mm256_extractf128_pd(out13, 1);
    std::memcpy(static_cast<void*>(p0), &r0, sizeof(r0));
    std::memcpy(static_cast<void*>(p1), &r1, sizeof(r1));
    std::memcpy(static_cast<void*>(p2), &r2, sizeof(r2));
    std::memcpy(static_cast<void*>(p3), &r3, sizeof(r3));

    const int mask = _mm256_movemask_pd(fresh);
    int lanes;
    std::memcpy(&lanes, order[mask], sizeof(lanes));
    const __m128i perm = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(lanes));
    const __m128 packed = _mm_permutevar_ps(_mm_castsi128_ps(cols), perm);
    std::memcpy(nz.data() + used, &packed, sizeof(packed));
    used += count[mask];
  }
  nz.resize(used);
  return i;
}
}  // namespace
#endif

void HighsLpAggregator::addRow(HighsInt row, double weight) {
  HighsInt len;
  const double* vals;
  const HighsInt* inds;
  lprelaxation.getRow(row, len, inds, vals);

  HighsInt done = 0;
#ifdef EARLYMIP_ADDROW_AVX2
  if (len >= 8 && __builtin_cpu_supports("avx2") &&
      __builtin_cpu_supports("popcnt"))
    done = addRowAvx2(vectorsum, inds, vals, len, weight);
#endif
  for (HighsInt i = done; i != len; ++i)
    vectorsum.add(inds[i], weight * vals[i]);
  vectorsum.add(lprelaxation.getLp().num_col_ + row, -weight);
}

void HighsLpAggregator::getCurrentAggregation(std::vector<HighsInt>& inds,
                                              std::vector<double>& vals,
                                              bool negate) {
  const double droptol =
      lprelaxation.getMipSolver().options_mip_->small_matrix_value;
  const HighsDomain& domain = lprelaxation.getMipSolver().mipdata_->getDomain();
  const HighsInt numCol = lprelaxation.numCols();
  // The reverse cleanup has already processed the tail. Whenever a
  // retained column moves into a hole, move its converted value as well.
  auto& columns = vectorsum.nonzeroinds;
  HighsInt end = static_cast<HighsInt>(columns.size());
  vals.resize(end);
  for (HighsInt i = end; i-- > 0;) {
    const HighsInt col = columns[i];
    const double value = vectorsum.getValue(col);
    // Only drop structural terms that are negligible over their full domain.
    if (col < numCol && termIsZero(value, domain.col_lower_[col],
                                   domain.col_upper_[col], droptol)) {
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
