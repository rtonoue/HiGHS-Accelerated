/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
#ifndef HIGHS_UTIL_INTEGERS_H_
#define HIGHS_UTIL_INTEGERS_H_

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "util/HighsCDouble.h"
#include "util/HighsType.h"

class HighsIntegers {
 public:
  static int64_t mod(int64_t a, int64_t m) {
    int64_t r = a % m;
    return r + (r < 0) * m;
  }

  static double mod(double a, double m) {
    return std::trunc(std::fmod(a, m)) + (a < 0) * m;
  }

  static int64_t nearestInteger(double x) {
    return (int64_t)(x + std::copysign(0.5, x));
  }

  static bool isIntegral(double x, double eps) {
    double y = std::fabs(x - std::trunc(x));
    return std::min(y, 1.0 - y) <= eps;
  }

  static int64_t modularInverse(int64_t a, int64_t m) {
    int64_t y = 0;
    int64_t x = 1;

    if (m == 1) return 0;

    a = mod(a, m);

    while (a > 1) {
      // compute quotient q = a / m and remainder r = a % m
      int64_t q = a / m;
      int64_t r = a - q * m;

      // update (a,m) = (m,r)
      a = m;
      m = r;

      // update x and y of extended euclidean algorithm
      r = x - q * y;
      x = y;
      y = r;
    }

    return x;
  }

  static int64_t gcd(int64_t a, int64_t b) {
    assert(a != std::numeric_limits<int64_t>::min());
    assert(b != std::numeric_limits<int64_t>::min());

    int64_t h;
    if (a < 0) a = -a;
    if (b < 0) b = -b;

    if (a == 0) return b;
    if (b == 0) return a;

    do {
      h = a % b;
      a = b;
      b = h;
    } while (b != 0);

    return a;
  }

  // computes a rational approximation with given maximal denominator
  static int64_t denominator(double x, double eps, int64_t maxdenom) {
    int64_t ai = (int64_t)x;
    int64_t m[] = {ai, 1, 1, 0};

    HighsCDouble xi = x;
    HighsCDouble fraction = xi - double(ai);

    while (fraction > eps) {
      xi = 1.0 / fraction;
      if (double(xi) > double(int64_t{1} << 53)) break;

      ai = (int64_t)(double)xi;
      int64_t t = m[2] * ai + m[3];
      if (t > maxdenom) break;

      m[3] = m[2];
      m[2] = t;

      t = m[0] * ai + m[1];
      m[1] = m[0];
      m[0] = t;

      fraction = xi - ai;
    }

    ai = (maxdenom - m[3]) / m[2];
    m[1] += m[0] * ai;
    m[3] += m[2] * ai;

    double x0 = static_cast<double>(m[0]) / static_cast<double>(m[2]);
    double x1 = static_cast<double>(m[1]) / static_cast<double>(m[3]);
    x = std::abs(x);
    double err0 = std::abs(x - x0);
    double err1 = std::abs(x - x1);

    if (err0 < err1) return m[2];
    return m[3];
  }

  static double integralScale(const double* vals, HighsInt numVals,
                              double deltadown, double deltaup) {
    if (numVals == 0) return 0.0;

    auto minmax = std::minmax_element(
        vals, vals + numVals,
        [](double a, double b) { return std::abs(a) < std::abs(b); });
    const double minval = *minmax.first;
    const double maxval = *minmax.second;
    constexpr int64_t maxExact = int64_t{1} << 53;
    if (!std::isfinite(minval) || !(std::abs(maxval) <= maxExact) ||
        maxval == 0.0)
      return 0.0;

    int expshift = 0;

    // to cover many small denominators at once use a denominator of 75 * 2^n
    // with n-3 being large enough so that the smallest value is not below 0.5
    // but ignore tiny values bew deltadown/deltaup.
    if (minval < -deltadown || minval > deltaup) std::frexp(minval, &expshift);
    expshift = std::max(-expshift, 0) + 3;

    // guard against making the largest value too big which may cause overflows
    // with intermediate gcd values
    int expMaxVal;
    std::frexp(maxval, &expMaxVal);
    expMaxVal = std::min(expMaxVal, 32);
    if (expMaxVal + expshift > 32) expshift = 32 - expMaxVal;

    // Keep denominators and rounded numerators exactly representable on
    // conversion to double. Decline the inference if that cannot be done.
    if (expshift > 53 - 7) return 0.0;  // 75 needs seven bits
    int64_t denom = int64_t{75} << expshift;
    int64_t startdenom = denom;
    int64_t currgcd = 0;
    bool recheck = false;
    for (HighsInt i = 0; i < numVals; ++i) {
      HighsCDouble val = denom * HighsCDouble(vals[i]);
      HighsCDouble downval = floor(val + deltaup);
      if (val - downval > deltadown) {
        // Extending the common denominator multiplies every previous
        // numerator and its rounding error by the same factor.
        val = startdenom * HighsCDouble(vals[i]);
        const int64_t factor =
            denominator(double(val - floor(val)), deltaup, 1000);
        if (factor <= 1 || denom > maxExact / factor) return 0.0;
        denom *= factor;
        // currgcd <= 2^53 and factor <= 1000, so this fits in int64_t.
        currgcd *= factor;
        recheck = true;
        val = denom * HighsCDouble(vals[i]);
        // The intermediate denominator may still have large common
        // factors. Use the nearest numerator for the GCD and test the
        // residual at the final (possibly much smaller) scale below.
        downval = round(val);
      }

      const double numerator = double(downval);
      if (!(std::abs(numerator) < maxExact)) return 0.0;
      if (currgcd == 1) continue;
      currgcd = gcd(currgcd, static_cast<int64_t>(numerator));
      if (currgcd > maxExact) return 0.0;
      if (denom > std::numeric_limits<unsigned int>::max() && currgcd > 1) {
        // Only cancel factors shared with the denominator. The scale
        // denom / currgcd can be fractional, even for integral variables.
        const int64_t common = gcd(denom, currgcd);
        denom /= common;
        currgcd /= common;
        startdenom /= gcd(common, startdenom);
      }
    }

    if (currgcd == 0) return 0.0;
    const double scale = double(denom) / double(currgcd);
    // Exact integer division alone can only shrink prior residuals. After
    // denominator growth or an inexact division, check the returned scale
    // against the original coefficients, respecting asymmetric tolerances.
    if (recheck || denom % currgcd != 0) {
      for (HighsInt i = 0; i < numVals; ++i) {
        const HighsCDouble v = scale * HighsCDouble(vals[i]);
        if (!(std::abs(double(v)) <= maxExact)) return 0.0;
        const HighsCDouble residual = v - std::round(double(v));
        if (residual < -deltaup || residual > deltadown) return 0.0;
      }
    }
    return scale;
  }

  static double integralScale(const std::vector<double>& vals, double deltadown,
                              double deltaup) {
    return integralScale(vals.data(), vals.size(), deltadown, deltaup);
  }
};

#endif
