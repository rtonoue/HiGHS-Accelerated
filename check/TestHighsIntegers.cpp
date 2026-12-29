#include <algorithm>
#include <cmath>
#include <limits>

#include "HCheckConfig.h"
#include "Highs.h"
#include "catch.hpp"
#include "util/HighsIntegers.h"

const bool dev_run = false;

TEST_CASE("HighsIntegers", "[util]") {
  double x1 = 6.4700675;
  double x2 = 0.27425;
  double x3 = 5.68625;

  // simple test case, that requires denominators above 1000, but not
  // well behaved ones as they contain multiple powers of two
  // this should get found by multiplying them by 600 before running
  // the continued fraction algorithm
  std::vector<double> tmp{x1, x2, x3};
  double integralscalar = HighsIntegers::integralScale(tmp, 1e-6, 1e-9);
  REQUIRE(integralscalar == 400000);

  if (dev_run) printf("integral scalar is %g\n", integralscalar);

  // stress test the algorithm with a constructed case:
  // add 6 fractions with prime number denominators just below 1000.
  // This will blow up the common denominator to a value around 9e17
  // with this magnitude the results are still representable
  // in an 64bit integers, but not in 53bits double precision.
  // The double precision error is already far above 1.0
  // so for computing the correct fraction it is necessary to use HighsCDouble
  // which represents a roughly quad precision number as the unevaluated sum of
  // two double precision numbers, otherwise the algorithm will fail.
  int64_t primes[] = {967, 971, 977, 983};
  std::vector<double> values{1.0 / primes[0], 2.0 / primes[1], 3.0 / primes[2],
                             4.0 / primes[3]};

  integralscalar = HighsIntegers::integralScale(values, 1e-6, 1e-6);

  REQUIRE(integralscalar == primes[0] * primes[1] * primes[2] * primes[3]);

  if (dev_run) printf("integral scalar is %g\n", integralscalar);
}

TEST_CASE("HighsIntegers-integral-scale", "[util][integral-scale]") {
  const double eps = 1e-9;
  REQUIRE(HighsIntegers::integralScale({0., 0.}, eps, eps) == 0.);
  REQUIRE(HighsIntegers::integralScale({0., 6., -9.}, eps, eps) == 1. / 3);
  // Avoid an excessive shift for tiny coefficients or an out-of-range
  // conversion when the scaled coefficient cannot be represented exactly.
  REQUIRE(HighsIntegers::integralScale({1e-150}, 0., 0.) == 0.);
  REQUIRE(HighsIntegers::integralScale({std::numeric_limits<double>::max()},
                                      eps, eps) == 0.);

  // The common denominator grows past UINT32_MAX. The exact scale is
  // fractional, even though the scaled coefficients are -517 and 101.
  std::vector<double> values = {-2. / 101, 2. / 517};
  for (int i = 0; i < 2; ++i) {
    REQUIRE(HighsIntegers::integralScale(values, eps, eps) == 101 * 517 / 2.);
    std::reverse(values.begin(), values.end());
  }

  // Extending the denominator must preserve all earlier coefficients.
  // A zero return safely declines to certify integrality.
  values = {1. / 960, 15. / 497, 15. / 29};
  do {
    const double s = HighsIntegers::integralScale(values, eps, eps);
    REQUIRE(std::isfinite(s));
    REQUIRE(s >= 0);
    if (s == 0) continue;
    for (double v : values) REQUIRE(std::abs(s * v - std::round(s * v)) <= eps);
  } while (std::next_permutation(values.begin(), values.end()));

  // At the starting scale 600 the first residual fits in eps, but after
  // the second fraction increases the scale to 997 the first no longer fits.
  REQUIRE(HighsIntegers::integralScale({1. + 1.5e-12, 998. / 997}, eps, eps) ==
          0.);

  // Rounding a positive residual down uses deltadown, and vice versa.
  const double d = std::ldexp(1.5, -30);
  REQUIRE(HighsIntegers::integralScale({1., 2. + d}, 1e-6, eps) == 1.);
  REQUIRE(HighsIntegers::integralScale({1., 2. - d}, eps, 1e-6) == 1.);
  REQUIRE(HighsIntegers::integralScale({1., 2. + d}, eps, 1e-6) == 0.);
  REQUIRE(HighsIntegers::integralScale({1., 2. - d}, 1e-6, eps) == 0.);
}

TEST_CASE("HighsIntegers-MIP-scale", "[highs_test_mip_solver][integral-scale]") {
  Highs highs;
  highs.resetThreadScheduler(true);
  REQUIRE(highs.setOptionValue("output_flag", dev_run) == HighsStatus::kOk);
  REQUIRE(highs.setOptionValue("threads", 1) == HighsStatus::kOk);

  HighsLp lp;
  lp.num_row_ = lp.a_matrix_.num_row_ = 1;
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  std::vector<double> expected;
  double optimum = 0;

  SECTION("presolve preserves a feasible equality") {
    // Multiplying by 960 makes only the last coefficient integral.
    // The resulting fractional RHS cannot prove infeasibility.
    const double a = 15. / 29, b = 15. / 497, c = 1. / 960;
    lp.a_matrix_.value_ = {a, b, c};
    lp.col_cost_ = {1., 2., 3.};
    lp.col_lower_ = {0., 0., 0.};
    lp.col_upper_ = {10., 100., 5000.};
    lp.row_lower_ = lp.row_upper_ = {a + b + c};
    expected = {1., 1., 1.};
    optimum = 6.;
  }

  SECTION("an incumbent one lattice step above the optimum can improve") {
    // The lower bounds give activity 30503. The objective equals the row
    // activity divided by 26108.5, with minimum activity 30502 at (0,302).
    REQUIRE(highs.setOptionValue("presolve", "off") == HighsStatus::kOk);
    REQUIRE(highs.setOptionValue("mip_abs_gap", 0.) == HighsStatus::kOk);
    REQUIRE(highs.setOptionValue("mip_rel_gap", 0.) == HighsStatus::kOk);
    lp.a_matrix_.value_ = {-517., 101.};
    lp.col_cost_ = {-2. / 101, 2. / 517};
    lp.col_lower_ = {-59., 0.};
    lp.col_upper_ = {0., 303.};
    lp.row_lower_ = {30502.};
    lp.row_upper_ = {kHighsInf};
    expected = {0., 302.};
    optimum = 30502. / 26108.5;
  }

  lp.num_col_ = lp.a_matrix_.num_col_ = (HighsInt)lp.col_cost_.size();
  lp.integrality_.assign(lp.num_col_, HighsVarType::kInteger);
  lp.a_matrix_.index_.assign(lp.num_col_, 0);
  lp.a_matrix_.start_.resize(lp.num_col_ + 1);
  for (HighsInt i = 0; i <= lp.num_col_; ++i) lp.a_matrix_.start_[i] = i;

  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  REQUIRE(highs.run() == HighsStatus::kOk);
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
  const auto& solution = highs.getSolution();
  REQUIRE(solution.value_valid);
  REQUIRE(solution.col_value.size() == expected.size());
  for (HighsInt i = 0; i < lp.num_col_; ++i)
    REQUIRE(std::abs(solution.col_value[i] - expected[i]) <= 1e-6);
  const auto& info = highs.getInfo();
  REQUIRE(std::abs(info.objective_function_value - optimum) <= 1e-9);
  REQUIRE(std::abs(info.mip_dual_bound - optimum) <= 1e-9);
  highs.resetThreadScheduler(true);
}
