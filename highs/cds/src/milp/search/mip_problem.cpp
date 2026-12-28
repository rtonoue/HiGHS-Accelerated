// Modified for R500: POPSO 0.19.0 CDS only, frozen defaults, cancellation and linear rows.
#include "milp/search/mip_problem.hpp"
namespace milp {
double MipProblem::max_violation(const std::vector<double>& x, double* int_viol, double* lin_viol) const {
  double viol = 0.0, iv = 0.0;
  std::vector<double> act(num_rows(), 0.0);
  for (Index j = 0; j < num_cols(); ++j) {
    viol = std::max({viol, col_lb[j] - x[j], x[j] - col_ub[j]});
    if (is_int[j]) iv = std::max(iv, std::abs(x[j] - std::round(x[j])));
    for (Index p = A.begin(j); p < A.end(j); ++p) act[A.index[p]] += A.value[p] * x[j];
  }
  for (const LiftedRow& lr : lifted_rows) {
    double e = 0.0;
    for (const auto& [t, c] : lr.terms) e += c * (x[bilinear[t].x] * x[bilinear[t].y] - x[bilinear[t].w]);
    act[lr.row] = std::isfinite(e) ? act[lr.row] + e : std::numeric_limits<double>::quiet_NaN();
  }
  for (Index i = 0; i < num_rows(); ++i) {
    const double v = std::max(row_lb[i] - act[i], act[i] - row_ub[i]);
    viol = v <= viol ? viol : std::isnan(v) ? kInf : v;
  }
  for (const Implication& im : implications) {
    if (std::abs(x[im.z] - im.zval) < 0.5) viol = std::max(viol, std::abs(x[im.col]));
  }
  if (lin_viol) *lin_viol = std::max(viol, iv);
  // (A violation that is not a number counts as infinite: std::max would drop it.)
  if (std::isnan(viol)) viol = kInf;
  if (int_viol) *int_viol = iv;
  return std::max(viol, iv);
}

}  // namespace milp
