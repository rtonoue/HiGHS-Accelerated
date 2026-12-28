#pragma once

#include <atomic>
#include <vector>

// Candidate-only interface. No HiGHS types and no persistent search state.
namespace earlycds {

struct Result {
  std::vector<double> x;
  long long effort = 0, conflicts = 0;
};

// Borrow a zero-based CSC matrix for this call. All column bounds must be
// integer-valued, costs in minimization sense. Rows may have infinite bounds.
// Empty x denotes no candidate (including inapplicable, stopped or failed).
// The caller must check any candidate in the host model before accepting it.
Result search(int n, int m, const int* start, const int* index,
              const double* value, const double* rl, const double* ru,
              const double* cl, const double* cu, const double* cost,
              double inf, unsigned seed, double seconds,
              const std::atomic<bool>* stop, long long work);

}  // namespace earlycds
