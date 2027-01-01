#include <future>
#include <limits>

#include "cds/cds.h"

namespace {
earlycds::Result runSearch() {
  // An odd cycle of binary disequalities. Fixing any vertex triggers
  // propagation and conflict analysis, regardless of the branching order.
  const int start[] = {0, 2, 4, 6};
  const int index[] = {0, 2, 0, 1, 1, 2};
  const double value[] = {1, 1, 1, 1, 1, 1};
  const double zero[] = {0, 0, 0};
  const double one[] = {1, 1, 1};
  return earlycds::search(3, 3, start, index, value, one, one, zero, one, zero,
                          std::numeric_limits<double>::infinity(), 7, 5,
                          nullptr, 1000000);
}
}  // namespace

int main() {
  // Exercise repeated worker teardown, as in the asynchronous MIP path.
  // A failure at thread exit may occur after search() has returned.
  for (int i = 0; i < 32; ++i) {
    const auto result = std::async(std::launch::async, runSearch).get();
    if (result.conflicts == 0 || !result.x.empty()) return 1;
  }
  return 0;
}
