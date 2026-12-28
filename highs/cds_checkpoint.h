#pragma once

#include "util/HighsInt.h"

class HighsOptions;

// The simplex solver only needs the root LP checkpoint hook.
namespace cds_async {
void checkpoint(const HighsOptions* options, bool original, HighsInt iteration);
}  // namespace cds_async
