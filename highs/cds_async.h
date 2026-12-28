#pragma once

#include "mip/HighsLpRelaxation.h"

class HighsMipSolver;

namespace cds_async {
void poll(HighsMipSolver& solver, const char* stage);
void beforeLp(HighsMipSolver& solver);
void finish(HighsMipSolver& solver, const char* stage);
HighsLpRelaxation::Status resolve(HighsMipSolver& mip);
}  // namespace cds_async
