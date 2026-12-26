#pragma once

// Match the mathematical work and data layout across all six schedules.
namespace x100_test {
constexpr int rows = 64, cols = 64, inner = 64;
constexpr int tile_rows = 4, tile_depth = 4;
}  // namespace x100_test
