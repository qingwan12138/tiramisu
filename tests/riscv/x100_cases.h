#pragma once

namespace x100_test {
struct Shape {
    const char *name;
    int rows, cols, inner;
};

constexpr Shape shapes[] = {
    {"square", 64, 64, 64},
    {"wide", 96, 128, 96},
    {"tail", 36, 67, 52},
};
constexpr int tile_rows = 4, tile_depth = 4;
}  // namespace x100_test
