#pragma once

#include <string_view>

// The same rows drive the generator, caller and result checker. All objects
// carry distinct symbols, even when the RV64 and X100 schedules coincide.
struct Spec {
    const char *id;
    std::string_view family, op, type;
    int m, n, k, seed;

    bool strict_float() const {
        return family == "ieee" || family == "reduce" || family == "linear" || family == "local";
    }
};

inline constexpr Spec cases[] = {
#include "rows.inc"
};
inline constexpr int count_cases = sizeof(cases) / sizeof(cases[0]);
static_assert(count_cases == 104, "matrix-v1 has a fixed denominator");
