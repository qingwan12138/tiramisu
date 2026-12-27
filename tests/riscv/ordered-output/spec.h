#pragma once

#include <string_view>

struct Case {
    std::string_view id, operation;
    int outputs, depth, first;
    bool fp64 = false;
    bool second() const { return operation == "bicg" || operation == "atax"; }
};

// The same declarations drive the generator, object audit and caller. These
// are extra schedule tests and do not change matrix-v1's frozen denominator.
inline constexpr Case cases[] = {
    {"single",   "row",      1, 17, 0},
    {"short",    "row",      3, 11, 0},
    {"half",     "row",      4, 13, 0},
    {"gemv",     "row",      5, 17, 0},
    {"near",     "row",      7, 13, 0},
    {"full",     "row",      8, 17, 0},
    {"tail",     "row",      9, 17, 0},
    {"mixed",    "row",     15, 19, 3},
    {"twice",    "row",     16, 17, 0},
    {"prime",    "row",     17, 13, 0},
    {"bicg",     "bicg",     5, 17, 0},
    {"atax",     "atax",     5, 17, 0},
    {"seeded",   "seeded",   9, 11, 2, true},
    {"distance", "distance", 7, 13, 0, true},
    {"empty_k",  "row",      5,  0, 0},
    {"unit_k",   "row",      5,  1, 0},
};
inline constexpr int count_cases = sizeof(cases) / sizeof(cases[0]);
