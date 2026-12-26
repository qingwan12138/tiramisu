#pragma once

namespace rvv_test {

// X100 has 256-bit vector registers. Include full groups and scalar tails.
constexpr int lanes32 = 256 / 32;
constexpr int lanes64 = 256 / 64;
constexpr int length = 37;
constexpr int rows = 5;
constexpr int inner = 11;
constexpr int middle = 12;
constexpr int cols = 19;

}  // namespace rvv_test
