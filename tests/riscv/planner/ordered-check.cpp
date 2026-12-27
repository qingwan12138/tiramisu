#include <HalideBuffer.h>
#include <tiramisu/riscv_runtime.h>
#include <cstdio>
#include "ordered_cells.o.h"

int main() {
    if (tiramisu::runtime::rvv_bits() < 256) return 77;
    using Halide::Runtime::Buffer;
    Buffer<float> a(4, 4), b(12, 4), result(12, 4);
    for (int i = 0; i < 4; ++i) {
        a(0, i) = 16777216.0f;
        a(1, i) = 1.0f;  // Lost to rounding before cancellation.
        a(2, i) = -16777216.0f;
        a(3, i) = float(i + 1);
    }
    b.fill(1.0f);
    for (int j = 0; j < 12; ++j) b(j, 3) = float(j + 1);
    result.fill(-1.0f);
    if (ordered_cells(a.raw_buffer(), b.raw_buffer(), result.raw_buffer())) return 1;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 12; ++j)
            if (result(j, i) != float((i + 1) * (j + 1))) {
                std::fprintf(stderr, "K order mismatch at (%d,%d), got %g\n", i, j, result(j, i));
                return 1;
            }
    std::puts("PASS: both full and half vectors preserve K order");
    return 0;
}
