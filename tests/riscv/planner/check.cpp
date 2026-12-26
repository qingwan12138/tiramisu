#include <HalideBuffer.h>
#include <tiramisu/riscv_runtime.h>
#include <cstdio>

#include "checked_reduction.o.h"
#include "shape.h"

int main() {
    if (tiramisu::runtime::rvv_bits() < 256) return 77;
    using Halide::Runtime::Buffer;
    Buffer<float> a(depth, rows), b(cols, depth), result(cols, rows), expected(cols, rows);
    for (int i = 0; i < rows; ++i) {
        for (int k = 0; k < depth; ++k)
            a(k, i) = ((i + 3 * k) % 13 - 6) / 4.0f;
        for (int j = 0; j < cols; ++j)
            result(j, i) = expected(j, i) = (i - 2 * j) / 8.0f;
    }
    for (int k = 0; k < depth; ++k)
        for (int j = 0; j < cols; ++j)
            b(j, k) = ((5 * j - k) % 17 - 2) / 8.0f;
    // All intermediates are exactly representable. Reuse C on the second
    // call to detect dropped initialization or repeated beta scaling.
    for (int pass = 0; pass < 2; ++pass) {
        if (checked_reduction(a.raw_buffer(), b.raw_buffer(), result.raw_buffer())) return 1;
        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j < cols; ++j) {
                float sum = expected(j, i) * 0.5f;
                for (int k = 0; k < depth; ++k) sum += 1.5f * a(k, i) * b(j, k);
                if (result(j, i) != sum) {
                    std::fprintf(stderr, "Mismatch at (%d,%d) on pass %d: %g != %g\n",
                                 i, j, pass, result(j, i), sum);
                    return 1;
                }
                expected(j, i) = sum;
            }
        }
    }
    // Rounding is intentional here. Reassociating these terms can turn a
    // left-to-right result of 3.5 into a different value, including 3.0.
    a.fill(0.0f);
    b.fill(1.0f);
    result.fill(0.0f);
    for (int i = 0; i < rows; ++i) {
        a(0, i) = 16777216.0f;
        a(1, i) = 1.0f;
        a(2, i) = -16777216.0f;
        a(3, i) = 1.0f;
    }
    if (checked_reduction(a.raw_buffer(), b.raw_buffer(), result.raw_buffer())) return 1;
    volatile float sequential = 0.0f;
    for (int t = 0; t < depth; ++t) sequential = sequential + a(t, 0) * 1.5f;
    for (int i = 0; i < rows; ++i)
        for (int j = 0; j < cols; ++j)
            if (result(j, i) != sequential) {
                std::fprintf(stderr, "K order mismatch at (%d,%d): %g != %g\n",
                             i, j, result(j, i), static_cast<float>(sequential));
                return 1;
            }
    std::puts("PASS: ordered FP32 update, shifted origins, both tails and one seed per call");
    return 0;
}
