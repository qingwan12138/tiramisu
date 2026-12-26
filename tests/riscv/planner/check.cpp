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
    std::puts("PASS: ordered FP32 update, shifted origins, both tails and one seed per call");
    return 0;
}
