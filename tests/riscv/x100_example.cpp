// Compile this file with -march=rv64gc -mabi=lp64d. Link gemm_plain_scalar.o
// (including the shared Halide runtime) and gemm_plain_rvv.o.
#include <HalideBuffer.h>
#include <cstdio>
#include "riscv_runtime.h"
#include "x100_cases.h"
#include "gemm_plain_scalar.o.h"
#include "gemm_plain_rvv.o.h"

int main() {
    using Halide::Runtime::Buffer;
    const auto &s = x100_test::shapes[0];
    // Halide's first dimension is contiguous. Store each matrix by rows.
    Buffer<float> a(s.inner, s.rows), b(s.cols, s.inner), c(s.cols, s.rows);
    for (int i = 0; i < s.rows; ++i)
        for (int k = 0; k < s.inner; ++k) a(k, i) = 1 + (3 * i + 2 * k) % 11;
    for (int k = 0; k < s.inner; ++k)
        for (int j = 0; j < s.cols; ++j) b(j, k) = 1 + (5 * k + j) % 13;
    c.fill(-1.0f);

    const auto gemm = tiramisu::runtime::select_x100_kernel(gemm_plain_scalar, gemm_plain_rvv);
    const int status = gemm(a.raw_buffer(), b.raw_buffer(), c.raw_buffer());
    if (status != 0) {
        std::fprintf(stderr, "FAIL: GEMM returned %d\n", status);
        return 1;
    }

    // Small integers keep all products and partial sums exact in FP32.
    for (int i = 0; i < s.rows; ++i) {
        for (int j = 0; j < s.cols; ++j) {
            float expected = 0;
            for (int k = 0; k < s.inner; ++k) expected += a(k, i) * b(j, k);
            if (c(j, i) != expected) {
                std::fprintf(stderr, "FAIL: C[%d,%d] is %g, expected %g\n", i, j, c(j, i), expected);
                return 1;
            }
        }
    }
    std::puts(gemm == gemm_plain_rvv ? "PASS: application selected rvv"
                                    : "PASS: application selected scalar");
}
