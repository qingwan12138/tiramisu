#include <HalideBuffer.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "sizes.h"
#include "add_plain.o.h"
#include "add_legacy.o.h"
#include "add_unrolled.o.h"
#include "gemm_plain.o.h"
#include "gemm_tiled.o.h"
#include "gemm_swapped.o.h"
#include "two_mm_plain.o.h"
#include "two_mm_scheduled.o.h"

using Halide::Runtime::Buffer;

namespace {

void require(bool ok, const char *name, const char *reason) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s: %s\n", name, reason);
        std::exit(1);
    }
}

void check_target(const halide_filter_metadata_t *md) {
    const std::string target = md->target;
    std::printf("%s: %s\n", md->name, md->target);
#ifdef __riscv
    static_assert(__riscv_xlen == 64, "expected RV64");
    const std::string expected = std::string(md->name) == "add_legacy"
                                     ? "riscv-64-linux-large_buffers"
                                     : "riscv-64-linux";
    require(target == expected, md->name, "incorrect RV64 target or features");
#else
    require(target.find("x86-64-linux") == 0 &&
            target.find("-avx") != std::string::npos &&
            target.find("-sse41") != std::string::npos &&
            target.find("-large_buffers") != std::string::npos,
            md->name, "changed x86 defaults");
#endif
}

void check_add(decltype(&add_plain) kernel, const halide_filter_metadata_t *md) {
    check_target(md);
    Buffer<int32_t> a(length), b(length), result(length);
    for (int i = 0; i < length; ++i) {
        a(i) = i * i - 200;
        b(i) = 3 - 11 * i;
        result(i) = -9999;
    }
    require(kernel(a.raw_buffer(), b.raw_buffer(), result.raw_buffer()) == 0, md->name, "kernel error");
    for (int i = 0; i < length; ++i) {
        require(result(i) == a(i) + b(i), md->name, "incorrect sum");
    }
}

// Use small dyadic fractions so every intermediate and final result is exact.
double value(int i, int j, int seed) {
    return ((i * 7 + j * 11 + seed * 3 + i * j) % 19 - 9) * 0.25;
}

Buffer<double> matrix(int m, int n, int seed) {
    // Halide dimension zero is contiguous.
    Buffer<double> out(n, m);
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < n; ++j)
            out(j, i) = value(i, j, seed);
    return out;
}

double product(int i, int j) {
    double acc = 0.0;
    for (int k = 0; k < inner; ++k)
        acc += 1.5 * value(i, k, 1) * value(k, j, 2);
    return acc;
}

void compare(const Buffer<double> &out, const char *name, bool chain) {
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            double ref = 0.5 * value(i, j, 4);
            if (chain) {
                for (int l = 0; l < middle; ++l)
                    ref += product(i, l) * value(l, j, 3);
            } else {
                ref += product(i, j);
            }
            if (out(j, i) != ref) {
                std::fprintf(stderr, "FAIL %s[%d,%d]: got %.17g, expected %.17g\n",
                             name, i, j, out(j, i), ref);
                std::exit(1);
            }
        }
    }
}

void check_gemm(decltype(&gemm_plain) kernel, const halide_filter_metadata_t *md) {
    check_target(md);
    auto a = matrix(rows, inner, 1), b = matrix(inner, cols, 2), c = matrix(rows, cols, 4);
    require(kernel(a.raw_buffer(), b.raw_buffer(), c.raw_buffer()) == 0, md->name, "kernel error");
    compare(c, md->name, false);
}

void check_chain(decltype(&two_mm_plain) kernel, const halide_filter_metadata_t *md) {
    check_target(md);
    auto a = matrix(rows, inner, 1), b = matrix(inner, middle, 2);
    auto c = matrix(middle, cols, 3), d = matrix(rows, cols, 4);
    require(kernel(a.raw_buffer(), b.raw_buffer(), c.raw_buffer(), d.raw_buffer()) == 0,
            md->name, "kernel error");
    compare(d, md->name, true);
}

}  // namespace

int main() {
    check_add(add_plain, add_plain_metadata());
    check_add(add_legacy, add_legacy_metadata());
    check_add(add_unrolled, add_unrolled_metadata());
    check_gemm(gemm_plain, gemm_plain_metadata());
    check_gemm(gemm_tiled, gemm_tiled_metadata());
    check_gemm(gemm_swapped, gemm_swapped_metadata());
    check_chain(two_mm_plain, two_mm_plain_metadata());
    check_chain(two_mm_scheduled, two_mm_scheduled_metadata());
    std::puts("PASS: 8 AOT kernels");
}
