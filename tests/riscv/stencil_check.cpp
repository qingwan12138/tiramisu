#include <HalideBuffer.h>
#include <cstdio>
#include <limits>
#include "riscv_runtime.h"
#include "stencil.o.h"
#include "stencil_size.h"

int main() {
    // The packaged object uses RVV. Guard it even for a manual RV64GC relink.
#if defined(__riscv) && !defined(STENCIL_SCALAR)
    if (tiramisu::runtime::rvv_bits() < 256) return 77;
#endif
    using Halide::Runtime::Buffer;
    Buffer<float> src(width, height), dst(width - 2, height - 2);
    for (int seed : {1, 13}) {
        for (int i = 0; i < height; ++i)
            for (int j = 0; j < width; ++j)
                src(j, i) = (17 * i * i + 13 * j + i * j * seed + 31 * seed) % 113 - 56;
        dst.fill(std::numeric_limits<float>::quiet_NaN());
        if (stencil(src.raw_buffer(), dst.raw_buffer()) != 0) return 1;
        for (int i = 1; i < height - 1; ++i) {
            for (int j = 1; j < width - 1; ++j) {
                const float expected = (4 * src(j, i) + src(j - 1, i) + src(j + 1, i) +
                                        src(j, i - 1) + src(j, i + 1)) / 8;
                if (dst(j - 1, i - 1) != expected) {
                    std::fprintf(stderr, "FAIL: five-point stencil at row %d, column %d\n", i, j);
                    return 1;
                }
            }
        }
    }
    std::puts("PASS: five-point stencil");
}
