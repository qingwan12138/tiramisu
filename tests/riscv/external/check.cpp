#include <HalideBuffer.h>
#include <tiramisu/riscv_runtime.h>
#include "affine.o.h"
#include <cstdio>

int main() {
#ifdef EXTERNAL_RVV
    if (tiramisu::runtime::rvv_bits() < 256) return 77;
#endif
    Halide::Runtime::Buffer<int32_t> src(35), dst(35);
    for (int i = 0; i < 35; ++i) src(i) = i * i - 49;
    dst.fill(-9999);
    if (affine(src.raw_buffer(), dst.raw_buffer()) != 0) return 1;
    for (int i = 0; i < 35; ++i) {
        if (dst(i) != 3 * (i * i - 49) - 2) {
            std::fprintf(stderr, "Incorrect affine result at %d\n", i);
            return 1;
        }
    }
    std::puts("PASS external CMake generator, including the tail");
}
