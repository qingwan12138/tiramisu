#include <HalideBuffer.h>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <sys/mman.h>
#include <unistd.h>

#include "riscv_runtime.h"
#include "rvv_add_i32_1.o.h"
#include "rvv_add_i32_7.o.h"
#include "rvv_add_i32_8.o.h"
#include "rvv_add_i32_9.o.h"
#include "rvv_add_i32_16.o.h"
#include "rvv_add_i32_17.o.h"
#include "rvv_context_ok.o.h"
#include "rvv_fused_ok.o.h"
#include "rvv_restored_tag.o.h"

int main() {
    // This translation unit runs on RV64GC, even when the kernel is unusable.
    const unsigned bits = tiramisu::runtime::rvv_bits();
    std::printf("Edge VLEN=%u\n", bits);
    if (bits < 256) {
        std::fputs("SKIP: the X100 target requires usable V with VLEN >= 256\n", stderr);
        return 77;
    }

    struct Test {
        int length;
        decltype(&rvv_add_i32_1) kernel;
    };
    const Test tests[] = {{1, rvv_add_i32_1}, {7, rvv_add_i32_7}, {8, rvv_add_i32_8},
                          {9, rvv_add_i32_9}, {16, rvv_add_i32_16}, {17, rvv_add_i32_17}};

    // Guard | input A | guard | input B | guard | output | guard.
    const size_t page = getpagesize();
    auto *base = static_cast<char *>(mmap(nullptr, 7 * page, PROT_NONE,
                                          MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    if (base == MAP_FAILED) {
        std::perror("mmap");
        return 1;
    }
    for (int p : {1, 3, 5}) {
        if (mprotect(base + p * page, page, PROT_READ | PROT_WRITE)) {
            std::perror("mprotect");
            return 1;
        }
    }

    for (const auto &test : tests) {
        const int n = test.length;
        for (bool tail : {false, true}) {
            std::fprintf(stderr, "RVV length %d, guarded %s\n", n, tail ? "end" : "start");
            auto buffer = [&](int p) {
                char *start = base + p * page + (tail ? page - n * sizeof(int32_t) : 0);
                return Halide::Runtime::Buffer<int32_t>(reinterpret_cast<int32_t *>(start), n);
            };
            auto a = buffer(1), b = buffer(3), out = buffer(5);
            for (int i = 0; i < n; ++i) {
                a(i) = 3 * i + 7 - n;
                b(i) = i * i - 100 + 2 * n;
                out(i) = -9999;
            }
            if (test.kernel(a.raw_buffer(), b.raw_buffer(), out.raw_buffer()) != 0) {
                std::fprintf(stderr, "FAIL: guarded addition failed for length %d\n", n);
                return 1;
            }
            for (int i = 0; i < n; ++i) {
                const int expected = i * i + 3 * i - 93 + n;
                if (out(i) != expected) {
                    std::fprintf(stderr, "Element %d: got %d, expected %d\n", i, out(i), expected);
                    return 1;
                }
            }
        }
    }
    std::puts("PASS: 6 RVV lengths guarded at both ends");
    // Exercise both output axes, the fused pair and the specialized domain.
    // Distinct coordinate values detect a swap even on square outputs.
    if (page < 512 * sizeof(int32_t)) return 1;
    for (bool tail : {false, true}) {
        auto start = [&](int p, size_t n) {
            return reinterpret_cast<int32_t *>(base + p * page + (tail ? page - n * sizeof(int32_t) : 0));
        };
        Halide::Runtime::Buffer<int32_t> a(start(1, 64), 8, 8), b(start(3, 64), 8, 8);
        Halide::Runtime::Buffer<int32_t> c(start(5, 512), 8, 8, 8);
        for (int pass = 0; pass < 2; ++pass) {
            a.fill(-1);
            if (rvv_restored_tag(a.raw_buffer()) != 0) return 1;
            for (int i = 0; i < 64; ++i)
                if (a(i % 8, i / 8) != i) {
                    std::fprintf(stderr, "FAIL: restored tag at %d\n", i);
                    return 1;
                }
            a.fill(-2);
            b.fill(-3);
            c.fill(-4);
            if (rvv_fused_ok(a.raw_buffer(), b.raw_buffer()) != 0 ||
                rvv_context_ok(c.raw_buffer()) != 0) return 1;
            for (int i = 0; i < 64; ++i)
                if (a(i % 8, i / 8) != i || b(i % 8, i / 8) != i + 100) {
                    std::fprintf(stderr, "FAIL: fused tag at %d\n", i);
                    return 1;
                }
            for (int i = 0; i < 512; ++i)
                if (c(i % 8, (i / 8) % 8, i / 64) != i) {
                    std::fprintf(stderr, "FAIL: contextual tag at %d\n", i);
                    return 1;
                }
        }
    }
    munmap(base, 7 * page);
    std::puts("PASS: 3 RVV schedules guarded at both ends");
}
