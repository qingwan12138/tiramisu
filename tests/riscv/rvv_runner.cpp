#include <HalideBuffer.h>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/auxv.h>
#include <sys/prctl.h>
#include <type_traits>

#include "rvv_sizes.h"
#include "rvv_add_i32.o.h"
#include "rvv_gemm_f32.o.h"
#include "rvv_2mm_f64.o.h"

using Halide::Runtime::Buffer;
using namespace rvv_test;

namespace {

void require(bool ok, const char *name, const char *reason) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s: %s\n", name, reason);
        std::exit(1);
    }
}

void check_target(const halide_filter_metadata_t *md) {
    std::printf("%s: %s\n", md->name, md->target);
    require(std::strcmp(md->target, "riscv-64-linux-rvv") == 0, md->name, "unexpected target");
}

// A full extra vector at each end exposes stores past the final partial group.
template<typename T, int count>
struct GuardedOutput {
    static constexpr int guard = 32 / sizeof(T);
    static constexpr T sentinel = -123456;
    alignas(64) std::array<T, count + 2 * guard> values;

    GuardedOutput() { values.fill(sentinel); }
    T *data() { return values.data() + guard; }

    void check(const char *name) const {
        for (int i = 0; i < guard; ++i) {
            require(values[i] == sentinel && values[guard + count + i] == sentinel,
                    name, "out-of-bounds vector store");
        }
    }
};

void check_add(int seed) {
    const char *name = "rvv_add_i32";
    GuardedOutput<int32_t, length> storage;
    Buffer<int32_t> a(length), b(length), result(storage.data(), length);
    for (int i = 0; i < length; ++i) {
        a(i) = seed + 3 * i * i - 19 * i;
        b(i) = 18 * seed - 5 * i * i + 37;
    }
    require(rvv_add_i32(a.raw_buffer(), b.raw_buffer(), result.raw_buffer()) == 0, name, "kernel error");
    storage.check(name);
    for (int i = 0; i < length; ++i) {
        require(result(i) == 19 * seed - 2 * i * i - 19 * i + 37, name, "incorrect sum");
    }
}

// Small multiples of 1/8 keep all products and sums exactly representable.
double sample(int i, int j, int seed) {
    return ((7 * i + 11 * j + i * j + seed * 3) % 37 - 18) * 0.125;
}

template<typename T>
Buffer<T> matrix(int m, int n, int seed) {
    Buffer<T> out(n, m);
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < n; ++j)
            out(j, i) = static_cast<T>(sample(i, j, seed));
    return out;
}

double product(int i, int j, int seed) {
    double acc = 0;
    for (int k = 0; k < inner; ++k)
        acc += sample(i, k, seed) * sample(k, j, seed + 1);
    return 1.5 * acc;
}

template<typename T>
void check_matrix(int seed) {
    constexpr bool chain = std::is_same_v<T, double>;
    const char *name = chain ? "rvv_2mm_f64" : "rvv_gemm_f32";
    auto a = matrix<T>(rows, inner, seed);
    auto b = matrix<T>(inner, chain ? middle : cols, seed + 1);
    GuardedOutput<T, rows * cols> storage;
    Buffer<T> out(storage.data(), cols, rows);
    for (int i = 0; i < rows; ++i)
        for (int j = 0; j < cols; ++j)
            out(j, i) = static_cast<T>(sample(i, j, seed + 3));

    if constexpr (chain) {
        auto c = matrix<T>(middle, cols, seed + 2);
        require(rvv_2mm_f64(a.raw_buffer(), b.raw_buffer(), c.raw_buffer(), out.raw_buffer()) == 0,
                name, "kernel error");
    } else {
        require(rvv_gemm_f32(a.raw_buffer(), b.raw_buffer(), out.raw_buffer()) == 0, name, "kernel error");
    }
    storage.check(name);
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            double ref = 0.5 * sample(i, j, seed + 3);
            if constexpr (chain) {
                for (int l = 0; l < middle; ++l)
                    ref += product(i, l, seed) * sample(l, j, seed + 2);
            } else {
                ref += product(i, j, seed);
            }
            if (out(j, i) != ref) {
                std::fprintf(stderr, "FAIL %s[%d,%d]: got %.17g, expected %.17g\n",
                             name, i, j, static_cast<double>(out(j, i)), ref);
                std::exit(1);
            }
        }
    }
}

}  // namespace

int main() {
    // Run this guard in an RV64GC translation unit, before entering any RVV object.
    if (!(getauxval(AT_HWCAP) & (1UL << ('V' - 'A')))) {
        std::fputs("SKIP: Linux does not advertise the RISC-V V extension\n", stderr);
        return 77;
    }
#ifdef PR_RISCV_V_GET_CONTROL
    // A Linux thread can have V disabled even when the CPU supports it.
    const int state = prctl(PR_RISCV_V_GET_CONTROL, 0L, 0L, 0L, 0L);
    if (state >= 0 && (state & PR_RISCV_V_VSTATE_CTRL_CUR_MASK) == PR_RISCV_V_VSTATE_CTRL_OFF) {
        std::fputs("SKIP: Linux has disabled vector instructions for this thread\n", stderr);
        return 77;
    }
#endif
    unsigned long vlenb;
    asm volatile("csrr %0, 0xc22" : "=r"(vlenb));
    std::printf("VLEN=%lu\n", vlenb * 8);
    if (vlenb < 32) {
        std::fputs("SKIP: the X100 target requires VLEN >= 256\n", stderr);
        return 77;
    }
    check_target(rvv_add_i32_metadata());
    check_target(rvv_gemm_f32_metadata());
    check_target(rvv_2mm_f64_metadata());
    for (int seed : {1, 7}) {
        check_add(seed);
        check_matrix<float>(seed);
        check_matrix<double>(seed);
    }
    std::puts("PASS: 3 RVV kernels");
}
