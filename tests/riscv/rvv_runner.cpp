#include <HalideBuffer.h>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <type_traits>

#include "riscv_runtime.h"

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

template<typename T>
void check_matrix(int seed, bool fractional = false) {
    static_assert(std::numeric_limits<long double>::digits > std::numeric_limits<T>::digits);
    constexpr bool chain = std::is_same_v<T, double>;
    const char *name = chain ? "rvv_2mm_f64" : "rvv_gemm_f32";
    // Eighths give exact dot products. Elevenths exercise rounding and cancellation.
    auto sample = [fractional](int i, int j, int s) {
        const int numerator = (7 * i + 11 * j + i * j + s * 3) % 37 - 18;
        return static_cast<T>(numerator) / (fractional ? 11 : 8);
    };
    auto matrix = [&](int m, int n, int s) {
        Buffer<T> buf(n, m);
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < n; ++j)
                buf(j, i) = sample(i, j, s);
        return buf;
    };
    auto a = matrix(rows, inner, seed);
    auto b = matrix(inner, chain ? middle : cols, seed + 1);
    GuardedOutput<T, rows * cols> storage;
    Buffer<T> out(storage.data(), cols, rows);
    for (int i = 0; i < rows; ++i)
        for (int j = 0; j < cols; ++j)
            out(j, i) = static_cast<T>(sample(i, j, seed + 3));

    if constexpr (chain) {
        auto c = matrix(middle, cols, seed + 2);
        require(rvv_2mm_f64(a.raw_buffer(), b.raw_buffer(), c.raw_buffer(), out.raw_buffer()) == 0,
                name, "kernel error");
    } else {
        require(rvv_gemm_f32(a.raw_buffer(), b.raw_buffer(), out.raw_buffer()) == 0, name, "kernel error");
    }
    storage.check(name);

    // Bound the error by gamma_n times the sum of absolute products. Each
    // path has two multiplications and up to inner additions, then one more
    // multiply and middle additions in 2mm. Use epsilon (twice unit roundoff)
    // to include the much smaller long-double reference error.
    const int n = 2 + inner + (chain ? 1 + middle : 0);
    const long double nu = n * std::numeric_limits<T>::epsilon();
    const long double gamma = fractional ? nu / (1 - nu) : 0;
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            long double ref = 0.5L * sample(i, j, seed + 3);
            long double magnitude = std::abs(ref);
            for (int l = 0; l < (chain ? middle : 1); ++l) {
                const long double factor = chain ? sample(l, j, seed + 2) : 1;
                long double dot = 0;
                for (int k = 0; k < inner; ++k) {
                    const long double term = 1.5L * sample(i, k, seed) * sample(k, chain ? l : j, seed + 1);
                    dot += term;
                    magnitude += std::abs(term * factor);
                }
                ref += dot * factor;
            }
            const long double tolerance = gamma * magnitude;
            if (!std::isfinite(out(j, i)) || std::abs(out(j, i) - ref) > tolerance) {
                std::fprintf(stderr, "FAIL %s[%d,%d]: got %.17g, expected %.17Lg +/- %.4Lg\n",
                             name, i, j, static_cast<double>(out(j, i)), ref, tolerance);
                std::exit(1);
            }
        }
    }
}

}  // namespace

int main(int argc, char **argv) {
    const bool probe = argc == 2 && std::strcmp(argv[1], "--probe") == 0;
    if (argc != 1 && !probe) {
        std::fputs("Usage: check_rvv [--probe]\n", stderr);
        return 2;
    }
    // Run this guard in an RV64GC translation unit, before entering any RVV object.
    const unsigned bits = tiramisu::runtime::rvv_bits();
    std::printf("VLEN=%u\n", bits);
    if (probe) {
        if (bits == 256) return 0;
        std::fprintf(stderr, "SKIP: X100 probe requires VLEN=256, got VLEN=%u\n", bits);
        return 77;
    }
    if (bits < 256) {
        std::fputs("SKIP: the X100 target requires usable V with VLEN >= 256\n", stderr);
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
    check_matrix<float>(3, true);
    check_matrix<double>(3, true);
    std::puts("PASS: 3 RVV kernels");
}
