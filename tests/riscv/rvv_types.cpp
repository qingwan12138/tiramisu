#include <HalideBuffer.h>
#include <array>
#include <cstdint>
#include <cstdio>
#include <limits>

#include "riscv_runtime.h"
#include "rvv_add_i8.o.h"
#include "rvv_add_u16.o.h"
#include "rvv_add_i64.o.h"

using Halide::Runtime::Buffer;

template<typename T>
bool check(decltype(&rvv_add_i8) kernel, int64_t bias, int64_t scale) {
    constexpr int lanes = 32 / sizeof(T);
    constexpr int count = 2 * lanes + 3;
    constexpr T sentinel = std::numeric_limits<T>::max();
    alignas(64) std::array<T, count + 2 * lanes> storage;
    storage.fill(sentinel);
    Buffer<T> a(count), b(count), result(storage.data() + lanes, count);
    for (int i = 0; i < count; ++i) {
        a(i) = bias + (11 * i % 101 - 50) * scale;
        b(i) = bias / 4 + (7 * i % 61 - 30) * scale;
    }
    if (kernel(a.raw_buffer(), b.raw_buffer(), result.raw_buffer()) != 0) {
        std::fprintf(stderr, "FAIL: %d-lane addition returned an error\n", lanes);
        return false;
    }
    for (int i = -lanes; i < count + lanes; ++i) {
        const int64_t expected = i < 0 || i >= count ? sentinel :
            bias + bias / 4 + (11 * i % 101 + 7 * i % 61 - 80) * scale;
        if (storage[i + lanes] != expected) {
            std::fprintf(stderr, "FAIL: %d-lane addition or guard at index %d\n", lanes, i);
            return false;
        }
    }
    return true;
}

int main() {
    const unsigned bits = tiramisu::runtime::rvv_bits();
    std::printf("Integer VLEN=%u\n", bits);
    if (bits < 256) {
        std::fputs("SKIP: the X100 target requires usable V with VLEN >= 256\n", stderr);
        return 77;
    }
    // Exercise unsigned values above INT16_MAX and both halves of each int64_t.
    if (!check<int8_t>(rvv_add_i8, 0, 1) ||
        !check<uint16_t>(rvv_add_u16, 40000, 1) ||
        !check<int64_t>(rvv_add_i64, 0, (1LL << 40) + 1)) return 1;
    std::puts("PASS: 3 RVV integer widths");
}
