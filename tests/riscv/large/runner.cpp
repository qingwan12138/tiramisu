// Reserve virtual address ranges only. Each operand touches a few pages.
#include <HalideRuntime.h>
#include <tiramisu/riscv_runtime.h>
#include <sys/mman.h>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <cstdio>
#include <algorithm>
#include <array>
#include <vector>
#if defined(__riscv)
#include <sys/auxv.h>
#if defined(TEST_RVV)
#include "entries-x100.h"
#else
#include "entries-rv64.h"
#endif
#else
#include "entries-host.h"
#endif

constexpr int side = 65536;
constexpr size_t pivot = size_t{1} << 31;
constexpr size_t space = pivot + size_t{side} * (side + 4);

struct view {
    uint8_t *start;
    halide_dimension_t dims[2] = {{0, side, 1, 0}, {0, side, side, 0}};
    halide_buffer_t buffer{};
    view() {
        start = static_cast<uint8_t *>(mmap(nullptr, space, PROT_READ | PROT_WRITE,
                                              MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0));
        if (start == MAP_FAILED) return;
        buffer.host = start + pivot;
        buffer.dimensions = 2;
        buffer.dim = dims;
        buffer.type = halide_type_of<uint8_t>();
    }
    ~view() {
        if (start != MAP_FAILED) munmap(start, space);
    }
    view(const view &) = delete;
    view &operator=(const view &) = delete;
};

using access_fn = int (*)(halide_buffer_t *, halide_buffer_t *, halide_buffer_t *);

bool affine(halide_buffer_t src, halide_buffer_t dst, access_fn fn,
            int32_t base, int32_t extent, int64_t (*reference)(int64_t)) {
    int32_t args[2] = {base, extent};
    halide_dimension_t pd{0,2,1,0}, sd{0,extent,1,0}, dd{0,32,1,0};
    halide_buffer_t param{};
    param.host = reinterpret_cast<uint8_t *>(args);
    param.type = halide_type_of<int32_t>();
    param.dimensions = src.dimensions = dst.dimensions = 1;
    param.dim = &pd;
    src.dim = &sd;
    dst.dim = &dd;
    for (int repeat : {0,1}) {
        args[0] = base + repeat;
        for (int i = 0; i < 32; ++i) {
            const int64_t index = reference(int64_t(args[0]) + i);
            if (index < 0 || index >= extent) return false;
            src.host[index] = uint8_t(index % 239 + repeat + 1);
            dst.host[i] = 250;
        }
        dst.host[32] = 251;
        if (fn(&param, &src, &dst) || dst.host[32] != 251) return false;
        for (int i = 0; i < 32; ++i) {
            const int64_t index = reference(int64_t(args[0]) + i);
            const int expected = int(index % 239 + repeat + 1);
            if (dst.host[i] != expected) {
                std::fprintf(stderr, "t=%d index=%lld expected=%d actual=%u\n",
                             args[0]+i, (long long)index, expected, unsigned(dst.host[i]));
                return false;
            }
        }
    }
    return true;
}

using square_fn = int (*)(halide_buffer_t *);
using pair_fn = int (*)(halide_buffer_t *, halide_buffer_t *);

template<typename T>
static halide_buffer_t wrap(T *data, halide_dimension_t *dims, int rank = 1) {
    halide_buffer_t result{};
    result.host = reinterpret_cast<uint8_t *>(data);
    result.type = halide_type_of<T>();
    result.dimensions = rank;
    result.dim = dims;
    return result;
}

// A zero-based physical loop must not narrow its logical induction variable.
// The narrow case uses 64-bit parameters with values inside the 32-bit contract.
template<typename Param, typename Counter>
static bool mixed_width(pair_fn run, bool fixed_four = false) {
    Param p[2]{};
    Counter out[39]{};
    halide_dimension_t a{0, 2, 1, 0}, b{0, 37, 1, 0};
    auto args = wrap(p, &a);
    auto dst = wrap(out + 1, &b);
    std::vector<int64_t> origins{0, -13, 17, 42001};
    if (sizeof(Counter) > 4) {
        origins.push_back(INT32_MIN);
        origins.push_back(INT32_MAX - 2);
        if (sizeof(Param) > 4) {
            origins.push_back(INT64_C(3000000001));
            origins.push_back(-INT64_C(3000000001));
        }
    }
    for (int64_t base : origins) for (int count : {-1, 0, 1, 2, 3, 4, 5, 7, 8, 9, 29, 33, 36, 37}) {
        if (fixed_four && count != 4) continue;
        std::fill_n(out, 39, -1);
        p[0] = static_cast<Param>(base);
        p[1] = count;
        if (run(&args, &dst)) return false;
        for (int i = -1; i <= 37; ++i) {
            const int64_t ref = i >= 0 && i < count ? (base + i) * (base + i) + 1 : -1;
            if (out[i + 1] != ref) {
                std::fprintf(stderr, "counter mismatch base=%lld count=%d offset=%d\n",
                             (long long)base, count, i);
                return false;
            }
        }
    }
    return true;
}

static bool ordered_tail(pair_fn run, bool predicate) {
    int32_t p[2]{}, data[3]{};
    halide_dimension_t a{0, 2, 1, 0}, b{0, 1, 1, 0};
    auto args = wrap(p, &a);
    auto dst = wrap(data + 1, &b);
    for (int base : {-30, -8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 8, 19}) {
        for (int count = -1; count <= 15; ++count) {
            p[0] = base;
            p[1] = count;
            int expected = data[1] = 7;
            for (int i = 0; i < count; ++i)
                if (!predicate || i % 3 != 1) expected = 3 * expected + i + 1;
            if (run(&args, &dst) || data[0] || data[1] != expected || data[2]) {
                std::fprintf(stderr, "ordered tail mismatch base=%d count=%d predicate=%d\n",
                             base, count, int(predicate));
                return false;
            }
        }
    }
    return true;
}

static bool duplicate_points() {
    int32_t x[12], y[7];
    halide_dimension_t a{0, 10, 1, 0}, b{0, 5, 1, 0};
    auto p = wrap(x + 1, &a);
    auto c = wrap(y + 1, &b);
    for (auto run : {aot::duppred, aot::dupshift, aot::dupmul}) {
        std::fill_n(x, 12, -99);
        std::fill_n(y, 7, -99);
        if (run(&p, &c) || x[0] != -99 || x[11] != -99 || y[0] != -99 || y[6] != -99)
            return false;
        for (int i = 0; i < 10; ++i)
            if (x[i+1] != (run == aot::duppred && i == 2 ? -99 : 10 + i)) return false;
        for (int i = 0; i < 5; ++i) {
            const int expected = run == aot::duppred ? (i == 1 ? -99 : 11 + i) :
                                 run == aot::dupshift ? 23 + 2*i : 10 + 2*i;
            if (y[i+1] != expected) return false;
        }
    }
    return true;
}

static bool grouped_tails() {
    int32_t data[3]{}, shape[2]{};
    halide_dimension_t a{0, 1, 1, 0}, b{0, 2, 1, 0};
    auto dst = wrap(data + 1, &a);
    auto param = wrap(shape, &b);
    if (aot::duofixed(&dst) || data[0] || data[1] != 398574 || data[2]) return false;
    for (int m = 0; m <= 7; ++m) for (int n = 0; n <= 7; ++n) {
        if (m * n > 15) continue; // Keep all signed intermediates representable.
        shape[0] = m;
        shape[1] = n;
        int expected = data[1] = 0;
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < n; ++j) expected = expected * 3 + i * 7 + j + 1;
        if (aot::duodynamic(&param, &dst) || data[0] || data[1] != expected || data[2]) {
            std::fprintf(stderr, "nested tail %dx%d: got %d expected %d\n", m, n, data[1], expected);
            return false;
        }
    }
    return true;
}

static bool origins() {
    int32_t data[6], param;
    halide_dimension_t a{0, 4, 1, 0}, b{0, 1, 1, 0};
    auto dst = wrap(data + 1, &a);
    auto arg = wrap(&param, &b);
    auto check = [&](int first) {
        if (data[0] != -99 || data[5] != -99) return false;
        for (int i = 0; i < 4; ++i) if (data[i+1] != first + i) return false;
        std::fill_n(data, 6, -99);
        return true;
    };
    std::fill_n(data, 6, -99);
    if (aot::end32(&dst) || !check(0) ||
        aot::bufpos(&dst) || !check(15) || aot::bufneg(&dst) || !check(5)) return false;
    for (int upper : {INT32_MIN + 3, -17, 0, 31, INT32_MAX}) {
        param = upper;
        if (aot::bound32(&arg, &dst) || !check(upper - 3)) return false;
    }
    for (int base : {-10000, -5, 0, 5, 11003}) {
        param = base;
        if (aot::bufoffset(&arg, &dst) || !check(base + 10)) return false;
    }
    return true;
}

static bool consumers(std::initializer_list<pair_fn> variants) {
    int32_t producer[7], consumer[7];
    halide_dimension_t d{0, 5, 1, 0};
    auto a = wrap(producer + 1, &d);
    auto b = wrap(consumer + 1, &d);
    for (auto run : variants) {
        std::fill_n(producer, 7, -99);
        std::fill_n(consumer, 7, -99);
        if (run(&a, &b)) return false;
        for (int i = -1; i <= 5; ++i) {
            const bool live = i >= 0 && i < 5;
            if (producer[i+1] != (live ? i + 10 : -99) || consumer[i+1] != (live ? i + 110 : -99)) {
                std::fprintf(stderr, "consumer saw stale producer at %d: %d\n", i, consumer[i+1]);
                return false;
            }
        }
    }
    return true;
}

static bool wide_parameter() {
    int64_t base;
    int32_t src[]{11, 20, 35, -31, 46, 97, -1}, out[6];
    halide_dimension_t a{0, 1, 1, 0}, b{0, 7, 1, 0}, c{0, 4, 1, 0};
    auto p = wrap(&base, &a);
    auto in = wrap(src, &b);
    auto dst = wrap(out + 1, &c);
    for (int64_t origin : {INT64_C(4294967296), -INT64_C(4294967296), INT64_C(2147483646),
                           -INT64_C(2147483650), INT64_C(13), -INT64_C(3)}) {
        base = origin;
        std::fill_n(out, 6, -99);
        if (aot::modulo(&p, &in, &dst) || out[0] != -99 || out[5] != -99) return false;
        for (int i = 0; i < 4; ++i) {
            const int k = int(((origin + i) % 7 + 7) % 7);
            if (out[i+1] != src[k]) {
                std::fprintf(stderr, "modulo index mismatch origin=%lld i=%d expected=%d actual=%d\n",
                             (long long)origin, i, src[k], out[i+1]);
                return false;
            }
        }
    }
    return true;
}

static bool temporaries(std::initializer_list<pair_fn> variants) {
    int32_t input[77], out[79];
    halide_dimension_t shape[]{{0, 11, 1, 0}, {0, 7, 11, 0}};
    auto src = wrap(input, shape, 2);
    auto dst = wrap(out + 1, shape, 2);
    for (auto run : variants) {
        for (int pass : {1, 2}) {
            for (int k = 0; k < 77; ++k) input[k] = pass * (k * k + 3) - 500;
            std::fill_n(out, 79, INT32_MIN);
            if (run(&src, &dst) || out[0] != INT32_MIN || out[78] != INT32_MIN) return false;
            for (int i = 0; i < 7; ++i) {
                auto value = [&](int j) { return 3 * input[11 * i + j] + i - j; };
                for (int j = 0; j < 11; ++j) {
                    const int expected = 2 * value(j) + (j ? value(j - 1) : 0) +
                                         (j == 10 ? 0 : value(j + 1));
                    if (out[i * 11 + j + 1] != expected) {
                        std::fprintf(stderr, "temporary mismatch pass=%d row=%d col=%d\n", pass, i, j);
                        return false;
                    }
                }
            }
        }
    }
    return true;
}

static bool parameters(int (*run)(halide_buffer_t *, halide_buffer_t *, halide_buffer_t *)) {
    int32_t p[3], result[42];
    std::vector<int32_t> src(100 * 224);
    halide_dimension_t args{0, 3, 1, 0};
    halide_dimension_t shape[]{{0, 224, 1, 0}, {0, 100, 224, 0}};
    halide_dimension_t out[]{{0, 10, 1, 0}, {0, 4, 10, 0}};
    auto params = wrap(p, &args);
    auto source = wrap(src.data(), shape, 2);
    auto dst = wrap(result + 1, out, 2);
    for (int rows : {1, 3, 4}) for (int r : {0, 5, 90}) for (int s : {0, 7, 31}) {
        p[0] = rows;
        p[1] = r;
        p[2] = s;
        std::fill_n(result, 42, -1);
        // A different, nonlinear pattern on each call exposes swapped axes,
        // lost coefficients and the accidental reuse of a previous result.
        for (int k = 0; k < 100 * 224; ++k) src[k] = k * k + r + s * rows;
        if (run(&params, &source, &dst) || result[0] != -1 || result[41] != -1) return false;
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 10; ++j) {
                const int32_t ref = i < rows ?
                    src[(i + r) * 224 + j + 3 * s + 1] +
                    src[(rows - 1 - i + r) * 224 + s + 3 + j + 2 * r] : -1;
                if (result[i * 10 + j + 1] != ref) {
                    std::fprintf(stderr, "subscript mismatch n=%d r=%d s=%d i=%d j=%d\n",
                                 rows, r, s, i, j);
                    return false;
                }
            }
    }
    return true;
}

static bool loops(square_fn square, pair_fn shifted, pair_fn paired, pair_fn parpair,
                  square_fn endpoint) {
    constexpr int64_t poison = INT64_C(0x514c2e3758);
    constexpr int n = 65537;
    std::vector<int64_t> values(n + 2, poison);
    halide_dimension_t length{0, n, 1, 0};
    auto dst = wrap(values.data() + 1, &length);
    if (square(&dst) || values[0] != poison || values[n + 1] != poison) return false;
    for (int64_t i = 0; i < n; ++i)
        if (values[i + 1] != i * i - n) return false;

    std::fill_n(values.data(), 6, poison);
    length.extent = 4;
    if (endpoint(&dst) || values[0] != poison || values[5] != poison) return false;
    for (int i = 0; i < 4; ++i)
        if (values[i + 1] != INT64_MAX - 3 + i) return false;

    int64_t bounds[2]{};
    halide_dimension_t args{0, 2, 1, 0};
    auto param = wrap(bounds, &args);
    length.extent = 33;
    for (int64_t base : {INT64_MIN, -INT64_C(4294967299), -INT64_C(7), INT64_C(2147483642),
                         INT64_C(4294967299), INT64_MAX - 33}) {
        for (int count : {0, 1, 17, 32, 33}) {
            std::fill_n(values.data(), 35, poison);
            bounds[0] = base;
            bounds[1] = base + count;
            if (shifted(&param, &dst)) return false;
            for (int i = -1; i <= 33; ++i) {
                const int64_t expected = i >= 0 && i < count ? base + i : poison;
                if (values[i + 1] != expected) {
                    std::fprintf(stderr, "i64 mismatch base=%lld count=%d offset=%d\n",
                                 (long long)base, count, i);
                    return false;
                }
            }
        }
    }

    int32_t side = 0;
    args.extent = 1;
    auto size = wrap(&side, &args);
    halide_dimension_t dims[]{{0, 17, 1, 0}, {0, 17, 17, 0}};
    int32_t matrix[17 * 17 + 2];
    auto result = wrap(matrix + 1, dims, 2);
    for (auto f : {paired, parpair}) {
        for (int k : {0, 1, 2, 3, 10, 11, 16, 17}) {
            side = k;
            std::fill_n(matrix, 17 * 17 + 2, -1);
            if (f(&size, &result) || matrix[0] != -1 || matrix[17 * 17 + 1] != -1) return false;
            for (int i = 0; i < 17; ++i)
                for (int j = 0; j < 17; ++j)
                    if (matrix[i * 17 + j + 1] != (i < k && j < k ? i * 101 + j : -1)) {
                        std::fprintf(stderr, "tile mismatch n=%d i=%d j=%d\n", k, i, j);
                        return false;
                    }
        }
    }
    return true;
}

// Vary which lower and upper constraints are active independently. The
// fifth choice ties all four bounds. Include empty and inverted intervals.
static bool multiple_limits() {
    constexpr int marker = -271;
    std::array<int32_t, 8> shape{};
    std::array<int32_t, 66> data;
    halide_dimension_t shape_dim{0, 8, 1, 0}, dst_dim{0, 64, 1, 0};
    halide_buffer_t args{}, dst{};
    args.type = dst.type = halide_type_of<int32_t>();
    args.dimensions = dst.dimensions = 1;
    args.dim = &shape_dim;
    dst.dim = &dst_dim;
    args.host = reinterpret_cast<uint8_t *>(shape.data());
    dst.host = reinterpret_cast<uint8_t *>(data.data() + 1);
    for (int a = 0; a <= 4; ++a) for (int b = 0; b <= 4; ++b)
    for (int len : {-1, 0, 1, 7, 8, 9, 17, 33, 55}) {
        const int lo = 5 + (a + b) % 4, end = lo + len;
        for (int j = 0; j < 4; ++j) {
            shape[j] = a == j || a == 4 ? lo : j;
            shape[j + 4] = b == j || b == 4 ? end : end + 1 + j;
        }
        const auto saved = shape;
        data.fill(marker);
        if (aot::limits(&args, &dst) || shape != saved) return false;
        for (int i = -1; i <= 64; ++i) {
            const int want = lo <= i && i < end ? i + 128 * lo + 16384 * (end - 1) : marker;
            if (data[i + 1] != want) {
                std::fprintf(stderr, "bounds lower=%d upper=%d len=%d at %d got=%d want=%d\n",
                             a, b, len, i, data[i + 1], want);
                return false;
            }
        }
    }
    return true;
}

// Exercise independent clipping at the start and end of each axis. Check
// every untouched cell, row padding, both canaries and the shape buffer.
static bool rectangles(int (*fn)(halide_buffer_t *, halide_buffer_t *), bool predicated) {
    constexpr int rows = 17, cols = 41, guard = 12, marker = -34121;
    std::array<int32_t, 4> shape{};
    std::array<int32_t, rows * cols + 2 * guard> data;
    halide_dimension_t args_dim{0, 4, 1, 0}, dims[] = {{0, cols, 1, 0}, {0, rows, cols, 0}};
    halide_buffer_t args{}, dst{};
    args.type = dst.type = halide_type_of<int32_t>();
    args.dimensions = 1;
    args.dim = &args_dim;
    args.host = reinterpret_cast<uint8_t *>(shape.data());
    dst.dimensions = 2;
    dst.dim = dims;
    dst.host = reinterpret_cast<uint8_t *>(data.data() + guard);
    int checked = 0;
    for (int b : {0, 1, -1, -8, 4, 100000003, -100000003})
    for (int d : {0, -1, 5, -11, 17, 268435461, -268435461})
    for (int m : {0, 1, 2, 3, 4, 5, 6, 7, 10, 14, 17})
    for (int n : {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 15, 16, 17, 19, 23, 24, 25, 29, 31, 32, 33, 37, 39, 40, 41}) {
        shape = {b, d, m, n};
        data.fill(marker);
        if (fn(&args, &dst) || shape != std::array<int32_t, 4>{b, d, m, n}) return false;
        for (int i = -guard; i < rows * cols + guard; ++i) {
            const int y = i / cols, x = i % cols;
            const bool written = i >= 0 && y < m && x < n && (!predicated || (x + y * 3) % 5 != 1);
            const int expected = written ? y * 259 + x * 3 + b - d : marker;
            if (data[i + guard] != expected) {
                std::fprintf(stderr, "rectangle predicate=%d origin=(%d,%d) shape=(%d,%d) index=%d got=%d want=%d\n",
                             predicated, b, d, m, n, i, data[i + guard], expected);
                return false;
            }
        }
        ++checked;
    }
    return checked == 14553;
}

int main(int argc, char **argv) {
    static_assert(sizeof(void *) == 8, "Requires a 64-bit address space");
    if (argc != 1) {
        if (argc != 2 || std::strcmp(argv[1], "--expect-no-v")) return 2;
#if defined(__riscv) && !defined(TEST_RVV)
        // Check the ISA exposed by QEMU, even if the thread cannot use V.
        const unsigned long hwcap = ::getauxval(AT_HWCAP);
        if (!(hwcap & (1ul << ('I' - 'A')))) return 1;
        if (hwcap & (1ul << ('V' - 'A'))) return 77;
#else
        return 2;
#endif
    }
#if defined(TEST_RVV)
    if (tiramisu::runtime::rvv_bits() < 256) return 77;
#endif
    const auto run = aot::copy;
    const auto folded = aot::folded;
    const auto symbolic = aot::symbolic;
    const auto past = aot::past;
    if (!loops(aot::square, aot::shifted, aot::paired, aot::parpair, aot::endpoint) ||
        !parameters(aot::params)) return 6;
    if (!temporaries({aot::atroot, aot::atrow, aot::atuse, aot::atbefore, aot::manual,
                      aot::atprior, aot::atpoint})) return 7;
    if (!consumers({aot::early, aot::late, aot::tailvec}) || !wide_parameter()) return 9;
    if (!duplicate_points()) return 10;
    if (!grouped_tails()) return 11;
    if (!origins()) return 12;
    if (!rectangles(aot::rectangle, false) || !rectangles(aot::clipped, true)) return 13;
    if (!multiple_limits()) return 14;
    if (!mixed_width<int32_t, int64_t>(aot::mixed) ||
        !mixed_width<int32_t, int64_t>(aot::parallel) ||
        !mixed_width<int64_t, int64_t>(aot::unrolled) ||
        !mixed_width<int64_t, int32_t>(aot::narrow) ||
        !mixed_width<int32_t, int64_t>(aot::fixedvec, true) ||
        !mixed_width<int64_t, int64_t>(aot::fixedunroll, true) ||
        !ordered_tail(aot::sequence, false) ||
        !ordered_tail(aot::conditional, true)) return 8;
    access_fn maps[] = {aot::quotient, aot::muldiv, aot::remainder, aot::negativeq};
    view a, b;
    if (!a.buffer.host || !b.buffer.host) { std::perror("mmap"); return 2; }
    int32_t width = side;
    halide_dimension_t dim{0, 1, 1, 0};
    halide_buffer_t param{};
    param.host = reinterpret_cast<uint8_t *>(&width);
    param.type = halide_type_of<int32_t>();
    param.dimensions = 1;
    param.dim = &dim;
    for (int mode : {0, 1, 2, 3}) for (int repeat : {0, 1}) {
        width = mode == 2 ? side - repeat : side;
        for (auto *view : {&a, &b}) {
            view->dims[0].extent = view->dims[1].stride = width;
            view->dims[1].extent = mode == 3 ? side + 4 : side;
        }
        const size_t src_row = size_t(mode == 3 ? side + 1 : side / 2 + 1) * width;
        const size_t dst_row = src_row + width;
        for (int i = 0; i < 33; ++i) {
            a.buffer.host[src_row+i] = 5 + 3*i + repeat;
            a.start[src_row-pivot+i] = 190;
            b.buffer.host[dst_row+i] = 233;
            b.start[dst_row-pivot+i] = 117;
        }
        const int code = mode == 2 ? symbolic(&param, &a.buffer, &b.buffer)
                                 : (mode == 3 ? past : mode ? folded : run)(&a.buffer, &b.buffer);
        if (code != 0) return 3;
        for (int i = 0; i < 33; ++i) {
            const int expected = i == 32 ? 233 : 5 + 3*i + repeat;
            if (b.buffer.host[dst_row+i] != expected || b.start[dst_row-pivot+i] != 117) {
                std::fprintf(stderr, "wide index mismatch mode=%d lane=%d expected=%d actual=%u prefix=%u\n",
                             mode, i, expected, unsigned(b.buffer.host[dst_row+i]),
                             unsigned(b.start[dst_row-pivot+i]));
                return 4;
            }
        }
    }
    std::puts("PASS: 64-bit dense offsets, literal, folded and symbolic, untouched prefix and end");
    if (!affine(a.buffer, b.buffer, maps[0], 33554432, 16777344, [](int64_t t) { return t/2; }) ||
        !affine(a.buffer, b.buffer, maps[1], 100000, 65536, [](int64_t t) { return (30011*t)/65537; }) ||
        !affine(a.buffer, b.buffer, maps[2], 100000, 65537, [](int64_t t) { return (30011*t)%65537; }) ||
        !affine(a.buffer, b.buffer, maps[3], -700000, 65536,
                [](int64_t t) { return 100003 + t/7 - (t%7 < 0); }))
        return 5;
    std::puts("PASS: exact affine quotient, product, remainder, negative floor and 4 GiB alias");
    std::puts("PASS: signed 64-bit loops, symbolic subscripts and guarded vector tiles");
    std::puts("PASS: root and row-local producer, temporary lifetime and both endpoints");
    std::puts("PASS: mixed-width parameters, shifted groups and ordered conditional tails");
    std::puts("PASS: 29106 clipped rectangular calls with independent signed origins");
    std::puts("PASS: 225 intervals with four lower and four upper bounds");
}
