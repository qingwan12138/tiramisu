#include <HalideBuffer.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <sched.h>

#include "riscv_runtime.h"
#include "x100_cases.h"
#include "gemm_plain_scalar.o.h"
#include "gemm_plain_rvv.o.h"
#include "gemm_tiled_scalar.o.h"
#include "gemm_tiled_rvv.o.h"
#include "gemm_unrolled_scalar.o.h"
#include "gemm_unrolled_rvv.o.h"
#include "gemm_wide_plain_scalar.o.h"
#include "gemm_wide_plain_rvv.o.h"
#include "gemm_wide_tiled_scalar.o.h"
#include "gemm_wide_tiled_rvv.o.h"
#include "gemm_wide_unrolled_scalar.o.h"
#include "gemm_wide_unrolled_rvv.o.h"
#include "gemm_tail_plain_scalar.o.h"
#include "gemm_tail_plain_rvv.o.h"
#include "gemm_tail_tiled_scalar.o.h"
#include "gemm_tail_tiled_rvv.o.h"
#include "gemm_tail_unrolled_scalar.o.h"
#include "gemm_tail_unrolled_rvv.o.h"

using Halide::Runtime::Buffer;
using namespace x100_test;

namespace {

constexpr int shape_count = sizeof(shapes) / sizeof(shapes[0]);
struct Variant {
    const char *schedule;
    const char *isa;
    decltype(&gemm_plain_scalar) kernels[shape_count];
};

// Each row follows the order of shapes in x100_cases.h.
constexpr Variant variants[] = {
    {"plain", "scalar", {gemm_plain_scalar, gemm_wide_plain_scalar, gemm_tail_plain_scalar}},
    {"plain", "rvv", {gemm_plain_rvv, gemm_wide_plain_rvv, gemm_tail_plain_rvv}},
    {"tiled", "scalar", {gemm_tiled_scalar, gemm_wide_tiled_scalar, gemm_tail_tiled_scalar}},
    {"tiled", "rvv", {gemm_tiled_rvv, gemm_wide_tiled_rvv, gemm_tail_tiled_rvv}},
    {"unrolled", "scalar", {gemm_unrolled_scalar, gemm_wide_unrolled_scalar, gemm_tail_unrolled_scalar}},
    {"unrolled", "rvv", {gemm_unrolled_rvv, gemm_wide_unrolled_rvv, gemm_tail_unrolled_rvv}},
};
constexpr int count = sizeof(variants) / sizeof(variants[0]);
constexpr int rounds = 24, calls = 16;
static_assert(count == 6 && rounds % 12 == 0, "Use complete balanced cycles of six variants");
using Samples = std::array<double, rounds>;

struct Matrices {
    const int index;
    const Shape &shape = shapes[index];
    Buffer<float> a{shape.inner, shape.rows}, b{shape.cols, shape.inner};
    Buffer<float> c{shape.cols, shape.rows}, ref{shape.cols, shape.rows};

    explicit Matrices(int id) : index(id) {
        const int rows = shape.rows, cols = shape.cols, inner = shape.inner;
        // Even at K=96, all partial numerators fit in 96 * 41 * 44 < 2^24.
        auto left = [](int i, int k) { return (17 * i + 11 * k + i * k + 19) % 83 - 41; };
        auto right = [](int k, int j) { return (13 * k + 7 * j + 3 * k * j + 5) % 89 - 44; };
        for (int i = 0; i < rows; ++i)
            for (int k = 0; k < inner; ++k) a(k, i) = left(i, k) / 8.0f;
        for (int k = 0; k < inner; ++k)
            for (int j = 0; j < cols; ++j) b(j, k) = right(k, j) / 8.0f;
        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j < cols; ++j) {
                int sum = 0;
                for (int k = 0; k < inner; ++k) sum += left(i, k) * right(k, j);
                ref(j, i) = sum / 64.0f;
            }
        }
    }

    void run(const Variant &v) {
        if (v.kernels[index](a.raw_buffer(), b.raw_buffer(), c.raw_buffer()) != 0) {
            std::fprintf(stderr, "FAIL %s/%s/%s: kernel error\n", shape.name, v.schedule, v.isa);
            std::exit(1);
        }
    }

    void verify(const Variant &v) {
        // Detect missing writes, then detect accidental accumulation on reuse.
        c.fill(std::numeric_limits<float>::quiet_NaN());
        for (int pass = 1; pass <= 2; ++pass) {
            run(v);
            for (int i = 0; i < shape.rows; ++i) {
                for (int j = 0; j < shape.cols; ++j) {
                    if (c(j, i) != ref(j, i)) {
                        std::fprintf(stderr, "FAIL %s/%s/%s pass %d [%d,%d]: got %.9g, expected %.9g\n",
                                     shape.name, v.schedule, v.isa, pass, i, j, c(j, i), ref(j, i));
                        std::exit(1);
                    }
                }
            }
        }
    }
};

int pinned_cpu() {
    cpu_set_t set;
    if (sched_getaffinity(0, sizeof(set), &set) != 0 || CPU_COUNT(&set) != 1) return -1;
    const int cpu = sched_getcpu();
    return cpu >= 0 && CPU_ISSET(cpu, &set) ? cpu : -1;
}

// Match the launcher's per-CPU check even when the binary is used directly.
bool is_x100(int cpu) {
    std::ifstream compatible("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/of_node/compatible");
    std::string model;
    while (std::getline(compatible, model, '\0'))
        if (model == "spacemit,x100") return true;
    return false;
}

// Keep scalar and RVV adjacent. Alternate the first ISA, rotate schedules
// and reverse the schedule order after each set of six rounds.
int variant_at(int round, int position) {
    const int pair = position / 2;
    const int schedule = (round + (round / 6 % 2 ? 2 - pair : pair)) % 3;
    return 2 * schedule + (round + position) % 2;
}

struct Summary {
    double median, mad;
};

Summary summarize(Samples values) {
    auto median = [&] {
        std::sort(values.begin(), values.end());
        return (values[rounds / 2 - 1] + values[rounds / 2]) / 2;
    };
    const double center = median();
    for (double &x : values) x = std::abs(x - center);
    return {center, median()};
}

// Exercise the statistics and ordering on the untimed CI path as well.
bool check_plan() {
    Samples descending{};
    int visits[count][count]{};
    for (int r = 0; r < rounds; ++r) {
        descending[r] = rounds - r;
        bool seen[count]{};
        for (int p = 0; p < count; ++p) {
            const int id = variant_at(r, p);
            if (id < 0 || id >= count || seen[id]) return false;
            seen[id] = true;
            ++visits[id][p];
        }
    }
    for (const auto &row : visits)
        for (int n : row)
            if (n != rounds / count) return false;
    const auto s = summarize(descending);
    return s.median == (rounds + 1) / 2.0 && s.mad == rounds / 4.0;
}

using Batches = std::array<std::array<long long, count>, rounds>;

using Measurements = std::array<Batches, shape_count>;

void write_shape(const Shape &shape, const Batches &elapsed, int cpu, unsigned bits) {
    Samples samples[count]{};
    for (int r = 0; r < rounds; ++r) {
        for (int p = 0; p < count; ++p) {
            const int id = variant_at(r, p);
            const auto &v = variants[id];
            samples[id][r] = static_cast<double>(elapsed[r][p]) / calls;
            std::printf("%s,%d,%d,%d,sample,%s,%s,%d,%d,%d,%lld,%.6f,,,%d,%u\n",
                        shape.name, shape.rows, shape.cols, shape.inner, v.schedule, v.isa,
                        r + 1, p + 1, calls, elapsed[r][p], samples[id][r], cpu, bits);
        }
    }
    for (int id = 0; id < count; ++id) {
        const auto s = summarize(samples[id]);
        std::printf("%s,%d,%d,%d,summary,%s,%s,,,,,,%.6f,%.6f,%d,%u\n",
                    shape.name, shape.rows, shape.cols, shape.inner, variants[id].schedule,
                    variants[id].isa, s.median, s.mad, cpu, bits);
    }
}

void write_csv(const Measurements &elapsed, int cpu, unsigned bits) {
    std::puts("shape,m,n,k,kind,schedule,isa,round,position,calls,elapsed_ns,ns_per_call,"
              "median_ns,mad_ns,cpu,vlen_bits");
    for (int i = 0; i < shape_count; ++i) write_shape(shapes[i], elapsed[i], cpu, bits);
}

}  // namespace

#ifdef TIRAMISU_TEST_X100_CSV
// CI builds a separate entry point without the benchmark or its clock reads.
int main(int argc, char **argv) {
    if (argc > 2 || (argc == 2 && (std::strlen(argv[1]) != 1 || argv[1][0] < '0' || argv[1][0] > '3')))
        return 2;
    const int seed = argc == 2 ? argv[1][0] - '0' : 0;
    Measurements elapsed;
    for (int i = 0; i < shape_count; ++i)
        for (int r = 0; r < rounds; ++r)
            for (int p = 0; p < count; ++p)
                elapsed[i][r][p] = (1LL << 32) + 100000 * seed + 10000 * i + 100 * r + (r + 1) * (p + 1);
    write_csv(elapsed, seed ? 4 : 5, 256);
}
#else
static int benchmark(Matrices &m, int cpu, Batches &elapsed) {
    using Clock = std::chrono::steady_clock;
    for (const auto &v : variants)
        for (int i = 0; i < 3; ++i) m.run(v);

    for (int r = 0; r < rounds; ++r) {
        for (int p = 0; p < count; ++p) {
            const auto &v = variants[variant_at(r, p)];
            const auto start = Clock::now();
            for (int i = 0; i < calls; ++i) m.run(v);
            const auto delta = Clock::now() - start;
            elapsed[r][p] = std::chrono::duration_cast<std::chrono::nanoseconds>(delta).count();
            if (pinned_cpu() != cpu || elapsed[r][p] <= 0) {
                std::fputs("FAIL: changed CPU affinity or invalid elapsed time\n", stderr);
                return 1;
            }
        }
    }

    return 0;
}

int main(int argc, char **argv) {
    const bool measure = argc == 2 && std::strcmp(argv[1], "--benchmark") == 0;
    if (argc != 1 && !measure) {
        std::fprintf(stderr, "Usage: %s [--benchmark]\n", argv[0]);
        return 2;
    }
    const unsigned bits = tiramisu::runtime::rvv_bits();
    const bool vector = bits >= 256;
    const int cpu = measure ? pinned_cpu() : -1;
    if (measure && (bits != 256 || cpu < 0 || !is_x100(cpu))) {
        std::fputs("SKIP: benchmark requires VLEN=256 and binding to one X100 CPU\n", stderr);
        return 77;
    }

    if (!check_plan()) {
        std::fputs("FAIL: invalid benchmark order or statistics\n", stderr);
        return 1;
    }
    std::array<Matrices, shape_count> matrices{Matrices(0), Matrices(1), Matrices(2)};
    const int step = vector ? 1 : 2;
    for (auto &m : matrices)
        for (int i = 0; i < count; i += step) m.verify(variants[i]);
    std::fprintf(measure ? stderr : stdout, "VLEN=%u\n%s\n", bits,
                 vector ? "PASS: 18 GEMM variants" : "PASS: 9 scalar GEMM variants");
    if (!measure) return 0;

    Measurements elapsed;
    for (auto &m : matrices)
        if (benchmark(m, cpu, elapsed[m.index])) return 1;
    // Defer all output and statistics until every shape has finished.
    write_csv(elapsed, cpu, bits);
    return 0;
}
#endif
