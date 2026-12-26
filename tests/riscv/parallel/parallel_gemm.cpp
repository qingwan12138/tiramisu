// Compile this caller, the fallback and the shared Halide runtime for RV64GC.
#include <tiramisu/riscv_parallel.h>
#include <HalideBuffer.h>
#include "gemm_wide_plain_scalar.o.h"
#include "gemm_wide_plain_rvv.o.h"
#include "x100_cases.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <vector>
#ifndef PARALLEL_VERIFY_ONLY
#include <chrono>
#include <sys/utsname.h>
extern "C" const char parallel_driver_sha256[];
#endif

namespace {
using namespace tiramisu::runtime;
using Halide::Runtime::Buffer;
using CPUs = std::vector<int>;
using Kernel = decltype(&gemm_wide_plain_scalar);
enum class Pattern { exact, fractional, ordered };
constexpr int slab = 96, n = 128, k = 96, seed = 17, minimum = 2;
static_assert(x100_test::shapes[1].rows == slab && x100_test::shapes[1].cols == n &&
              x100_test::shapes[1].inner == k, "X100 wide kernel changed");

void require(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}

class Guard {
    size_t page, bytes;
    char *base;
public:
    float *data;
    Guard(size_t count, bool high) {
        const long size = sysconf(_SC_PAGESIZE);
        require(size > 0, "page size");
        page = size;
        const size_t used = count * sizeof(float);
        bytes = (used + page - 1) / page * page;
        base = static_cast<char *>(mmap(nullptr, bytes + 2 * page, PROT_NONE,
                                        MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
        require(base != MAP_FAILED, "guard allocation");
        if (mprotect(base + page, bytes, PROT_READ | PROT_WRITE)) {
            munmap(base, bytes + 2 * page);
            throw std::runtime_error("guard protection");
        }
        data = reinterpret_cast<float *>(base + page + (high ? bytes - used : 0));
    }
    Guard(const Guard &) = delete;
    ~Guard() { munmap(base, bytes + 2 * page); }
    void readonly() { require(!mprotect(base + page, bytes, PROT_READ), "read-only input"); }
};

// A[(96 * blocks),96] and B[96,128] produce C[(96 * blocks),128].
// Each slab starts on a separate cache line. No worker shares mutable
// descriptors, even for B. The AOT kernel owns the full ordered K loop.
struct Gemm {
    const int blocks, m;
    Guard a, b, c;
    std::vector<double> ref, bound;

    Gemm(int count, bool high, Pattern pattern = Pattern::exact, int input_seed = seed)
        : blocks(count), m(count * slab), a(m * k, high), b(k * n, high), c(m * n, high),
          ref(m * n), bound(m * n) {
        if (pattern == Pattern::ordered) {
            // FP32 round-to-nearest-even drops the unit between +2^24
            // and -2^24. Reassociation can add it to the final term.
            // Test both ends of K in each slab with a nonzero result.
            std::fill_n(a.data, m*k, 0.f);
            std::fill_n(b.data, k*n, 1.f);
            for (int i = 0; i < m; ++i) {
                const int base = i*k + (i % 2 ? k - 4 : 0);
                a.data[base] = 16777216.f;
                a.data[base+1] = 1.f;
                a.data[base+2] = -16777216.f;
                a.data[base+3] = float(7 + i % 13);
                std::fill_n(ref.data() + i*n, n, 7 + i % 13);
            }
            a.readonly();
            b.readonly();
            reset();
            return;
        }
        const bool fractional = pattern == Pattern::fractional;
        for (int i = 0; i < m; ++i)
            for (int l = 0; l < k; ++l)
                a.data[i*k+l] = ((17*i + 11*l + i*l + input_seed) % 83 - 41) / (fractional ? 13.f : 8.f);
        for (int l = 0; l < k; ++l)
            for (int j = 0; j < n; ++j)
                b.data[l*n+j] = ((13*l + 7*j + 3*l*j + input_seed) % 89 - 44) / (fractional ? 17.f : 8.f);
        a.readonly();
        b.readonly();
        // Exact-data numerators stay below 96*41*44 < 2^24. For fractions
        // include the error of the double reference and its absolute sum.
        const double u = std::numeric_limits<float>::epsilon() / 2;
        const double v = std::numeric_limits<double>::epsilon() / 2;
        const double fp32 = 2*k*u / (1 - 2*k*u), fp64 = k*v / (1 - k*v);
        for (int i = 0; i < m; ++i) for (int j = 0; j < n; ++j) {
            double sum = 0, magnitude = 0;
            for (int l = 0; l < k; ++l) {
                const double term = double(a.data[i*k+l]) * b.data[l*n+j];
                sum += term;
                magnitude += std::abs(term);
            }
            ref[i*n+j] = sum;
            bound[i*n+j] = fractional ? magnitude * (fp32 + fp64) / (1 - fp64) : 0;
        }
        reset();
    }
    void reset() { std::fill_n(c.data, m*n, std::numeric_limits<float>::quiet_NaN()); }
    int run(block_range r, Kernel kernel) {
        Buffer<float> right(b.data, n, k);
        for (auto block = r.begin; block < r.end; ++block) {
            Buffer<float> left(a.data + block * slab * k, k, slab);
            Buffer<float> out(c.data + block * slab * n, n, slab);
            const int rc = kernel(left.raw_buffer(), right.raw_buffer(), out.raw_buffer());
            if (rc) return rc;
        }
        return 0;
    }
    void check() const {
        for (int q = 0; q < m * n; ++q) {
            if (!(std::abs(c.data[q] - ref[q]) <= bound[q])) {
                std::fprintf(stderr, "M=%d [%d,%d] got %.9g expected %.12g +/- %.9g\n",
                             m, q / n, q % n, c.data[q], ref[q], bound[q]);
                throw std::runtime_error("GEMM mismatch");
            }
        }
    }
};

void scalar_check(Gemm &g) {
    for (int pass = 0; pass < 2; ++pass) {
        g.reset();
        const auto result = parallel_x100_blocks(g.blocks, {},
            [&](block_range r) { return g.run(r, gemm_wide_plain_scalar); },
            [](block_range) { return -1; });
        require(result.path == parallel_path::unavailable && !result.status, "empty CPU set fallback");
        g.check();
    }
}

#ifdef PARALLEL_VERIFY_ONLY
// QEMU user mode can exercise the real per-thread HWCAP/policy/CSR sequence
// and both linked kernels. It cannot attest the host CPU model or K3 affinity.
int verify_only() {
    const unsigned bits = rvv_bits();
    for (auto pattern : {Pattern::exact, Pattern::fractional, Pattern::ordered}) {
        Gemm g(3, pattern == Pattern::fractional, pattern);
        scalar_check(g);
        for (bool reject_one : {true, false}) {
            for (int pass = 0; pass < 2; ++pass) {
                g.reset();
                std::atomic<int> vectors{0};
                auto scalar = [&](block_range r) { return g.run(r, gemm_wide_plain_scalar); };
                auto vector = [&](block_range r) {
                    ++vectors;
                    return g.run(r, gemm_wide_plain_rvv);
                };
                auto result = parallel_detail::dispatch(g.blocks, 2, 1, scalar, vector,
                    [&](size_t i) { return rvv_bits() >= 256 && !(reject_one && i == 1); },
                    [](size_t) { return true; }, parallel_detail::start_thread{});
                const bool enabled = bits >= 256 && !reject_one;
                require(!result.status && vectors == (enabled ? 2 : 0) &&
                        result.path == (enabled ? parallel_path::vector : parallel_path::preflight),
                        "per-thread capability dispatch");
                g.check();
            }
        }
    }
    std::fprintf(stderr, "PASS: verification-only AOT GEMM VLEN=%u path=%s\n",
                 bits, bits >= 256 ? "rvv" : "scalar");
    return 0;
}
#else

using Clock = std::chrono::steady_clock;
using Nanos = std::chrono::nanoseconds;
struct alignas(64) Active { long long ns = 0; };

parallel_result execute(Gemm &g, const CPUs &cpus, Active *times = nullptr) {
    auto serial = [&](block_range r) { return g.run(r, gemm_wide_plain_scalar); };
    auto vector = [&](block_range r) {
        if (!times) return g.run(r, gemm_wide_plain_rvv);
        auto start = Clock::now();
        int status = g.run(r, gemm_wide_plain_rvv);
        times[r.worker].ns += std::chrono::duration_cast<Nanos>(Clock::now() - start).count();
        return status;
    };
    return parallel_x100_blocks(g.blocks, cpus, serial, vector, minimum);
}

void require_vector(parallel_result result, size_t workers) {
    if (result.path != parallel_path::vector || result.status || result.workers != workers) {
        std::fprintf(stderr, "Requested=%zu actual=%zu path=%d status=%d\n",
                     workers, result.workers, int(result.path), result.status);
        throw std::runtime_error("X100 team rejected or kernel failed");
    }
}

CPUs eligible() {
    CPUs result;
    for (int cpu : x100_cpus()) {
        auto noop = [](block_range) { return 0; };
        auto probe = parallel_x100_blocks(1, {cpu}, noop, noop);
        if (probe.path == parallel_path::vector && !probe.status) {
            result.push_back(cpu);
            std::fprintf(stderr, "CPU=%d compatible=spacemit,x100 VLEN=256\n", cpu);
        } else {
            std::fprintf(stderr, "SKIP: CPU=%d probe path=%d status=%d\n", cpu, int(probe.path), probe.status);
        }
    }
    return result;
}

std::vector<CPUs> matrix(const CPUs &cpus) {
    std::vector<CPUs> teams;
    for (size_t p : {1u, 2u, 4u}) {
        if (p > cpus.size()) {
            std::fprintf(stderr, "SKIP: %zu workers exceed the permitted X100 set\n", p);
            continue;
        }
        teams.emplace_back(cpus.begin(), cpus.begin() + p);
    }
    if (teams.back() != cpus) teams.push_back(cpus);
    return teams;
}

void verify(const std::vector<CPUs> &teams) {
    const auto &all = teams.back();
    for (bool high : {false, true}) for (auto pattern : {Pattern::exact, Pattern::fractional, Pattern::ordered}) {
        Gemm g(minimum * int(all.size()) + 1, high, pattern);
        scalar_check(g);
        for (const auto &cpus : teams) {
            for (int pass = 0; pass < 2; ++pass) {
                g.reset();
                require_vector(execute(g, cpus), cpus.size());
                g.check();
            }
            const char *name = pattern == Pattern::ordered ? "ordered-k" :
                               pattern == Pattern::fractional ? "fractional" : "exact";
            std::fprintf(stderr, "PASS: workers=%zu blocks=%d high=%d pattern=%s passes=2\n",
                         cpus.size(), g.blocks, high, name);
        }
    }
    Gemm small(minimum * int(all.size()) - 1, false);
    auto result = execute(small, all);
    require(result.path == parallel_path::small && !result.status, "small workload fallback");
    small.check();
    std::fprintf(stderr, "PASS: serial threshold=%d blocks per worker\n", minimum);

    Gemm repeated(minimum * int(all.size()), false);
    cpu_set_t inherited{};
    require(!sched_getaffinity(0, sizeof(inherited), &inherited), "read inherited mask");
    int excluded = 0;
    while (excluded < CPU_SETSIZE && CPU_ISSET(excluded, &inherited)) ++excluded;
    if (excluded < CPU_SETSIZE) {
        // bind_cpu must reject the second worker before sched_setaffinity.
        // It cannot widen the inherited mask even for a CPU that exists.
        std::atomic<int> entered{0};
        auto rejected = parallel_x100_blocks(repeated.blocks, {all.front(), excluded},
            [&](block_range r) { return repeated.run(r, gemm_wide_plain_scalar); },
            [&](block_range) { ++entered; return -1; });
        require(rejected.path == parallel_path::preflight && !rejected.status && !entered,
                "mixed allowed and excluded team");
        repeated.check();
        std::fprintf(stderr, "PASS: CPU=%d excluded, whole call scalar, zero vector entries\n", excluded);
    }
    for (size_t round = 0; round < 32; ++round) {
        const auto &cpus = teams[round % teams.size()];
        repeated.reset();
        require_vector(execute(repeated, cpus), cpus.size());
        repeated.check();
    }
    // Independent simultaneous callers. Split their masks if possible. They
    // never share a mutable descriptor, result, gate or Halide pool setting.
    const auto half = all.begin() + all.size() / 2;
    CPUs first(all.begin(), all.size() == 1 ? all.end() : half), second(half, all.end());
    auto concurrent = [](const CPUs &cpus, int input_seed) {
        Gemm g(minimum * int(cpus.size()) + 1, false, Pattern::exact, input_seed);
        for (int pass = 0; pass < 8; ++pass) {
            g.reset();
            require_vector(execute(g, cpus), cpus.size());
            g.check();
        }
    };
    std::exception_ptr failure;
    std::thread other([&] {
        try { concurrent(second, 31); } catch (...) { failure = std::current_exception(); }
    });
    try { concurrent(first, 7); } catch (...) { other.join(); throw; }
    other.join();
    if (failure) std::rethrow_exception(failure);
    std::fprintf(stderr, "PASS: 32 team restarts and 2 concurrent callers x 8\n");
}

#include "benchmark.h"

int board(bool timing) {
    cpu_set_t original{}, after{};
    require(!sched_getaffinity(0, sizeof(original), &original), "caller affinity");
    const auto cpus = eligible();
    if (cpus.empty()) {
        Gemm scalar(1, false);
        scalar_check(scalar);
        std::fputs("SKIP: no allowed online X100 with usable VLEN=256. Scalar GEMM passed.\n", stderr);
        return 77;
    }
    const auto teams = matrix(cpus);
    std::fprintf(stderr, "Commit=%s kit=%s driver=%s workers=%zu mode=%s\n", PARALLEL_COMMIT,
                 PARALLEL_KIT, parallel_driver_sha256, cpus.size(), timing ? "measure" : "verify");
    verify(teams);
    require(!sched_getaffinity(0, sizeof(after), &after) && CPU_EQUAL(&original, &after),
            "caller affinity changed");
    if (timing) measure(teams);
    std::fputs("PASS: X100 parallel GEMM\n", stderr);
    return 0;
}
#endif
}  // namespace

int main(int argc, char **argv) try {
#ifdef PARALLEL_VERIFY_ONLY
    (void)argv;
    if (argc != 1) return 2;
    return verify_only();
#else
    const bool timing = argc == 2 && std::strcmp(argv[1], "--measure") == 0;
    if (argc != 1 && !timing) return 2;
    return board(timing);
#endif
} catch (const std::exception &error) {
    std::fprintf(stderr, "FAIL: %s\n", error.what());
    return 1;
}
