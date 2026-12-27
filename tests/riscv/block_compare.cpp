// Compile for RV64GC. Every call through the table has the same Halide ABI.
#include <HalideBuffer.h>
#include "riscv_runtime.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

#ifndef BLOCK_VERIFY_ONLY
#include <chrono>
#include <fstream>
#include <sched.h>
#include <string>
#include <sys/utsname.h>
#endif

using Halide::Runtime::Buffer;
using Kernel = int (*)(halide_buffer_t *, halide_buffer_t *, halide_buffer_t *);

#ifdef BLOCK_SELECTION
// Generated declarations and immutable shape / plan table.
#include "selection.inc"
#ifndef BLOCK_SELECTION_SCHEMA
#define BLOCK_SELECTION_SCHEMA "select-v1"
#endif
namespace {
#else
#define VARIANTS(F, S) F(S, plain) F(S, tiled) F(S, unrolled) F(S, r4g2) F(S, r4g4) F(S, r6g2)
#define DECL(S, V) extern "C" int block_##S##_##V(halide_buffer_t *, halide_buffer_t *, halide_buffer_t *);
VARIANTS(DECL, square)
VARIANTS(DECL, wide)
VARIANTS(DECL, tail)
VARIANTS(DECL, rect)
VARIANTS(DECL, odd)
VARIANTS(DECL, shortcol)
#undef DECL

namespace {
constexpr int variants = 6;
struct Shape {
    const char *name;
    int m, n, k;
    Kernel fn[variants];
};

#define PTR(S, V) block_##S##_##V,
#define NAME(S, V) #V,
constexpr const char *names[] = {VARIANTS(NAME, unused)};
constexpr Shape shapes[] = {
    {"square", 64, 64, 64, {VARIANTS(PTR, square)}},
    {"wide", 96, 128, 96, {VARIANTS(PTR, wide)}},
    {"tail", 36, 67, 52, {VARIANTS(PTR, tail)}},
    {"rect", 48, 80, 40, {VARIANTS(PTR, rect)}},
    {"odd", 37, 71, 53, {VARIANTS(PTR, odd)}},
    {"shortcol", 5, 7, 11, {VARIANTS(PTR, shortcol)}},
};
#undef NAME
#undef PTR
#undef VARIANTS
#endif

void require(bool ok, const char *message) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        std::exit(1);
    }
}

// Run twice to put the live bytes immediately next to either guard page.
class Guard {
    size_t page, bytes;
    char *mapping;
public:
    float *data;
    Guard(size_t count, bool end) {
        const long size = sysconf(_SC_PAGESIZE);
        require(size > 0, "page size");
        page = size;
        const size_t used = count * sizeof(float);
        bytes = (used + page - 1) / page * page;
        mapping = static_cast<char *>(mmap(nullptr, bytes + 2 * page, PROT_NONE,
                                           MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
        require(mapping != MAP_FAILED, "mmap");
        require(mprotect(mapping + page, bytes, PROT_READ | PROT_WRITE) == 0, "mprotect");
        data = reinterpret_cast<float *>(mapping + page + (end ? bytes - used : 0));
    }
    void readonly() {
        require(mprotect(mapping + page, bytes, PROT_READ) == 0, "read-only input");
    }
    Guard(const Guard &) = delete;
    ~Guard() { munmap(mapping, bytes + 2 * page); }
};

struct Case {
    const Shape &s;
    Buffer<float> a, b, c;
    const bool fractional;
    Case(const Shape &shape, float *A, float *B, float *C, bool frac)
        : s(shape), a(A, s.k, s.m), b(B, s.n, s.k), c(C, s.n, s.m), fractional(frac) {
        for (int i = 0; i < s.m; ++i)
            for (int l = 0; l < s.k; ++l)
                a(l, i) = ((17*i + 11*l + i*l + 19) % 83 - 41) / (frac ? 13.f : 8.f);
        for (int l = 0; l < s.k; ++l)
            for (int j = 0; j < s.n; ++j)
                b(j, l) = ((13*l + 7*j + 3*l*j + 5) % 89 - 44) / (frac ? 17.f : 8.f);
    }
    void run(int v) {
        if (s.fn[v](a.raw_buffer(), b.raw_buffer(), c.raw_buffer()) != 0) {
            std::fprintf(stderr, "FAIL block_%s_%s call\n", s.name, names[v]);
            std::exit(1);
        }
    }
#ifdef BLOCK_SELECTION
    void verify_order() {
        // (2^24 + 1) - 2^24 rounds to zero. Reversing the reduction or
        // combining the two large terms first can yield one instead.
        require(s.k >= 3, "order fixture");
        b.fill(1.f);
        for (int base : {0, s.k - 3}) {
            a.fill(0.f);
            for (int i = 0; i < s.m; ++i) {
                a(base, i) = 16777216.f;
                a(base + 1, i) = 1.f;
                a(base + 2, i) = -16777216.f;
            }
            for (int v = 0; v < variants; ++v) {
                c.fill(1.f);
                run(v);
                for (int i = 0; i < s.m; ++i)
                    for (int j = 0; j < s.n; ++j)
                        if (c(j, i) != 0.f) {
                            std::fprintf(stderr, "FAIL K order block_%s_%s offset=%d [%d,%d]\n",
                                         s.name, names[v], base, i, j);
                            std::exit(1);
                        }
            }
        }
    }
#endif
    void verify() {
        std::vector<double> ref(s.m * s.n), bounds(s.m * s.n);
        // For the exact inputs all partial numerators fit in 96*41*44 < 2^24.
        // Otherwise use the forward error bound for a separate multiply and add.
        const double u = std::numeric_limits<float>::epsilon() / 2;
        const double gamma = 2*s.k*u / (1 - 2*s.k*u);
        for (int i = 0; i < s.m; ++i) for (int j = 0; j < s.n; ++j) {
            double sum = 0, magnitude = 0;
            for (int l = 0; l < s.k; ++l) {
                const double term = double(a(l, i)) * b(j, l);
                sum += term;
                magnitude += std::abs(term);
            }
            ref[i*s.n + j] = sum;
            bounds[i*s.n + j] = fractional ? gamma * magnitude : 0;
        }
        for (int v = 0; v < variants; ++v) {
#ifdef BLOCK_VERIFY_ONLY
            std::fprintf(stderr, "Checking block_%s_%s fractional=%d\n", s.name, names[v], fractional);
#endif
            c.fill(std::numeric_limits<float>::quiet_NaN());
            for (int pass = 1; pass <= 2; ++pass) {
#ifdef BLOCK_SELECTION
                if (pass == 2) c.fill(std::numeric_limits<float>::quiet_NaN());
#endif
                run(v);
                for (int i = 0; i < s.m; ++i) for (int j = 0; j < s.n; ++j) {
                    const int q = i*s.n + j;
                    if (!(std::abs(c(j, i) - ref[q]) <= bounds[q])) {
                        std::fprintf(stderr, "FAIL block_%s_%s fractional=%d pass=%d [%d,%d]"
                                     " got %.9g expected %.12g +/- %.12g\n",
                                     s.name, names[v], fractional, pass, i, j, c(j,i), ref[q], bounds[q]);
                        std::exit(1);
                    }
                }
            }
        }
    }
};

#ifndef BLOCK_VERIFY_ONLY
int pinned_cpu() {
    cpu_set_t set;
    if (sched_getaffinity(0, sizeof(set), &set) || CPU_COUNT(&set) != 1) return -1;
    const int cpu = sched_getcpu();
    return cpu >= 0 && CPU_ISSET(cpu, &set) ? cpu : -1;
}

bool eligible(int cpu) {
    if (cpu < 0 || pinned_cpu() != cpu) return false;
    std::ifstream dt("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/of_node/compatible");
    std::string value;
    while (std::getline(dt, value, '\0'))
        if (value == "spacemit,x100") return tiramisu::runtime::rvv_bits() == 256;
    return false;
}

// A balanced Latin square. In a full cycle each ordered pair occurs once
// in consecutive positions and each kernel visits each position once.
constexpr int rounds = 24, calls = 16;
int order(int r, int p) {
    static_assert(variants % 2 == 0 && rounds % variants == 0);
    const int offset = p % 2 ? (p + 1) / 2 : variants - p / 2;
    return (r + offset) % variants;
}

int measure(int cpu) {
    using Clock = std::chrono::steady_clock;
#ifdef BLOCK_SELECTION
    const auto run_id = std::to_string(getpid()) + "-" +
        std::to_string(std::chrono::duration_cast<std::chrono::nanoseconds>(
            Clock::now().time_since_epoch()).count());
#endif
    constexpr int count = sizeof(shapes) / sizeof(shapes[0]);
    long long elapsed[count][rounds][variants]{};
    struct utsname uts;
    require(uname(&uts) == 0, "uname");
    std::ifstream gov("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/cpufreq/scaling_governor");
    std::string governor;
    if (!(gov >> governor)) governor = "unknown";
    for (int i = 0; i < count; ++i) {
        const Shape &s = shapes[i];
        Buffer<float> a(s.k, s.m), b(s.n, s.k), c(s.n, s.m);
        Case test(s, a.data(), b.data(), c.data(), false);
        test.verify();
#ifdef BLOCK_SELECTION
        // Each verification pass matched the exact dyadic oracle. Keep it
        // separate from the output shared by the measured calls.
        std::vector<float> reference(c.data(), c.data() + s.m * s.n);
#endif
        for (int v = 0; v < variants; ++v)
            for (int warmup = 0; warmup < 3; ++warmup) test.run(v);
        for (int r = 0; r < rounds; ++r) for (int p = 0; p < variants; ++p) {
            const int v = order(r, p);
#ifdef BLOCK_SELECTION
            c.fill(std::numeric_limits<float>::quiet_NaN());
#endif
            const auto start = Clock::now();
            for (int j = 0; j < calls; ++j) test.run(v);
            elapsed[i][r][p] = std::chrono::duration_cast<std::chrono::nanoseconds>(
                Clock::now() - start).count();
            require(pinned_cpu() == cpu && elapsed[i][r][p] > 0, "affinity or elapsed time");
#ifdef BLOCK_SELECTION
            require(std::equal(reference.begin(), reference.end(), c.data()), "batch result");
#endif
        }
    }
    if (!eligible(cpu)) return 77;
#ifdef BLOCK_SELECTION
    std::puts("schema,commit,plans,run,cpu,vlen_bits,kernel,governor,shape,m,n,k,choice,round,position,variant,calls,elapsed_ns");
#else
    std::puts("schema,commit,cpu,vlen_bits,kernel,governor,shape,m,n,k,round,position,variant,calls,elapsed_ns");
#endif
    for (int i = 0; i < count; ++i) {
        const Shape &s = shapes[i];
        for (int r = 0; r < rounds; ++r) for (int p = 0; p < variants; ++p)
#ifdef BLOCK_SELECTION
            std::printf(BLOCK_SELECTION_SCHEMA ",%s,%s,%s,%d,256,%s,%s,%s,%d,%d,%d,%s,%d,%d,%s,%d,%lld\n",
                        BLOCK_COMMIT, plans_digest, run_id.c_str(), cpu, uts.release,
                        governor.c_str(), s.name, s.m, s.n, s.k, s.choice,
#else
            std::printf("block-v1,%s,%d,256,%s,%s,%s,%d,%d,%d,%d,%d,%s,%d,%lld\n",
                        BLOCK_COMMIT, cpu, uts.release, governor.c_str(), s.name, s.m, s.n, s.k,
#endif
                        r+1, p+1, names[order(r,p)], calls, elapsed[i][r][p]);
    }
    return std::fflush(stdout) || std::ferror(stdout) ? 1 : 0;
}
#endif
}  // namespace

int main(int argc, char **argv) {
#ifdef BLOCK_VERIFY_ONLY
    (void)argv;
    if (argc != 1) return 2;
    const auto bits = tiramisu::runtime::rvv_bits();
    if (bits < 256) return 77;
    std::fprintf(stderr, "Verification only, VLEN=%u\n", bits);
#else
    const bool timing = argc == 2 && !std::strcmp(argv[1], "--measure");
    if (argc != 1 && !timing) return 2;
    const int cpu = pinned_cpu();
    if (!eligible(cpu)) return 77;
    std::fprintf(stderr, "Commit=%s CPU=%d VLEN=256 mode=%s\n",
                 BLOCK_COMMIT, cpu, timing ? "measure" : "verify");
#endif
    for (const auto &s : shapes) {
#ifdef BLOCK_SELECTION
        Buffer<float> x(s.k, s.m), y(s.n, s.k), z(s.n, s.m);
        Case(s, x.data(), y.data(), z.data(), false).verify_order();
#endif
        for (bool end : {false, true}) for (bool frac : {false, true}) {
            Guard a(s.m*s.k, end), b(s.k*s.n, end), c(s.m*s.n, end);
            Case test(s, a.data, b.data, c.data, frac);
            a.readonly();
            b.readonly();
            test.verify();
        }
        for (const auto name : names)
            std::fprintf(stderr, "PASS block_%s_%s exact+fractional start+end two passes\n", s.name, name);
    }
#ifdef BLOCK_SELECTION
    std::fprintf(stderr, "PASS: %zu AOT selections plans=%s\n",
                 variants * sizeof(shapes) / sizeof(shapes[0]), plans_digest);
#else
    std::fputs("PASS: 36 AOT kernels\n", stderr);
#endif
#ifndef BLOCK_VERIFY_ONLY
    if (!eligible(cpu)) return 77;
    if (timing) return measure(cpu);
#endif
    return 0;
}
