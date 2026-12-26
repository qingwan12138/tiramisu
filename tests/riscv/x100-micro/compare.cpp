// Independent test of a schedule hypothesis. Compile the driver for RV64GC.
#include <HalideBuffer.h>
#include "selected_aot.h"
#include "x100_cases.h"
#include <iterator>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sched.h>
#include <string>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

extern "C" void micro(int, int, const float*, const float*, float*);
using Halide::Runtime::Buffer;
using x100_test::shapes;
using Clock = std::chrono::steady_clock;
constexpr int rounds = 24, calls = 16;
constexpr const char* names[] = {"aot_plain", "4x16", "4x32", "6x16"};
static void require(bool ok, const char* label) {
    if (!ok) { std::fprintf(stderr, "FAIL %s\n", label); std::exit(1); }
}

// The microkernels specialize on both size and index. Reject incompatible kits.
static_assert(std::size(shapes) == 3 &&
              shapes[0].rows == 64 && shapes[0].cols == 64 && shapes[0].inner == 64 &&
              shapes[1].rows == 96 && shapes[1].cols == 128 && shapes[1].inner == 96 &&
              shapes[2].rows == 36 && shapes[2].cols == 67 && shapes[2].inner == 52,
              "Unexpected X100 GEMM shapes or order");

#ifndef MICRO_VERIFY_ONLY
static int pinned_cpu() {
    cpu_set_t cpus;
    if (sched_getaffinity(0, sizeof(cpus), &cpus) || CPU_COUNT(&cpus) != 1)
        return -1;
    const int cpu = sched_getcpu();
    return cpu >= 0 && CPU_ISSET(cpu, &cpus) ? cpu : -1;
}

static bool eligible(int cpu) {
    if (cpu < 0 || pinned_cpu() != cpu) return false;
    std::ifstream dt("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/of_node/compatible");
    std::string value;
    while (std::getline(dt, value, '\0'))
        if (value == "spacemit,x100") return tiramisu::runtime::rvv_bits() == 256;
    return false;
}

#endif

// Pin a complete matrix to one edge of a writable mapping. The opposite
// edge is tested in a second invocation. Use read-only A and B during tests.
struct Guard {
    size_t page, size;
    char *p;
    float *data;
    Guard(size_t count, bool end) {
        const long page_size = sysconf(_SC_PAGESIZE);
        require(page_size > 0, "page size");
        page = static_cast<size_t>(page_size);
        size_t bytes = count * sizeof(float);
        size = (bytes + page - 1) / page * page;
        p = static_cast<char*>(mmap(nullptr, size+2*page, PROT_NONE,
                                    MAP_PRIVATE|MAP_ANONYMOUS, -1, 0));
        require(p != MAP_FAILED, "mmap");
        require(!mprotect(p+page, size, PROT_READ|PROT_WRITE), "mprotect");
        data = reinterpret_cast<float*>(p+page+(end ? size-bytes : 0));
    }
    void readonly() { require(!mprotect(p+page, size, PROT_READ), "readonly"); }
    Guard(const Guard&) = delete;
    ~Guard() { munmap(p, size+2*page); }
};

struct Case {
    int id, m, n, k;
    Buffer<float> a, b, c;
    x100_local::Kernel chosen, scalar;
    Case(int s, float *A, float *B, float *C, bool fractional)
        : id(s), m(shapes[s].rows), n(shapes[s].cols), k(shapes[s].inner),
          a(A,k,m), b(B,n,k), c(C,n,m),
          chosen(x100_local::select(m,n,k)), scalar(x100_local::plan(m,n,k).scalar) {
        require(chosen && chosen == x100_local::plan(m,n,k).rvv && scalar, "AOT selection");
        for (int i=0;i<m;++i)
            for (int l=0;l<k;++l)
                a(l,i) = ((17*i + 11*l + i*l + 19)%83 - 41) / (fractional ? 13.f : 8.f);
        for (int l=0;l<k;++l)
            for (int j=0;j<n;++j)
                b(j,l) = ((13*l + 7*j + 3*l*j + 5)%89 - 44) / (fractional ? 17.f : 8.f);
    }
    void run(int variant) {
        if (variant <= 0) {
            const auto kernel = variant == 0 ? chosen : scalar;
            require(kernel(a.raw_buffer(), b.raw_buffer(), c.raw_buffer()) == 0, "AOT call");
        } else {
            micro(variant-1, id, a.data(), b.data(), c.data());
        }
    }
    void check(bool fractional) {
        std::vector<double> ref(m*n), bounds(m*n);
        const double eps = std::numeric_limits<float>::epsilon() / 2.0;
        const double gamma = 2*k*eps / (1.0-2*k*eps);
        for (int i=0;i<m;++i) for (int j=0;j<n;++j) {
            double sum=0, abs_sum=0;
            for (int l=0;l<k;++l) {
                const double term = double(a(l,i))*b(j,l);
                sum += term;
                abs_sum += std::abs(term);
            }
            ref[i*n+j] = sum;
            bounds[i*n+j] = fractional ? gamma*abs_sum : 0;
        }
        for (int v=-1;v<4;++v) {
            c.fill(std::numeric_limits<float>::quiet_NaN());
            for (int pass=0;pass<2;++pass) {
                run(v);
                for (int i=0;i<m;++i) for (int j=0;j<n;++j) {
                    const int q=i*n+j;
                    if (!(std::abs(c(j,i)-ref[q]) <= bounds[q])) {
                        std::fprintf(stderr, "FAIL shape=%d variant=%d pass=%d [%d,%d] %.9g ref=%.12g bound=%.12g\n",
                                     id,v,pass,i,j,c(j,i),ref[q],bounds[q]);
                        std::exit(1);
                    }
                }
            }
        }
    }
};

int main(int argc, char** argv) {
#ifdef MICRO_VERIFY_ONLY
    // Separate QEMU entry point. No timing code or board claims.
    if (argc != 1) return 2;
    if (tiramisu::runtime::rvv_bits() < 256) return 77;
#else
    const bool timing = argc==2 && !std::strcmp(argv[1],"--measure");
    if (argc>1 && !timing) return 2;
    const int cpu = pinned_cpu();
    if (!eligible(cpu)) {
        std::fputs("Pin to a single eligible X100 with VLEN=256.\n", stderr);
        return 77;
    }
#endif
    require(x100_local::select(36,66,52)==nullptr, "unsupported shape");
    for (int s=0;s<3;++s) {
        const auto &t=shapes[s];
        for (bool end : {false,true}) for (bool fractional : {false,true}) {
            Guard a(t.rows*t.inner,end), b(t.inner*t.cols,end), c(t.rows*t.cols,end);
            Case test(s,a.data,b.data,c.data,fractional);
            a.readonly();
            b.readonly();
            test.check(fractional);
        }
        std::fprintf(stderr,"PASS %s scalar+rvv AOT and 3 prototypes, exact+fractional, both guards, 2 passes\n", t.name);
    }
#ifdef MICRO_VERIFY_ONLY
    return 0;
#else
    if (!timing) return eligible(cpu) ? 0 : 77;
    long long elapsed[3][rounds][4]{};
    int order[rounds][4]{};
    for (int r=0;r<rounds;++r) for (int p=0;p<4;++p)
        order[r][p] = (r + ((r/4)%2 ? 3-p : p))%4;
    for (int s=0;s<3;++s) {
        const auto &t=shapes[s];
        Buffer<float> a(t.inner,t.rows), b(t.cols,t.inner), c(t.cols,t.rows);
        Case test(s,a.data(),b.data(),c.data(),false);
        test.check(false);
        for(int v=0;v<4;++v) for(int j=0;j<3;++j) test.run(v);
        for(int r=0;r<rounds;++r) for(int p=0;p<4;++p) {
            const int v=order[r][p];
            const auto start=Clock::now();
            for(int j=0;j<calls;++j) test.run(v);
            elapsed[s][r][p]=std::chrono::duration_cast<std::chrono::nanoseconds>(
                Clock::now()-start).count();
            require(pinned_cpu() == cpu && elapsed[s][r][p] > 0, "CPU affinity or elapsed time");
        }
    }
    if (!eligible(cpu)) return 77;
    std::puts("shape,round,position,version,calls,elapsed_ns,cpu,vlen_bits");
    for(int s=0;s<3;++s) for(int r=0;r<rounds;++r) for(int p=0;p<4;++p)
        std::printf("%s,%d,%d,%s,%d,%lld,%d,256\n",shapes[s].name,r+1,p+1,
                    names[order[r][p]],calls,elapsed[s][r][p],cpu);
    return std::fflush(stdout) || std::ferror(stdout) ? 1 : 0;
#endif
}
