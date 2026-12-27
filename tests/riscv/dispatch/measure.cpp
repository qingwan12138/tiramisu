// Timings for the complete dispatcher, including descriptor setup and copies.
// Reuse the same AOT entry points and views as the guarded correctness test.
#include "example.h"
#include <tiramisu/riscv_parallel.h>
#include <chrono>
#include <fstream>
#include <iterator>
#include <memory>
#include <sys/utsname.h>

#ifndef DYNAMIC_VALIDATE_ONLY
extern "C" const char dynamic_inputs[];
#endif

namespace {
constexpr int variants = 6, calls = 16, rounds = 24;
constexpr const char *requests[] = {"scalar", "r4g2", "r4g4", "r6g2", "automatic", "prepared"};
constexpr Layout dense{0,0,1};
constexpr Trial trials[] = {
    {48,96,64,dense}, {37,71,53,dense}, {7,17,5,dense}, {5,7,11,dense}, {19,37,17,{2,3,2}}
};
constexpr const char *names[] = {"full","residual","small","short","strided"};
constexpr int rotation[] = {0,1,5,2,4,3};
using Clock = std::chrono::steady_clock;

struct Work {
    int op;
    Trial t;
    View a, b;
    std::array<std::unique_ptr<View>, calls> outputs;
    std::vector<float> initial, expected;
    dynamic_options options[variants];
    std::string paths[variants];

    Work(int op, Trial shape)
        : op(op), t(shape), a(t.m,t.k,t.layout,false), b(t.k,t.n,t.layout,false) {
        const auto [m,n,k,layout] = t;
        for (auto &z : outputs) z.reset(new View(m,n,layout,false));
        initial.assign(outputs[0]->allocation.size, -999.f);
        expected = initial;
        for (int i=0; i<m; ++i) for (int l=0; l<k; ++l)
            a.at(i,l) = float((7*i + 5*l + 17) % 19 - 9)/4;
        for (int l=0; l<k; ++l) for (int j=0; j<n; ++j)
            b.at(l,j) = float((17*l + 11*j + 3) % 23 - 11)/4;
        a.allocation.protect();
        b.allocation.protect();
        for (int i=0; i<m; ++i) for (int j=0; j<n; ++j) {
            const int q = outputs[0]->index(i,j);
            // Scaled products are multiples of 1/32. A seed with an odd
            // numerator over 32 cannot equal half itself plus their sum.
            const float seed = float(i - 3*j + 1)/8 + 1.f/32;
            initial[q] = op == 1 ? seed : std::numeric_limits<float>::quiet_NaN();
            double value = op == 1 ? 0.5 * seed : 0;
            for (int l=0; l<k; ++l) {
                const double x = a.at(i,l), y = b.at(l,j);
                value += op == 2 ? (x-y)*(x-y) : op == 1 ? x*y*1.5 : x*y;
            }
            expected[q] = float(value);
            check(expected[q] == value, "inexact timing reference");
            check(op != 1 || expected[q] != initial[q], "unobservable seeded update");
        }
        for (int r=0; r<5; ++r) {
            auto &opt = options[r];
            opt.mode = !r ? sch::policy::original :
                       r == 4 ? sch::policy::automatic : sch::policy::explicit_tile;
            opt.contract = contract;
            opt.reads_initial_output = op == 1;
            if (r && r < 4) opt.tile = tiles[r];
        }
        options[5] = preselect_dynamic({m,n,k}, options[4]);
    }

    // Reset and compare outside the timer. Each member of the batch has an
    // independent destination, including its own copy of the initial C.
    int64_t batch(int r, int count, bool timing) {
        const int m = t.m, n = t.n, k = t.k;
        for (int j=0; j<count; ++j)
            std::copy(initial.begin(), initial.end(), outputs[j]->allocation.data());
        std::array<dynamic_result, calls> actual{};
        auto start = Clock::time_point{};
#ifndef DYNAMIC_VALIDATE_ONLY
        if (timing) start = Clock::now();
#endif
        for (int j=0; j<count; ++j) {
            actual[j] = dispatch_2d({m,n,k}, operands(a.v,b.v), outputs[j]->v, options[r],
                [&](const dynamic_result &d, std::array<const float *,2> src, float *out) {
                    return invoke(op, index_for(d), d, src, out, m,n,k);
                });
        }
        int64_t ns = 0;
#ifndef DYNAMIC_VALIDATE_ONLY
        if (timing) ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
#endif
        check(!timing || ns > 0, "invalid batch time");
        for (int j=0; j<count; ++j) {
            const auto &d = actual[j];
            check(!d.status, d.reason);
            const int v = index_for(d);
            const std::string path = d.path == dynamic_path::packed_scalar ? "packed" : requests[v];
            if (paths[r].empty()) paths[r] = path;
            check(paths[r] == path && (!v || d.vlen_bits >= 256), "path changed in batch");
            auto &out = outputs[j]->allocation;
            out.verify();
            check(std::equal(expected.begin(), expected.end(), out.data()), "wrong result or padding");
        }
        a.allocation.verify();
        b.allocation.verify();
        return ns;
    }
};

#ifndef DYNAMIC_VALIDATE_ONLY
bool eligible(int cpu) {
    return parallel_detail::pinned(cpu) && parallel_detail::online_x100(cpu) && rvv_bits() == 256;
}
std::string governor(int cpu) {
    std::ifstream input("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/cpufreq/scaling_governor");
    std::string value;
    check(bool(input >> value) && value != "unknown", "unavailable governor");
    return value;
}
#endif
}  // namespace

int main(int argc, char **argv) try {
#ifdef DYNAMIC_VALIDATE_ONLY
    if (argc != 1) return 2;
    if (rvv_bits() < 256) return 77;
    std::puts("op,shape,m,n,k,variant,path");
#else
    const bool timing = argc == 2 && !std::strcmp(argv[1],"--measure");
    if (argc != 1 && !timing) return 2;
    const int cpu = sched_getcpu();
    if (!eligible(cpu)) return 77;
    utsname os{};
    check(uname(&os) == 0, "uname");
    const auto gov = governor(cpu);
    const auto stamp = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    const auto id = std::to_string(stamp) + "-" + std::to_string(getpid());
    std::fprintf(stderr, "dynamic-cost-v1 %s %s %s %d %s %s %s\n", DYNAMIC_SHA, dynamic_inputs,
                 id.c_str(), cpu, os.release, gov.c_str(), timing ? "measure" : "verify");
    if (timing) std::puts("schema,commit,inputs,run,cpu,vlen_bits,kernel,governor,op,shape,m,n,k,"
                          "round,position,variant,path,calls,elapsed_ns");
    else std::puts("op,shape,m,n,k,variant,path");
#endif
    for (int op=0; op<3; ++op) for (size_t s=0; s<std::size(trials); ++s) {
        const auto t = trials[s];
        Work work(op,t);
        for (int r=0; r<variants; ++r) {
            work.batch(r,calls,false);
#ifndef DYNAMIC_VALIDATE_ONLY
            if (!timing)
#endif
                std::printf("%s,%s,%d,%d,%d,%s,%s\n", labels[op],names[s],t.m,t.n,t.k,
                            requests[r],work.paths[r].c_str());
        }
        check(work.paths[4] == work.paths[5], "prepared decision differs");
        std::fprintf(stderr, "PASS %s %s 6 paths x 16 outputs\n", labels[op],names[s]);
#ifndef DYNAMIC_VALIDATE_ONLY
        if (!timing) continue;
        for (int r=0; r<variants; ++r)
            for (int i=0; i<3; ++i) work.batch(r,1,false);
        int64_t times[rounds][variants]{};
        for (int i=0; i<rounds; ++i) for (int j=0; j<variants; ++j) {
            times[i][j] = work.batch((i + rotation[j]) % variants,calls,true);
            check(parallel_detail::pinned(cpu), "affinity changed");
        }
        for (int i=0; i<rounds; ++i) for (int j=0; j<variants; ++j) {
            const int r = (i + rotation[j]) % variants;
            std::printf("dynamic-cost-v1,%s,%s,%s,%d,256,%s,%s,%s,%s,%d,%d,%d,%d,%d,%s,%s,%d,%lld\n",
                        DYNAMIC_SHA,dynamic_inputs,id.c_str(),cpu,os.release,gov.c_str(),labels[op],names[s],
                        t.m,t.n,t.k,i+1,j+1,requests[r],work.paths[r].c_str(),calls,
                        static_cast<long long>(times[i][j]));
        }
#endif
    }
#ifndef DYNAMIC_VALIDATE_ONLY
    if (!eligible(cpu) || governor(cpu) != gov) return 77;
#endif
    if (std::fflush(stdout) || std::ferror(stdout)) return 1;
    std::fputs("PASS: 90 dynamic path checks\n",stderr);
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr,"FAIL: %s\n",e.what());
    return 1;
}
