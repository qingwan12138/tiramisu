// Compile the caller for RV64GC only. The wrapped Linux policy is per thread;
// the VLEN CSR, if reached, is real. No AOT vector body is needed to test
// the admission decision. The same source also runs as a no-V host test.
#include <tiramisu/riscv_dispatch.h>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <thread>

namespace rt = tiramisu::runtime;
namespace sch = tiramisu::schedule;
using path = rt::dynamic_path;
constexpr rt::dynamic_domain d{16,64,32};
constexpr sch::register_tile tile{3,2,false,true};
constexpr rt::dynamic_options options{sch::policy::automatic, {4,2},
    sch::cell_contract::independent_dense_no_alias, false, {}};

static void check(bool ok, const char *label) {
    if (!ok) {
        std::fprintf(stderr, "FAIL dispatch audit: %s\n", label);
        std::exit(1);
    }
}
namespace {
struct state {
    bool v = false;
    int current = 1, error = 0, caps = 0, controls = 0;
};
thread_local state policy;
std::atomic<bool> testing{false};
std::atomic<int> calls{0}, vectors{0};
int scalar() { return 1; }
int vector() { return 2; }
template<std::size_t N>
float *aligned(float (&storage)[N]) {
    void *base=storage;
    std::size_t bytes=sizeof(storage);
    return static_cast<float *>(std::align(32, (N-8)*sizeof(float), base, bytes));
}
}
#if defined(__linux__) && defined(__riscv) && __riscv_xlen == 64
constexpr bool rv = true;
extern "C" unsigned long __real_getauxval(unsigned long);
extern "C" unsigned long __wrap_getauxval(unsigned long key) {
    if (key != AT_HWCAP || !testing.load()) return __real_getauxval(key);
    ++policy.caps;
    return policy.v ? 1UL << ('V'-'A') : 0;
}
extern "C" int __wrap_prctl(int op, ...) {
    // Linux PR_RISCV_V_GET_CONTROL is 70, also with pre-RVV headers.
    if (op != 70 || !testing.load()) { errno=EINVAL; return -1; }
    ++policy.controls;
    errno=policy.error;
    return policy.current;
}
#else
constexpr bool rv = false;
#endif

int main(int argc, char **argv) {
    if (argc!=2) return 2;
    const int bits=std::atoi(argv[1]);
    check(!bits || (rv && (bits==128 || bits==256 || bits==512)), "actual VLEN argument");
    testing=true;
    policy={bits!=0,2};
    const auto catalog=rt::dynamic_variants::only({tile});
    const rt::linked_dynamic_options linked(catalog, options);
    const auto fixed=rt::preselect_linked_dynamic(d,linked);
    const auto old=rt::preselect_dynamic(d,options);
    check(fixed.mode==sch::policy::explicit_tile && fixed.linked.contains(fixed.tile) &&
          old.mode==sch::policy::explicit_tile && !policy.caps && !policy.controls,
          "preparation cached capability or selected no body");

    auto test=[&](state requested,int available) {
        policy=requested;
        float y[16*65+8]{}, x[16*64+8]{};
        auto *output=aligned(y), *input=aligned(x);
        check(output && input, "aligned buffers");
        const std::array<rt::projected_input,1> src{{
            {{input,16*64,0,16,64,64,1},rt::axis::row,rt::axis::column}
        }};
        const rt::matrix_view dst{output,16*65,0,16,64,64,1};
        const bool enabled=available>=256;
        const auto expected=enabled ? path::vector_tiles : path::scalar;
        errno=EDOM;
        const int choice=rt::select_x100_kernel(scalar,vector)();
        check(choice==(enabled?2:1) && errno==EDOM,"function pointer guard or errno");
        auto once=[&](const auto &plan,auto, float *out) {
            ++calls;
            check(plan.path==expected && int(plan.vlen_bits)==available,"thread state leaked");
            if (enabled) {
                ++vectors;
                check(plan.row_blocks==d.rows/plan.tile.rows &&
                      plan.col_blocks==d.cols/(8*plan.tile.groups), "block counts");
            }
            out[0]+=1;
            return 0;
        };
        for (const auto *o:{&fixed,&linked}) {
            auto run=rt::dispatch_linked_2d(d,src,dst,*o,once);
            check(!run.status && (!enabled || catalog.contains(run.tile)), "unlinked key");
        }
        for (const auto *o:{&old,&options})
            check(!rt::dispatch_2d(d,src,dst,*o,once).status,"legacy dispatch");
        const int expected_caps=rv ? 5 : 0;
        const int expected_controls=requested.v ? expected_caps : 0;
        check(policy.caps==expected_caps && policy.controls==expected_controls &&
              output[0]==4,"cached probe or callback replay");

        // Each path below is ineligible before the ISA check.
        auto no_vector=[](const auto &plan, auto, float *) {
            return (plan.path==path::scalar || plan.path==path::packed_scalar) ? 0 : 1;
        };
        auto layout=dst;
        layout.row_stride=65;
        auto packed=rt::dispatch_linked_2d(d,src,layout,fixed,no_vector);
        layout=dst;
        layout.offset=1;
        auto misaligned=rt::dispatch_linked_2d(d,src,layout,fixed,no_vector);
        auto limited=fixed;
        limited.resources.registers=1;
        auto budget=rt::dispatch_linked_2d(d,src,dst,limited,no_vector);
        auto alias=dst;
        alias.base=input;
        alias.capacity=16*64;
        auto bad=rt::dispatch_linked_2d(d,src,alias,fixed,no_vector);
        check(!packed.status && packed.path==path::packed_scalar &&
              !misaligned.status && misaligned.path==path::scalar &&
              !budget.status && budget.path==path::scalar && bad.status==-EINVAL &&
              policy.caps==expected_caps && policy.controls==expected_controls,
              "layout fallback, alias rejection or extra ISA query");
    };
    test({bits!=0,2},bits);
    std::thread second([&] {
        for (int i=0;i<8;++i) {
            test({true,1|(2<<2)},0); // current OFF, next ON
            test({true,-1,EACCES},0);
            test({true,0},0);
            test({false,2},0);
            if (bits) {
                test({true,2|(1<<2)},bits); // current ON, next OFF
                test({true,-1,EINVAL},bits); // legacy kernel with HWCAP V
            }
        }
    });
    for (int i=0;i<8;++i) test({bits!=0,2},bits);
    second.join();
    test({bits!=0,2},bits);
    testing=false;
    check(calls==4*(10+8*(bits?6:4)) && vectors==(bits>=256?104:0), "accounting");
    std::printf("PASS threads VLEN=%d calls=%d vector=%d\n",bits,calls.load(),vectors.load());
}
