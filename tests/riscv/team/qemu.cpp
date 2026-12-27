// Validation only. This program does not consult the host device tree and
// never establishes X100 identity. The board executable uses team_policy.
#include "workload.h"

namespace {
using namespace demo;
struct test_policy {
    bool *reject;
    bool exact;
    bool allowed(const CPUs &) const { return true; }
    bool bind(int) const { return true; }
    bool valid(int) const { return exact ? rvv_bits()==256 : rvv_bits()>=256; }
    bool ready(int cpu) const { return valid(cpu) && !(cpu==1 && *reject); }
};
}

int main(int argc, char **) try {
    if (argc!=1) return 2;
    const auto bits=rvv_bits();
    int vectors=0,scalars=0;
    for (bool exact : {true,false}) {
        bool reject=false;
        detail::reusable_team<test_policy,detail::start_thread> team({0,1},{&reject,exact},{});
        for (auto p:{pattern::exact,pattern::ordered,pattern::fractional}) {
            data_set g(5,1,p==pattern::fractional,p);
            for (bool deny:{false,false,true,false}) {
                reject=deny;
                if (deny || (exact ? bits!=256 : bits<256)) {
                    expect_scalar(team,g,path::preflight);
                    ++scalars;
                    continue;
                }
                std::atomic<int> entries{0};
                g.reset();
                auto r=team.run(g.blocks,[](block_range){return -1;},[&](block_range range) {
                    ++entries;
                    return g.apply(range,gemm_wide_plain_rvv);
                },minimum);
                check_vector(r,2);
                require(entries==2,"incomplete QEMU team");
                g.check();
                ++vectors;
            }
        }
    }
    std::printf("PASS: team verification VLEN=%u vector=%d scalar=%d\n",bits,vectors,scalars);
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr,"FAIL: %s\n",e.what());
    return 1;
}
