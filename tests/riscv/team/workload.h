#pragma once
#include <tiramisu/riscv_team.h>
#include <HalideBuffer.h>
#include "gemm_wide_plain_scalar.o.h"
#include "gemm_wide_plain_rvv.o.h"
#include "x100_cases.h"
#include "../coverage/matrix/guard.h"
#include <array>
#include <chrono>
#include <exception>
#include <iterator>

namespace demo {
using namespace tiramisu::runtime;
namespace detail = tiramisu::runtime::parallel_detail;
using CPUs = std::vector<int>;
using path = parallel_path;
using Kernel = decltype(&gemm_wide_plain_scalar);
using Guard = matrix::Buffer<float>;
enum class pattern { exact, fractional, ordered };
constexpr int slab=96, columns=128, depth=96, minimum=2, seed=17;
static_assert(x100_test::shapes[1].rows==slab && x100_test::shapes[1].cols==columns &&
              x100_test::shapes[1].inner==depth,"standard kit changed");

inline void require(bool ok, const char *what) {
    if (!ok) throw std::runtime_error(what);
}

inline std::string list(const CPUs &ids) {
    std::string text;
    for (int cpu:ids) {
        if (!text.empty()) text+='|';
        text+=std::to_string(cpu);
    }
    return text;
}

// Same serial AOT objects, descriptors, input formula and dyadic reference
// as parallel-v1. Timing uses a separate freshly poisoned C for every call.
struct data_set {
    const int blocks,rows;
    Guard a,b;
    std::vector<std::unique_ptr<Guard>> outputs;
    std::vector<double> expected,bound;

    data_set(int count, int copies, bool high, pattern kind=pattern::exact, int input_seed=seed)
        : blocks(count),rows(count*slab),a({rows,depth},high),b({depth,columns},high),
          expected(rows*columns),bound(rows*columns) {
        for (int i=0;i<copies;++i) outputs.emplace_back(new Guard({rows,columns},high));
        if (kind==pattern::ordered) {
            a.fill(0.f);
            b.fill(1.f);
            for (int i=0;i<rows;++i) {
                const auto q=i*depth+(i%2 ? depth-4 : 0);
                a[q]=0x1p24f;
                a[q+1]=1.f;
                a[q+2]=-0x1p24f;
                a[q+3]=float(7+i%13);
                std::fill_n(expected.data()+i*columns,columns,7+i%13);
            }
        } else {
            const bool fraction=kind==pattern::fractional;
            for (int i=0;i<rows;++i) for (int l=0;l<depth;++l)
                a[i*depth+l]=((17*i+11*l+i*l+input_seed)%83-41)/(fraction ? 13.f : 8.f);
            for (int l=0;l<depth;++l) for (int j=0;j<columns;++j)
                b[l*columns+j]=((13*l+7*j+3*l*j+input_seed)%89-44)/(fraction ? 17.f : 8.f);
            const double u=std::numeric_limits<float>::epsilon()/2;
            const double v=std::numeric_limits<double>::epsilon()/2;
            const double g=2*depth*u/(1-2*depth*u), h=depth*v/(1-depth*v);
            for (int i=0;i<rows;++i) for (int j=0;j<columns;++j) {
                double total=0,mass=0;
                for (int l=0;l<depth;++l) {
                    double term=double(a.data()[i*depth+l])*b.data()[l*columns+j];
                    total+=term;
                    mass+=std::abs(term);
                }
                expected[i*columns+j]=total;
                if (fraction) bound[i*columns+j]=mass*(g+h)/(1-h);
                else require(total==float(total),"inexact dyadic input");
            }
        }
        a.protect();
        b.protect();
    }

    void reset(int copies=1) {
        for (int j=0;j<copies;++j) outputs.at(j)->fill(std::numeric_limits<float>::quiet_NaN());
    }

    int apply(block_range r, Kernel body, int slot=0) {
        using Halide::Runtime::Buffer;
        Buffer<float> right(b.data(),columns,depth);
        auto *dest=outputs[slot]->data();
        for (auto block=r.begin;block<r.end;++block) {
            Buffer<float> left(a.data()+block*slab*depth,depth,slab);
            Buffer<float> out(dest+block*slab*columns,columns,slab);
            const int rc=body(left.raw_buffer(),right.raw_buffer(),out.raw_buffer());
            if (rc) return rc;
        }
        return 0;
    }

    void check(int copies=1) {
        a.verify(); b.verify();
        for (int j=0;j<copies;++j) {
            auto &out=*outputs.at(j);
            out.verify();
            for (int q=0;q<out.size;++q) {
                if (!(std::abs(out.data()[q]-expected[q])<=bound[q])) {
                    std::fprintf(stderr,"FAIL blocks=%d copy=%d row=%d column=%d got=%a want=%a\n",
                                 blocks,j,q/columns,q%columns,double(out.data()[q]),expected[q]);
                    throw std::runtime_error("numerical error");
                }
            }
        }
    }
};

inline void check_vector(parallel_result r, std::size_t count) {
    if (r.path!=path::vector || r.status || r.workers!=count) {
        std::fprintf(stderr,"FAIL expected=%zu actual=%zu path=%d status=%d\n",
                     count,r.workers,int(r.path),r.status);
        throw std::runtime_error("vector team failed");
    }
}

template<class Team>
void expect_scalar(Team &team, data_set &g, path expected, int cutoff=1) {
    std::atomic<int> scalar{0},vector{0};
    g.reset();
    auto result=team.run(g.blocks,
        [&](block_range r) { ++scalar; return g.apply(r,gemm_wide_plain_scalar); },
        [&](block_range) { ++vector; return -1; },cutoff);
    require(result.path==expected && result.workers==1 && !result.status &&
            scalar==1 && !vector,"wrong scalar call or unexpected vector entry");
    g.check();
}
} // namespace demo
