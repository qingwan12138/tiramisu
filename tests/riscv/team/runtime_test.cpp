// Fault injection into the same synchronous state machine used on X100.
#include <tiramisu/riscv_team.h>
#include <array>
#include <atomic>
#include <cfenv>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace {
using namespace tiramisu::runtime;
namespace detail = parallel_detail;
using path = parallel_path;
using CPUs = std::vector<int>;
constexpr int count = 4, blocks = 17;

// Existing callers may use exhaustive switches with -Werror=switch.
[[maybe_unused]] bool is_parallel(path p) {
    switch (p) {
        case path::empty: case path::small: case path::unavailable:
        case path::startup: case path::preflight: return false;
        case path::vector: return true;
    }
    std::abort();
}

void check(bool ok, const char *message) {
    if (!ok) {
        std::fprintf(stderr,"FAIL: %s\n",message);
        std::abort();
    }
}

enum class fault { none, caller, launch, bind, probe, throws, before, after, kernel, exception };

struct state {
    fault fail = fault::none;
    std::atomic<int> started{0}, living{0}, probes{0};
    std::array<int,count> checked{};
    std::array<std::thread::id,count> owners{};
};

struct start {
    state *s;
    template<class Task>
    std::thread operator()(std::size_t index, Task task) const {
        if (s->fail == fault::launch && index == 2) throw std::runtime_error("launch");
        auto *track = s;
        return std::thread([track,task] {
            ++track->started;
            ++track->living;
            task();
            --track->living;
        });
    }
};

struct probe {
    state *s;
    bool allowed(const CPUs &) const { return s->fail != fault::caller; }
    bool bind(int cpu) const {
        s->owners[cpu] = std::this_thread::get_id();
        return cpu || s->fail != fault::bind;
    }
    bool ready(int cpu) const {
        ++s->probes;
        s->checked[cpu]=0;
        if (cpu == 1 && s->fail == fault::throws) throw std::runtime_error("probe");
        return cpu != 1 || s->fail != fault::probe;
    }
    bool valid(int cpu) const {
        const auto visit=++s->checked[cpu];
        check(std::this_thread::get_id()==s->owners[cpu], "worker lost its slot");
        return cpu != 1 || (s->fail != fault::before && !(s->fail==fault::after && visit==2));
    }
};
using engine = detail::reusable_team<probe,start>;
const CPUs cpus{3,1,0,2};

void faults() {
    state s;
    {
        engine team(cpus,probe{&s},start{&s});
        const auto caller=std::this_thread::get_id();
        for (fault f : {fault::none,fault::none,fault::caller,fault::probe,fault::launch,fault::bind,
                        fault::throws,fault::none,fault::before,fault::after,fault::kernel,
                        fault::exception,fault::none}) {
            s.fail = f;
            s.probes = 0;
            std::atomic<int> scalar{0},vector{0};
            std::array<std::atomic<int>,blocks> values;
            for (auto &v : values) v=3;
            auto serial = [&](block_range r) {
                check(std::this_thread::get_id()==caller && !r.begin && r.end==blocks && !r.worker,
                      "wrong scalar ownership");
                if (f != fault::caller) check(!s.living,"failed team still live");
                ++scalar;
                for (auto &v : values) ++v;
                return 0;
            };
            auto kernel = [&](block_range r) {
                check(s.probes==count && std::this_thread::get_id()==s.owners[cpus.at(r.worker)],
                      "incomplete preflight or wrong CPU order");
                ++vector;
                for (auto j=r.begin; j<r.end; ++j) ++values[j];
                if (f==fault::exception && r.worker==1) throw std::runtime_error("partial write");
                return f==fault::kernel && r.worker==1 ? -37 : 0;
            };
            const auto result=team.run(blocks,serial,kernel);
            if (f==fault::caller || f==fault::launch || f==fault::bind ||
                f==fault::throws || f==fault::probe) {
                check(result.path==(f==fault::launch ? path::startup : path::preflight) &&
                      result.workers==1 && !result.status && scalar==1 && !vector,"team fallback");
                if (f==fault::caller) check(!s.probes,"disallowed caller woke workers");
            } else {
                const int code=f==fault::kernel ? -37 : f==fault::exception ? -ECANCELED :
                               f==fault::none ? 0 : -EIO;
                check(result.path==path::vector && result.workers==count && result.status==code &&
                      !scalar && vector==(f==fault::before ? count-1 : count),"post-commit status or replay");
            }
            for (auto &v : values)
                check(v==4 || (f==fault::before && v==3),"initial value applied twice");
        }
    }
    check(!s.living,"destruction left a worker");
}

// A waiting submitter must be released after a partial start, a failed
// preflight, a throwing serial fallback or a committed worker failure.
void queued_failures() {
    constexpr int rounds = 8;
    state s;
    {
        engine team(cpus,probe{&s},start{&s});
        for (auto failure : {fault::launch, fault::throws, fault::exception}) {
            s.fail = failure;
            std::atomic<int> scalar{0}, vector{0};
            const auto expected = failure == fault::launch ? path::startup :
                                  failure == fault::throws ? path::preflight : path::vector;
            auto submit = [&] {
                for (int i=0; i<rounds; ++i) {
                    auto result = team.run(blocks, [&](block_range) -> int {
                        check(!s.living, "overlap with partial team or next job");
                        ++scalar;
                        throw std::runtime_error("serial");
                    }, [&](block_range r) {
                        ++vector;
                        if (r.worker == 1) throw std::runtime_error("worker");
                        return 0;
                    });
                    check(result.path == expected && result.status == -ECANCELED,
                          "queued failure lost its status");
                }
            };
            std::thread other(submit);
            submit();
            other.join();
            check(!s.living && scalar == (expected == path::vector ? 0 : 2*rounds) &&
                  vector == (expected == path::vector ? 2*rounds*count : 0),
                  "queued error replayed work or leaked workers");
        }
        s.fail = fault::none;
        const auto ok = team.run(blocks, [](block_range) { return -1; },
                                 [](block_range) { return 0; });
        check(ok.path == path::vector && !ok.status, "team could not restart");
    }
    check(!s.living,"failed queue left a worker");
}

void concurrent() {
    state s,other;
    {
        engine team(cpus,probe{&s},start{&s});
        engine second(cpus,probe{&other},start{&other});
        std::atomic<int> nested{0};
        auto submit = [&](int seed) {
            for (int turn=0; turn<48; ++turn) {
                std::array<int,blocks> out;
                out.fill(seed);
                auto serial = [](block_range) { return -1; };
                auto work = [&](block_range r) {
                    for (auto j=r.begin;j<r.end;++j) out[j]+=turn+1;
                    if (r.worker==0) {
                        auto local = [&](block_range sub) {
                            check(!sub.begin && sub.end==9 && !sub.worker,"wrong nested range");
                            ++nested;
                            return 0;
                        };
                        for (auto *inside : {&team,&second}) {
                            auto res=inside->run(9,local,serial);
                            check(res.path==path::preflight && !res.status,"nested call blocked");
                        }
                        const auto once=parallel_x100_blocks(9,cpus,local,serial);
                        check(once.path==path::preflight && !once.status,"nested fresh launch");
                    }
                    return 0;
                };
                auto res=team.run(blocks,serial,work);
                check(res.path==path::vector && !res.status,"concurrent submission");
                for (int value:out) check(value==seed+turn+1,"submission crossed jobs");
            }
        };
        std::thread caller(submit,17);
        submit(73);
        caller.join();
        check(s.started==count && s.probes==count*96 && nested==96*3 &&
              !other.started,"unexpected restart, cached preflight or nested workers");
        const int modes[] = {FE_DOWNWARD,FE_UPWARD,FE_TONEAREST};
        const int original=std::fegetround();
        for (int mode:modes) {
            check(!std::fesetround(mode),"caller rounding mode");
            auto fp = [&](block_range) {
                if (std::fegetround()!=mode) return -3;
                return std::fesetround(FE_TOWARDZERO);
            };
            const auto res=team.run(blocks,[](block_range){return -1;},fp);
            check(!res.status && std::fegetround()==mode,"stale worker floating-point state");
        }
        check(!std::fesetround(original),"restore rounding mode");
    }
    check(!s.living && !other.living,"concurrent cleanup");
}

void public_policy() {
    CPUs ids{3,1,0,2};
    x100_team team(ids);
    ids.clear();
    check(team.cpus()==cpus, "CPU list not retained");
    auto serial = [](block_range){return -29;};
    auto bad = [](block_range){std::abort(); return 0;};
    const auto zero=team.run(0,bad,bad);
    check(zero.path==path::empty && !zero.status && !zero.workers,"empty");
    const auto small=team.run(7,serial,bad,2);
    check(small.path==path::small && small.status==-29 && small.workers==1,"small");
    for (const auto &invalid:{CPUs{},CPUs{-1},CPUs{3,3}}) {
        x100_team user(invalid);
        const auto result=user.run(16,serial,bad);
        check(result.path==path::unavailable && result.status==-29, "invalid list");
    }
    auto throws=[](block_range)->int{throw std::runtime_error("fallback");};
    check(team.run(1,throws,bad).status==-ECANCELED,"caught serial exception");
#if defined(__linux__)
    x100_team oversized({CPU_SETSIZE});
    check(oversized.run(16,serial,bad).path==path::unavailable,"oversized CPU ID");
    cpu_set_t mask{},after{};
    check(!sched_getaffinity(0,sizeof(mask),&mask),"caller mask");
    int cpu=0;
    while (cpu<CPU_SETSIZE && !CPU_ISSET(cpu,&mask)) ++cpu;
    check(cpu<CPU_SETSIZE,"no available CPU");
#if !defined(__riscv)
    x100_team host({cpu});
    check(host.run(1,serial,bad).path==path::preflight,"host selected RVV");
#endif
    check(!sched_getaffinity(0,sizeof(after),&after) && CPU_EQUAL(&mask,&after),"caller mask changed");
#endif
}
} // namespace

int main() {
    public_policy();
    faults();
    queued_failures();
    concurrent();
    std::puts("PASS: team ownership, per-call preflight, cancellation, no replay, concurrency and FP environment");
}
