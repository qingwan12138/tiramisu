// Compile this file twice with hidden symbols to give each module its own
// callback flag. Neither path needs RISC-V hardware or a vector instruction.
#include <tiramisu/riscv_team.h>
#include <atomic>
#include <cstdio>

namespace rt = tiramisu::runtime;
namespace detail = rt::parallel_detail;

namespace reentry_test {
struct host_policy {
    bool allowed(const std::vector<int> &) const { return true; }
    bool bind(int) const { return true; }
    bool ready(int) const { return true; }
    bool valid(int) const { return true; }
};
using pool = detail::reusable_team<host_policy, detail::start_thread>;
}  // namespace reentry_test

#ifdef TEAM_REENTRY_PLUGIN
template<class Team>
static int nested(Team &team) {
    if (detail::inside_callback()) return 40;  // The test needs separate flags.
    int calls = 0;
    const auto caller = std::this_thread::get_id();
    auto r = team.run(7, [&](rt::block_range part) {
        ++calls;
        return !part.begin && part.end == 7 && !part.worker &&
               std::this_thread::get_id() == caller && detail::inside_callback() ? 37 : -1;
    }, [](rt::block_range) { return -2; });
    return calls == 1 && r.path == rt::parallel_path::preflight &&
           r.workers == 1 && r.status == 37 && !detail::inside_callback() ? 0 : 41;
}

extern "C" __attribute__((visibility("default")))
int nested_submit(void *team, int workers) {
    if (workers) return nested(*static_cast<reentry_test::pool *>(team));
    return nested(*static_cast<rt::x100_team *>(team));
}
#else
extern "C" int nested_submit(void *, int);

int main() {
    rt::x100_team empty({});
    auto unexpected = [](rt::block_range) { return -1; };
    int calls = 0;
    const auto serial = empty.run(1, [&](rt::block_range) {
        ++calls;
        return nested_submit(&empty, 0);
    }, unexpected);
    if (calls != 1 || serial.path != rt::parallel_path::unavailable || serial.status) return 1;

    reentry_test::pool team({0, 1, 2}, {}, {});
    std::atomic<int> completed{0}, errors{0};
    auto submit = [&] {
        for (int i = 0; i < 32; ++i) {
            auto result = team.run(17, unexpected, [&](rt::block_range) {
                ++completed;
                return nested_submit(&team, 1);
            });
            if (result.path != rt::parallel_path::vector || result.status || result.workers != 3)
                ++errors;
        }
    };
    std::thread other(submit);
    submit();
    other.join();
    if (completed != 2 * 32 * 3 || errors) return 2;
    std::puts("PASS same-team recursion across hidden shared-library boundaries");
}
#endif
