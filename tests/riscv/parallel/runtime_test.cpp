// Native C++17 tests. Faults are injected into the launch and probe functions
// of the same dispatcher as the installed X100 entry point.
#include <cstdio>
#include <tiramisu/riscv_parallel.h>
#include <array>
#include <atomic>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {
using namespace tiramisu::runtime;
using path = parallel_path;
namespace detail = parallel_detail;

void check(bool condition, const char *what) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::abort();
    }
}

void ranges() {
    for (size_t n : {size_t(1), size_t(7), size_t(63), std::numeric_limits<size_t>::max()}) {
        for (size_t workers = 1; workers <= 17 && workers <= n; ++workers) {
            size_t position = 0;
            for (size_t i = 0; i < workers; ++i) {
                const auto r = detail::partition(n, workers, i);
                check(r.worker == i && r.begin == position && r.begin < r.end, "disjoint contiguous ranges");
                check(r.end - r.begin == n / workers + (i < n % workers), "balanced remainder");
                position = r.end;
            }
            check(position == n, "all blocks assigned");
        }
    }
}

void faults() {
    enum fault { none, deny, probe_throws, launch_throws, after_release, after_write, code, throws };
    for (fault fail : {none, deny, probe_throws, launch_throws, after_release, after_write, code, throws}) {
        constexpr size_t workers = 4, n = 13;
        std::array<std::atomic<int>, n> output;
        for (auto &cell : output) cell.store(3);
        std::array<std::atomic<int>, workers> checks;
        for (auto &counter : checks) counter.store(0);
        std::atomic<size_t> probes{0}, scalar_calls{0}, vector_calls{0};
        const auto caller = std::this_thread::get_id();
        auto probe = [&](size_t i) {
            ++probes;
            if (i == workers - 1 && fail == probe_throws) throw std::runtime_error("probe");
            return i != workers - 1 || fail != deny;
        };
        auto launch = [&](size_t i, auto task) {
            if (i == 2 && fail == launch_throws) throw std::runtime_error("thread creation");
            return std::thread(std::move(task));
        };
        auto scalar = [&](block_range r) {
            ++scalar_calls;
            check(std::this_thread::get_id() == caller && r.begin == 0 && r.end == n, "serial owner");
            check(!vector_calls.load(), "fallback after a vector write");
            for (auto &cell : output) ++cell;
            return 0;
        };
        auto vector = [&](block_range r) {
            ++vector_calls;
            check(probes == workers && std::this_thread::get_id() != caller, "preflight barrier");
            for (size_t i = r.begin; i < r.end; ++i) ++output[i];
            if (r.worker == 1 && fail == throws) throw std::runtime_error("kernel");
            return r.worker == 1 && fail == code ? -17 : 0;
        };
        auto valid = [&](size_t i) {
            const int visit = ++checks[i];
            return i != 1 || (fail != after_release && !(fail == after_write && visit == 2));
        };
        const auto res = detail::dispatch(n, workers, 1, scalar, vector, probe, valid, launch);
        if (fail == deny || fail == probe_throws || fail == launch_throws) {
            check(res.path == (fail == launch_throws ? path::startup : path::preflight) &&
                  !res.status && res.workers == 1 && scalar_calls == 1 && vector_calls == 0, "rejected team");
            check(probes == (fail == launch_throws ? 2 : workers), "partial team joined");
        } else {
            check(res.path == path::vector && res.workers == workers && !scalar_calls, "never replay a released job");
            check((res.status == 0) == (fail == none), "failure propagation");
            if (fail == code) check(res.status == -17, "kernel error code");
            if (fail == after_write)
                check(checks[1] == 2 && vector_calls == workers && res.status == -EIO,
                      "post-write affinity failure");
        }
        for (auto &cell : output) {
            check(cell.load() == 4 || (fail == after_release && cell.load() == 3), "initial value applied at most once");
        }
    }
}

void policies() {
    std::atomic<int> serial{0};
    auto scalar = [&](block_range) { ++serial; return -31; };
    auto vector = [](block_range) { std::abort(); return 0; };
    auto zero = parallel_x100_blocks(0, {0}, scalar, vector);
    check(zero.path == path::empty && !zero.status && !zero.workers && !serial, "empty");
    auto small = parallel_x100_blocks(3, {0, 1}, scalar, vector, 2);
    check(small.path == path::small && small.status == -31 && serial == 1, "small request");
    for (auto cpus : {std::vector<int>{}, std::vector<int>{-1}, std::vector<int>{4, 4},
                      std::vector<int>{std::numeric_limits<int>::max()}}) {
        auto bad = parallel_x100_blocks(10, cpus, scalar, vector);
        check(bad.path == path::unavailable && bad.status == -31, "invalid CPU list");
    }
    check(serial == 5, "one scalar dispatch per fallback");
    auto throwing = [](block_range) -> int { throw std::runtime_error("scalar"); };
    check(parallel_x100_blocks(1, {}, throwing, vector).status != 0, "scalar exception");
#if defined(__linux__)
    cpu_set_t before{}, after{};
    check(!sched_getaffinity(0, sizeof(before), &before), "inherited affinity");
    int first = -1, other = -1;
    for (int i = 0; i < CPU_SETSIZE; ++i) {
        if (!CPU_ISSET(i, &before)) continue;
        if (first < 0) first = i;
        else { other = i; break; }
    }
    check(first >= 0, "no allowed CPU");
    std::thread child([&] {
        check(detail::bind_cpu(first) && detail::pinned(first), "worker pin");
        if (other >= 0) check(!detail::bind_cpu(other) && detail::pinned(first), "do not widen affinity");
    });
    child.join();
    check(!sched_getaffinity(0, sizeof(after), &after) && CPU_EQUAL(&before, &after), "caller affinity changed");
#if !defined(__riscv)
    const auto host = parallel_x100_blocks(1, {first}, scalar, vector);
    check(host.path == path::preflight && host.status == -31, "no RVV on host");
#endif
#endif
}

void stress() {
    for (size_t turn = 0; turn < 32; ++turn) {
        const size_t workers = 1 + turn % 5;
        std::array<std::atomic<int>, 19> output;
        for (auto &cell : output) cell.store(0);
        auto work = [&](block_range r) {
            for (size_t j = r.begin; j < r.end; ++j) ++output[j];
            return 0;
        };
        auto ok = [](size_t) { return true; };
        auto res = detail::dispatch(output.size(), workers, 1, work, work, ok, ok, detail::start_thread{});
        check(res.path == path::vector && !res.status && res.workers == workers, "stress team");
        for (auto &cell : output) check(cell == 1, "stress output");
    }
}
}  // namespace

int main() {
    ranges();
    faults();
    policies();
    std::thread other(stress);
    stress();
    other.join();
    std::puts("PASS: parallel barrier, faults, partition and concurrent restarts");
}
