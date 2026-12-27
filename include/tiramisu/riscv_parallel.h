#ifndef TIRAMISU_RISCV_PARALLEL_H
#define TIRAMISU_RISCV_PARALLEL_H

#include "riscv_runtime.h"
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstddef>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#if defined(__linux__)
#include <sched.h>
#endif

namespace tiramisu {
namespace runtime {

struct block_range {
    std::size_t begin, end, worker;  // Half-open block numbers, zero-based worker index.
};

enum class parallel_path { empty, small, unavailable, startup, preflight, vector };

struct parallel_result {
    parallel_path path;
    int status;           // Kernel status, -ECANCELED on exception, -EIO on lost affinity.
    std::size_t workers;  // Actual count, including one for a serial fallback.
};

namespace parallel_detail {

inline block_range partition(std::size_t n, std::size_t count, std::size_t i) {
    const auto quotient = n / count, remainder = n % count;
    const auto begin = i * quotient + std::min(i, remainder);
    return {begin, begin + quotient + (i < remainder), i};
}

#if defined(__linux__)
inline bool pinned(int cpu) {
    cpu_set_t mask{};
    return cpu >= 0 && cpu < CPU_SETSIZE &&
           sched_getaffinity(0, sizeof(mask), &mask) == 0 &&
           CPU_COUNT(&mask) == 1 && CPU_ISSET(cpu, &mask) && sched_getcpu() == cpu;
}

// Called on a fresh worker only. sched_setaffinity can otherwise widen an
// inherited mask even when a deployment deliberately restricted the caller.
inline bool bind_cpu(int cpu) {
    cpu_set_t inherited{}, one{};
    if (cpu < 0 || cpu >= CPU_SETSIZE ||
        sched_getaffinity(0, sizeof(inherited), &inherited) ||
        !CPU_ISSET(cpu, &inherited)) return false;
    CPU_SET(cpu, &one);
    return sched_setaffinity(0, sizeof(one), &one) == 0 && pinned(cpu);
}

inline bool online_x100(int cpu) {
    const std::string dir = "/sys/devices/system/cpu/cpu" + std::to_string(cpu);
    // Non-hotpluggable CPUs can have no online file. In that case Linux's
    // active affinity mask and successful execution on that CPU are required.
    errno = 0;
    std::ifstream online(dir + "/online");
    std::string token;
    if (online) {
        if (!(online >> token) || token != "1") return false;
    } else if (errno != ENOENT) {
        return false;
    }
    std::ifstream dt(dir + "/of_node/compatible", std::ios::binary);
    while (std::getline(dt, token, '\0')) {
        if (token == "spacemit,x100" && !dt.eof()) return true;
    }
    return false;
}
#endif

// A callback may synchronously call another block operation. Never start a
// second pool or wait for the worker that is already serving this callback.
inline bool &inside_callback() {
    static thread_local bool active = false;
    return active;
}

struct callback_scope {
    const bool outer = inside_callback();
    callback_scope() { inside_callback() = true; }
    ~callback_scope() { inside_callback() = outer; }
};

template<class Kernel>
int invoke(Kernel &kernel, block_range range) noexcept {
    callback_scope scope;
    try {
        return kernel(range);
    } catch (...) {
        return -ECANCELED;
    }
}

template<class Serial>
parallel_result fallback(std::size_t n, Serial &serial, parallel_path reason) {
    return {reason, parallel_detail::invoke(serial, {0, n, 0}), 1};
}

struct start_thread {
    template<class Task>
    std::thread operator()(std::size_t, Task task) const {
        return std::thread(std::move(task));
    }
};

// A partial launch can never reach 'count'. Cancellation releases even workers
// that have not yet reached the barrier. Joining them precedes any serial call.
struct start_gate {
    std::mutex lock;
    std::condition_variable changed;
    std::size_t arrived = 0;
    bool rejected = false, cancelled = false;

    bool ready(bool ok, std::size_t count) {
        std::unique_lock<std::mutex> guard(lock);
        rejected |= !ok;
        if (++arrived == count) changed.notify_all();
        else changed.wait(guard, [&] { return cancelled || arrived == count; });
        return !cancelled && !rejected;
    }

    void cancel() {
        std::lock_guard<std::mutex> guard(lock);
        cancelled = true;
        changed.notify_all();
    }
};

template<class Serial, class Vector, class Probe, class Valid, class Launch>
parallel_result dispatch(std::size_t n, std::size_t count, std::size_t minimum,
                         Serial &serial, Vector &vector, Probe probe, Valid valid, Launch launch) {
    if (!n) return {parallel_path::empty, 0, 0};
    if (!count) return fallback(n, serial, parallel_path::unavailable);
    if (n / count < std::max<std::size_t>(minimum, 1))
        return fallback(n, serial, parallel_path::small);

    std::vector<std::thread> workers;
    std::unique_ptr<start_gate> gate;
    std::atomic<int> status{0};
    try {
        gate = std::make_unique<start_gate>();
        workers.reserve(count);
        for (std::size_t i = 0; i < count; ++i) {
            workers.emplace_back(launch(i, [&, i] {
                bool ok = false;
                try { ok = probe(i); } catch (...) {}
                if (!gate->ready(ok, count)) return;
                // The whole team is committed to this path. Lost affinity or
                // an exception here must never trigger replay of a reduction.
                int result = -EIO;
                try {
                    if (valid(i)) {
                        result = parallel_detail::invoke(vector, partition(n, count, i));
                        if (!result && !valid(i)) result = -EIO;
                    }
                } catch (...) {
                    result = -ECANCELED;
                }
                int expected = 0;
                if (result) status.compare_exchange_strong(expected, result);
            }));
        }
    } catch (...) {
        if (gate) gate->cancel();
    }
    for (auto &thread : workers) thread.join();
    if (workers.size() != count) return fallback(n, serial, parallel_path::startup);
    if (gate->rejected) return fallback(n, serial, parallel_path::preflight);
    return {parallel_path::vector, status.load(), count};
}

}  // namespace parallel_detail

// Discover CPU candidates in ascending order. No CSR is read here. Capability
// belongs to the executing thread and is checked again for every dispatch.
inline std::vector<int> x100_cpus() {
    std::vector<int> cpus;
#if defined(__linux__) && defined(__riscv) && __riscv_xlen == 64
    cpu_set_t allowed{};
    if (sched_getaffinity(0, sizeof(allowed), &allowed) == 0) {
        for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu)
            if (CPU_ISSET(cpu, &allowed) && parallel_detail::online_x100(cpu))
                cpus.push_back(cpu);
    }
#endif
    return cpus;
}

// Explicit opt-in, one worker per distinct requested CPU. Each callback has
// signature int(block_range). Only use independent blocks with serial kernels,
// private mutable state and disjoint writes. The scalar callback must be
// callable on the unpinned caller. Keep inputs, policy and masks stable until
// return. A failed kernel may already have written output. Do not replay it.
template<class Serial, class Vector>
parallel_result parallel_x100_blocks(std::size_t blocks, const std::vector<int> &cpus,
                                     Serial &&serial, Vector &&vector,
                                     std::size_t minimum_blocks_per_worker = 1) {
    if (!blocks) return {parallel_path::empty, 0, 0};
    if (parallel_detail::inside_callback())
        return parallel_detail::fallback(blocks, serial, parallel_path::preflight);
    if (!cpus.empty() && blocks / cpus.size() < std::max<std::size_t>(1, minimum_blocks_per_worker))
        return parallel_detail::fallback(blocks, serial, parallel_path::small);
#if defined(__linux__)
    cpu_set_t seen{};
    for (int cpu : cpus) {
        if (cpu < 0 || cpu >= CPU_SETSIZE || CPU_ISSET(cpu, &seen))
            return parallel_detail::fallback(blocks, serial, parallel_path::unavailable);
        CPU_SET(cpu, &seen);
    }
    auto probe = [&](std::size_t i) {
        return parallel_detail::bind_cpu(cpus[i]) && parallel_detail::online_x100(cpus[i]) &&
               parallel_detail::pinned(cpus[i]) && rvv_bits() == 256;
    };
    auto valid = [&](std::size_t i) { return parallel_detail::pinned(cpus[i]); };
    return parallel_detail::dispatch(blocks, cpus.size(), minimum_blocks_per_worker,
                                     serial, vector, probe, valid, parallel_detail::start_thread{});
#else
    (void)vector;
    return parallel_detail::fallback(blocks, serial, parallel_path::unavailable);
#endif
}

}  // namespace runtime
}  // namespace tiramisu

#endif  // TIRAMISU_RISCV_PARALLEL_H
