#ifndef TIRAMISU_RISCV_TEAM_H
#define TIRAMISU_RISCV_TEAM_H

#include "riscv_parallel.h"
#include <cfenv>

namespace tiramisu {
namespace runtime {
namespace parallel_detail {

struct team_policy {
    // Reuse must never grant a new caller access to workers outside its
    // own allowed CPUs or bypass its disabled vector policy.
    bool allowed(const std::vector<int> &cpus) const {
#if defined(__linux__) && defined(__riscv) && __riscv_xlen == 64
        cpu_set_t mask{};
        if (sched_getaffinity(0,sizeof(mask),&mask)) return false;
        for (int cpu : cpus) if (!CPU_ISSET(cpu,&mask)) return false;
        return rvv_bits() == 256;
#else
        (void)cpus;
        return false;
#endif
    }
    bool bind(int cpu) const {
#if defined(__linux__)
        return bind_cpu(cpu);
#else
        (void)cpu;
        return false;
#endif
    }
    bool valid(int cpu) const {
#if defined(__linux__)
        return pinned(cpu) && rvv_bits()==256;
#else
        (void)cpu;
        return false;
#endif
    }
    bool ready(int cpu) const {
#if defined(__linux__)
        return pinned(cpu) && online_x100(cpu) && valid(cpu);
#else
        (void)cpu;
        return false;
#endif
    }
};

inline bool distinct_cpus(const std::vector<int> &ids) {
    if (ids.empty()) return false;
#if defined(__linux__)
    cpu_set_t seen{};
    for (int cpu : ids) {
        if (cpu<0 || cpu>=CPU_SETSIZE || CPU_ISSET(cpu,&seen)) return false;
        CPU_SET(cpu,&seen);
    }
#else
    for (auto it=ids.begin(); it!=ids.end(); ++it)
        if (*it<0 || std::find(ids.begin(),it,*it)!=it) return false;
#endif
    return true;
}

// One synchronous job is published under state_lock. The call owner
// retains all captures until the last worker has reported completion.
// Policy and Launch are injectable only for the internal fault tests.
template<class Policy, class Launch>
class reusable_team {
    struct job {
        std::size_t blocks;
        std::fenv_t environment;
        int rounding = -1;
        virtual int apply(block_range r) noexcept = 0;
        explicit job(std::size_t n) : blocks(n) {}
    };
    template<class Kernel>
    struct work final : job {
        Kernel &kernel;
        work(std::size_t n, Kernel &f) : job(n), kernel(f) {}
        int apply(block_range r) noexcept override { return parallel_detail::invoke(kernel,r); }
    };

    const std::vector<int> ids;
    const bool available;
    Policy policy;
    Launch launch;
    std::vector<std::thread> threads;
    std::mutex state_lock;
    std::condition_variable idle, wake, barrier, done;
    std::thread::id submitter;
    job *current = nullptr;
    // No next job can start before every worker observes the previous
    // toggle, so a single bit is sufficient even after arbitrarily many calls.
    bool turn = false, stopping = false, rejected = false;
    std::size_t unready = 0, remaining = 0, first_error = 0;
    int status = 0;

    // Hidden shared libraries can each have their own callback flag. Check
    // the actual submitter and workers before waiting on this team's owner.
    // The thread vector is stable while current is published. During startup
    // and retirement current is null and only the owner may touch the vector.
    bool claim() {
        if (inside_callback()) return false;
        const auto self = std::this_thread::get_id();
        std::unique_lock<std::mutex> guard(state_lock);
        if (submitter == self) return false;
        if (current) {
            for (const auto &worker : threads)
                if (worker.get_id() == self) return false;
        }
        idle.wait(guard, [&] { return submitter == std::thread::id{}; });
        submitter = self;
        return true;
    }

    // Keep ownership through cleanup and any serial fallback. No callback
    // runs with state_lock held. Release on every return, including errors.
    struct submission {
        reusable_team &team;
        ~submission() {
            std::lock_guard<std::mutex> guard(team.state_lock);
            team.submitter = {};
            team.idle.notify_one();
        }
    };

    void worker(std::size_t i) {
        const int cpu = ids[i];
        bool bound = false, seen = false;
        try { bound = policy.bind(cpu); } catch (...) {}
        std::unique_lock<std::mutex> guard(state_lock);
        for (;;) {
            wake.wait(guard,[&] { return stopping || turn!=seen; });
            if (stopping) return;
            seen = turn;
            job &task = *current;
            guard.unlock();
            bool ok = false;
            try {
                // Some hosts use separate scalar and SIMD controls. Check
                // the effective mode even if restoring the environment succeeds.
                ok = bound && std::fesetenv(&task.environment)==0 &&
                     (std::fegetround()==task.rounding ||
                      (std::fesetround(task.rounding)==0 && std::fegetround()==task.rounding)) &&
                     policy.ready(cpu);
            } catch (...) {}
            guard.lock();
            rejected |= !ok;
            if (!--unready) barrier.notify_all();
            else barrier.wait(guard,[&] { return !unready; });

            // Every worker has completed this round's probe. Nothing after
            // this point can turn a committed call into a scalar replay.
            int rc = 0;
            if (!rejected) {
                guard.unlock();
                try {
                    if (!policy.valid(cpu)) rc = -EIO;
                    else {
                        rc = task.apply(partition(task.blocks,ids.size(),i));
                        if (!rc && !policy.valid(cpu)) rc = -EIO;
                    }
                } catch (...) { rc = -ECANCELED; }
                guard.lock();
            }
            if (rc && i<first_error) {
                first_error = i;
                status = rc;
            }
            if (!--remaining) done.notify_one();
        }
    }

    // Called with no in-flight job, including a partially constructed team.
    void retire() {
        {
            std::lock_guard<std::mutex> guard(state_lock);
            stopping = true;
        }
        wake.notify_all();
        for (auto &t : threads) t.join();
        threads.clear();
        stopping = turn = false;
    }

    bool start() {
        if (!threads.empty()) return true;
        try {
            threads.reserve(ids.size());
            for (std::size_t i=0; i<ids.size(); ++i)
                threads.emplace_back(launch(i,[this,i] { worker(i); }));
            return true;
        } catch (...) {
            retire();
            return false;
        }
    }

public:
    reusable_team(const std::vector<int> &cpus, Policy p, Launch l)
        : ids(cpus), available(distinct_cpus(ids)), policy(std::move(p)), launch(std::move(l)) {}
    reusable_team(const reusable_team &) = delete;
    reusable_team &operator=(const reusable_team &) = delete;
    ~reusable_team() { retire(); }
    const std::vector<int> &cpus() const { return ids; }

    template<class Serial, class Vector>
    parallel_result run(std::size_t blocks, Serial &&serial, Vector &&vector,
                        std::size_t minimum_blocks_per_worker = 1) {
        if (!blocks) return {parallel_path::empty,0,0};
        if (!claim()) return fallback(blocks,serial,parallel_path::preflight);
        submission owner{*this};
        if (!ids.empty() && blocks/ids.size()<std::max<std::size_t>(1,minimum_blocks_per_worker))
            return fallback(blocks,serial,parallel_path::small);
        if (!available) return fallback(blocks,serial,parallel_path::unavailable);
        work<Vector> task(blocks,vector);
        bool allowed = false;
        try {
            task.rounding = std::fegetround();
            allowed = task.rounding>=0 && policy.allowed(ids) && std::fegetenv(&task.environment)==0;
        } catch (...) {}
        if (!allowed) return fallback(blocks,serial,parallel_path::preflight);
        if (!start()) return fallback(blocks,serial,parallel_path::startup);
        {
            std::unique_lock<std::mutex> guard(state_lock);
            unready = remaining = first_error = ids.size();
            status = 0;
            rejected = false;
            current = &task;
            turn = !turn;
            wake.notify_all();
            done.wait(guard,[&] { return !remaining; });
            current = nullptr;
        }
        if (rejected || status) retire();
        if (rejected) return fallback(blocks,serial,parallel_path::preflight);
        return {parallel_path::vector,status,ids.size()};
    }
};
}  // namespace parallel_detail

// An explicit, fixed list of X100 CPUs with lazily started, sleeping workers.
// Same callback, disjoint-output and lifetime contracts as parallel_x100_blocks.
// Concurrent calls on one team wait their turn. A direct recursive call on
// the same team runs its serial body even across shared libraries. Nesting
// across distinct teams requires a shared callback flag. Keep the team alive
// until all submissions have returned. Its destructor joins all workers.
class x100_team {
    parallel_detail::reusable_team<parallel_detail::team_policy,parallel_detail::start_thread> workers;
public:
    explicit x100_team(const std::vector<int> &cpus) : workers(cpus,{},{}) {}
    const std::vector<int> &cpus() const { return workers.cpus(); }

    template<class Serial, class Vector>
    parallel_result run(std::size_t blocks, Serial &&serial, Vector &&vector,
                        std::size_t minimum_blocks_per_worker = 1) {
        return workers.run(blocks,std::forward<Serial>(serial),std::forward<Vector>(vector),
                           minimum_blocks_per_worker);
    }
};
}  // namespace runtime
}  // namespace tiramisu

#endif  // TIRAMISU_RISCV_TEAM_H
