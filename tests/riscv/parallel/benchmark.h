// Included only in the board driver. Raw CSV is deferred until all checks pass.
constexpr int rounds = 24, calls = 16, warmups = 3;

struct Sample {
    int blocks, round, position;
    long long elapsed = 0;
    std::vector<Active> active;
};

std::string governor_list(const CPUs &cpus) {
    std::string values;
    for (int cpu : cpus) {
        std::ifstream file("/sys/devices/system/cpu/cpu" + std::to_string(cpu) +
                           "/cpufreq/scaling_governor");
        std::string value;
        if (!(file >> value)) value = "unknown";
        if (!values.empty()) values += '|';
        values += value;
    }
    return values;
}

void measure(const std::vector<CPUs> &teams) {
    const CPUs &all = teams.back();
    const int count = int(teams.size());
    require(rounds % (2 * count) == 0, "unbalanced rotation");
    struct utsname uts{};
    require(!uname(&uts), "uname");
    const auto policies = governor_list(all);
    std::string cpus;
    for (int cpu : all) {
        if (!cpus.empty()) cpus += '|';
        cpus += std::to_string(cpu);
    }
    const auto epoch = std::chrono::system_clock::now().time_since_epoch();
    const std::string id = std::to_string(std::chrono::duration_cast<Nanos>(epoch).count()) +
                           "-" + std::to_string(getpid());
    std::fprintf(stderr, "Run=%s CPUs=%s kernel=%s governors=%s seed=%d\n",
                 id.c_str(), cpus.c_str(), uts.release, policies.c_str(), seed);

    std::vector<std::unique_ptr<Gemm>> cases;
    for (int factor : {2, 8}) {
        cases.emplace_back(std::make_unique<Gemm>(factor * std::max(8, int(all.size())), true));
        Gemm &g = *cases.back();
        scalar_check(g);
        for (const auto &workers : teams) {
            for (int pass = 0; pass < 2; ++pass) {
                g.reset();
                require_vector(execute(g, workers), workers.size());
                g.check();
            }
        }
        std::fprintf(stderr, "PASS: timed input M=%d N=%d K=%d validated on every team\n", g.m, n, k);
    }

    std::vector<Sample> samples;
    for (auto &test : cases) {
        auto &g = *test;
        for (const auto &workers : teams) {
            for (int i = 0; i < warmups; ++i) {
                g.reset();
                require_vector(execute(g, workers), workers.size());
                g.check();
            }
        }

        for (int r = 0; r < rounds; ++r) {
            for (int pos = 0; pos < count; ++pos) {
                const int offset = (r / count) % 2 ? count - 1 - pos : pos;
                const auto &workers = teams[(r + offset) % count];
                Sample batch{g.blocks, r + 1, pos + 1, 0, std::vector<Active>(workers.size())};
                g.reset();
                const auto start = Clock::now();
                for (int i = 0; i < calls; ++i)
                    require_vector(execute(g, workers, batch.active.data()), workers.size());
                batch.elapsed = std::chrono::duration_cast<Nanos>(Clock::now() - start).count();
                g.check();
                for (auto &worker : batch.active)
                    require(worker.ns > 0 && worker.ns <= batch.elapsed, "invalid worker duration");
                samples.emplace_back(std::move(batch));
            }
        }
    }
    require(eligible() == all && governor_list(all) == policies, "CPU set or governors changed");
    std::puts("schema,commit,kit_sha256,model,cpus,vlen_bits,kernel,governors,driver_sha256,run_id,seed,"
              "blocks,m,n,k,min_blocks,warmups,round,position,threads,calls,elapsed_ns,worker_ns");
    for (const auto &s : samples) {
        std::printf("parallel-v1,%s,%s,spacemit-x100,%s,256,%s,%s,%s,%s,%d,"
                    "%d,%d,%d,%d,%d,%d,%d,%d,%zu,%d,%lld,",
                    PARALLEL_COMMIT, PARALLEL_KIT, cpus.c_str(), uts.release, policies.c_str(),
                    parallel_driver_sha256, id.c_str(), seed, s.blocks, s.blocks * slab, n, k,
                    minimum, warmups, s.round, s.position,
                    s.active.size(), calls, s.elapsed);
        for (size_t i = 0; i < s.active.size(); ++i)
            std::printf("%s%lld", i ? "|" : "", s.active[i].ns);
        std::putchar('\n');
    }
    require(!std::fflush(stdout) && !std::ferror(stdout), "CSV write");
}
