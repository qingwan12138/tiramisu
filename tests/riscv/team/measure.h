// Included only by the physical-board checker in namespace demo.
using Clock=std::chrono::steady_clock;
using Point=Clock::time_point;
using ns_count=long long;
constexpr int rounds=24, calls=16, warmups=3;

inline ns_count nanos(Point end,Point begin) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(end-begin).count();
}
inline std::string governors(const CPUs &ids) {
    std::string result;
    for (int cpu:ids) {
        std::ifstream file("/sys/devices/system/cpu/cpu"+std::to_string(cpu)+"/cpufreq/scaling_governor");
        std::string value;
        require(bool(file>>value) && value!="unknown","missing governor");
        if (!result.empty()) result+='|';
        result+=value;
    }
    return result;
}

// Private cache lines for timestamps. No logging or verification on a worker.
struct alignas(64) span {
    Point start{},end{};
    int cpu=-1;
};

struct sample {
    ns_count elapsed=0, before=0, active=0, gaps=0, after=0, skew=0;
    std::vector<ns_count> workers;
    explicit sample(std::size_t p) : workers(p,0) {}
    void add(span *ranges,const CPUs &ids,Point low,Point high) {
        for (std::size_t i=0;i<ids.size();++i) {
            const auto &s=ranges[i];
            require(s.cpu==ids[i] && low<=s.start && s.start<s.end && s.end<=high,
                    "invalid CPU or callback interval");
            workers[i]+=nanos(s.end,s.start);
        }
        std::sort(ranges,ranges+ids.size(),[](const span &l,const span &r){return l.start<r.start;});
        const auto first=ranges[0].start;
        before+=nanos(first,low);
        skew+=nanos(ranges[ids.size()-1].start,first);
        // Exact interval union within each call, including disjoint callbacks.
        auto end=first;
        for (std::size_t i=0;i<ids.size();++i) {
            if (ranges[i].start>end) {
                gaps+=nanos(ranges[i].start,end);
                end=ranges[i].start;
            }
            if (ranges[i].end>end) {
                active+=nanos(ranges[i].end,end);
                end=ranges[i].end;
            }
        }
        after+=nanos(high,end);
        elapsed+=nanos(high,low);
    }
};

struct variant {
    CPUs ids;
    int rotation;
    std::unique_ptr<x100_team> team;
    ns_count first=0;

    variant(const CPUs &order,int shift,bool reuse) : ids(order),rotation(shift) {
        if (reuse) team=std::make_unique<x100_team>(ids);
    }

    sample batch(data_set &g,int count) {
        g.reset(count);
        std::vector<span> slots(std::size_t(count)*ids.size());
        std::array<Point,calls+1> edge{};
        sample result(ids.size());
        edge[0]=Clock::now();
        for (int j=0;j<count;++j) {
            auto scalar=[&](block_range r){return g.apply(r,gemm_wide_plain_scalar,j);};
            auto vector=[&](block_range r) {
                auto &entry=slots[std::size_t(j)*ids.size()+r.worker];
                entry.cpu=sched_getcpu();
                entry.start=Clock::now();
                const int rc=g.apply(r,gemm_wide_plain_rvv,j);
                entry.end=Clock::now();
                return rc;
            };
            auto done=team ? team->run(g.blocks,scalar,vector,minimum) :
                             parallel_x100_blocks(g.blocks,ids,scalar,vector,minimum);
            check_vector(done,ids.size());
            edge[j+1]=Clock::now();
        }
        for (int j=0;j<count;++j)
            result.add(slots.data()+std::size_t(j)*ids.size(),ids,edge[j],edge[j+1]);
        require(result.elapsed>0 && result.elapsed==result.before+result.active+result.gaps+result.after,
                "callback accounting mismatch");
        g.check(count);
        return result;
    }
};

struct record {
    int round,position;
    const variant *choice;
    sample times;
};

inline int rotated(int index,int pair,int count) {
    // Each four-round group covers both a rotation and its exact reverse.
    // Space the six starting points evenly for counts one through four.
    const int offset=(pair/2)*count/(rounds/4);
    return (offset+(pair%2 ? count-1-index : index))%count;
}

void measure(const CPUs &all) {
    utsname kernel{};
    require(!uname(&kernel),"uname");
    const auto policy=governors(all);
    const auto allowed=list(all);
    const auto stamp=std::chrono::system_clock::now().time_since_epoch();
    const auto run=std::to_string(std::chrono::duration_cast<std::chrono::nanoseconds>(stamp).count())+
                   "-"+std::to_string(getpid());
    std::fprintf(stderr,"run=%s kernel=%s governors=%s seed=%d\n",run.c_str(),kernel.release,policy.c_str(),seed);
    std::puts("schema,commit,kit,inputs,run,cpus,vlen_bits,kernel,governors,seed,blocks,m,n,k,"
              "round,position,threads,shift,order,method,calls,first_call_ns,elapsed_ns,"
              "before_ns,active_ns,gaps_ns,after_ns,start_skew_ns,worker_ns");
    const int unit=std::max(8,int(all.size()));
    const auto groups=matrix(all);
    for (int blocks:{2*unit,8*unit,4*unit+3}) {
        data_set g(blocks,calls,true);
        x100_team disabled({});
        expect_scalar(disabled,g,path::unavailable);
        std::vector<std::vector<variant>> variants(groups.size());
        for (std::size_t i=0;i<groups.size();++i) {
            const auto &ids=groups[i];
            for (int shift=0;shift<(ids.size()==1 ? 1 : 2);++shift) {
                const auto order=shift ? shifted(ids) : ids;
                for (bool reuse:{false,true}) variants[i].emplace_back(order,shift,reuse);
            }
        }
        // First calls and three warmups are excluded from steady-state pairs.
        // First-call times are descriptive. Team construction itself is outside.
        for (auto &group:variants) for (auto &v:group) {
            v.first=v.batch(g,1).elapsed;
            for (int w=0;w<warmups;++w) v.batch(g,1);
        }
        std::vector<record> records;
        const int width=int(variants.size());
        require(rounds%(2*width)==0,"unbalanced thread matrix");
        for (int r=0;r<rounds;++r) {
            int position=0;
            for (int i=0;i<width;++i) {
                // Keep every slot and CPU order fixed for two rounds,
                // swapping fresh and reuse in the second one.
                auto &group=variants[rotated(i,r/2,width)];
                const int choices=int(group.size());
                for (int j=0;j<choices;++j) {
                    auto &v=group[rotated(j,r/2,choices) ^ (r%2)];
                    records.push_back({r+1,++position,&v,v.batch(g,calls)});
                }
            }
        }
        require(eligible()==all && governors(all)==policy,"timing CPU set or governor changed");
        for (const auto &row:records) {
            const auto &v=*row.choice;
            const auto &t=row.times;
            std::printf("team-v1,%s,%s,%s,%s,%s,256,%s,%s,%d,%d,%d,%d,%d,%d,%d,%zu,%d,%s,%s,"
                        "%d,%lld,%lld,%lld,%lld,%lld,%lld,%lld,",
                        TEAM_SHA,TEAM_KIT,team_inputs,run.c_str(),allowed.c_str(),kernel.release,
                        policy.c_str(),seed,blocks,g.rows,columns,depth,row.round,row.position,
                        v.ids.size(),v.rotation,list(v.ids).c_str(),v.team ? "reuse" : "fresh",
                        calls,v.first,t.elapsed,t.before,t.active,t.gaps,t.after,t.skew);
            for (std::size_t i=0;i<t.workers.size();++i)
                std::printf("%s%lld",i ? "|" : "",t.workers[i]);
            std::putchar('\n');
        }
        std::fprintf(stderr,"PASS measured blocks=%d batches=%zu calls=%d warmups=%d verified_each=1\n",
                     blocks,records.size(),calls,warmups);
    }
}
