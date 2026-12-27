#include "workload.h"
#include <fstream>
#include <sys/utsname.h>

extern "C" const char team_inputs[];

namespace demo {
inline CPUs eligible() {
    const CPUs ids=x100_cpus();
    if (ids.empty() || rvv_bits()!=256) return {};
    auto noop=[](block_range){return 0;};
    for (int cpu:ids) {
        const auto r=parallel_x100_blocks(1,{cpu},noop,noop);
        if (r.path!=path::vector || r.status) return {};
    }
    return ids;
}

inline std::vector<CPUs> matrix(const CPUs &all) {
    std::vector<CPUs> teams;
    for (std::size_t p:{1u,2u,4u})
        if (p<=all.size()) teams.emplace_back(all.begin(),all.begin()+p);
    if (teams.back()!=all) teams.push_back(all);
    return teams;
}

inline CPUs shifted(CPUs cpus) {
    if (cpus.size()>1) std::rotate(cpus.begin(),cpus.begin()+1,cpus.end());
    return cpus;
}

static void checked_call(data_set &g, x100_team &team, std::vector<std::thread::id> *ids=nullptr) {
    const auto &cpus=team.cpus();
    std::atomic<std::size_t> entries{0};
    g.reset();
    auto r=team.run(g.blocks,[](block_range){return -1;},[&](block_range range) {
        const int cpu=cpus.at(range.worker);
        if (!detail::pinned(cpu) || rvv_bits()!=256) return -2;
        if (ids) {
            auto &owner=ids->at(range.worker);
            if (owner==std::thread::id{}) owner=std::this_thread::get_id();
            if (owner!=std::this_thread::get_id()) return -3;
        }
        ++entries;
        return g.apply(range,gemm_wide_plain_rvv);
    },minimum);
    check_vector(r,cpus.size());
    require(entries==cpus.size(),"wrong callback count");
    g.check();
}

template<class Function> void child(Function task) {
    std::exception_ptr error;
    std::thread worker([&] {
        try { task(); } catch (...) { error=std::current_exception(); }
    });
    worker.join();
    if (error) std::rethrow_exception(error);
}

static void verify_set(const CPUs &cpus,const char *label) {
    x100_team team(cpus);
    std::vector<std::thread::id> ids(cpus.size());
    for (bool end:{false,true}) for (auto p:{pattern::exact,pattern::ordered,pattern::fractional}) {
        data_set g(minimum*int(cpus.size())+1,1,end,p);
        checked_call(g,team,&ids);
        checked_call(g,team,&ids);
    }
    std::fprintf(stderr,"PASS set=%s order=%s guarded_calls=12\n",label,list(cpus).c_str());
}

static void check_masks(const CPUs &all) {
    x100_team live(all);
    data_set g(minimum*int(all.size())+1,1,false);
    std::vector<std::thread::id> owners(all.size());
    checked_call(g,live,&owners);
    if (all.size()>1) {
        child([&] {
            require(detail::bind_cpu(all.front()),"narrow child affinity");
            // A live team inherited the wider mask from its first caller.
            // The restricted submitter must never wake the wider team.
            expect_scalar(live,g,path::preflight);
            require(detail::pinned(all.front()),"narrow caller mask changed");
        });
        checked_call(g,live,&owners);
    }
    data_set small(minimum*int(all.size())-1,1,false);
    expect_scalar(live,small,path::small,minimum);
    x100_team invalid({all.front(),all.front()});
    expect_scalar(invalid,g,path::unavailable);
    x100_team none({});
    expect_scalar(none,small,path::unavailable);
    std::fprintf(stderr,"PASS restricted_caller=%d small duplicate empty_list\n",int(all.size()>1));

    for (bool throws:{false,true}) {
        std::atomic<int> replay{0};
        std::vector<int> written(g.blocks,3);
        auto r=live.run(g.blocks,[&](block_range){ ++replay; return -1; },[&](block_range part) {
            for (auto j=part.begin;j<part.end;++j) ++written[j];
            if (!part.worker && throws) throw std::runtime_error("deliberate callback failure");
            return part.worker ? 0 : -37;
        });
        require(r.path==path::vector && r.status==(throws ? -ECANCELED : -37) && !replay,
                "lost or replayed partial failure");
        require(std::all_of(written.begin(),written.end(),[](int x){return x==4;}),"nonunique output");
        checked_call(g,live);
    }
    std::fputs("PASS partial_writes=2 no_replay restarts=2\n",stderr);
}

static void concurrent(x100_team &a,x100_team &b) {
    data_set first(minimum*int(a.cpus().size())+1,1,false,pattern::exact,7);
    data_set second(minimum*int(b.cpus().size())+1,1,true,pattern::exact,31);
    detail::start_gate gate;
    auto task=[&](x100_team &team,data_set &data) {
        require(gate.ready(true,2),"concurrent caller barrier");
        for (int i=0;i<8;++i) checked_call(data,team);
    };
    std::exception_ptr failure;
    std::thread sibling([&] {
        try { task(a,first); } catch (...) { failure=std::current_exception(); }
    });
    try { task(b,second); } catch (...) { sibling.join(); throw; }
    sibling.join();
    if (failure) std::rethrow_exception(failure);
}

static void verify(const CPUs &all) {
    for (const auto &cpus:matrix(all)) {
        verify_set(cpus,"ascending");
        if (cpus.size()>1) verify_set(shifted(cpus),"rotated");
    }
    if (all.size()>=6) verify_set(CPUs(all.begin(),all.begin()+6),"six");
    if (all.size()>=3) {
        CPUs irregular;
        for (std::size_t i=0;i<all.size();i+=2) irregular.push_back(all[i]);
        std::reverse(irregular.begin(),irregular.end());
        child([&] {
            // Restrict only this child using IDs from its inherited mask.
            cpu_set_t mask{},inherited{};
            require(!sched_getaffinity(0,sizeof(inherited),&inherited),"read irregular caller mask");
            for (int cpu:irregular) {
                require(CPU_ISSET(cpu,&inherited),"irregular CPU outside inherited set");
                CPU_SET(cpu,&mask);
            }
            require(!sched_setaffinity(0,sizeof(mask),&mask),"irregular child mask");
            verify_set(irregular,"irregular");
            cpu_set_t after{};
            require(!sched_getaffinity(0,sizeof(after),&after) && CPU_EQUAL(&mask,&after),
                    "irregular mask changed");
        });
    }
    check_masks(all);
    {
        x100_team shared(all);
        concurrent(shared,shared);
    }
    std::fputs("PASS shared_team=2x8\n",stderr);
    if (all.size()>=2) {
        const auto half=all.begin()+all.size()/2;
        x100_team a(CPUs(all.begin(),half)),b(CPUs(half,all.end()));
        concurrent(a,b);
        std::fputs("PASS disjoint_teams=2x8\n",stderr);
    }
}

#include "measure.h"

} // namespace demo

int main(int argc,char **argv) try {
    using namespace demo;
    const bool timing=argc==2 && !std::strcmp(argv[1],"--measure");
    if (argc!=1 && !timing) return 2;
    cpu_set_t caller{},after{};
    require(!sched_getaffinity(0,sizeof(caller),&caller),"read caller mask");
    const auto all=eligible();
    if (all.empty()) {
        data_set g(1,1,false);
        x100_team serial({});
        expect_scalar(serial,g,path::unavailable);
        std::fputs("SKIP: no complete X100 set with usable VLEN=256, scalar passed\n",stderr);
        return 77;
    }
    std::fprintf(stderr,"team-v1 commit=%s kit=%s inputs=%s cpus=%s VLEN=256 mode=%s\n",TEAM_SHA,
                 TEAM_KIT,team_inputs,list(all).c_str(),timing ? "measure" : "verify");
    verify(all);
    if (timing) measure(all);
    require(eligible()==all && !sched_getaffinity(0,sizeof(after),&after) &&
            CPU_EQUAL(&caller,&after),"caller mask or CPU inventory changed");
    require(!std::fflush(stdout) && !std::ferror(stdout),"failed output");
    std::fputs("PASS: X100 team-v1\n",stderr);
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr,"FAIL: %s\n",e.what());
    return 1;
}
