// Check the public dispatch surface on a host with no RVV requirement.
#include <tiramisu/riscv_dispatch.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <type_traits>

namespace rt = tiramisu::runtime;
namespace sch = tiramisu::schedule;
using tile = sch::register_tile;
using variants = rt::dynamic_variants;
using linked = rt::linked_dynamic_options;
using policy = sch::policy;

namespace {
// The original five fields form a literal, trivial aggregate. Keep checks
// independent of pointer width and padding in the build platform's ABI.
struct previous_options {
    policy mode;
    tile tile_request;
    sch::cell_contract contract;
    bool reads_initial_output;
    sch::tile_resources resources;
};
constexpr rt::dynamic_options legacy{policy::automatic,{4,2},
    sch::cell_contract::independent_dense_no_alias,false,{}};
static_assert(legacy.mode==policy::automatic && legacy.tile.unroll_groups);
static_assert(std::is_aggregate_v<rt::dynamic_options> && std::is_trivially_copyable_v<rt::dynamic_options>);
static_assert(sizeof(rt::dynamic_options)==sizeof(previous_options) &&
              alignof(rt::dynamic_options)==alignof(previous_options));
static_assert(offsetof(rt::dynamic_options,resources)==offsetof(previous_options,resources));
static_assert(!std::is_convertible_v<linked,rt::dynamic_options> &&
              !std::is_convertible_v<rt::dynamic_options,linked> &&
              !std::is_default_constructible_v<linked> && std::is_const_v<decltype(linked::linked)>);
using prepare_fn = rt::dynamic_options (*)(rt::dynamic_domain, rt::dynamic_options);
static_assert(std::is_same_v<decltype(&rt::preselect_dynamic),prepare_fn>);

void require(bool ok, const char *why) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", why);
        std::exit(1);
    }
}

void inventory() {
    auto rejected = [](std::vector<tile> tiles) {
        try { (void)variants::only(tiles); }
        catch (const std::invalid_argument &) { return true; }
        return false;
    };
    require(rejected({{2,1}}) && rejected({{1,2}}) && rejected({{0,0}}) &&
            rejected({{INT32_MAX,2}}) && rejected({{4,8}}) && rejected({{-1,2}}) &&
            rejected({{4,2},{4,2}}), "invalid or duplicate kernel");
    std::vector<tile> source{{4,2}};
    const auto copy = variants::only(std::move(source));
    source.at(0).groups = 5;
    require(copy.contains({4,2}) && !copy.contains({4,5}), "linked list aliases caller storage");
    const auto base = variants{};
    require(base.size() == 3 && base.contains({4,2}) && base.contains({4,4}) &&
            base.contains({6,2}) && !base.contains({3,2}) && !base.contains({4,2,false,true}),
            "legacy catalog");
    auto mixed = variants::only({{4,2,true,false}, {4,2,false,true}, {3,2}});
    require(mixed.size() == 3 && mixed.contains({4,2,false,true}) &&
            mixed.contains({4,2,true,false}) && !mixed.contains({4,2}) &&
            !mixed.contains({4,2,false,false}), "unroll flags are part of the key");
    auto none = variants::only({});
    auto destination = std::move(none);
    require(!destination.size() && !none.size(), "moving a scalar catalog restored defaults");
    destination = std::move(mixed);
    require(destination.size()==3 && mixed.contains({3,2}) && !mixed.contains({4,2}),
            "moving a restricted set added an unlinked body");
    linked request(none,legacy);
    auto moved = std::move(request);
    require(!request.linked.size() && !moved.linked.size(), "moving a request broadened its set");
}

alignas(32) float data[16*64]{}, result[16*64]{};
void compatibility() {
    const rt::dynamic_domain shape{16,64,32};
    using operands = std::array<rt::projected_input,1>;
    const operands x{{{{data,16*64,0,16,64,64,1},rt::axis::row,rt::axis::column}}};
    const rt::matrix_view y{result,16*64,0,16,64,64,1};
    int called=0;
    auto body=[&](const rt::dynamic_result &d,auto, float *) {
        ++called;
        require(d.path==rt::dynamic_path::scalar,"unexpected host ISA");
        return 0;
    };
    using callback=decltype(body);
    using function=rt::dynamic_result (*)(rt::dynamic_domain,const operands &,rt::matrix_view,
                                            rt::dynamic_options,callback);
    function old_entry=&rt::dispatch_2d<1,callback>;
    require(!rt::dispatch_2d(shape,x,y,{},body).status && !old_entry(shape,x,y,{},body).status &&
            called==2,"ambiguous or changed aggregate dispatch");
    auto automatic=legacy;
    automatic.resources.code_budget=8;
    const auto once=rt::preselect_dynamic(shape,automatic);
    require(once.mode==policy::explicit_tile && once.tile.rows==4 && once.tile.groups==2,
            "legacy complete-tile code estimate changed");
    require(!std::strcmp(old_entry(shape,x,y,once,body).reason,"thread-vector-unavailable") &&
            !std::strcmp(old_entry(shape,x,y,automatic,body).reason,"thread-vector-unavailable") &&
            called==4,"legacy selection or explicit policy changed");
    auto explicit_request=once;
    explicit_request.resources.registers=1;
    require(!std::strcmp(old_entry(shape,x,y,explicit_request,body).reason,"thread-vector-unavailable") &&
            called==5,"legacy explicit cost hint changed");
    for (tile bad : {tile{4,2,false,true},tile{4,2,true,false},tile{4,2,false,false},tile{3,2}}) {
        explicit_request.tile=bad;
        const auto d=old_entry(shape,x,y,explicit_request,body);
        require(d.status==-EINVAL && !std::strcmp(d.reason,"invalid-policy-or-tile") && called==5,
                "legacy dispatch accepted an unlinked tile");
    }
    explicit_request=once;
    explicit_request.resources.lmul=7;
    explicit_request.contract=sch::cell_contract::unknown;
    require(!std::strcmp(old_entry(shape,x,y,explicit_request,body).reason,"unproven-independent-cells") &&
            called==6,"cost hint bypassed independence");
    auto alias=y;
    alias.base=data;
    require(old_entry(shape,x,alias,explicit_request,body).status==-EINVAL && called==6,
            "cost hint bypassed alias checks");
}

void exercise() {
    const rt::dynamic_domain domain{16,64,32};
    const rt::matrix_view input{data,16*64,0,16,64,64,1};
    const std::array<rt::projected_input,1> sources{{{input,rt::axis::row,rt::axis::column}}};
    rt::matrix_view dest{result,16*64,0,16,64,64,1};
    int calls = 0;
    auto run = [&](const linked &o) {
        return rt::dispatch_linked_2d(domain, sources, dest, o,
            [&](const auto &p, auto x, float *y) {
                ++calls;
                require(p.path == rt::dynamic_path::scalar, "host scalar callback");
                y[0] = x[0][0]+7;
                return 0;
            });
    };
    auto opts = legacy;
    opts.mode = policy::explicit_tile;
    opts.tile = {3,2,false,true};
    auto unavailable = run(linked(variants{},opts));
    require(unavailable.status == -EINVAL && !calls && !result[0], "unexpected default kernel");
    const auto custom = variants::only({opts.tile});
    const auto ok = run(linked(custom,opts));
    require(ok.status == 0 && calls == 1 && result[0] == 7 &&
            !std::strcmp(ok.reason,"thread-vector-unavailable"), "custom scalar fallback");
    opts.tile.unroll_rows = true;
    const auto wrong = run(linked(custom,opts));
    require(wrong.status == -EINVAL && calls == 1 &&
            !std::strcmp(wrong.reason,"tile-not-linked"), "silently substituted unroll policy");
    opts.tile.unroll_rows = false;
    opts.resources.registers = 2;
    const auto denied = run(linked(custom,opts));
    require(!denied.status && calls == 2 && !std::strcmp(denied.reason,"tile-resource-limit"),
            "explicit request ignored register budget");
    opts.resources = {};
    opts.resources.code_budget = 1;
    require(!std::strcmp(run(linked(custom,opts)).reason, "tile-resource-limit") && calls == 3,
            "explicit request ignored code budget");
    opts.resources.lmul = 7;
    require(run(linked(custom,opts)).status == -EINVAL && calls == 3, "invalid resources reached callback");
    opts.resources = {};
    opts.mode = policy::automatic;
    const linked scalar_only(variants::only({}),opts);
    const auto empty = rt::preselect_linked_dynamic(domain,scalar_only);
    require(empty.mode == policy::original && empty.linked.size() == 0 &&
            !std::strcmp(run(scalar_only).reason,"no-linked-tiles") && calls == 4, "scalar-only catalog");
    auto fixed = rt::preselect_linked_dynamic(domain,linked(variants::only({{3,2}}),opts));
    require(fixed.mode == policy::explicit_tile && fixed.tile.rows == 3 && fixed.tile.groups == 2 &&
            fixed.linked.size() == 1 && fixed.linked.contains(fixed.tile), "single custom kernel");
    require(!run(fixed).status && calls == 5, "prepared catalog must outlive source");
    fixed.resources.registers = 1;
    require(!std::strcmp(run(fixed).reason,"tile-resource-limit") && calls == 6,
            "stale preference violated current resource budget");
    fixed.resources = {};
    fixed.contract = sch::cell_contract::unknown;
    require(!std::strcmp(run(fixed).reason,"unproven-independent-cells") && calls == 7,
            "contract bypass after preparation");
    fixed.tile = {4,2};
    require(run(fixed).status == -EINVAL && calls == 7, "stale explicit kernel");
    require(rt::preselect_linked_dynamic({4,64,16},linked(variants::only({{12,2}}),opts)).mode == policy::original,
            "incomplete custom tiles");
    require(rt::preselect_linked_dynamic({32,96,16},linked(variants::only({{2,12}}),opts)).mode == policy::original,
            "custom candidate exceeds default registers");

    // A generated symbolic r4g2 body has eight unrolled updates and
    // two remaining loops, no matter how many residual cells execute.
    const auto single = variants::only({{4,2}});
    opts.resources.registers = 14;
    opts.resources.code_budget = 10;
    for (int n : {32,40}) {
        const auto once = rt::preselect_linked_dynamic({16,n,32},linked(single,opts));
        require(once.mode == policy::explicit_tile && once.tile.rows == 4 && once.tile.groups == 2,
                "symbolic body charged for static tail expansion");
    }
    opts.resources.code_budget = 9;
    require(rt::preselect_linked_dynamic(domain,linked(single,opts)).mode == policy::original,
            "mandatory symbolic tails not charged");
    opts.resources.code_budget = 10;
    opts.resources.registers = 13;
    require(rt::preselect_linked_dynamic(domain,linked(single,opts)).mode == policy::original,
            "insufficient register budget");
    opts.mode = policy::explicit_tile;
    opts.tile = {4,2};
    require(!std::strcmp(run(linked(single,opts)).reason,"tile-resource-limit") && calls == 8,
            "explicit register limit differs from automatic");
    opts.resources.registers = 14;
    require(!std::strcmp(run(linked(single,opts)).reason,"thread-vector-unavailable") && calls == 9,
            "exact register and code budgets must be admitted");
    opts.resources.code_budget = 9;
    require(!std::strcmp(run(linked(single,opts)).reason,"tile-resource-limit") && calls == 10,
            "explicit code limit differs from automatic");
}

// Verify every subset of the old variants against an independent filter
// of the public ranked candidates, with no registry-specific tie breaker.
void subsets() {
    int count = 0;
    for (int mask=0; mask<8; ++mask) {
        std::vector<tile> allowed;
        if (mask & 4) allowed.push_back({6,2});
        if (mask & 2) allowed.push_back({4,4});
        if (mask & 1) allowed.push_back({4,2});
        const linked opts(variants::only(allowed),legacy);
        for (int m : {0,4,6,12,31,64}) for (int n : {7,16,24,31,32,67,96})
        for (int k : {0,1,3,17,96}) {
            auto rank = sch::rank_tiles(m,n,k,8);
            const sch::tile_estimate *best = nullptr;
            for (const auto &e : rank.candidates) {
                if (!e.rejected.empty()) continue;
                if (e.tile.rows && (!opts.linked.contains(e.tile) || e.tile.rows>m ||
                                    e.tile.groups*8>n)) continue;
                if (!best || e.score<best->score) best=&e;
            }
            const auto expected = best ? best->tile : tile{0,0};
            const auto once = rt::preselect_linked_dynamic({m,n,k},opts);
            require(once.tile.rows == expected.rows && once.tile.groups == expected.groups &&
                    once.mode == (expected.rows ? policy::explicit_tile : policy::original),
                    "subset or canonical tie order");
            ++count;
        }
    }
    require(count == 1680, "unexpected subset count");
    std::printf("PASS: %d linked-schedule subset choices, budgets and callback checks\n",count);
}
} // namespace

int main() {
    inventory();
    compatibility();
    exercise();
    subsets();
}
