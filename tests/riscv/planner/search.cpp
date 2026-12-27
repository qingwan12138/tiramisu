#include <tiramisu/schedule/register_plan.h>
#include <algorithm>
#include <cstdio>
#include <stdexcept>
using namespace tiramisu::schedule;

static void check(bool condition, const char *message) {
    if (!condition) throw std::runtime_error(message);
}

int main() {
    // An existing aggregate initializer must remain warning-free under -Wextra.
    plan_options legacy{policy::automatic, {4,2}, false, 0, 0, {}, {}, ""};
    check(legacy.candidates.empty(), "existing option lists must retain v1 behavior");
    const std::vector<register_tile> one{{4,4}};
    tile_resources limited;
    limited.registers = 12;
    const auto old = rank_tiles(4, 8, 64, 8, limited);
    check(old.candidates[2].rejected == "register-pressure", "v1 budget changed");
    const auto narrow = rank_static_tiles(4, 8, 64, 8, one, limited);
    check(narrow.version == "ordered-f32-v2" && narrow.candidates.size() == 2 &&
          narrow.candidates[1].registers == 9 && narrow.candidates[1].rejected.empty() &&
          narrow.state == decision::applied, "narrow specialized body should fit");
    const auto full = rank_static_tiles(4, 32, 64, 8, one, limited);
    check(full.state == decision::unchanged && full.candidates[1].registers == 24 &&
          full.candidates[1].rejected == "register-pressure", "full tile must still be filtered");
    check(rank_static_tiles(32, 16, 64, 8, {}).state == decision::invalid, "empty candidates");
    check(rank_static_tiles(32, 16, 64, 8, {{2,2},{2,2}}).state == decision::invalid, "duplicate");
    check(rank_static_tiles(32, 16, 64, 8, {{4,7}}).state == decision::invalid, "too large");
    check(rank_static_tiles(32, 16, 64, 0, one).state == decision::invalid, "invalid width");
    check(rank_static_tiles(INT32_MAX, 16, 64, 8, one).state == decision::invalid, "overflow");
    check(rank_static_tiles(32, 7, 64, 8, one).state == decision::unchanged, "short columns");
    const auto loops = rank_static_tiles(16, 32, 64, 8,
        {{4,2},{4,2,false,true},{4,2,true,false},{4,2,false,false}});
    check(loops.candidates.size() == 5, "unrolling choices must not collide");
    for (int i = 2; i <= 4; ++i)
        check(loops.candidates[i].score > loops.candidates[1].score,
              "a rolled inner loop must account for repeated accumulator traffic");
    const auto low_budget = rank_static_tiles(16, 32, 64, 8,
        {{4,2},{4,2,false,true}}, limited);
    check(low_budget.variant == "r4g2-loop-r" && low_budget.candidates[1].rejected == "register-pressure",
          "a smaller working set should remain eligible under pressure");
    for (size_t i = 0; i < loops.candidates.size(); ++i)
        for (size_t j = 0; j < i; ++j)
            check(loops.candidates[i].variant != loops.candidates[j].variant, "ambiguous cache key");

    // Check the bounds independently. Only the largest materialized region
    // controls register demand. Smaller edge pieces accumulate code size.
    size_t tested = 0;
    for (int rows : {1,2,3,4,5,7,13,37})
        for (int lanes : {2,4,8,16})
            for (int cols = lanes; cols <= 5*lanes+3; ++cols)
                for (int h = 1; h <= 24; ++h)
                    for (int g = 1; h*g <= 24; ++g)
                        for (unsigned flags = 0; flags < 4; ++flags) {
                            const register_tile t{h,g,bool(flags&1),bool(flags&2)};
                            const auto p = rank_static_tiles(rows, cols, 17, lanes, {t});
                            const auto &e = p.candidates.at(1);
                            const int height = t.unroll_rows ? std::min(rows,h) : 1;
                            const int groups = t.unroll_groups ? std::min(cols/lanes,g) : 1;
                            check(e.registers == height*groups + groups + 4, "live-register count");
                            check(e.code_size >= height*groups && e.score > 0, "code size or score");
                            check((e.registers <= 32 && e.code_size <= 64) == e.rejected.empty(),
                                  "limit enforcement");
                            ++tested;
                        }
    std::printf("PASS: %zu static candidate and boundary checks\n", tested);
}
