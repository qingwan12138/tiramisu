#include <tiramisu/schedule/register_plan.h>

#include <iostream>
#include <stdexcept>

using namespace tiramisu::schedule;

namespace {
void check(bool condition, const char *message) {
    if (!condition) throw std::runtime_error(message);
}
}

int main() try {
    for (int lanes : {2, 4, 8, 16, 32}) {
        for (int rows : {1, 3, 4, 5, 6, 7, 13, 37}) {
            for (int cols = 1; cols <= 4 * lanes + 9; ++cols) {
                for (auto t : {register_tile{4, 2}, register_tile{4, 4}, register_tile{6, 2}}) {
                    std::vector<int> hits(rows * cols);
                    for (const auto &r : register_detail::partition(rows, cols, lanes, t)) {
                        for (int io = 0; io < r.blocks_i; ++io)
                            for (int jo = 0; jo < r.blocks_j; ++jo)
                                for (int i = 0; i < r.height; ++i)
                                    for (int g = 0; g < r.groups; ++g)
                                        for (int v = 0; v < r.width; ++v) {
                                            int row = r.i + io * r.height + i;
                                            int col = r.j + (jo * r.groups + g) * r.width + v;
                                            check(row < rows && col < cols, "out of bounds");
                                            ++hits.at(row * cols + col);
                                        }
                    }
                    for (int n : hits) check(n == 1, "duplicate or missing cell");
                }
            }
        }
    }
    for (int size : {0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 71, 83, 128}) {
        const auto a = rank_tiles(37, size, 53, 8);
        const auto b = rank_tiles(37, size, 53, 8);
        check(a.variant == b.variant && a.reason == b.reason, "non-deterministic ranking");
        if (size < 8) check(a.state == decision::unchanged, "short row");
        else check(a.candidates.size() == 4, "candidate set");
        std::cout << "columns=" << size << " selected=" << a.variant;
        for (const auto &e : a.candidates)
            std::cout << ' ' << e.variant << '=' << e.score << '/' << e.rejected;
        std::cout << '\n';
    }
    check(rank_tiles(64, 64, 64, 8).state == decision::applied, "blocked candidate");
    check(rank_tiles(64, 64, 2, 8).state == decision::unchanged, "short K setup");
    check(rank_tiles(1, 8, 32, 8).state == decision::unchanged, "small job");
    check(rank_tiles(64, 64, 0, 8).state == decision::unchanged, "empty reduction");
    check(rank_tiles(-1, 9, 2, 8).state == decision::invalid, "negative shape");
    check(rank_tiles(INT32_MAX, INT32_MAX, 2, 8).state == decision::invalid, "size overflow");
    check(rank_tiles(9, 9, 2, 7).state == decision::invalid, "invalid width");
    tile_resources r;
    r.lmul = 4;
    check(rank_tiles(64, 64, 64, 8, r).state == decision::unchanged, "register budget");
    r.lmul = 1;
    r.code_budget = 1;
    check(rank_tiles(64, 64, 64, 8, r).state == decision::unchanged, "code budget");
    r.code_budget = 64;
    r.row_reads = r.column_reads = r.cell_reads = 32;
    check(rank_tiles(1, INT32_MAX / 4, INT32_MAX, 8, r).state == decision::unchanged,
          "large estimate");
    check(register_detail::partition(2, 8, 8, {1, INT32_MAX}).empty(), "tile overflow");
    check(register_detail::partition(INT32_MAX, 8, 8, {4, 2}).empty(), "offset overflow");
    std::cout << "PASS: deterministic tile ranking and exact region coverage\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
