#pragma once

#include <tiramisu/tiramisu.h>
#include <memory>
#include <stdexcept>
#include <vector>

namespace tiramisu {
namespace schedule {

// Construction-time schedule for a rectangular family of ordered reductions.
// No existing definitions or their predicates are rewritten. The generator
// supplies a pure update expression for one cell. All its other loads must be
// read-only and disjoint from the dense output. No inter-cell dependencies,
// aliases or indirect stores are supported. If not proven, use the old path.
struct register_tile {
    int rows;
    int groups;
    bool unroll_rows = true;
    bool unroll_groups = true;
};

enum class cell_contract { unknown, independent_dense_no_alias };
using stages = std::vector<std::unique_ptr<computation>>;

// A false result means no stage was created. Keep stages alive until codegen.
// The caller initializes the output separately, allowing arbitrary seeds.
// Each region covers a disjoint rectangle. Singleton loop axes are omitted
// up front because ISL elides them before Halide resolves depth-based tags.
template<class Update>
bool register_block(stages &keep, const std::string &prefix, computation &seed,
                    buffer &out, int rows, int cols, int first, int count,
                    const Halide::Target &target, register_tile tile,
                    cell_contract contract, Update update) {
    if (contract != cell_contract::independent_dense_no_alias ||
        target.arch != Halide::Target::RISCV || !target.has_feature(Halide::Target::RVV) ||
        rows <= 0 || cols <= 0 || first < 0 || count <= 0 || first > INT32_MAX - count ||
        tile.rows < 1 || tile.groups < 1 || tile.rows > 24 || tile.groups > 24 / tile.rows ||
        out.get_n_dims() != 2 || !out.has_constant_extents() ||
        out.get_elements_type() != p_float32 || out.get_argument_type() != a_output ||
        out.get_dim_sizes()[0].get_int_val() != rows ||
        out.get_dim_sizes()[1].get_int_val() != cols)
        return false;
    const int lanes = target.natural_vector_size<float>();
    if (lanes < 2 || cols < lanes || count < 2) return false;
    computation *previous = &seed;
    auto region = [&](int i0, int ni, int height, int j0, int nj, int groups, int width) {
        if (!ni || !nj) return;
        const std::string id = prefix + std::to_string(keep.size());
        std::vector<var> axes;
        auto axis = [&](std::string suffix, int extent) -> expr {
            if (extent == 1) return expr(0);
            axes.emplace_back(id + suffix, 0, extent);
            return axes.back();
        };
        // io, jo, k, row, vector group, lane. K is never reordered within
        // a cell. Unrolling independent rows exposes shared column loads.
        const expr io = axis("io", ni);
        const expr jo = axis("jo", nj);
        var k(id + "k", first, first + count);
        axes.push_back(k);
        const int row_level = static_cast<int>(axes.size());
        const expr r = axis("r", height);
        const int group_level = static_cast<int>(axes.size());
        const expr g = axis("g", groups);
        const expr v = axis("v", width);
        const expr i = io * height + r + i0;
        const expr j = jo * (groups * width) + g * width + v + j0;
        keep.emplace_back(new computation(id, axes, update(i, j, k)));
        auto &stage = *keep.back();
        stage.store_in(&out, {i, j});
        if (width == lanes && !stage.vectorize(axes.back(), target))
            throw std::runtime_error("Expected a complete independent vector group");
        // Only a separately constructed, exact, contiguous residual domain
        // can use this narrower tag. Never round it up or overlap the last
        // full group: these stores update an existing reduction.
        if (width > 1 && width * 2 == lanes)
            stage.tag_vector_level(axes.back(), width);
        if (height > 1 && tile.unroll_rows) stage.tag_unroll_level(row_level);
        if (groups > 1 && tile.unroll_groups) stage.tag_unroll_level(group_level);
        previous->then(stage, computation::root);
        previous = &stage;
    };
    const int width = tile.groups * lanes;
    auto strip = [&](int start, int blocks, int height) {
        if (!blocks) return;
        region(start, blocks, height, 0, cols / width, tile.groups, lanes);
        const int extra = (cols % width) / lanes;
        if (extra) region(start, blocks, height, cols - cols % width, 1, extra, lanes);
        // Avoid non-power-of-two fixed vectors: widening a seven-lane load
        // can cross the final guard page. Use one exact half group and
        // leave the remaining cells to the ordinary scalar loop.
        int left = cols % lanes;
        if (lanes >= 4 && left >= lanes / 2) {
            region(start, blocks, height, cols - left, 1, 1, lanes / 2);
            left -= lanes / 2;
        }
        if (left) region(start, blocks, height, cols - left, 1, 1, left);
    };
    strip(0, rows / tile.rows, tile.rows);
    if (rows % tile.rows) strip(rows - rows % tile.rows, 1, rows % tile.rows);
    return true;
}
}  // namespace schedule
}  // namespace tiramisu
