#pragma once
#include "register_block.h"

namespace tiramisu {
namespace schedule {

// Emit the update of an already initialized FP32 output. This is a
// low-level schedule builder for a trusted generator, not static analysis.
// The caller proves projections, independent cells, absence of side effects,
// and a single ordered self-update. The runtime adapter checks layout and
// supplies floor-divided block counts. All symbols must outlive codegen.
// Discard the entire generator on failure.
template<class Update>
void emit_dynamic_update(stages &keep, computation &seed, buffer &output,
                         expr rows, expr cols, expr depth, expr row_blocks, expr col_blocks,
                         const Halide::Target &target, register_tile tile,
                         cell_contract contract, Update update) {
    using T = Halide::Target;
    const bool blocked = tile.rows != 0 || tile.groups != 0;
    for (const auto &size : {rows, cols, depth, row_blocks, col_blocks})
        if (!size.is_defined() || size.get_data_type() != p_int32)
            throw std::invalid_argument("Expected int32 dynamic extents");
    if (!keep.empty() || !graph_reader::dynamic_seed(seed, output) || output.get_n_dims() != 2 ||
        seed.get_data_type() != p_float32 || output.get_elements_type() != p_float32 ||
        output.get_argument_type() != a_output || !target.has_feature(T::StrictFloat) ||
        contract != cell_contract::independent_dense_no_alias ||
        (blocked && (!register_detail::valid_dynamic_tile(tile) || !register_detail::vector_target(target))))
        throw std::invalid_argument("Expected an ordered independent FP32 update");

    for (const char *id : {"complete", "completei", "completek", "completej", "interior",
                           "blockRow", "blockColumn", "step", "withinRow", "group", "lane",
                           "right", "righti", "rightk", "rightj", "bottom", "bottomi",
                           "bottomk", "bottomj"})
        if (!graph_reader::free_symbol(id))
            throw std::invalid_argument(std::string("Reserved symbolic loop or stage: ") + id);

    computation *previous = &seed;
    auto append = [&](const std::string &name, const std::vector<var> &axes,
                      expr i, expr j, expr k) -> computation & {
        expr value = update(i, j, k);
        if (!value.is_defined() || value.get_data_type() != p_float32)
            throw std::invalid_argument("Expected a defined FP32 dynamic update");
        if (previous == &seed) graph_reader::guard_ordered(seed, target);
        keep.emplace_back(new computation(name, axes, value));
        auto &stage = *keep.back();
        stage.store_in(&output, {i, j});
        previous->then(stage, computation::root);
        previous = &stage;
        return stage;
    };
    auto plain = [&](const std::string &name, expr i0, expr i1, expr j0, expr j1) {
        var i(name + "i", i0, i1), k(name + "k", 0, depth), j(name + "j", j0, j1);
        auto &stage = append(name, {i, k, j}, i, j, k);
        graph_reader::guard_ordered(stage, target);
    };
    if (!blocked) {
        plain("complete", 0, rows, 0, cols);
        return;
    }
    const int lanes = target.natural_vector_size<float>();
    if (lanes != 8)
        throw std::invalid_argument("Dynamic tiles need non-singleton axes and 8 FP32 lanes");
    const int width = tile.groups * lanes;
    var io("blockRow", 0, row_blocks), jo("blockColumn", 0, col_blocks);
    var k("step", 0, depth), r("withinRow", 0, tile.rows), g("group", 0, tile.groups);
    var v("lane", 0, lanes);
    auto &body = append("interior", {io, jo, k, r, g, v},
                        io * tile.rows + r, jo * width + g * lanes + v, k);
    // The three outer loops have symbolic bounds. The inner three are
    // rectangular by construction, irrespective of the actual problem size.
    graph_reader::guard_vector(body, v, lanes);
    if (tile.unroll_groups) body.tag_unroll_level(g);
    if (tile.unroll_rows) body.tag_unroll_level(r);
    graph_reader::guard_ordered(body, target);
    // Right excludes the bottom rows. Bottom spans all columns. Each point
    // in the output has one writer and traverses exactly [0, depth).
    const expr full_rows = row_blocks * tile.rows;
    plain("right", 0, full_rows, col_blocks * width, cols);
    plain("bottom", full_rows, rows, 0, cols);
}

}  // namespace schedule
}  // namespace tiramisu
