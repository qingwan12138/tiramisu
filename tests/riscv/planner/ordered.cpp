// Exercise public APIs after a legal plan has been applied. Every invocation
// has its own process and directory so a previous object cannot mask failure.
#include <tiramisu/schedule/register_block.h>
#include <iostream>
#include <string>

using namespace tiramisu;
namespace sch = tiramisu::schedule;

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    const std::string mode = argv[1];
    init("ordered_cells");
    constexpr int rows = 4;
    const int cols = mode == "reverse-tail" ? 10 : 12;
    const int depth = mode == "whole" ? 8 : 4;
    auto target = spacemit_x100_target();
    target.set_feature(Halide::Target::NoRuntime);
    const bool legacy = mode == "legacy" || mode == "legacy-half";
    if (!legacy) target.set_feature(Halide::Target::StrictFloat);
    var i("i", 0, rows), j("j", 0, cols), k("k", 0, depth);
    input a("a", {i, k}, p_float32), b("b", {k, j}, p_float32);
    computation seed("seed", {i, j}, expr(0.0f));
    buffer x("x", {rows, depth}, p_float32, a_input);
    buffer y("y", {depth, cols}, p_float32, a_input);
    buffer z("z", {rows, cols}, p_float32, a_output);
    a.store_in(&x);
    b.store_in(&y);
    seed.store_in(&z, {i, j});
    auto update = [&](expr r, expr c, expr t) { return seed(r, c) + a(r, t) * b(t, c); };
    sch::plan_options options;
    options.mode = sch::policy::explicit_tile;
    options.tile = {4, 2};
    options.required = true;
    constexpr auto contract = sch::cell_contract::independent_dense_no_alias;
    sch::stages keep;
    if (legacy) {
        if (!sch::register_block(keep, "tile", seed, z, rows, cols, 0, depth, target,
                                 options.tile, contract, update)) return 3;
    } else {
        auto plan = sch::analyze(seed, z, rows, cols, 0, depth, target, contract, update, options);
        if (!sch::apply(keep, "tile", seed, z, rows, cols, 0, depth, target, contract, update, plan)) {
            std::cerr << "Failed to apply ordered plan " << plan.reason << '\n';
            return 3;
        }
    }
    // Both rectangles have axes (k,row,lane). Matching k and lane extents
    // ensure checking only the vector length would silently vectorize k.
    if (keep.size() != 2) return 4;
    // Generating an AST freezes the loop order and access expressions. A
    // later restoration of the schedule must not certify the stale AST.
    if (mode == "ast-base" || mode == "ast-half" || mode == "ast-reverse" ||
        mode == "ast-input" || mode == "domain-reverse" || mode == "domain-reset" ||
        mode == "domain-clear") {
        auto *f = global::get_implicit_function();
        if (mode == "ast-half") keep.back()->interchange(0, 2);
        if (mode == "ast-reverse" || mode == "domain-reverse") keep.back()->loop_reversal(0);
        if (mode == "ast-input") a.store_in(&x, {i, expr(depth - 1) - k});
        f->set_arguments({&x, &y, &z});
        f->gen_time_space_domain();
        if (mode == "domain-reverse") keep.back()->loop_reversal(0);
        if (mode == "domain-reset" || mode == "domain-clear") {
            f->reset_all_static_dims_to_zero();
            if (mode == "domain-reset") {
                f->gen_time_space_domain();
            } else {
                // Rebuilding only individual domains preserves the root
                // edges in the graph but loses their actual static order.
                seed.gen_time_space_domain();
                for (auto &stage : keep) stage->gen_time_space_domain();
            }
        }
        f->gen_isl_ast();
        if (mode == "ast-half") keep.back()->interchange(0, 2);
        if (mode == "ast-reverse") keep.back()->loop_reversal(0);
        if (mode == "ast-input") a.store_in(&x, {i, k});
        f->gen_halide_stmt();
        f->gen_halide_obj("ordered_cells.o", target);
        return 0;
    }
    if (mode == "half" || mode == "legacy-half" || mode == "restore") {
        keep.back()->interchange(0, 2);
        if (mode == "restore") keep.back()->interchange(0, 2);
    } else if (mode == "whole") {
        keep.front()->interchange(0, 2);
    } else if (mode == "reverse" || mode == "reverse-tail") {
        keep.back()->loop_reversal(0);
    } else if (mode == "relaxed" || mode == "ir-relaxed") {
        target.set_feature(Halide::Target::StrictFloat, false);
    } else if (mode == "scalar") {
        target.set_feature(Halide::Target::RVV, false);
    } else if (mode == "post-k") {
        keep.front()->tag_parallel_level(0);
    } else if (mode == "post-vector") {
        keep.back()->tag_vector_level(0, depth);
    } else if (mode == "post-fuse") {
        seed.then(*keep.front(), 0);
    } else if (mode == "post-seed") {
        seed.add_predicate(i > expr(0));
    } else if (mode == "post-update") {
        keep.front()->set_expression(expr(42.0f));
    } else if (mode == "post-output-map") {
        seed.store_in(&z, {i, expr(cols - 1) - j});
    } else if (mode == "post-input-map") {
        a.store_in(&x, {i, k + expr(1)});
    } else if (mode == "input-stride") {
        // Restore the original access map, keeping the new physical stride.
        a.storage_fold(k, 2);
        a.store_in(&x);
    } else if (mode == "output-stride") {
        seed.storage_fold(j, 4);
        seed.store_in(&z, {i, j});
    } else if (mode == "post-let") {
        keep.back()->add_associated_let_stmt("c1", expr(0));
    } else if (mode != "base" && mode != "legacy") {
        return 2;
    }
    if (mode == "ir-relaxed")
        global::get_implicit_function()->get_halide_ir({&x, &y, &z}, target);
    else
        tiramisu::codegen({&x, &y, &z}, "ordered_cells.o", target);
    return 0;
}
