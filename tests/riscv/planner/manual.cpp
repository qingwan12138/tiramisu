// A low-level annotation has no target at the point it is created. A
// subsequent RVV lowering must check the tagged axis even at equal widths.
#include <tiramisu/tiramisu.h>
#include <string>
using namespace tiramisu;

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    using T = Halide::Target;
    const std::string mode(argv[1]);
    init("manual_axis");
    auto target = mode == "host" ? T(T::Linux, T::X86, 64) :
                  mode == "scalar" ? T(T::Linux, T::RISCV, 64) : spacemit_x100_target();
    target.set_feature(T::NoRuntime);
    // With one row, ISL drops i. Vectorizing AST depth 1 would now run
    // the dependent k steps concurrently on the very same output cell.
    if (mode == "sum-base" || mode == "sum" || mode == "sum-ir" || mode == "sum-split") {
        const int rows = mode == "sum-base" ? 2 : 1;
        var i("i", 0, rows), j("j", 0, 4), k("k", 0, 4);
        computation seed("seed", {i,j}, expr(0));
        computation update("update", {i,j,k}, seed(i,j) + k + expr(1));
        buffer out("out", {rows,4}, p_int32, a_output);
        seed.store_in(&out, {i,j});
        update.store_in(&out, {i,j});
        seed.then(update, computation::root);
        if (mode == "sum-split") update.vectorize(j, 4);
        else update.tag_vector_level(j, 4);
        if (mode == "sum-ir") global::get_implicit_function()->get_halide_ir({&out}, target);
        else tiramisu::codegen({&out}, "manual_axis.o", target);
        return 0;
    }
    if (mode == "inner" || mode == "stale-inner" || mode == "inner-stale") {
        var i("i", 0, 4), j("j", 0, 4), k("k", 0, 7);
        computation fill("fill", {i,j,k}, (i * 4 + j) * 7 + k);
        fill.tag_vector_level(j, 4);
        if (mode == "stale-inner") fill.interchange(0, 1);
        fill.unroll(k, 4);
        if (mode == "inner-stale") fill.interchange(0, 1);
        buffer out("out", {4,4,7}, p_int32, a_output);
        fill.store_in(&out);
        tiramisu::codegen({&out}, "manual_axis.o", target);
        return 0;
    }
    const int cols = mode == "split" ? 9 : 4;
    var i("i", 0, 4), j("j", 0, cols);
    computation fill("fill", {i, j}, i * cols + j);
    if (mode == "split") {
        fill.vectorize(j, 4);
    } else {
        fill.tag_vector_level(j, 4);
        if (mode == "stale" || mode == "restore" || mode == "ir" || mode == "obj" ||
            mode == "after-ast" || mode == "after-stmt" ||
            mode == "host" || mode == "scalar") {
            fill.interchange(0, 1);
            if (mode == "restore") fill.interchange(0, 1);
        } else if (mode != "base") {
            return 2;
        }
    }
    buffer out("out", {4, cols}, p_int32, a_output);
    fill.store_in(&out);
    auto *f = global::get_implicit_function();
    if (mode == "ir") {
        f->get_halide_ir({&out}, target);
    } else if (mode == "obj" || mode == "after-ast" || mode == "after-stmt") {
        f->set_arguments({&out});
        f->gen_time_space_domain();
        f->gen_isl_ast();
        if (mode == "after-ast") fill.interchange(0, 1);
        f->gen_halide_stmt();
        if (mode == "after-stmt") fill.interchange(0, 1);
        f->gen_halide_obj("manual_axis.o", target);
    } else {
        tiramisu::codegen({&out}, "manual_axis.o", target);
    }
    return 0;
}
