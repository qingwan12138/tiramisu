#include <tiramisu/tiramisu.h>
#include <isl/map.h>
#include <isl/set.h>
#include <cstdint>

#include "rvv_sizes.h"
#include "x100_cases.h"

using namespace tiramisu;
using namespace rvv_test;

namespace {

void check_fallbacks(const Halide::Target &target) {
    auto *f = global::get_implicit_function();
    var i("i");
    computation fresh("{fresh[i]: 0<=i<16}", expr(1), true, p_int32, f);
    if (!supports_riscv_cpu_target(target)) ERROR("Expected a supported RVV target", true);
    for (auto feature : {Halide::Target::SoftFloatABI, Halide::Target::AVX, Halide::Target::JIT}) {
        const auto invalid = target.with_feature(feature);
        isl_map *before = isl_map_copy(fresh.get_schedule());
        if (supports_riscv_cpu_target(invalid) || fresh.vectorize(i, invalid) ||
            isl_map_is_equal(before, fresh.get_schedule()) != isl_bool_true ||
            f->get_computation_by_name(fresh.get_name()).size() != 1) {
            ERROR("An invalid target changed a fresh schedule", true);
        }
        isl_map_free(before);
    }
    computation param("[n]->{param[i]: 0<=i<n}", expr(1), true, p_int32, f);
    computation offset("[n]->{offset[i]: n<=i<n+16}", expr(1), true, p_int32, f);
    computation triangle("{triangle[j,i]: 0<=i<=j<16}", expr(1), true, p_int32, f);
    computation singleton("{singleton[b,i,j]: b=0 and 0<=i<8 and 0<=j<3}", expr(1), true, p_int32, f);
    computation skipped("{skipped[i]: 0<=i<16}", expr(1), false, p_int32, f);
    computation inlined("{inlined[i]: 0<=i<16}", expr(1), true, p_int32, f);
    inlined.set_inline(true);
    computation tagged("{tagged[i,j]: 0<=i<16 and 0<=j<4}", expr(1), true, p_int32, f);
    tagged.tag_vector_level(1, 4);
    // Splitting off i=8 must never discard the condition that excludes it.
    computation guarded("{guarded[i]: 0<=i<9}", expr(1), true, p_int32, f);
    guarded.add_predicate(i < expr(8));
    // A name-only tag on the second definition would vectorize the first one.
    computation multi("{multi[i]: 0<=i<16}", expr(1), true, p_int32, f);
    multi.add_definitions("{multi[i]: 16<=i<24}", expr(2), true, p_int32, f);
    for (auto *c : {&param, &offset, &triangle, &singleton, &skipped, &inlined, &tagged,
                    &guarded, &multi, &multi.get_update(1)}) {
        const auto definitions = f->get_computation_by_name(c->get_name()).size();
        isl_map *before = isl_map_copy(c->get_schedule());
        const bool scheduled = c->vectorize(i, target);
        const auto unchanged = isl_map_is_equal(before, c->get_schedule());
        isl_map_free(before);
        if (scheduled || unchanged != isl_bool_true ||
            f->get_computation_by_name(c->get_name()).size() != definitions) {
            ERROR("Expected an unchanged schedule for " << c->get_name(), true);
        }
    }
}

void stale_vector_tag(const std::string &name, const Halide::Target &target, int height, bool restore = false) {
    var i("i", 0, height), j("j", 0, lanes32);
    computation fill("fill", {i, j}, i * lanes32 + j);
    if (!fill.vectorize(j, target)) {
        ERROR("Expected a full vector before interchange", true);
    }
    // A depth-only tag would select i even when i and j have equal extents.
    fill.interchange(i, j);
    if (restore) fill.interchange(j, i);
    buffer out("out", {height, lanes32}, p_int32, a_output);
    fill.store_in(&out);
    tiramisu::codegen({&out}, name + ".o", target);
}

void split_vector_tag(const std::string &name, const Halide::Target &target, int width) {
    var i("i", 0, lanes32), j("j", 0, width);
    computation fill("splitfill", {i, j}, i * width + j);
    if (!fill.vectorize(j, target)) ERROR("Expected a split vector", true);
    // The main update has two equally wide axes, even with a scalar tail.
    fill.get_update(0).interchange(0, 2);
    buffer out("out", {lanes32, width}, p_int32, a_output);
    fill.store_in(&out);
    tiramisu::codegen({&out}, name + ".o", target);
}

void stale_outer_unroll(const std::string &name, const Halide::Target &target) {
    // A 3-row loop leaves a tail and no new level. An interchange on either
    // side of that restriction still invalidates the two-lane k tag.
    const bool split = name == "rvv_outer_split";
    const int height = split ? 4 : 3;
    var i("i", 0, height), j("j", 0, 2), k("k", 0, 2);
    computation fill("outerfill", {i, j, k}, i * 4 + j * 2 + k);
    fill.tag_vector_level(k, 2);
    if (name == "rvv_stale_outer") fill.interchange(1, 2);
    const int depth = isl_map_dim(fill.get_schedule(), isl_dim_out);
    fill.unroll(i, 2);
    // With four rows, a real split puts j at level 2 instead of k.
    if (isl_map_dim(fill.get_schedule(), isl_dim_out) != depth + (split ? 2 : 0))
        ERROR("Unexpected schedule depth after outer unroll", true);
    if (name == "rvv_outer_stale") fill.interchange(1, 2);
    buffer out("out", {height, 2, 2}, p_int32, a_output);
    fill.store_in(&out);
    tiramisu::codegen({&out}, name + ".o", target);
}

void tiled_outer_unroll(const std::string &name, const Halide::Target &target) {
    var i("i", 0, 11), j("j", 0, 11), i0("i0"), j0("j0"), i1("i1"), j1("j1");
    computation fill("tiledfill", {i, j}, i * 11 + j);
    fill.tile(i, j, 2, 2, i0, j0, i1, j1);
    fill.vectorize(j1, 2);
    fill.unroll(i1, 2);
    // The full block retains the original j1 axis. Its two disjoint tails
    // cover the final column (including the corner) and the rest of row 10.
    auto has_domain = [](computation &stage, const char *expected) {
        auto *actual = isl_map_domain(isl_map_copy(stage.get_schedule()));
        actual = isl_set_intersect(actual, isl_set_copy(stage.get_iteration_domain()));
        auto *wanted = isl_set_read_from_str(isl_set_get_ctx(actual), expected);
        const bool same = isl_set_is_equal(actual, wanted) == isl_bool_true;
        isl_set_free(wanted);
        isl_set_free(actual);
        return same;
    };
    if (global::get_implicit_function()->get_computation_by_name("tiledfill").size() != 3 ||
        !has_domain(fill.get_update(0), "{ tiledfill[i,j] : 0 <= i,j < 10 }") ||
        !has_domain(fill.get_update(1), "{ tiledfill[i,j] : 0 <= i < 11 and j = 10 }") ||
        !has_domain(fill.get_update(2), "{ tiledfill[i,j] : i = 10 and 0 <= j < 10 }"))
        ERROR("Unexpected partition after vectorization and outer unroll", true);
    buffer out("out", {11, 11}, p_int32, a_output);
    fill.store_in(&out);
    tiramisu::codegen({&out}, name + ".o", target);
}

void fused_vector_tags(const std::string &name, const Halide::Target &target) {
    var i("i", 0, lanes32), j("j", 0, lanes32);
    computation first("first", {i, j}, i * lanes32 + j);
    computation second("second", {i, j}, i * lanes32 + j + 100);
    if (!first.vectorize(j, target) || !second.vectorize(j, target)) {
        ERROR("Expected full vectors before fusion", true);
    }
    if (name == "rvv_fused_first") first.interchange(i, j);
    if (name == "rvv_fused_second") second.interchange(i, j);
    first.then(second, 1);
    buffer a("a", {lanes32, lanes32}, p_int32, a_output);
    buffer b("b", {lanes32, lanes32}, p_int32, a_output);
    first.store_in(&a);
    second.store_in(&b);
    tiramisu::codegen({&a, &b}, name + ".o", target);
}

void contextual_vector_tag(const std::string &name, const Halide::Target &target) {
    auto *f = global::get_implicit_function();
    f->set_context_set("[n] -> { : n = 8 }");
    var i("i"), j("j"), k("k");
    computation fill("[n] -> { ctxfill[i,j,k] : 0 <= i < n and 0 <= j,k < 8 }",
                     i * 64 + j * 8 + k, true, p_int32, f);
    if (!fill.vectorize(j, target)) ERROR("Expected a full vector under n=8", true);
    // ISL can eliminate i after specialization. Depth 1 then selects k.
    if (name == "rvv_context_stale") f->set_context_set("[n] -> { : n = 1 }");
    buffer out("out", {8, 8, 8}, p_int32, a_output);
    fill.store_in(&out);
    tiramisu::codegen({&out}, name + ".o", target);
}

void vector_add(const std::string &name, const Halide::Target &target, int count, int start = 0) {
    var index("index", 0, count), i("i", start, start + count);
    input a("a", {index}, p_int32), b("b", {index}, p_int32);
    computation sum("sum", {i}, a(i - start) + b(i - start));

    const Halide::Target scalar(Halide::Target::Linux, Halide::Target::RISCV, 64);
    if (sum.vectorize(i, scalar) || sum.vectorize(i, target) != (count >= lanes32)) {
        ERROR("Unexpected vector schedule for " << name, true);
    }

    buffer x("x", {count}, p_int32, a_input);
    buffer y("y", {count}, p_int32, a_input);
    buffer z("z", {count}, p_int32, a_output);
    a.store_in(&x);
    b.store_in(&y);
    sum.store_in(&z, {i - start});
    tiramisu::codegen({&x, &y, &z}, name + ".o", target);
}

void gemm(const std::string &name, const Halide::Target &target) {
    var i("i", 0, rows), j("j", 0, cols), k("k", 0, inner);
    input a("a", {i, k}, p_float32), b("b", {k, j}, p_float32), c("c", {i, j}, p_float32);
    computation scale("scale", {i, j}, c(i, j) * 0.5f);
    computation update("update", {i, j, k}, c(i, j) + a(i, k) * b(k, j) * 1.5f);

    // Vectorize independent columns, keeping the reduction over k sequential.
    update.interchange(j, k);
    if (!update.vectorize(j, target)) {
        ERROR("Expected a vectorized FP32 update", true);
    }
    scale.then(update, computation::root);

    buffer x("x", {rows, inner}, p_float32, a_input);
    buffer y("y", {inner, cols}, p_float32, a_input);
    buffer z("z", {rows, cols}, p_float32, a_output);
    a.store_in(&x);
    b.store_in(&y);
    c.store_in(&z);
    scale.store_in(&z);
    update.store_in(&z, {i, j});
    tiramisu::codegen({&x, &y, &z}, name + ".o", target);
}

void two_mm(const std::string &name, const Halide::Target &target) {
    var i("i", 0, rows), j("j", 0, cols), k("k", 0, inner), l("l", 0, middle);
    input a("a", {i, k}, p_float64), b("b", {k, l}, p_float64);
    input c("c", {l, j}, p_float64), d("d", {i, j}, p_float64), tmp("tmp", {i, l}, p_float64);
    computation zero("zero", {i, l}, 0.0);
    computation first("first", {i, k, l}, tmp(i, l) + a(i, k) * b(k, l) * 1.5);
    computation scale("scale", {i, j}, d(i, j) * 0.5);
    computation second("second", {i, l, j}, d(i, j) + tmp(i, l) * c(l, j));

    if (!first.vectorize(l, target) || !second.vectorize(j, target)) {
        ERROR("Expected two vectorized FP64 updates", true);
    }
    zero.then(first, computation::root);
    first.get_last_update().then(scale, computation::root).then(second, computation::root);

    buffer x("x", {rows, inner}, p_float64, a_input);
    buffer y("y", {inner, middle}, p_float64, a_input);
    buffer w("w", {middle, cols}, p_float64, a_input);
    buffer z("z", {rows, cols}, p_float64, a_output);
    buffer t("t", {rows, middle}, p_float64, a_temporary);
    a.store_in(&x);
    b.store_in(&y);
    c.store_in(&w);
    d.store_in(&z);
    tmp.store_in(&t);
    zero.store_in(&t);
    first.store_in(&t, {i, l});
    scale.store_in(&z);
    second.store_in(&z, {i, j});
    tiramisu::codegen({&x, &y, &w, &z}, name + ".o", target);
}

// Paired variants share bounds, initialization, layout and reduction order.
// Every invocation starts from zero so a timing batch can reuse its buffers.
bool comparison_gemm(const std::string &name, const Halide::Target &x100) {
    const auto split = name.rfind('_');
    if (split == std::string::npos) return false;
    const auto divider = name.rfind('_', split - 1);
    if (divider == std::string::npos || divider >= split) return false;
    const auto prefix = name.substr(0, divider);
    const auto schedule = name.substr(divider + 1, split - divider - 1);
    const auto isa = name.substr(split + 1);
    if (schedule != "plain" && schedule != "tiled" && schedule != "unrolled")
        return false;
    // Keep the original symbol names for the square application example.
    const x100_test::Shape *selected = nullptr;
    for (const auto &s : x100_test::shapes) {
        std::string stem = "gemm";
        if (std::string(s.name) != "square") stem += "_" + std::string(s.name);
        if (stem == prefix) selected = &s;
    }
    if (!selected) return false;
    const auto &shape = *selected;
    if (isa != "scalar" && isa != "rvv") return false;
    const bool rvv = isa == "rvv";
    // Supply the weak Halide runtime only once, from an RV64GC object.
    // Link order must never pull in an RVV implementation on a scalar CPU.
    auto target = rvv ? x100 : Halide::Target(Halide::Target::Linux, Halide::Target::RISCV, 64);
    if (name != "gemm_plain_scalar")
        target.set_feature(Halide::Target::NoRuntime);
    var i("i", 0, shape.rows), j("j", 0, shape.cols), k("k", 0, shape.inner);
    input a("a", {i, k}, p_float32), b("b", {k, j}, p_float32);
    computation zero("zero", {i, j}, 0.0f);
    computation update("update", {i, j, k}, zero(i, j) + a(i, k) * b(k, j));
    update.interchange(j, k);
    var io("io"), ko("ko"), ii("ii"), ki("ki");
    if (schedule != "plain")
        update.tile(i, k, x100_test::tile_rows, x100_test::tile_depth, io, ko, ii, ki);
    if (update.vectorize(j, target) != rvv) {
        ERROR("Unexpected vectorization decision for " << name, true);
    }
    if (schedule == "unrolled")
        update.tag_unroll_level(ki);
    zero.then(update, computation::root);

    buffer x("x", {shape.rows, shape.inner}, p_float32, a_input);
    buffer y("y", {shape.inner, shape.cols}, p_float32, a_input);
    buffer z("z", {shape.rows, shape.cols}, p_float32, a_output);
    a.store_in(&x);
    b.store_in(&y);
    zero.store_in(&z);
    update.store_in(&z, {i, j});
    tiramisu::codegen({&x, &y, &z}, name + ".o", target);
    return true;
}

}  // namespace

int main(int argc, char **argv) try {
    if (argc != 2) return 2;
    const std::string name = argv[1];
    tiramisu::init(name);
    const auto target = tiramisu::spacemit_x100_target();
    if (target.natural_vector_size<int32_t>() != lanes32 ||
        target.natural_vector_size<float>() != lanes32 ||
        target.natural_vector_size<double>() != lanes64) {
        ERROR("Expected 8 i32, 8 f32 and 4 f64 lanes on X100", true);
    }
    if (name == "rvv_fallbacks") {
        check_fallbacks(target);
    } else if (name == "rvv_split_16" || name == "rvv_split_17") {
        split_vector_tag(name, target, name == "rvv_split_16" ? 16 : 17);
    } else if (name == "rvv_stale_outer" || name == "rvv_outer_stale" || name == "rvv_outer_split") {
        stale_outer_unroll(name, target);
    } else if (name == "rvv_outer_11") {
        tiled_outer_unroll(name, target);
    } else if (name == "rvv_context_ok" || name == "rvv_context_stale") {
        contextual_vector_tag(name, target);
    } else if (name == "rvv_fused_first" || name == "rvv_fused_second" || name == "rvv_fused_ok") {
        fused_vector_tags(name, target);
    } else if (name == "rvv_stale_tag_8" || name == "rvv_restored_tag") {
        stale_vector_tag(name, target, lanes32, name == "rvv_restored_tag");
    } else if (name == "rvv_stale_tag_3" || name == "rvv_stale_tag_16") {
        stale_vector_tag(name, target, name == "rvv_stale_tag_3" ? 3 : 16);
    } else if (name == "rvv_add_i32") {
        vector_add(name, target, length);
    } else if (name.find("rvv_add_i32_") == 0) {
        for (int n : {1, 7, 8, 9, 16, 17}) {
            if (name == "rvv_add_i32_" + std::to_string(n)) {
                // Cover a nonzero lower bound for both a full group and a tail.
                vector_add(name, target, n, n == 8 || n == 9 ? 3 : 0);
                return 0;
            }
        }
        return 2;
    } else if (name == "rvv_gemm_f32") {
        gemm(name, target);
    } else if (name == "rvv_2mm_f64") {
        two_mm(name, target);
    } else if (!comparison_gemm(name, target)) {
        return 2;
    }
} catch (const Halide::Error &error) {
    std::cerr << error.what() << std::endl;
    return 1;
}
