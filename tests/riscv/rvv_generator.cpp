#include <tiramisu/tiramisu.h>
#include <cstdint>

#include "rvv_sizes.h"

using namespace tiramisu;
using namespace rvv_test;

namespace {

void vector_add(const std::string &name, const Halide::Target &target) {
    var i("i", 0, length);
    input a("a", {i}, p_int32), b("b", {i}, p_int32);
    computation sum("sum", {i}, a(i) + b(i));
    sum.vectorize(i, target.natural_vector_size<int32_t>());

    buffer x("x", {length}, p_int32, a_input);
    buffer y("y", {length}, p_int32, a_input);
    buffer z("z", {length}, p_int32, a_output);
    a.store_in(&x);
    b.store_in(&y);
    sum.store_in(&z);
    tiramisu::codegen({&x, &y, &z}, name + ".o", target);
}

void gemm(const std::string &name, const Halide::Target &target) {
    var i("i", 0, rows), j("j", 0, cols), k("k", 0, inner);
    input a("a", {i, k}, p_float32), b("b", {k, j}, p_float32), c("c", {i, j}, p_float32);
    computation scale("scale", {i, j}, c(i, j) * 0.5f);
    computation update("update", {i, k, j}, c(i, j) + a(i, k) * b(k, j) * 1.5f);

    // Vectorize independent columns, keeping the reduction over k sequential.
    update.vectorize(j, target.natural_vector_size<float>());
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

    const int lanes = target.natural_vector_size<double>();
    first.vectorize(l, lanes);
    second.vectorize(j, lanes);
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

}  // namespace

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    const std::string name = argv[1];
    tiramisu::init(name);
    const auto target = tiramisu::spacemit_x100_target();
    if (target.natural_vector_size<int32_t>() != lanes32 ||
        target.natural_vector_size<float>() != lanes32 ||
        target.natural_vector_size<double>() != lanes64) {
        ERROR("Expected 8 i32, 8 f32 and 4 f64 lanes on X100", true);
    }
    if (name == "rvv_add_i32") {
        vector_add(name, target);
    } else if (name == "rvv_gemm_f32") {
        gemm(name, target);
    } else if (name == "rvv_2mm_f64") {
        two_mm(name, target);
    } else {
        return 2;
    }
}
