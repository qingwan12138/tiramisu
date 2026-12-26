#include <tiramisu/tiramisu.h>

#include "sizes.h"

using namespace tiramisu;

namespace {

void emit(const std::vector<buffer *> &args, const std::string &name, bool host) {
    const std::string path = name + ".o";
    if (host) {
        tiramisu::codegen(args, path);
        return;
    }

    using Target = Halide::Target;
    const Target rv64(Target::Linux, Target::RISCV, 64);
    if (name == "add_legacy") {
        // Exercise the original overload that used to overwrite the target.
        auto *f = global::get_implicit_function();
        f->set_arguments(args);
        f->gen_time_space_domain();
        f->gen_isl_ast();
        f->gen_halide_stmt();
        f->gen_halide_obj(path, rv64.os, rv64.arch, rv64.bits);
    } else {
        tiramisu::codegen(args, path, rv64);
    }
}

void vector_add(const std::string &name, bool host) {
    var i("i", 0, length);
    input a("a", {i}, p_int32), b("b", {i}, p_int32);
    computation sum("sum", {i}, a(i) + b(i));
    if (name == "add_unrolled") {
        sum.unroll(i, 4);
    }
    buffer x("x", {length}, p_int32, a_input);
    buffer y("y", {length}, p_int32, a_input);
    buffer z("z", {length}, p_int32, a_output);
    a.store_in(&x);
    b.store_in(&y);
    sum.store_in(&z);
    emit({&x, &y, &z}, name, host);
}

void gemm(const std::string &name, bool host) {
    var i("i", 0, rows), j("j", 0, cols), k("k", 0, inner);
    input a("a", {i, k}, p_float64), b("b", {k, j}, p_float64), c("c", {i, j}, p_float64);
    computation scale("scale", {i, j}, c(i, j) * 0.5);
    computation update("update", {i, j, k}, c(i, j) + a(i, k) * b(k, j) * 1.5);
    if (name == "gemm_tiled") {
        update.tile(i, j, 4, 4);
    } else if (name == "gemm_swapped") {
        update.interchange(j, k);
    }
    scale.then(update, computation::root);
    buffer x("x", {rows, inner}, p_float64, a_input);
    buffer y("y", {inner, cols}, p_float64, a_input);
    buffer z("z", {rows, cols}, p_float64, a_output);
    a.store_in(&x);
    b.store_in(&y);
    c.store_in(&z);
    scale.store_in(&z);
    update.store_in(&z, {i, j});
    emit({&x, &y, &z}, name, host);
}

void two_mm(const std::string &name, bool host) {
    var i("i", 0, rows), j("j", 0, cols), k("k", 0, inner), l("l", 0, middle);
    input a("a", {i, k}, p_float64), b("b", {k, l}, p_float64);
    input c("c", {l, j}, p_float64), d("d", {i, j}, p_float64), tmp("tmp", {i, l}, p_float64);
    computation zero("zero", {i, l}, 0.0);
    computation first("first", {i, l, k}, tmp(i, l) + a(i, k) * b(k, l) * 1.5);
    computation scale("scale", {i, j}, d(i, j) * 0.5);
    computation second("second", {i, j, l}, d(i, j) + tmp(i, l) * c(l, j));
    if (name == "two_mm_scheduled") {
        first.tile(i, l, 4, 3);
        second.interchange(j, l);
    }
    zero.then(first, computation::root).then(scale, computation::root).then(second, computation::root);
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
    emit({&x, &y, &w, &z}, name, host);
}

}  // namespace

int main(int argc, char **argv) {
    if (argc != 3 || (std::string(argv[1]) != "host" && std::string(argv[1]) != "rv64")) {
        return 2;
    }
    const bool host = std::string(argv[1]) == "host";
    const std::string name = argv[2];
    tiramisu::init(name);
    if (name == "add_plain" || name == "add_unrolled" || name == "add_legacy") {
        vector_add(name, host);
    } else if (name == "gemm_plain" || name == "gemm_tiled" || name == "gemm_swapped") {
        gemm(name, host);
    } else if (name == "two_mm_plain" || name == "two_mm_scheduled") {
        two_mm(name, host);
    } else {
        return 2;
    }
}
