#include <tiramisu/schedule/dynamic_block.h>
#include <iostream>

using namespace tiramisu;

// Build one variant per process. The scheduler sees a pure cell update,
// independent of the application name. All variants take the same buffers.
int main(int argc, char **argv) try {
    if (argc != 3) return 2;
    const std::string example(argv[1]), mode(argv[2]);
    if (example != "product" && example != "scaled" && example != "distance") return 2;
    schedule::register_tile tile{0, 0};
    if (mode == "r4g2") tile = {4, 2};
    else if (mode == "r4g4") tile = {4, 4};
    else if (mode == "r6g2") tile = {6, 2};
    else if (mode == "r3g2loop") tile = {3, 2, false, true};
    else if (mode != "host" && mode != "scalar") return 2;
    const std::string name = "dynamic_" + example + "_" + mode;
    init(name);
    using T = Halide::Target;
    auto target = mode == "host" ? T(T::Linux, T::X86, 64) :
                  mode == "scalar" ? T(T::Linux, T::RISCV, 64) : spacemit_x100_target();
    target.set_feature(T::StrictFloat);
    if (mode != "host" || example != "product") target.set_feature(T::NoRuntime);

    input shape("shape", {"dim"}, {5}, p_int32);
    constant m("M", shape(0)), n("N", shape(1)), k("K", shape(2));
    constant mb("MB", shape(3)), nb("NB", shape(4));
    var i("i", 0, m), j("j", 0, n), l("l", 0, k);
    input a("a", {i, l}, p_float32), b("b", {l, j}, p_float32);
    input c("c", {i, j}, p_float32);
    const bool scaled = example == "scaled";
    computation seed("seed", {i, j}, scaled ? c(i, j) * 0.5f : expr(0.f));
    buffer x("x", {m, k}, p_float32, a_input);
    buffer y("y", {k, n}, p_float32, a_input);
    buffer z("z", {m, n}, p_float32, a_output);
    a.store_in(&x);
    b.store_in(&y);
    c.store_in(&z);
    seed.store_in(&z);

    auto update = [&](expr row, expr col, expr step) {
        const auto left = a(row, step), right = b(step, col);
        const auto diff = left - right;
        return seed(row, col) + (example == "distance" ? diff * diff :
                                 scaled ? (left * right) * 1.5f : left * right);
    };
    schedule::stages keep;
    schedule::emit_dynamic_update(keep, seed, z, m, n, k, mb, nb, target, tile,
        schedule::cell_contract::independent_dense_no_alias, update);
    tiramisu::codegen({shape.get_buffer(), &x, &y, &z}, name + ".o", target);
    global::get_implicit_function()->dump_halide_stmt();
    return 0;
} catch (const Halide::Error &error) {
    std::cerr << error.what() << '\n';
    return 1;
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
