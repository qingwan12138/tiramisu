#include <tiramisu/schedule/ordered_output.h>
#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <string>
#include "spec.h"

namespace {
using namespace tiramisu;
namespace sch = tiramisu::schedule;
using Target = Halide::Target;
constexpr auto contract = sch::cell_contract::independent_dense_no_alias;

void check(bool ok, const std::string &why) {
    if (!ok) throw std::runtime_error(why);
}

template<class Test>
void reject(Test test, const std::string &why) {
    try {
        test();
    } catch (const std::invalid_argument &error) {
        check(std::string(error.what()).find(why) != std::string::npos, error.what());
        return;
    }
    throw std::runtime_error("Expected rejection of " + why);
}

void negatives() {
    init("ordered_invalid");
    auto t = spacemit_x100_target();
    reject([&] { sch::ordered_output_chain chain(t, contract); }, "strict-float");
    t.set_feature(Target::StrictFloat);
    reject([&] { sch::ordered_output_chain chain(t, sch::cell_contract::unknown); }, "alias");

    var i("i", 0, 5), k("k", 0, 17);
    input a("a", {i, k}, p_float32), old("old", {i}, p_float32);
    buffer x("x", {5, 17}, p_float32, a_input), q("q", {5}, p_float32, a_output);
    a.store_in(&x);
    old.store_in(&q);
    sch::ordered_output_chain chain(t, contract);
    auto zero = [](expr) { return expr(0.0f); };
    auto valid = [&](expr acc, expr u, expr v) { return acc + a(u, v); };
    auto bad = [&](auto update, const std::string &why) {
        reject([&] { chain.append("row", q, 0, 17, zero, update); }, why);
        check(global::get_implicit_function()->get_computation_by_name("rowSeed").empty(),
              "rejected update left a seed");
    };
    bad([&](expr acc, expr u, expr v) { return acc + a(u, v + 1); }, "out-of-bounds");
    bad([&](expr acc, expr u, expr v) { return acc + a(u * v, v); }, "non-affine");
    bad([&](expr acc, expr u, expr) { return acc + old(u + 1); }, "output-read");
    bad([&](expr acc, expr, expr v) { return acc + a(i, v); }, "symbolic-index");
    bad([&](expr, expr u, expr v) { return a(u, v); }, "accumulator");
    bad([](expr acc, expr, expr) { return acc + acc; }, "accumulator");
    bad([](expr, expr, expr) { return expr(0.0); }, "element-type");
    reject([&] { chain.append("row", q, INT32_MAX, 2, zero, valid); }, "range");
    reject([&] { chain.append("row", q, 0, -1, zero, valid); }, "range");
    reject([&] {
        chain.append("row", q, 0, 17, [&](expr u) { return old(u + 1); }, valid);
    }, "output-read");
    const auto choice = chain.append("row", q, 0, 17, zero, valid);
    check(choice.half_vectors == 1 && choice.scalar_outputs == 1, "failed recovery");
    reject([&] { chain.append("more", q, 0, 17, zero, valid); }, "writer");
    std::cout << "PASS: ordered output rejection and graph rollback\n";
}

void verify(const sch::ordered_output_schedule &p, int outputs, int depth, int lanes, bool rvv) {
    const bool use = rvv && depth > 1 && outputs >= lanes / 2;
    check(p.full_vectors == (use ? outputs / lanes : 0), "full-vector count");
    check(p.half_vectors == (use && outputs % lanes >= lanes / 2 ? 1 : 0), "half-vector count");
    check(p.scalar_outputs == (use ? outputs % (lanes / 2) : outputs), "scalar tail");
    check(p.vectorized() == use && !p.reason.empty(), "missing scheduling decision");
    std::cout << "OUTPUT " << outputs << " K " << depth << " FULL " << p.full_vectors
              << " HALF " << p.half_vectors << " SCALAR " << p.scalar_outputs << ' ' << p.reason << '\n';
}

void generate(const Case &s, const std::string &mode) {
    const std::string name = "oo_" + mode + "_" + std::string(s.id);
    init(name);
    auto t = mode == "host" ? Target(Target::Linux, Target::X86, 64) :
             mode == "rv64" ? Target(Target::Linux, Target::RISCV, 64) : spacemit_x100_target();
    t.set_feature(Target::StrictFloat);
    if (mode != "host" || &s != &cases[0]) t.set_feature(Target::NoRuntime);
    const bool atax = s.operation == "atax";
    const int m = s.outputs, n = std::max(s.depth, 1);
    const auto type = s.fp64 ? p_float64 : p_float32;
    var i("i", 0, m), k("k", 0, n);
    input a("a", {i, k}, type), p("p", {k}, type), r("r", {i}, type);
    buffer x("x", {m, n}, type, a_input), v("v", {n}, type, a_input);
    buffer q("q", {m}, type, atax ? a_temporary : a_output);
    buffer u("u", {m}, type, a_input), z("z", {n}, type, a_output);
    a.store_in(&x);
    p.store_in(&v);
    r.store_in(s.operation == "bicg" ? &u : &q);

    sch::ordered_output_chain chain(t, contract);
    int seeds = 0, updates = 0;
    auto seed = [&](expr row) {
        ++seeds;
        if (s.operation == "seeded") return r(row) * 0.5;
        return s.fp64 ? expr(0.0) : expr(0.0f);
    };
    auto update = [&](expr acc, expr row, expr step) {
        ++updates;
        const auto col = step - s.first;
        const auto left = a(row, col), right = p(col);
        if (s.operation == "distance") return acc + (left - right) * (left - right);
        return acc + left * right;
    };
    auto first = chain.append("row", q, s.first, s.depth, seed, update);
    check(seeds == 1 && updates == (s.depth ? 1 : 0), "callback evaluated per region");
    verify(first, m, s.depth, s.fp64 ? 4 : 8, mode == "x100");
    std::vector<buffer *> args{&x, &v};
    if (!s.second()) {
        args.push_back(&q);
    } else {
        auto second = chain.append("column", z, 0, m, [](expr) { return expr(0.0f); },
            [&](expr acc, expr col, expr step) { return acc + a(step, col) * r(step); });
        verify(second, n, m, 8, mode == "x100");
        if (!atax) {
            args.push_back(&u);
            args.push_back(&q);
        }
        args.push_back(&z);
    }
    tiramisu::codegen(args, name + ".o", t);
    global::get_implicit_function()->dump_halide_stmt();
}
}  // namespace

int main(int argc, char **argv) try {
    if (argc < 2) return 2;
    const std::string mode(argv[1]);
    if (argc == 2 && mode == "negative") {
        negatives();
        return 0;
    }
    if (argc == 2 && mode == "list") {
        for (const auto &s : cases)
            std::cout << s.id << ' ' << s.outputs << ' ' << s.depth << ' '
                      << (s.fp64 ? 64 : 32) << ' ' << (s.second() ? 1 : 0) << '\n';
        return 0;
    }
    if (argc != 3 || (mode != "rv64" && mode != "x100" && mode != "host")) return 2;
    for (const auto &s : cases) {
        if (s.id == argv[2]) {
            generate(s, mode);
            return 0;
        }
    }
    return 2;
} catch (const Halide::Error &error) {
    std::cerr << error.what() << '\n';
    return 1;
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
