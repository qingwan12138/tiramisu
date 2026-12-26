// Compile against the installed host package. One process per AOT object
// keeps Halide's process-wide LLVM options local to a single target.
#include <tiramisu/tiramisu.h>
#include <isl/map.h>
#include <iostream>
#include <stdexcept>
#include <string>
#include "spec.h"

namespace {
using namespace tiramisu;
using Target = Halide::Target;

void require(bool condition, const std::string &reason) {
    if (!condition) throw std::runtime_error(reason);
}

struct Generator {
    const Spec &s;
    std::string name;
    Target target;

    void emit(std::vector<buffer *> args) const {
        tiramisu::codegen(args, name + ".o", target);
        global::get_implicit_function()->dump_halide_stmt();
    }

    // Call this only on an independent, contiguous output axis. The number
    // of lanes is checked independently of the target scheduling helper.
    void lanes(computation &stage, var axis, int length, int width) const {
        if (target.arch == Target::X86) return;
        const bool expected = target.has_feature(Target::RVV) && length >= width;
        require(stage.vectorize(axis, target) == expected, "unexpected vector scheduling decision");
    }

    void point(primitive_t t, primitive_t converted, int width) const {
        var i("i", 0, s.n);
        input a("a", {i}, t), b("b", {i}, t);
        computation add("add", {i}, a(i) + b(i));
        computation mul("mul", {i}, a(i) * b(i));
        computation choose("choose", {i}, expr(o_select, a(i) < b(i), a(i), b(i)));
        computation madd("madd", {i}, a(i) * b(i) + b(i));
        computation convert("convert", {i}, expr(o_cast, converted, a(i)));
        for (auto *stage : {&add, &mul, &choose, &madd})
            lanes(*stage, i, s.n, width);
        // The split tail belongs to the producer, including its root edge.
        add.get_last_update().then(mul, computation::root);
        mul.get_last_update().then(choose, computation::root);
        choose.get_last_update().then(madd, computation::root);
        madd.get_last_update().then(convert, computation::root);
        buffer x("x", {s.n}, t, a_input), y("y", {s.n}, t, a_input);
        buffer z("z", {s.n}, t, a_output), p("p", {s.n}, t, a_output);
        buffer q("q", {s.n}, t, a_output), r("r", {s.n}, t, a_output);
        buffer w("w", {s.n}, converted, a_output);
        a.store_in(&x);
        b.store_in(&y);
        add.store_in(&z);
        mul.store_in(&p);
        choose.store_in(&q);
        madd.store_in(&r);
        convert.store_in(&w);
        emit({&x, &y, &z, &p, &q, &r, &w});
    }

    void ieee() const {
        const auto t = s.type == "f32" ? p_float32 : p_float64;
        var i("i", 0, s.m), j("j", 0, s.n);
        input a("a", {i, j}, t), b("b", {i, j}, t);
        computation copy("copy", {i, j}, a(i, j));
        computation mul("mul", {i, j}, a(i, j) * b(i, j));
        computation init("init", {i}, t == p_float32 ? expr(0.0f) : expr(0.0));
        computation sum("sum", {i, j}, init(i) + a(i, j));
        lanes(mul, j, s.n, t == p_float32 ? 8 : 4);
        copy.then(mul, computation::root);
        mul.get_last_update().then(init, computation::root).then(sum, computation::root);
        buffer x("x", {s.m, s.n}, t, a_input), y("y", {s.m, s.n}, t, a_input);
        buffer p("p", {s.m, s.n}, t, a_output), q("q", {s.m, s.n}, t, a_output);
        buffer z("z", {s.m}, t, a_output);
        a.store_in(&x);
        b.store_in(&y);
        copy.store_in(&p);
        mul.store_in(&q);
        init.store_in(&z);
        sum.store_in(&z, {i});
        emit({&x, &y, &p, &q, &z});
    }

    void layout() const {
        const bool transpose = s.op == "transpose", slice = s.op == "slice";
        const bool stride = s.op == "stride", pad = s.op == "padding";
        const int h = s.m + (slice ? 2 : 0);
        const int w = stride ? 2 * s.n : s.n + (slice ? 4 : pad ? 3 : 0);
        const int dst_w = stride ? 3 * s.n : transpose ? s.m : s.n + (pad ? 5 : 0);
        var y("y", 0, h), x("x", 0, w);
        var i("i", 0, s.m), j("j", 0, s.n);
        input a("a", {y, x}, p_int32);
        computation copy("copy", {i, j},
                         a(i + (slice ? 1 : 0), j * (stride ? 2 : 1) + (slice ? 3 : stride ? 1 : 0)));
        buffer src("src", {h, w}, p_int32, a_input);
        buffer dst("dst", {transpose ? s.n : s.m, dst_w}, p_int32, a_output);
        a.store_in(&src);
        if (transpose) copy.store_in(&dst, {j, i});
        else if (stride) copy.store_in(&dst, {i, j * 3 + 1});
        else copy.store_in(&dst);
        emit({&src, &dst});
    }

    void reduce() const {
        const bool column = s.op == "column", seeded = s.op == "seeded";
        const bool extrema = s.op == "minimum" || s.op == "maximum";
        const int rows = column ? s.n : s.m, depth = column ? s.m : s.n;
        var y("y", 0, s.m), x("x", 0, s.n), i("i", 0, rows), k("k", extrema ? 1 : 0, depth);
        input a("a", {y, x}, p_float64);
        buffer src("src", {s.m, s.n}, p_float64, a_input), dst("dst", {rows}, p_float64, a_output);
        a.store_in(&src);
        if (s.op == "dot") {
            input b("b", {y, x}, p_float64);
            buffer rhs("rhs", {s.m, s.n}, p_float64, a_input);
            computation zero("zero", {i}, 0.0);
            computation dot("dot", {i, k}, zero(i) + a(i, k) * b(i, k));
            zero.then(dot, computation::root);
            b.store_in(&rhs);
            zero.store_in(&dst);
            dot.store_in(&dst, {i});
            emit({&src, &rhs, &dst});
        } else if (seeded) {
            input old("old", {i}, p_float64);
            computation scale("scale", {i}, old(i) * 0.5);
            computation update("update", {i, k}, old(i) + a(i, k));
            scale.then(update, computation::root);
            old.store_in(&dst);
            scale.store_in(&dst);
            update.store_in(&dst, {i});
            emit({&src, &dst});
        } else {
            computation init("init", {i}, extrema ? a(i, 0) : expr(0.0));
            const auto op = s.op == "minimum" ? o_min : s.op == "maximum" ? o_max : o_add;
            computation update("update", {i, k}, expr(op, init(i), column ? a(k, i) : a(i, k)));
            init.then(update, computation::root);
            init.store_in(&dst);
            update.store_in(&dst, {i});
            emit({&src, &dst});
        }
    }

    void matvec() const {
        var i("i", 0, s.m), j("j", 0, s.n);
        input a("a", {i, j}, p_float32), p("p", {j}, p_float32);
        buffer x("x", {s.m, s.n}, p_float32, a_input), v("v", {s.n}, p_float32, a_input);
        buffer q("q", {s.m}, p_float32, s.op == "atax" ? a_temporary : a_output);
        a.store_in(&x);
        p.store_in(&v);
        computation zero("zero", {i}, 0.0f);
        computation first("first", {i, j}, zero(i) + a(i, j) * p(j));
        zero.then(first, computation::root);
        zero.store_in(&q);
        first.store_in(&q, {i});
        if (s.op == "gemv") {
            emit({&x, &v, &q});
            return;
        }
        // ATAX consumes the first product. BICG has an independent row input.
        input r("r", {i}, p_float32);
        buffer u("u", {s.m}, p_float32, a_input), z("z", {s.n}, p_float32, a_output);
        r.store_in(s.op == "atax" ? &q : &u);
        computation clear("clear", {j}, 0.0f);
        computation second("second", {j, i}, clear(j) + a(i, j) * r(i));
        first.then(clear, computation::root).then(second, computation::root);
        clear.store_in(&z);
        second.store_in(&z, {j});
        if (s.op == "atax") emit({&x, &v, &z});
        else emit({&x, &v, &u, &q, &z});
    }

    void gemm() const {
        var i("i", 0, s.m), j("j", 0, s.n), l("l", 0, s.k), k("k", 3, s.k + 3);
        input a("a", {i, l}, p_float32), b("b", {l, j}, p_float32), c("c", {i, j}, p_float32);
        computation scale("scale", {i, j}, c(i, j) * 0.5f);
        computation update("update", {i, j, k}, c(i, j) + a(i, k - 3) * b(k - 3, j) * 1.5f);
        update.interchange(j, k);
        require(update.get_loop_level_number_from_dimension_name("k") == 1 &&
                update.get_loop_level_number_from_dimension_name("j") == 2, "GEMM interchange failed");
        lanes(update, j, s.n, 8);
        scale.then(update, computation::root);
        buffer x("x", {s.m, s.k}, p_float32, a_input), y("y", {s.k, s.n}, p_float32, a_input);
        buffer z("z", {s.m, s.n}, p_float32, a_output);
        a.store_in(&x);
        b.store_in(&y);
        c.store_in(&z);
        scale.store_in(&z);
        update.store_in(&z, {i, j});
        emit({&x, &y, &z});
    }

    void chain() const {
        constexpr int middle = 11, depth = 13;
        var i("i", 0, s.m), j("j", 0, s.n), k("k", 0, s.k), l("l", 0, middle);
        input a("a", {i, k}, p_float64), b("b", {k, l}, p_float64);
        input tmp("tmp", {i, l}, p_float64), rhs("rhs", {l, j}, p_float64);
        buffer x("x", {s.m, s.k}, p_float64, a_input), y("y", {s.k, middle}, p_float64, a_input);
        buffer t("t", {s.m, middle}, p_float64, a_temporary), out("out", {s.m, s.n}, p_float64, a_output);
        computation zero("zero", {i, l}, 0.0);
        computation left("left", {i, k, l}, tmp(i, l) + a(i, k) * b(k, l));
        computation init("init", {i, j}, 0.0);
        computation product("product", {i, l, j}, init(i, j) + tmp(i, l) * rhs(l, j));
        zero.then(left, computation::root);
        init.then(product, computation::root);
        a.store_in(&x);
        b.store_in(&y);
        tmp.store_in(&t);
        zero.store_in(&t);
        left.store_in(&t, {i, l});
        init.store_in(&out);
        product.store_in(&out, {i, j});
        if (s.op == "two_mm") {
            buffer z("z", {middle, s.n}, p_float64, a_input);
            rhs.store_in(&z);
            left.then(init, computation::root);
            emit({&x, &y, &z, &out});
        } else {
            var h("h", 0, depth);
            input c("c", {l, h}, p_float64), d("d", {h, j}, p_float64);
            buffer z("z", {middle, depth}, p_float64, a_input), w("w", {depth, s.n}, p_float64, a_input);
            buffer u("u", {middle, s.n}, p_float64, a_temporary);
            computation clear("clear", {l, j}, 0.0);
            computation right("right", {l, h, j}, rhs(l, j) + c(l, h) * d(h, j));
            left.then(clear, computation::root).then(right, computation::root).then(init, computation::root);
            c.store_in(&z);
            d.store_in(&w);
            rhs.store_in(&u);
            clear.store_in(&u);
            right.store_in(&u, {l, j});
            emit({&x, &y, &z, &w, &out});
        }
    }

    void stencil() const {
        const int halo = s.op == "jacobi" ? 2 : 1;
        const int h = s.m + 2 * halo, w = s.n + 2 * halo;
        var y("y", 0, h), x("x", 0, w), i("i", 1, h - 1), j("j", 1, w - 1);
        input a("a", {y, x}, p_float32);
        auto smooth = [](input &u, var r, var c) {
            return u(r, c) * 0.5f + (u(r - 1, c) + u(r + 1, c) + u(r, c - 1) + u(r, c + 1)) * 0.125f;
        };
        computation first("first", {i, j}, smooth(a, i, j));
        buffer src("src", {h, w}, p_float32, a_input), out("out", {s.m, s.n}, p_float32, a_output);
        a.store_in(&src);
        if (halo == 1) {
            first.store_in(&out, {i - 1, j - 1});
            emit({&src, &out});
        } else {
            var v("v", 0, h - 2), u("u", 0, w - 2), r("r", 1, h - 3), c("c", 1, w - 3);
            input tmp("tmp", {v, u}, p_float32);
            computation second("second", {r, c}, smooth(tmp, r, c));
            buffer t("t", {h - 2, w - 2}, p_float32, a_temporary);
            first.then(second, computation::root);
            first.store_in(&t, {i - 1, j - 1});
            tmp.store_in(&t);
            second.store_in(&out, {r - 1, c - 1});
            emit({&src, &out});
        }
    }

    void convolution() const {
        const int step = s.op == "conv2d" ? 2 : 1;
        const int h = step * (s.m - 1) + 3, w = step * (s.n - 1) + 3;
        var y("y", 0, h), x("x", 0, w), c("c", 0, s.k);
        var i("i", 0, s.m), j("j", 0, s.n), r("r", 0, 3), q("q", 0, 3);
        input a("a", {y, x, c}, p_float32), b("b", {r, q, c}, p_float32);
        computation zero("zero", {i, j, c}, 0.0f);
        computation update("update", {i, j, r, q, c}, zero(i, j, c) +
                           a(i * step + r, j * step + q, c) * b(r, q, c));
        if (s.op == "depthwise") lanes(update, c, s.k, 8);
        zero.then(update, computation::root);
        buffer src("src", {h, w, s.k}, p_float32, a_input), kernel("kernel", {3, 3, s.k}, p_float32, a_input);
        buffer out("out", {s.m, s.n, s.k}, p_float32, a_output);
        a.store_in(&src);
        b.store_in(&kernel);
        zero.store_in(&out);
        update.store_in(&out, {i, j, c});
        emit({&src, &kernel, &out});
    }

    void unchanged(computation &stage, var j) const {
        auto *f = global::get_implicit_function();
        const auto copies = f->get_computation_by_name(stage.get_name()).size();
        isl_map *before = isl_map_copy(stage.get_schedule());
        const bool applied = stage.vectorize(j, target);
        const auto equal = isl_map_is_equal(before, stage.get_schedule());
        isl_map_free(before);
        require(!applied && equal == isl_bool_true &&
                copies == f->get_computation_by_name(stage.get_name()).size(), "rejection changed schedule");
    }

    void scheduling() const {
        var i("i", 0, s.m), j("j", 0, s.n);
        input a("a", {i, j}, p_int32);
        buffer src("src", {s.m, s.n}, p_int32, a_input), out("out", {s.m, s.n}, p_int32, a_output);
        a.store_in(&src);
        if (s.op == "fusion") {
            computation first("first", {i, j}, a(i, j) * 3);
            computation second("second", {i, j}, first(i, j) + 5);
            buffer tmp("tmp", {s.m, s.n}, p_int32, a_temporary);
            first.then(second, i);
            first.store_in(&tmp);
            second.store_in(&out);
            emit({&src, &out});
            return;
        }
        if (s.op == "multiple") {
            auto *f = global::get_implicit_function();
            computation stage("{stage[i,j]: 0<=i<5 and 0<=j<8}", a(i, j) * 3 + 5, true, p_int32, f);
            stage.add_definitions("{stage[i,j]: 0<=i<5 and 8<=j<17}", a(i, j) * 3 - 7, true, p_int32, f);
            stage.get_update(1).after(stage, computation::root);
            for (int u = 0; u < 2; ++u) {
                unchanged(stage.get_update(u), j);
                stage.get_update(u).store_in(&out);
            }
            emit({&src, &out});
            return;
        }
        computation stage("stage", {i, j}, a(i, j) * 3 + 5);
        var io("io"), ii("ii"), jo("jo"), ji("ji");
        auto level = [&](const char *dim, int expected) {
            require(stage.get_loop_level_number_from_dimension_name(dim) == expected, "unexpected loop level");
        };
        if (s.op == "split") {
            stage.split(j, 4, jo, ji);
            level("ji", 2);
        } else if (s.op == "interchange") {
            stage.interchange(i, j);
            level("i", 1);
            level("j", 0);
        } else if (s.op == "tile") {
            stage.tile(i, j, 2, 4, io, jo, ii, ji);
            level("ii", 2);
            level("ji", 3);
        } else if (s.op == "unroll") {
            stage.unroll(j, 4, jo, ji);
            level("ji", 2);
        } else if (s.op == "vector") {
            if (target.arch == Target::X86) stage.vectorize(j, 4);
            else lanes(stage, j, s.n, 8);
        } else if (s.op == "parallel") {
            stage.tag_parallel_level(i);
        } else if (s.op == "predicate") {
            stage.add_predicate(j < expr(s.n - 1));
            unchanged(stage, j);
        } else throw std::runtime_error("unknown schedule");
        stage.store_in(&out);
        emit({&src, &out});
    }

    void run() const {
        if (s.family == "point") {
            if (s.type == "i8") return point(p_int8, p_int16, 32);
            if (s.type == "u8") return point(p_uint8, p_uint16, 32);
            if (s.type == "i16") return point(p_int16, p_int32, 16);
            if (s.type == "u16") return point(p_uint16, p_uint32, 16);
            if (s.type == "i32") return point(p_int32, p_int64, 8);
            if (s.type == "u32") return point(p_uint32, p_uint64, 8);
            if (s.type == "i64") return point(p_int64, p_float64, 4);
            if (s.type == "u64") return point(p_uint64, p_float64, 4);
            if (s.type == "f32") return point(p_float32, p_float64, 8);
            if (s.type == "f64") return point(p_float64, p_float32, 4);
        }
        if (s.family == "ieee") return ieee();
        if (s.family == "layout") return layout();
        if (s.family == "reduce") return reduce();
        if (s.family == "schedule") return scheduling();
        if (s.op == "gemm") return gemm();
        if (s.op == "gemv" || s.op == "bicg" || s.op == "atax") return matvec();
        if (s.op == "two_mm" || s.op == "three_mm") return chain();
        if (s.op == "jacobi" || s.op == "five_point") return stencil();
        if (s.op == "conv2d" || s.op == "depthwise") return convolution();
        throw std::runtime_error("unsupported matrix case");
    }
};
}  // namespace

int main(int argc, char **argv) try {
    if (argc != 3) return 2;
    const std::string mode = argv[1];
    Halide::Target target;
    // The portable reference must not inherit CPU-specific extensions from
    // whichever host generated the artifacts. Reproduce native lowering in
    // a separate directory with exactly the same kernel name and inputs.
    if (mode == "host") target = Halide::Target(Halide::Target::Linux, Halide::Target::X86, 64);
    else if (mode == "native" && std::string_view(argv[2]) == "pt_i16_15")
        target = Halide::get_host_target();
    else if (mode == "rv64") target = Halide::Target(Halide::Target::Linux, Halide::Target::RISCV, 64);
    else if (mode == "x100") target = tiramisu::spacemit_x100_target();
    else return 2;

    for (const auto &s : cases) {
        if (std::string_view(argv[2]) != s.id) continue;
        const std::string name = "mx_" + (mode == "native" ? "host" : mode) + "_" + s.id;
        tiramisu::init(name);
        // One native runtime per link. All X100 calls use the RV64GC one.
        if (mode == "x100" || &s != &cases[0]) target.set_feature(Halide::Target::NoRuntime);
        if (s.family == "ieee") target.set_feature(Halide::Target::StrictFloat);
        Generator{s, name, target}.run();
        return 0;
    }
    return 2;
} catch (const Halide::Error &e) {
    std::cerr << e.what() << '\n';
    return 1;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
