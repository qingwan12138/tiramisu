// Exercise a signed-offset boundary without allocating the logical buffers in the generator.
#include <tiramisu/tiramisu.h>
#include <cstdint>
#include <iostream>
#include <memory>
#include <string>

// Cover full materialization and row-local production before a stencil with
// separately scheduled endpoints. Use different iterator names in the two
// stages to test which loop nest owns a store_at() level.
static void temporary_case(const std::string &kind, const std::string &symbol,
                           Halide::Target target, bool ir) {
    using namespace tiramisu;
    auto *f = global::get_implicit_function();
    input source("source", {"a", "b"}, {7, 11}, p_int32);
    var y("y"), x("x"), i("i"), j("j");
    std::unique_ptr<computation> seed;
    std::unique_ptr<buffer> seed_buf;
    expr read = source(y, x);
    if (kind == "atprior") {
        seed.reset(new computation("{seed[y,x] : 0 <= y < 7 and 0 <= x < 11}",
                                   source(6 - y, x), true, p_int32, f));
        seed_buf.reset(new buffer("seed_buf", {7, 11}, p_int32, a_temporary));
        seed->store_in(seed_buf.get());
        read = (*seed)(6 - y, x);
    }
    computation stage("{stage[y,x] : 0 <= y < 7 and 0 <= x < 11}",
                      3 * read + y - x, true, p_int32, f);
    computation inner("{inner[i,j] : 0 <= i < 7 and 1 <= j < 10}",
                      stage(i, j - 1) + 2 * stage(i, j) + stage(i, j + 1), true, p_int32, f);
    computation left("{left[i,j] : 0 <= i < 7 and j = 0}",
                     2 * stage(i, j) + stage(i, j + 1), true, p_int32, f);
    computation right("{right[i,j] : 0 <= i < 7 and j = 10}",
                      stage(i, j - 1) + 2 * stage(i, j), true, p_int32, f);
    if (kind == "badtup") {
        inner.set_low_level_schedule("{inner[i,j]->stage[0,0,i,0,j,0]}");
        return;
    }
    if (kind == "badrank") {
        inner.set_low_level_schedule("{inner[i]->inner[0,0,i,0]}");
        return;
    }
    if (kind == "cycle") {
        left.after(inner, i);
        right.after(left, i);
        inner.after(right, i);
        return;
    }
    if (kind == "badstore") {
        stage.compute_at(inner, i);
        stage.store_at(inner, j);
        return;
    }
    if (kind == "badchain") {
        left.after(stage, computation::root);
        inner.after(left, i);
        stage.store_at(inner, i);
        return;
    }
    if (kind == "baddepth") {
        stage.store_at(inner, j);
        stage.compute_at(inner, i);
        return;
    }
    if (kind == "twoedges") {
        right.after(inner, i);
        right.after(left, i);
        return;
    }
    if (kind == "noread") {
        inner.compute_at(right, i);
        return;
    }
    if (kind == "badlevel" || kind == "badroot") {
        stage.compute_at(inner, kind == "badlevel" ? 2 : -2);
        return;
    }
    std::unique_ptr<buffer> scratch;
    if (kind == "manual") {
        stage.set_low_level_schedule("{stage[y,x]->stage[0,0,y,0,x,0]}");
        inner.set_low_level_schedule("{inner[i,j]->inner[0,0,i,1,j,0]}");
        left.set_low_level_schedule("{left[i,j]->left[0,0,i,2,j,0]}");
        right.set_low_level_schedule("{right[i,j]->right[0,0,i,3,j,0]}");
        scratch.reset(new buffer("scratch", {7, 11}, p_int32, a_temporary));
        stage.store_in(scratch.get());
    } else {
        const bool root = kind == "atroot";
        const auto level = root ? computation::root : (kind == "atpoint" ? j : i);
        if (seed) inner.after(*seed, computation::root);
        if (seed || kind == "atbefore" || kind == "atpoint") stage.store_at(inner, i);
        stage.compute_at(inner, level);
        left.after(inner, level);
        right.after(left, level);
        if (kind == "atuse")
            stage.store_at(inner, i);
        else if (!seed && kind != "atbefore" && kind != "atpoint")
            stage.store_at(stage, root ? computation::root : y);
    }
    buffer dst("dst", {7, 11}, p_int32, a_output);
    for (auto value : {&inner, &left, &right}) value->store_in(&dst);
    std::vector<buffer *> args{source.get_buffer(), &dst};
    if (ir)
        std::cout << f->get_halide_ir(args, target);
    else
        codegen(args, symbol + ".o", target);
}

// Keep the physical Halide counter, logical iterator and buffer index distinct.
static void loop_case(const std::string &kind, const std::string &symbol,
                      Halide::Target target, bool ir) {
    using namespace tiramisu;
    auto emit = [&](std::vector<buffer *> args) {
        if (ir)
            std::cout << global::get_implicit_function()->get_halide_ir(args, target);
        else
            codegen(args, symbol + ".o", target);
    };
    auto *f = global::get_implicit_function();
    if (kind == "duppred" || kind == "dupshift" || kind == "dupmul") {
        var y("y"), i("i");
        computation p("{p[y] : 0 <= y < 10}", y + 10, true, p_int32, f);
        expr read = kind == "duppred" ? p(i + 1) :
                    kind == "dupshift" ? p(i + 1) + p(i + 2) : p(2 * i);
        computation c("{c[i] : 0 <= i < 5}", read, true, p_int32, f);
        if (kind == "duppred") {
            p.add_predicate(y != 2);
            c.add_predicate(i != 1);
        }
        buffer a("a", {10}, p_int32, a_output), b("b", {5}, p_int32, a_output);
        p.store_in(&a);
        c.store_in(&b);
        p.compute_at(c, i);
        emit({&a, &b});
        return;
    }
    if (kind == "duofixed" || kind == "duodynamic") {
        const bool dynamic = kind == "duodynamic";
        input old("old", {"q"}, {1}, p_int32);
        var i("i"), j("j");
        std::unique_ptr<input> shape;
        std::unique_ptr<constant> m, n;
        if (dynamic) {
            shape.reset(new input("shape", {"s"}, {2}, p_int32));
            m.reset(new constant("M", (*shape)(0)));
            n.reset(new constant("N", (*shape)(1)));
        }
        computation step(dynamic ? "[M,N]->{step[i,j] : 0 <= i < M and 0 <= j < N}" :
                                   "{step[i,j] : 0 <= i < 4 and 0 <= j < 3}",
                         old(0) * 3 + i * (dynamic ? 7 : 3) + j + 1, true, p_int32, f);
        buffer dst("dst", {1}, p_int32, a_output);
        old.store_in(&dst);
        step.set_access("{step[i,j]->dst[0]}");
        step.unroll(j, 2);
        step.unroll(i, 2);
        if (dynamic) emit({shape->get_buffer(), &dst});
        else emit({&dst});
        return;
    }
    if (kind == "end32" || kind == "bound32") {
        var i("i");
        buffer dst("dst", {4}, p_int32, a_output);
        if (kind == "end32") {
            computation value("{value[i] : 2147483644 <= i <= 2147483647}",
                              i - 2147483644, true, p_int32, f);
            value.set_access("{value[i]->dst[i-2147483644]}");
            emit({&dst});
        } else {
            input p("p", {"q"}, {1}, p_int32);
            constant limit("E", p(0));
            computation value("[E]->{value[i] : E-3 <= i <= E}", i + 0, true, p_int32, f);
            value.set_access("[E]->{value[i]->dst[i-E+3]}");
            emit({p.get_buffer(), &dst});
        }
        return;
    }
    if (kind == "bufpos" || kind == "bufneg" || kind == "bufoffset") {
        var y("y"), i("i");
        const bool dynamic = kind == "bufoffset";
        std::unique_ptr<input> origin;
        std::unique_ptr<constant> base;
        if (dynamic) {
            origin.reset(new input("origin", {"q"}, {1}, p_int32));
            base.reset(new constant("B", (*origin)(0)));
        }
        computation p(dynamic ? "[B]->{p[y] : B <= y < B+4}" :
                      kind == "bufpos" ? "{p[y] : 5 <= y < 9}" : "{p[y] : -5 <= y < -1}",
                      y + 10, true, p_int32, f);
        computation c("{c[i] : 0 <= i < 4}",
                      dynamic ? p(i + *base) : p(i + (kind == "bufpos" ? 5 : -5)), true, p_int32, f);
        buffer dst("dst", {4}, p_int32, a_output);
        c.store_in(&dst);
        p.compute_at(c, computation::root);
        p.store_at(c, computation::root);
        if (dynamic) emit({origin->get_buffer(), &dst});
        else emit({&dst});
        return;
    }
    if (kind == "modulo") {
        input p("p", {"d"}, {1}, p_int64);
        constant base("B", p(0));
        var i("i", 0, 4);
        input a("a", {i}, p_int32);
        computation value("value", {i}, a(i));
        buffer src("src", {7}, p_int32, a_input), dst("dst", {4}, p_int32, a_output);
        a.set_access("[B]->{a[i]->src[(B+i) mod 7]}");
        value.store_in(&dst);
        emit({p.get_buffer(), &src, &dst});
        return;
    }
    if (kind == "early" || kind == "late" || kind == "tailvec") {
        var i("i", 0, 5);
        computation p("p", {i}, i + 10);
        computation c("c", {i}, p(i) + 100);
        buffer a("a", {5}, p_int32, a_output), b("b", {5}, p_int32, a_output);
        if (kind == "early") c.after(p, computation::root);
        if (kind == "tailvec") p.vectorize(i, 4);
        else p.unroll(i, 4);
        if (kind != "early") c.after(p, computation::root);
        p.store_in(&a);
        c.store_in(&b);
        emit({&a, &b});
        return;
    }
    if (kind == "params") {
        input p("p", {"d"}, {3}, p_int32);
        constant n("N", p(0)), r("R", p(1)), s("S", p(2));
        var i("i", 0, n), j("j", 0, 10);
        input source("source", {"a", "b"}, {100, 224}, p_int32);
        // Free parameters may appear after the iterator, in more than one
        // dimension, and more than once in an expression. N is also a bound.
        computation value("value", {i, j},
                          source(i + r, j + r + s * 2 - r + s + 1) +
                          source(n - 1 - i + r, s + 3 + j + 2 * r));
        buffer dst("dst", {4, 10}, p_int32, a_output);
        value.store_in(&dst);
        emit({p.get_buffer(), source.get_buffer(), &dst});
        return;
    }
    if (kind == "limits") {
        input shape("shape", {"idx"}, {8}, p_int32);
        constant a("A", shape(0)), b("B", shape(1)), c("C", shape(2)), d("D", shape(3));
        constant p("P", shape(4)), q("Q", shape(5)), r("R", shape(6)), s("S", shape(7));
        var i("i");
        computation fill("[A,B,C,D,P,Q,R,S]->{fill[i] : A<=i<P and B<=i<Q and C<=i<R and D<=i<S}",
                         i + 1, true, p_int32, f);
        auto *domain = fill.get_iteration_domain();
        const auto lo = utility::get_bound(domain, 0, false);
        const auto hi = utility::get_bound(domain, 0, true);
        fill.set_expression(i + lo * 128 + hi * 16384);
        buffer dst("dst", {64}, p_int32, a_output);
        fill.store_in(&dst);
        fill.vectorize(i, 8);
        emit({shape.get_buffer(), &dst});
        return;
    }
    if (kind == "rectangle" || kind == "clipped") {
        input shape("shape", {"s"}, {4}, p_int32);
        constant b("B", shape(0)), d("D", shape(1)), m("M", shape(2)), n("N", shape(3));
        var y("y"), x("x"), yo("yo"), xo("xo"), yi("yi"), xi("xi");
        computation fill("[B,D,M,N]->{fill[y,x] : B <= y < B+M and D <= x < D+N}",
                         (y - b) * 259 + (x - d) * 3 + b - d, true, p_int32, f);
        buffer dst("dst", {17, 41}, p_int32, a_output);
        fill.set_access("[B,D]->{fill[y,x]->dst[y-B,x-D]}");
        if (kind == "clipped") fill.add_predicate(((x - d) + (y - b) * 3) % 5 != 1);
        fill.tile(y, x, 3, 8, yo, xo, yi, xi);
        fill.vectorize(xi, 8);
        fill.unroll(yi, 3);
        emit({shape.get_buffer(), &dst});
        return;
    }
    if (kind == "paired" || kind == "parpair") {
        input p("p", {"d"}, {1}, p_int32);
        constant n("N", p(0));
        var i("i", 0, n), j("j", 0, n), io("io"), jo("jo"), ii("ii"), ji("ji");
        computation value("value", {i, j}, i * 101 + j);
        value.tile(i, j, 2, 2, io, jo, ii, ji);
        value.vectorize(ji, 2);
        value.unroll(ii, 2);
        if (kind == "parpair") value.parallelize(io);
        buffer dst("dst", {17, 17}, p_int32, a_output);
        value.store_in(&dst);
        emit({p.get_buffer(), &dst});
        return;
    }
    if (kind == "sequence" || kind == "conditional") {
        input p("p", {"d"}, {2}, p_int32);
        constant base("B", p(0)), n("N", p(1));
        input old("old", {"q"}, {1}, p_int32);
        var i("i");
        computation step("[B,N]->{step[i] : B <= i < B+N}", old(0) * 3 + (i - base + 1),
                         true, p_int32, global::get_implicit_function());
        buffer dst("dst", {1}, p_int32, a_output);
        old.store_in(&dst);
        step.set_access("{step[i]->dst[0]}");
        if (kind == "conditional") step.add_predicate((i - base) % 3 != 1);
        step.unroll(i, 4);
        emit({p.get_buffer(), &dst});
        return;
    }
    if (kind == "fixedvec" || kind == "fixedunroll") {
        global::set_loop_iterator_type(p_int64);
        input p("p", {"d"}, {2}, kind == "fixedvec" ? p_int32 : p_int64);
        constant base("B", p(0));
        var i("i");
        computation value("[B]->{value[i] : B <= i <= B+3}", i * i + 1,
                          true, p_int64, global::get_implicit_function());
        buffer dst("dst", {37}, p_int64, a_output);
        value.set_access("[B]->{value[i]->dst[i-B]}");
        if (kind == "fixedvec") value.tag_vector_level(i, 4);
        else value.tag_unroll_level(i, 4);
        emit({p.get_buffer(), &dst});
        return;
    }
    if (kind == "mixed" || kind == "narrow" || kind == "unrolled" || kind == "parallel") {
        const auto type = kind == "narrow" ? p_int32 : p_int64;
        global::set_loop_iterator_type(type);
        input p("p", {"d"}, {2}, kind == "narrow" || kind == "unrolled" ? p_int64 : p_int32);
        constant base("forecast", p(0)), n("N", p(1));
        var i("i");
        computation value("[forecast,N]->{value[i] : forecast <= i < forecast+N}", i * i + 1,
                          true, type, global::get_implicit_function());
        buffer dst("dst", {37}, type, a_output);
        value.set_access("[forecast]->{value[i]->dst[i-forecast]}");
        if (kind == "mixed") value.vectorize(i, 4);
        if (kind == "unrolled") value.unroll(i, 4);
        if (kind == "parallel") value.parallelize(i);
        emit({p.get_buffer(), &dst});
        return;
    }
    if (kind == "square")
        global::set_loop_iterator_default_data_type(p_int64);
    else
        global::set_loop_iterator_type(p_int64);
    if (kind == "endpoint") {
        var i(p_int64, "i");
        computation value("{value[i] : 9223372036854775804 <= i <= 9223372036854775807}",
                          i + expr(INT64_C(0)), true, p_int64, global::get_implicit_function());
        value.tag_vector_level(i, 4);
        buffer dst("dst", {4}, p_int64, a_output);
        value.set_access("{value[i]->dst[i - 9223372036854775804]}");
        emit({&dst});
    } else if (kind == "square") {
        const expr n(INT64_C(65537));
        var i("i", expr(INT64_C(0)), n);
        computation value("value", {i}, i * i - n);
        buffer dst("dst", {65537}, p_int64, a_output);
        value.store_in(&dst);
        emit({&dst});
    } else {
        input p("p", {"d"}, {2}, p_int64);
        constant base("B", p(0)), end("E", p(1));
        var i("i", base, end);
        computation value("value", {i}, i + expr(INT64_C(0)));
        buffer dst("dst", {33}, p_int64, a_output);
        value.set_access("[B]->{value[i]->dst[i-B]}");
        emit({p.get_buffer(), &dst});
    }
}

int main(int argc, char **argv) {
    using namespace tiramisu;
    using T = Halide::Target;
    if (argc != 3) return 2;
    const std::string arch = argv[1], mode = argv[2];
    if (arch != "host" && arch != "rv64" && arch != "x100") return 2;
    const bool symbolic = mode == "symbolic" || mode == "symbolic-ir";
    const bool folded = mode == "folded" || mode == "folded-ir" || mode == "folded-limit";
    const bool past = mode == "past" || mode == "past-ir";
    const auto kind = mode.substr(0, mode.find('-'));
    const bool temporary = kind == "atprior" || kind == "atroot" || kind == "atrow" || kind == "atuse" ||
                           kind == "atpoint" || kind == "badstore" || kind == "badchain" ||
                           kind == "atbefore" || kind == "manual" || kind == "badtup" || kind == "twoedges" ||
                           kind == "badrank" || kind == "cycle" || kind == "baddepth" ||
                           kind == "badlevel" || kind == "badroot" || kind == "noread";
    const bool loop = kind == "early" || kind == "late" || kind == "tailvec" ||
                      kind == "duppred" || kind == "dupshift" || kind == "dupmul" ||
                      kind == "duofixed" || kind == "duodynamic" || kind == "end32" ||
                      kind == "bound32" || kind == "bufpos" || kind == "bufneg" || kind == "bufoffset" ||
                      kind == "modulo" || kind == "square" || kind == "shifted" || kind == "paired" ||
                      kind == "parpair" || kind == "endpoint" || kind == "params" ||
                      kind == "sequence" || kind == "conditional" || kind == "mixed" ||
                      kind == "unrolled" || kind == "parallel" || kind == "narrow" ||
                      kind == "fixedvec" || kind == "fixedunroll" || kind == "rectangle" ||
                      kind == "clipped" || kind == "limits";
    const bool affine = kind == "quotient" || kind == "muldiv" || kind == "remainder" ||
                        kind == "negativeq";
    const std::string symbol = (affine || loop || temporary ? "large_" + kind + "_" : past ? "large_past_" :
                                symbolic ? "large_symbolic_" : folded ? "large_folded_" :
                                "large_copy_") + arch;
    init(symbol);
    T target = arch == "host" ? Halide::get_host_target() :
               arch == "rv64" ? T(T::Linux, T::RISCV, 64) : spacemit_x100_target();
    target.set_feature(T::LargeBuffers, !affine && mode != "small-limit" && mode != "folded-limit");
    target.set_feature(T::NoRuntime, arch == "x100" || symbolic || folded || past || affine || loop || temporary);

    if (temporary) {
        temporary_case(kind, symbol, target, mode == kind + "-ir");
        return 0;
    }
    if (loop) {
        loop_case(kind, symbol, target, mode == kind + "-ir");
        return 0;
    }

    if (affine) {
        // All coordinates fit int32. Intermediate products and an accidental
        // conversion to float would corrupt these ordinary small-buffer loads.
        input param("param", {"d"}, {2}, p_int32);
        constant base("B", param(0)), extent("S", param(1));
        var t("t", base, base + 32);
        input a("a", {t}, p_uint8);
        computation copy("copy", {t}, a(t));
        const std::string index = kind == "quotient" ? "floor(t/2)" :
                                  kind == "muldiv" ? "floor((30011*t)/65537)" :
                                  kind == "remainder" ? "(30011*t) mod 65537" :
                                  "100003 + floor(t/7)";
        const expr size = kind == "quotient" ? expr(16777344) :
                          kind == "remainder" ? static_cast<expr>(extent) : expr(65536);
        buffer src("src", {size}, p_uint8, a_input), dst("dst", {32}, p_uint8, a_output);
        a.set_access("{a[t]->src[" + index + "]}");
        copy.set_access("[B]->{copy[t]->dst[t-B]}");
        std::vector<buffer *> args{param.get_buffer(), &src, &dst};
        if (mode == kind + "-ir")
            std::cout << global::get_implicit_function()->get_halide_ir(args, target);
        else
            codegen(args, symbol + ".o", target);
        return 0;
    }

    constexpr int n = 65536;
    std::unique_ptr<input> param;
    std::unique_ptr<constant> width;
    if (symbolic) {
        param.reset(new input("param", {"d"}, {1}, p_int32));
        width.reset(new constant("C", (*param)(0)));
    }
    const int height = past ? n + 4 : n;
    const int from = past ? n + 1 : n / 2 + 1;
    var y("y", 0, height), x("x", 0, n), t("t", 0, 32);
    const auto element = mode == "bytes" ? p_float64 : p_uint8;
    input a("a", {y,x}, element);
    computation copy("copy", {t}, a(from, t));
    std::vector<expr> source_dims{height,n}, dest_dims{height,n};
    if (symbolic) {
        source_dims[1] = dest_dims[1] = *width;
    } else if (folded) {
        // Both the shape check and index selection must see equivalent extents.
        source_dims[0] = expr(n) + expr(0);
        dest_dims[1] = (expr(n / 2) + expr(1)) * expr(2) - expr(2);
    } else if (mode == "shift-stride") {
        source_dims = {2, n, expr(o_left_shift, expr(1), expr(16))};
    } else if (mode == "floating") {
        source_dims[0] = expr(65536.5);
    } else if (mode == "stride") {
        source_dims = {2,n,n};
    } else if (mode == "output-stride") {
        dest_dims = {2,n,n};
    } else if (mode == "extent") {
        source_dims[0] = expr(INT64_C(2147483648));
    } else if (mode == "negative") {
        source_dims[0] = expr(-1);
    } else if (mode == "folded-extent") {
        source_dims[0] = expr(INT64_C(65536)) * expr(INT64_C(65536));
    } else if (mode == "bytes") {
        source_dims = {expr(INT32_MAX),expr(INT32_MAX)};
    } else if (mode != "copy" && mode != "ir" && mode != "small-limit" && !past) {
        return 2;
    }
    buffer src("src", source_dims, element, a_input);
    buffer dst("dst", dest_dims, element, a_output);
    if (mode == "stride" || mode == "shift-stride") a.store_in(&src, {0,y,x});
    else a.store_in(&src);
    if (mode == "output-stride") copy.store_in(&dst, {0,32770,t});
    else copy.store_in(&dst, {from + 1,t});
    if (arch == "x100" && !copy.vectorize(t, target)) return 3;
    std::vector<buffer *> args{&src,&dst};
    if (symbolic) args.insert(args.begin(), param->get_buffer());
    if (mode == "ir" || mode == "symbolic-ir" || mode == "folded-ir" || mode == "past-ir") {
        std::cout << global::get_implicit_function()->get_halide_ir(args, target);
        return 0;
    }
    codegen(args, symbol + ".o", target);
    return 0;
}
