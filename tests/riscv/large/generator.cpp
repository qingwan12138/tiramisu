// Exercise a signed-offset boundary without allocating the logical buffers in the generator.
#include <tiramisu/tiramisu.h>
#include <cstdint>
#include <iostream>
#include <memory>
#include <string>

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
    const bool affine = kind == "quotient" || kind == "muldiv" || kind == "remainder" ||
                        kind == "negativeq";
    const std::string symbol = (affine ? "large_" + kind + "_" : past ? "large_past_" :
                                symbolic ? "large_symbolic_" : folded ? "large_folded_" :
                                "large_copy_") + arch;
    init(symbol);
    T target = arch == "host" ? Halide::get_host_target() :
               arch == "rv64" ? T(T::Linux, T::RISCV, 64) : spacemit_x100_target();
    target.set_feature(T::LargeBuffers, !affine && mode != "small-limit" && mode != "folded-limit");
    target.set_feature(T::NoRuntime, arch == "x100" || symbolic || folded || past || affine);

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
