// Isolated upstream capability probe, independent of the shipping compiler.
#include <Halide.h>
#include <iostream>

int main(int argc, char **argv) try {
    if (argc != 2) return 2;
    using namespace Halide;
    const std::string mode = argv[1];
    Target t(Target::Linux, Target::RISCV, 64, {Target::NoRuntime});
    if (mode == "vector" || mode == "unspecified") {
        t.set_feature(Target::RVV);
        if (mode == "vector") t.vector_bits = 256;
    } else if (mode != "scalar") return 2;
    std::cout << t.to_string() << std::endl;
    if (!t.supported()) return 3;
    if (mode == "vector" && t.natural_vector_size<float>() != 8) return 4;
    ImageParam a(Float(32), 1, "input");
    Var x("x");
    Func value("value");
    value(x) = a(x) * 2.0f + 1.0f;
    value.bound(x, 0, 32);
    if (mode == "vector") value.vectorize(x, 8);
    value.compile_to_object(mode + ".o", {a}, "probe_" + mode, t);
    return 0;
} catch (const Halide::Error &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
