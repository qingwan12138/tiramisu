#include <tiramisu/tiramisu.h>

static_assert(__cplusplus >= 201703L, "The installed target must request C++17");
using namespace tiramisu;

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    const std::string mode = argv[1];
    using T = Halide::Target;
    T target;
    if (mode == "host") target = Halide::get_host_target();
    else if (mode == "rv64") target = T(T::Linux, T::RISCV, 64);
    else if (mode == "x100") target = spacemit_x100_target();
    else return 2;

    tiramisu::init("affine");
    var i("i", 0, 35);
    input x("x", {i}, p_int32);
    computation y("y", {i}, x(i) * 3 - 2);
    const bool vectorized = y.vectorize(i, target);
    if ((mode == "rv64" && vectorized) || (mode == "x100" && !vectorized))
        return 3;

    buffer src("src", {35}, p_int32, a_input);
    buffer dst("dst", {35}, p_int32, a_output);
    x.store_in(&src);
    y.store_in(&dst);
    tiramisu::codegen({&src, &dst}, "affine.o", target);
}
