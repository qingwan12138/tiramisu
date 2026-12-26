// Standalone host generator. Build using only installed public headers.
#include <tiramisu/tiramisu.h>
#include "stencil_size.h"

using namespace tiramisu;

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    const std::string mode = argv[1];
    using Target = Halide::Target;
    Target target;
    if (mode == "host")
        target = Halide::get_host_target();
    else if (mode == "rv64")
        target = Target(Target::Linux, Target::RISCV, 64);
    else if (mode == "x100")
        target = tiramisu::spacemit_x100_target();
    else
        return 2;

    tiramisu::init("stencil");
    var y("y", 0, height), x("x", 0, width);
    input image("image", {y, x}, p_float32);

    // A one-pixel border supplies the neighbours. Columns are independent.
    var i("i", 1, height - 1), j("j", 1, width - 1);
    computation smooth("smooth", {i, j},
        image(i, j) * 0.5f + (image(i - 1, j) + image(i + 1, j) +
                              image(i, j - 1) + image(i, j + 1)) * 0.125f);
    const bool scheduled = smooth.vectorize(j, target);
    if ((mode == "x100" && !scheduled) || (mode == "rv64" && scheduled)) {
        ERROR("Unexpected vectorization decision for " << mode, true);
    }

    buffer src("src", {height, width}, p_float32, a_input);
    buffer dst("dst", {height - 2, width - 2}, p_float32, a_output);
    image.store_in(&src);
    smooth.store_in(&dst, {i - 1, j - 1});
    tiramisu::codegen({&src, &dst}, "stencil.o", target);
}
