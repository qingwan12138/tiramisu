// Exercise the existing parallel marker independently of the X100 dispatcher.
#include <tiramisu/tiramisu.h>

int main() {
    using namespace tiramisu;
    tiramisu::init("parallel_audit");
    var i("i", 0, 37), j("j", 0, 71);
    input source("source", {i, j}, p_int32);
    computation twice("twice", {i, j}, source(i, j) + source(i, j));
    twice.parallelize(i);
    buffer src("src", {37, 71}, p_int32, a_input), dst("dst", {37, 71}, p_int32, a_output);
    source.store_in(&src);
    twice.store_in(&dst);
    using Target = Halide::Target;
    Target rv64(Target::Linux, Target::RISCV, 64);
    rv64.set_feature(Target::NoRuntime);
    tiramisu::codegen({&src, &dst}, "parallel_audit.o", rv64);
}
