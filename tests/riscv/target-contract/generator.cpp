// One process per target. Invalid calls must stop before producing artifacts.
#include <tiramisu/tiramisu.h>

using namespace tiramisu;

static int manual_mapping(const std::string &action, const std::string &test,
                          const Halide::Target &target) {
    tiramisu::init("mapping");
    global::set_auto_data_mapping(false);
    var i("i", 0, 16);
    computation writer("writer", {i}, expr((int32_t)7));
    buffer dst("dst", {16}, p_int32, a_output);
    writer.set_low_level_schedule("{writer[i]->writer[0,0,i,0]}");
    // Manual storage uses the three coordinates left after trimming the
    // redundancy dimension. An iteration-space map is no longer sufficient.
    if (action == "rank")
        writer.set_access("{writer[i]->dst[i]}");
    else if (action == "multiple")
        writer.set_access("{writer[a,i,b]->dst[j]: j=i or j=15-i}");
    else
        writer.set_access("{writer[a,i,b]->dst[i]}");
    auto *f = global::get_implicit_function();
    f->codegen({&dst}, action + "_" + test + ".o", target);
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    const std::string action = argv[1], test = argv[2];
    using T = Halide::Target;
    T target(T::Linux, T::RISCV, 64);
    if (action == "backend") {
        if (test != "cpu" && test != "gpu" && test != "flexnlp") return 2;
    } else if (test == "host") target = Halide::get_host_target();
    else if (test == "rv64") target.set_feature(T::NoRuntime);
    else if (test == "rvv") {
        target.set_feature(T::RVV);
        target.set_feature(T::NoRuntime);
    } else if (test == "flags") {
        for (auto feature : {T::LargeBuffers, T::StrictFloat, T::NoRuntime,
                             T::NoAsserts, T::NoBoundsQuery})
            target.set_feature(feature);
    } else if (test == "unknown") target = T();
    else if (test == "bits") target.bits = 16;
    else if (test == "rv32") target.bits = 32;
    else if (test == "os") target.os = T::Windows;
    else if (test == "jit") target.set_feature(T::JIT);
    else if (test == "soft") target.set_feature(T::SoftFloatABI);
    else if (test == "avx") target.set_feature(T::AVX);
    else if (test == "cuda") target.set_feature(T::CUDA);
    else if (test == "host_rvv") target = Halide::get_host_target().with_feature(T::RVV);
    else return 2;

    if (action == "supports")
        return supports_riscv_cpu_target(target) ? 0 : 3;
    if (action == "mapping" || action == "rank" || action == "multiple")
        return manual_mapping(action, test, target);

    tiramisu::init("contract");
    var i("i", 0, 16);
    input x("x", {i}, p_int32);
    computation inc("inc", {i}, x(i) + 1);
    buffer src("src", {16}, p_int32, a_input);
    buffer dst("dst", {16}, p_int32, a_output);
    x.store_in(&src);
    inc.store_in(&dst);
    const std::vector<buffer *> args{&src, &dst};
    auto *f = global::get_implicit_function();
    if (action == "ir") return f->get_halide_ir(args, target).empty() ? 4 : 0;
    if (action == "object") {
        f->codegen(args, test + ".o", target);
    } else if (action == "typed") {
        // Select the final target only after creating a portable statement.
        // This must exercise gen_halide_obj's own validation on bad targets.
        if (f->get_halide_ir(args).empty()) return 4;
        f->gen_halide_obj("typed_" + test + ".o", target);
    } else if (action == "legacy" && test == "host") {
        if (f->get_halide_ir(args).empty()) return 4;
        f->gen_halide_obj("legacy.o", false);
    } else if (action == "backend") {
        if (f->get_halide_ir(args, target).empty()) return 4;
        using HW = hardware_architecture_t;
        const auto backend = test == "gpu" ? HW::arch_nvidia_gpu :
                             test == "flexnlp" ? HW::arch_flexnlp : HW::arch_cpu;
        f->gen_halide_obj(test + ".o", target.os, target.arch, target.bits, backend);
    } else {
        return 2;
    }
}
