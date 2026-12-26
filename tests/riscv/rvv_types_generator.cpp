#include <tiramisu/tiramisu.h>
#include <cstdint>

using namespace tiramisu;

template<typename T>
void generate(const std::string &name, primitive_t type) {
    const auto target = tiramisu::spacemit_x100_target();
    constexpr int lanes = 32 / sizeof(T);
    constexpr int count = 2 * lanes + 3;
    var i("i", 0, count);
    input a("a", {i}, type), b("b", {i}, type);
    computation sum("sum", {i}, a(i) + b(i));
    if (target.natural_vector_size<T>() != lanes || !sum.vectorize(i, target)) {
        ERROR("Expected a " << lanes << "-lane X100 schedule for " << name, true);
    }
    buffer x("x", {count}, type, a_input);
    buffer y("y", {count}, type, a_input);
    buffer z("z", {count}, type, a_output);
    a.store_in(&x);
    b.store_in(&y);
    sum.store_in(&z, {i});
    tiramisu::codegen({&x, &y, &z}, name + ".o", target);
}

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    const std::string name = argv[1];
    tiramisu::init(name);
    if (name == "rvv_add_i8") generate<int8_t>(name, p_int8);
    else if (name == "rvv_add_u16") generate<uint16_t>(name, p_uint16);
    else if (name == "rvv_add_i64") generate<int64_t>(name, p_int64);
    else return 2;
}
