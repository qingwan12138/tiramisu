// Header-only driver support. No compiler libraries on the machine under test.
#pragma once
#include <Halide.h>
#include <cassert>
#include <cstdlib>
#include <iostream>
#include <string>

template<typename T>
inline void init_buffer(Halide::Buffer<T> &buf, T val) {
    buf.fill(val);
}
template<typename T>
inline void prepare_output(Halide::Buffer<T> &out, const Halide::Buffer<T> &reference,
                           bool initialized) {
    // Only for full writes with independent references. Keep existing data
    // unless it would already pass. Never read an uninitialized output.
    out.for_each_element([&](const int *p) {
        if (!initialized || out(p) == reference(p))
            out(p) = reference(p) == T(0xa5) ? T(0) : T(0xa5);
    });
}
template<typename T>
inline void print_buffer(const Halide::Buffer<T> &buf) {
    buf.for_each_element([&](const int *p) { std::cout << +buf(p) << ' '; });
    std::cout << '\n';
}
template<typename T>
inline void compare_buffers(const std::string &id, const Halide::Buffer<T> &actual,
                            const Halide::Buffer<T> &reference) {
    if (actual.dimensions() != reference.dimensions() || !actual.number_of_elements())
        std::exit(2);
    for (int i = 0; i < actual.dimensions(); ++i) {
        if (actual.dim(i).extent() != reference.dim(i).extent() ||
            actual.dim(i).min() != reference.dim(i).min())
            std::exit(2);
    }
    actual.for_each_element([&](const int *p) {
        if (actual(p) != reference(p)) {
            std::cerr << id << " expected " << +reference(p) << " got " << +actual(p) << '\n';
            std::exit(1);
        }
    });
    std::cout << id << " succeeded.\n";
}

inline void checked_aot(int status) {
    if (status != 0) {
        std::cerr << "AOT call returned " << status << '\n';
        std::exit(3);
    }
    std::cout << "AOT call succeeded\n";
}
