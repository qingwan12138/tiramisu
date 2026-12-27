#pragma once
#include <tiramisu/riscv_dispatch.h>
#include <HalideBuffer.h>
#include "../coverage/matrix/guard.h"

#include <array>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>

using namespace tiramisu::runtime;
namespace sch = tiramisu::schedule;
using matrix::check;
using matrix::Buffer;
using Inputs = std::array<projected_input, 2>;
using Kernel = int (*)(halide_buffer_t *, halide_buffer_t *, halide_buffer_t *, halide_buffer_t *);

#define DECL(name) extern "C" int name(halide_buffer_t *, halide_buffer_t *, halide_buffer_t *, halide_buffer_t *);
#ifdef DYNAMIC_HOST
#define PROGRAM(op) DECL(dynamic_##op##_host)
#define TABLE(op) {dynamic_##op##_host, nullptr, nullptr, nullptr}
#else
#define PROGRAM(op) DECL(dynamic_##op##_scalar) DECL(dynamic_##op##_r4g2) \
                    DECL(dynamic_##op##_r4g4) DECL(dynamic_##op##_r6g2)
#define TABLE(op) {dynamic_##op##_scalar, dynamic_##op##_r4g2, dynamic_##op##_r4g4, dynamic_##op##_r6g2}
#endif
PROGRAM(product)
PROGRAM(scaled)
PROGRAM(distance)

namespace {
constexpr Kernel programs[][4] = {TABLE(product), TABLE(scaled), TABLE(distance)};
constexpr const char *labels[] = {"product", "scaled", "distance"};
constexpr sch::register_tile tiles[] = {{0, 0}, {4, 2}, {4, 4}, {6, 2}};
constexpr auto contract = sch::cell_contract::independent_dense_no_alias;

int index_for(const dynamic_result &p) {
    if (p.path != dynamic_path::vector_tiles) return 0;
    for (int v = 1; v < 4; ++v)
        if (p.tile.rows == tiles[v].rows && p.tile.groups == tiles[v].groups &&
            p.tile.unroll_rows == tiles[v].unroll_rows &&
            p.tile.unroll_groups == tiles[v].unroll_groups) return v;
    throw std::logic_error("unsupported selected tile");
}

struct Layout {
    int offset, gap, step;
};
struct View {
    static int size(int rows, int cols, Layout l) {
        return rows && cols ? l.offset + (rows-1)*(cols*l.step+l.gap) + (cols-1)*l.step + 1 : 0;
    }
    Buffer<float> allocation;
    matrix_view v;
    View(int rows, int cols, Layout l, bool end)
        : allocation({std::max(1, size(rows, cols, l))}, end),
          v{size(rows, cols, l) ? allocation.data() : nullptr, std::size_t(size(rows, cols, l)),
            rows && cols ? l.offset : 0, rows, cols, cols*l.step+l.gap, l.step} {
        allocation.fill(-999.f);
    }
    int index(int i, int j) const { return int(v.offset + i*v.row_stride + j*v.col_stride); }
    float &at(int i, int j) { return allocation[index(i, j)]; }
    bool aligned() const { return !v.base || reinterpret_cast<uintptr_t>(v.base + v.offset) % 32 == 0; }
};

Inputs operands(matrix_view a, matrix_view b) {
    return {{{a, axis::row, axis::reduction}, {b, axis::reduction, axis::column}}};
}

struct Trial {
    int m, n, k;
    Layout layout;
};

int invoke_kernel(Kernel kernel, const dynamic_result &p, std::array<const float *, 2> src,
                  float *dst, int m, int n, int k) {
    int32_t dims[] = {m, n, k, p.row_blocks, p.col_blocks};
    using Halide::Runtime::Buffer;
    Buffer<int32_t> shape(dims, 5);
    Buffer<const float> x(src[0], std::max(1,k), k ? m : 1);
    Buffer<const float> y(src[1], k ? n : 1, std::max(1,k));
    Buffer<float> out(dst, n, m);
    return kernel(shape.raw_buffer(), x.raw_buffer(), y.raw_buffer(), out.raw_buffer());
}

int invoke(int op, int v, const dynamic_result &p, std::array<const float *, 2> src,
           float *dst, int m, int n, int k) {
    return invoke_kernel(programs[op][v], p, src, dst, m, n, k);
}
}  // namespace
#undef PROGRAM
#undef TABLE
#undef DECL
