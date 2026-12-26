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
int hits[3][4]{};
int total, packed, skipped;

int index_for(const dynamic_result &p) {
    if (p.path != dynamic_path::vector_tiles) return 0;
    for (int v = 1; v < 4; ++v)
        if (p.tile.rows == tiles[v].rows && p.tile.groups == tiles[v].groups) return v;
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

void exercise(int op, Trial t, bool end, int request, unsigned bits) {
    const auto [m, n, k, layout] = t;
    View a(m, k, layout, end), b(k, n, layout, end), z(m, n, layout, end);
    for (int i = 0; i < m; ++i)
        for (int l = 0; l < k; ++l) a.at(i, l) = float((7*i + 5*l + 17) % 19 - 9)/4;
    for (int l = 0; l < k; ++l)
        for (int j = 0; j < n; ++j) b.at(l, j) = float((17*l + 11*j + 3) % 23 - 11)/4;
    a.allocation.protect();
    b.allocation.protect();
    dynamic_options opts;
    opts.mode = request == 0 ? sch::policy::original :
                request == 4 ? sch::policy::automatic : sch::policy::explicit_tile;
    if (request >= 1 && request <= 3) opts.tile = tiles[request];
    opts.contract = contract;
    opts.reads_initial_output = op == 1;
    const auto chosen = request == 4 ? dispatch_detail::complete_tile(m,n,k) : opts.tile;
    const bool needs_pack = layout.gap || layout.step != 1;
    const bool vector = bits >= 256 && request && !needs_pack && k >= 2 &&
                        a.aligned() && b.aligned() && z.aligned() && chosen.rows &&
                        m >= chosen.rows && n >= chosen.groups*8;

    // All intermediate numerators for these dyadic inputs fit in 24 bits.
    std::vector<float> expected(z.allocation.size, -999.f);
    for (int i = 0; i < m; ++i) for (int j = 0; j < n; ++j)
        expected[z.index(i, j)] = z.at(i, j) = float(i - 3*j + 1) / 8;
    for (int pass = 0; pass < 2; ++pass) {
        // The scaled update consumes the actual previous result. The two
        // overwrite operations must not read their old output, even for K=0.
        for (int i = 0; i < m; ++i) for (int j = 0; j < n; ++j) {
            int q = z.index(i, j);
            if (op != 1) z.at(i, j) = std::numeric_limits<float>::quiet_NaN();
            double value = op == 1 ? 0.5 * expected[q] : 0;
            for (int l = 0; l < k; ++l) {
                const double x = a.at(i, l), y = b.at(l, j);
                value += op == 2 ? (x-y)*(x-y) : op == 1 ? x*y*1.5 : x*y;
            }
            expected[q] = float(value);
        }
        int calls = 0;
        auto call = [&](const dynamic_result &p, std::array<const float *, 2> src, float *dst) {
            ++calls;
            const int v = index_for(p);
            check((v != 0) == vector && programs[op][v], "unexpected executable");
            if (v) {
                check(p.row_blocks == m/chosen.rows && p.col_blocks == n/(8*chosen.groups) &&
                      p.vlen_bits == bits && p.tile.rows == chosen.rows &&
                      p.tile.groups == chosen.groups, "incorrect vector partition");
            }
            int32_t dims[] = {m, n, k, p.row_blocks, p.col_blocks};
            using Halide::Runtime::Buffer;
            Buffer<int32_t> shape(dims, 5);
            Buffer<const float> x(src[0], std::max(1,k), k ? m : 1);
            Buffer<const float> y(src[1], k ? n : 1, std::max(1,k));
            Buffer<float> out(dst, n, m);
            ++hits[op][v];
            return programs[op][v](shape.raw_buffer(), x.raw_buffer(), y.raw_buffer(), out.raw_buffer());
        };
        auto result = dispatch_2d({m,n,k}, operands(a.v,b.v), z.v, opts, call);
        check(result.status == 0, result.reason);
        if (!m || !n) {
            check(!calls && result.path == dynamic_path::empty, "empty output was accessed");
            ++skipped;
        } else {
            check(calls == 1 && (result.path == dynamic_path::packed_scalar) == needs_pack,
                  "wrong fallback");
            packed += needs_pack;
        }
        for (int q = 0; q < z.allocation.size; ++q) {
            if (expected[q] != z.allocation[q]) {
                std::fprintf(stderr, "%s %dx%dx%d end=%d request=%d pass=%d q=%d got=%g expected=%g\n",
                             labels[op], m,n,k,end,request,pass,q,z.allocation[q],expected[q]);
                throw std::runtime_error("wrong update or modified padding");
            }
        }
        a.allocation.verify();
        b.allocation.verify();
        z.allocation.verify();
        ++total;
    }
}

void negative() {
    check(dispatch_detail::complete_tile(4,24,32).groups == 2, "filtered an applicable tile");
    alignas(32) float a[128]{}, b[128]{}, c[128]{};
    matrix_view x{a,128,0,4,8,8,1}, y{b,128,0,8,16,16,1}, z{c,128,0,4,16,16,1};
    int calls = 0;
    dynamic_options options;
    options.mode = sch::policy::explicit_tile;
    options.contract = contract;
    auto fail = [&](const dynamic_result &, const std::array<const float *,2> &, float *dest) {
        ++calls;
        dest[0] = 27;
        return -EIO;
    };
    auto reject = [&](matrix_view input, matrix_view output, int depth = 8) {
        auto r = dispatch_2d({4,16,depth}, operands(input,y), output, options, fail);
        check(!calls && !a[0] && !c[0] && r.path == dynamic_path::invalid && r.status == -EINVAL,
              "invalid input reached a kernel");
    };
    auto invalid = z;
    invalid.base = a; reject(x, invalid);
    invalid = z; invalid.offset = 100; reject(x, invalid);
    invalid = z; invalid.row_stride = 15; reject(x, invalid);
    invalid = z; invalid.col_stride = 0; reject(x, invalid);
    invalid = z; invalid.col_stride = -1; reject(x, invalid);
    invalid = z; invalid.offset = -1; reject(x, invalid);
    invalid = z; invalid.capacity = SIZE_MAX; reject(x, invalid);
    invalid = z; invalid.row_stride = INT64_MAX; reject(x, invalid);
    invalid = x; invalid.cols = 7; reject(invalid,z);
    invalid = x; invalid.capacity = 31; reject(invalid,z);
    invalid = x; invalid.base = nullptr; reject(invalid,z);
    reject(x,z,-1);
    reject(x,z,INT32_MAX);
    options.tile = {INT32_MAX,INT32_MAX}; reject(x,z);
    options.tile = {4,2};
    options.contract = sch::cell_contract::unknown;
    auto r = dispatch_2d({4,16,8}, operands(x,y), z, options, fail);
    check(r.path == dynamic_path::scalar && calls == 1 && r.status == -EIO && c[0] == 27,
          "unproven contract or retry on partial write");
    c[0] = 33;
    z.row_stride = 17;
    r = dispatch_2d({4,16,8}, operands(x,y), z, options, fail);
    check(r.path == dynamic_path::packed_scalar && calls == 2 && r.status == -EIO && c[0] == 33,
          "failed packed call must not scatter");
    z.row_stride = 16;
    y.base = a;
    r = dispatch_2d({4,16,8}, operands(x,y), z, options,
        [&](const dynamic_result &, std::array<const float *,2> in, float *) {
            return in[0] != in[1] ? 0 : -EIO;
        });
    check(!r.status && r.path == dynamic_path::packed_scalar, "overlapping input spans");
}
}  // namespace

int main() try {
    const unsigned bits = rvv_bits();
    negative();
    constexpr Layout dense{0,0,1};
    const Trial trials[] = {
        {0,11,3,dense}, {4,0,6,dense}, {4,16,0,dense}, {8,32,1,dense},
        {1,1,1,dense}, {3,15,7,dense}, {4,16,2,dense}, {5,17,3,dense},
        {6,16,8,dense}, {7,31,17,dense}, {4,32,5,dense}, {5,33,11,dense},
        {9,35,9,dense}, {24,64,32,dense}, {37,71,53,dense}, {5,7,11,dense},
        {11,37,13,{8,0,1}}, {13,41,17,{1,0,1}}, {8,32,9,{0,5,1}},
        {13,19,11,{2,3,2}}, {7,17,0,{3,4,3}}
    };
    for (int op = 0; op < 3; ++op) {
        for (auto trial : trials) for (bool end : {false, true})
            for (int request = 0; request < 5; ++request)
                exercise(op,trial,end,request,bits);
        std::printf("%s scalar=%d r4g2=%d r4g4=%d r6g2=%d\n", labels[op],
                    hits[op][0], hits[op][1], hits[op][2], hits[op][3]);
        check(hits[op][0] && (hits[op][1] > 0) == (bits >= 256) &&
              (hits[op][2] > 0) == (bits >= 256) && (hits[op][3] > 0) == (bits >= 256),
              "missing path");
    }
    check(total == 1260 && skipped == 120 && packed == 180, "case accounting");
    std::printf("PASS: dynamic-v1 VLEN=%u checks=%d empty=%d packed=%d\n", bits,total,skipped,packed);
    return 0;
} catch (const std::exception &error) {
    std::fprintf(stderr, "FAIL: %s\n",error.what());
    return 1;
}
