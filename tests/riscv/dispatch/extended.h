#pragma once
// Additional floating-point and linked-subset probes, reported separately
// from the original dynamic-v1 dyadic matrix and the timing experiment.
#include "example.h"
#include <cmath>

#ifndef DYNAMIC_HOST
extern "C" int dynamic_product_r3g2loop(halide_buffer_t *, halide_buffer_t *,
                                        halide_buffer_t *, halide_buffer_t *);
#endif

namespace extended {
enum sample { product, scaled, distance, contraction, special, seed_only };
constexpr const char *names[] = {
    "product-order", "scaled-order", "distance-order",
    "product-round", "product-ieee", "seed-zero-depth"};
constexpr sch::register_tile custom{3,2,false,true};
constexpr int m = 16, n = 40;
struct counts { int scalar = 0, packed = 0, vector = 0, extra = 0; };

inline float special_value(int index) {
    constexpr float inf = std::numeric_limits<float>::infinity();
    constexpr float values[] = {0.f, -0.f, inf, -inf, std::numeric_limits<float>::quiet_NaN(),
                                1.f, -3.f, 0x1p-125f};
    return values[index % 8];
}

inline float input(sample id, int row, int k) {
    if (k >= 3) return 0;
    constexpr float ordered[] = {0x1p24f, 1.f, -0x1p24f};
    // Independently rounded products with 1.5f give [2^24, 1, -2^24].
    constexpr float factors[] = {11184811.f, 0x1.555556p-1f, -11184811.f};
    constexpr float differences[] = {4096.f, 1.f, 1.f};
    constexpr float rounding[] = {-1.f, 1.f + 0x1p-13f, 0.f};
    if (id == product) return ordered[k];
    if (id == scaled) return factors[k];
    if (id == distance) return differences[k];
    if (id == contraction) return rounding[k];
    return k ? 0.f : special_value(row);
}

inline float multiplier(sample id, int col, int k) {
    if (id == distance) return 0;
    if (id == contraction && k == 1) return 1.f - 0x1p-13f;
    if (id == special && col % 2) return -1.f;
    return 1.f;
}

inline float expected(sample id, int i, int j, int pass) {
    // The first three samples distinguish the ordered result from reverse
    // K (1, 2 and 16777218 on the first call). Contraction would give
    // -2^-26 instead of the independently rounded zero for sample four.
    if (id == distance) return 0x1p24f;
    if (id == seed_only) return special_value(i+j) * (pass ? 0.25f : 0.5f);
    if (id == special) {
        const float x = special_value(i);
        return x == 0 ? 0.f : (j % 2 ? -x : x);
    }
    return 0.f;
}

inline bool same(float x, float y) {
    if (std::isnan(y)) return std::isnan(x);
    return x == y && (x != 0.f || std::signbit(x) == std::signbit(y));
}

inline void exercise(sample id, Layout layout, bool end, int r, unsigned bits, counts &total) {
    const int op = id == distance ? 2 : (id == scaled || id == seed_only) ? 1 : 0;
    const int k = id == seed_only ? 0 : 8;
    const bool is_custom = r >= 6;
    const bool packed = layout.step != 1 || layout.gap;
    View a(m,k,layout,end), b(k,n,layout,end), z(m,n,layout,end);
    for (int i=0; i<m; ++i)
        for (int l=0; l<k; ++l) a.at(i,l) = input(id,i,l);
    for (int l=0; l<k; ++l)
        for (int j=0; j<n; ++j) b.at(l,j) = multiplier(id,j,l);
    a.allocation.protect();
    b.allocation.protect();
    dynamic_options base;
    base.reads_initial_output = op == 1;
    base.contract = contract;
    base.mode = !r ? sch::policy::original :
                (r <= 3 || r == 6) ? sch::policy::explicit_tile : sch::policy::automatic;
    if (r && r <= 3) base.tile = tiles[r];
    if (r == 6) base.tile = custom;
    const auto available = r >= 4 ? dynamic_variants::only({is_custom ? custom : tiles[1]})
                                  : dynamic_variants{};
    const linked_dynamic_options direct(available,base);
    const auto opts = r == 5 || r == 8 ? preselect_linked_dynamic({m,n,k},direct) : direct;
    const bool vector = r && k && bits >= 256 && !packed &&
                        a.aligned() && b.aligned() && z.aligned();
    const int expected_index = r <= 3 ? r : 1;
    const auto want = is_custom ? custom : tiles[expected_index];
    for (int i=0; i<m; ++i) for (int j=0; j<n; ++j)
        z.at(i,j) = id == seed_only ? special_value(i+j) : 2.f;
    for (int pass = 0; pass < 2; ++pass) {
        if (op != 1)
            for (int i=0; i<m; ++i) for (int j=0; j<n; ++j) z.at(i,j) = 123.f;
        int calls = 0;
        const auto result = dispatch_linked_2d({m,n,k}, operands(a.v,b.v), z.v, opts,
            [&](const dynamic_result &p, std::array<const float *,2> x, float *out) {
                ++calls;
                check(p.path == (vector ? dynamic_path::vector_tiles :
                                 packed ? dynamic_path::packed_scalar : dynamic_path::scalar),
                      "unexpected linked fallback");
                Kernel body = programs[op][0];
                if (vector) {
                    check(opts.linked.contains(p.tile) && p.tile.rows == want.rows &&
                          p.tile.groups == want.groups && p.tile.unroll_rows == want.unroll_rows &&
                          p.tile.unroll_groups == want.unroll_groups && p.vlen_bits == bits &&
                          p.row_blocks == m / want.rows && p.col_blocks == n / (8*want.groups),
                          "wrong linked variant or block counts");
                    if (is_custom) {
#ifndef DYNAMIC_HOST
                        body = dynamic_product_r3g2loop;
#else
                        throw std::runtime_error("host selected RVV");
#endif
                        ++total.extra;
                    } else body = programs[op][index_for(p)];
                    ++total.vector;
                } else if (packed) ++total.packed;
                else ++total.scalar;
                check(body != nullptr, "missing linked entry");
                return invoke_kernel(body, p, x, out, m, n, k);
            });
        check(!result.status && calls == 1, "failed or retried linked callback");
        int q = 0;
        for (int i=0; i<m; ++i) for (int j=0; j<n; ++j) {
            const int pos = z.index(i,j);
            while (q < pos) check(z.allocation[q++] == -999.f, "modified padding");
            const float ref = expected(id,i,j,pass);
            const float got = z.allocation[q++];
            if (!same(got,ref)) {
                std::fprintf(stderr, "%s i=%d j=%d end=%d request=%d pass=%d got=%a expected=%a\n",
                             names[id],i,j,end,r,pass,double(got),double(ref));
                throw std::runtime_error("ordered or IEEE dynamic update failed");
            }
        }
        check(q == z.allocation.size, "unexpected layout");
        a.allocation.verify(); b.allocation.verify(); z.allocation.verify();
    }
}

inline void run(unsigned bits, bool verbose) {
    counts total;
    constexpr Layout layouts[] = {{0,0,1}, {1,0,1}, {2,3,2}};
    for (sample id : {product,scaled,distance,contraction,special,seed_only}) {
        const int requests = id == product || id == contraction || id == special ? 9 : 6;
        for (auto l : layouts) for (bool end : {false,true}) for (int r=0; r<requests; ++r)
            exercise(id,l,end,r,bits,total);
        if (verbose)
            std::printf("PASS %s M=%d N=%d K=%d checks=%d\n",
                        names[id],m,n,id == seed_only ? 0 : 8,12*requests);
    }
    check(total.scalar == (bits>=256 ? 156 : 360) && total.packed == 180 &&
          total.vector == (bits>=256 ? 204 : 0) && total.extra == (bits>=256 ? 54 : 0),
          "incorrect extended coverage");
    if (verbose)
        std::printf("PASS: dynamic-extended-v1 VLEN=%u checks=540 scalar=%d packed=%d vector=%d custom=%d\n",
                    bits,total.scalar,total.packed,total.vector,total.extra);
}
} // namespace extended
