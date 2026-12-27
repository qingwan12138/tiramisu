// Native C++17 checks for the installed dispatcher. No target code or timing.
#include <tiramisu/riscv_dispatch.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>

namespace rt = tiramisu::runtime;
namespace detail = rt::dispatch_detail;
namespace sch = tiramisu::schedule;
using rt::matrix_view;

namespace {
// This single-threaded test program only injects failures during dispatch.
// Reset the fault before throwing so exception handling can allocate normally.
int fail_after = -1;

#if defined(__GNUC__)
__attribute__((noinline))
#endif
void release(void *p) noexcept {
    std::free(p);
}
}  // namespace

void *operator new(std::size_t n) {
    if (fail_after == 0) {
        fail_after = -1;
        throw std::bad_alloc{};
    }
    if (fail_after > 0) --fail_after;
    if (void *p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc{};
}
void operator delete(void *p) noexcept { release(p); }
void operator delete(void *p, std::size_t) noexcept { release(p); }

namespace {
alignas(64) float storage[256], output[256];

void check(bool ok, const char *message) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        std::exit(1);
    }
}

// Enumerate actual element addresses independently of the GCD and division
// tests in bounded(). Empty views perform no indexing.
void bounds() {
    int cases = 0;
    for (int m = 0; m <= 6; ++m) for (int n = 0; n <= 6; ++n)
    for (int rs = -1; rs <= 11; ++rs) for (int cs = -1; cs <= 11; ++cs)
    for (int offset = -1; offset <= 7; ++offset) for (int cap = 0; cap <= 26; ++cap) {
        matrix_view view{storage, std::size_t(cap), offset, m, n, rs, cs};
        bool valid = offset >= 0 && offset <= cap;
        if (m && n) valid = valid && rs > 0 && cs > 0;
        bool seen[26]{};
        int last = 0;
        for (int i = 0; valid && i < m; ++i) for (int j = 0; valid && j < n; ++j) {
            const int pos = offset + i*rs + j*cs;
            valid = pos >= 0 && pos < cap && !seen[pos];
            if (valid) {
                last = std::max(last, pos);
                seen[pos] = true;
            }
        }
        detail::span span;
        if (detail::bounded(view, span) != valid) {
            std::fprintf(stderr, "rows=%d cols=%d strides=%d,%d offset=%d cap=%d\n",
                         m, n, rs, cs, offset, cap);
            check(false, "view acceptance differs from enumeration");
        }
        if (valid && m && n) {
            check(span.begin == reinterpret_cast<uintptr_t>(storage + offset) &&
                  span.end == reinterpret_cast<uintptr_t>(storage + last + 1), "incorrect address span");
            check(span.dense == (rs == n && cs == 1) && span.aligned == (offset % 8 == 0),
                  "density or origin alignment");
        }
        ++cases;
    }
    detail::span span;
    check(cases == 2012283, "small-view coverage");
    check(!detail::bounded({storage, SIZE_MAX, INT64_MAX, 1, 1, 1, 1}, span), "address overflow");
    check(!detail::bounded({storage, 256, 1, 2, 2, INT64_MAX, 1}, span), "stride overflow");
    check(!detail::valid_shape(INT32_MAX/4 + 1, 1) && detail::valid_shape(INT32_MAX/4, 1),
          "signed byte limit");
    check(detail::bounded({storage, 256, 1, 1, 1, INT64_MAX, INT64_MAX}, span), "singleton");
    std::printf("PASS: %d small view combinations and large metadata limits\n", cases);
}

void packing() {
    for (int i = 0; i < 256; ++i) storage[i] = float(i);
    std::fill_n(output, 256, -1.f);
    const rt::dynamic_domain d{3, 4, 5};
    using rt::axis;
    const std::array<rt::projected_input, 2> inputs{{
        {{storage, 256, 1, 3, 5, 11, 2}, axis::row, axis::reduction},
        {{storage, 256, 2, 5, 4, 7, 1}, axis::reduction, axis::column}
    }};
    const matrix_view out{output, 256, 5, 3, 4, 11, 2};
    rt::dynamic_options options;
    options.mode = sch::policy::automatic;
    options.contract = sch::cell_contract::independent_dense_no_alias;
    options.reads_initial_output = true;
    int calls = 0;
    auto compute = [&](const rt::dynamic_result &plan, auto input, float *dst) {
        ++calls;
        check(plan.path == rt::dynamic_path::packed_scalar && input[0] != input[1], "unpacked shared reads");
        for (int i = 0; i < 3; ++i) for (int j = 0; j < 4; ++j) {
            const int q = i*4 + j;
            check(dst[q] == -1, "lost initial output");
            for (int l = 0; l < 5; ++l) {
                check(input[0][i*5+l] == 1+i*11+l*2 && input[1][l*4+j] == 2+l*7+j, "gather");
                dst[q] += input[0][i*5+l] * input[1][l*4+j];
            }
        }
        return calls == 1 ? -31 : 0;
    };
    auto unchanged = [] {
        return std::all_of(output, output + 256, [](float x) { return x == -1; });
    };

    // Fail the first input allocation, the second and then the output.
    for (int allocation = 0; allocation < 3; ++allocation) {
        fail_after = allocation;
        const auto error = rt::dispatch_2d(d, inputs, out, options, compute);
        fail_after = -1;
        check(error.status == -ENOMEM && !std::strcmp(error.reason, "packing-allocation") &&
              !calls && unchanged(), "packing failure wrote output or ran a callback");
    }
    auto fail = rt::dispatch_2d(d, inputs, out, options, compute);
    check(fail.status == -31 && calls == 1 && unchanged(), "scattered failed callback or retried");
    auto ok = rt::dispatch_2d(d, inputs, out, options, compute);
    check(!ok.status && calls == 2, "expected one successful callback");
    std::array<float, 256> expected;
    expected.fill(-1);
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 4; ++j) for (int l = 0; l < 5; ++l)
        expected[5+i*11+j*2] += (1+i*11+l*2) * (2+l*7+j);
    check(std::equal(expected.begin(), expected.end(), output), "scatter or untouched padding");
    auto alias = out;
    alias.base = storage;
    auto overlap = rt::dispatch_2d(d, inputs, alias, options, compute);
    check(overlap.status == -EINVAL && calls == 2, "accepted an output alias");

    const std::array<rt::projected_input, 1> dense{{
        {{storage, 256, 0, 8, 32, 32, 1}, axis::row, axis::column}
    }};
    const rt::linked_dynamic_options custom(rt::dynamic_variants::only({{3,2,false,true}}),options);
    fail_after = 0;
    const auto once = rt::preselect_dynamic({8,32,9},options);
    const auto linked_once = rt::preselect_linked_dynamic({8,32,9},custom);
    int selected = 0;
    auto count = [&](const auto &, auto, float *) { ++selected; return 0; };
    const matrix_view compact{output, 256, 0, 8, 32, 32, 1};
    const auto direct = rt::dispatch_2d({8,32,9}, dense, compact, options, count);
    const auto prepared = rt::dispatch_2d({8,32,9}, dense, compact, once, count);
    const auto linked = rt::dispatch_linked_2d({8,32,9},dense,compact,custom,count);
    const auto linked_prepared = rt::dispatch_linked_2d({8,32,9},dense,compact,linked_once,count);
    const bool no_allocations = fail_after == 0;
    fail_after = -1;
    check(no_allocations && !direct.status && !prepared.status && direct.path == prepared.path &&
          !linked.status && !linked_prepared.status && linked.path==linked_prepared.path &&
          selected == 4 && std::equal(expected.begin(), expected.end(), output),
          "cost-only selection allocated, wrote output or missed a callback");
    std::puts("PASS: direct and prepared dense dispatch require no ranking allocations");
    std::puts("PASS: shared reads, output aliases, gather, scatter, padding and allocation failures");
}

void choices() {
    int cases = 0;
    for (int m = 4; m <= 32; ++m) for (int n = 16; n <= 95; ++n)
    for (int k : {3, 7, 16, 32, 65}) {
        const auto rank = sch::rank_tiles(m, n, k, 8);
        check(!rank.candidates.empty() && rank.candidates.front().variant == "plain", "missing baseline");
        const auto *best = &rank.candidates.front();
        // With complete runtime blocks, a cheap strip-only static candidate
        // cannot disqualify a different, executable candidate.
        for (const auto &candidate : rank.candidates)
            if (candidate.rejected.empty() && candidate.score < best->score &&
                candidate.tile.rows > 0 && candidate.tile.rows <= m && candidate.tile.groups*8 <= n)
                best = &candidate;
        auto chosen = detail::complete_tile(m, n, k);
        check(chosen.rows == best->tile.rows && chosen.groups == best->tile.groups,
              "automatic request missed the cheapest complete tile");
        rt::dynamic_options options;
        options.mode = sch::policy::automatic;
        options.reads_initial_output = true;
        auto once = rt::preselect_dynamic({m,n,k}, options);
        check(once.tile.rows == chosen.rows && once.tile.groups == chosen.groups &&
              once.reads_initial_output && once.contract == options.contract &&
              once.mode == (chosen.rows ? sch::policy::explicit_tile : sch::policy::original),
              "preselection changed the contract");
        ++cases;
    }
    check(cases == 11600, "selection coverage");
    rt::dynamic_options pressure;
    pressure.mode = sch::policy::automatic;
    pressure.resources.cell_reads = 32;
    check(rt::preselect_dynamic({64,64,64}, pressure).mode == sch::policy::original,
          "ignored resource pressure");
    pressure.resources.lmul = 3;
    bool invalid = false;
    try { rt::preselect_dynamic({64,64,64}, pressure); }
    catch (const std::invalid_argument &) { invalid = true; }
    check(invalid, "invalid resources accepted");
    auto rejected = [](rt::dynamic_domain shape, sch::policy mode) {
        rt::dynamic_options opts;
        opts.mode = mode;
        try { rt::preselect_dynamic(shape, opts); }
        catch (const std::invalid_argument &) { return true; }
        return false;
    };
    check(rejected({INT32_MAX, 16, 1}, sch::policy::automatic) &&
          rejected({3, 9, -1}, sch::policy::automatic) &&
          rejected({3, 9, 1}, sch::policy::explicit_tile), "preselection should reject");
    std::printf("PASS: %d feasible dynamic tile decisions\n", cases);
}
}  // namespace

int main() {
    bounds();
    packing();
    choices();
}
