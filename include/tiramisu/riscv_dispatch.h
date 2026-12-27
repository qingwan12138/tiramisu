#pragma once

#include "riscv_runtime.h"
#include "schedule/register_plan.h"
#include <algorithm>
#include <array>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

namespace tiramisu {
namespace runtime {

// Storage is an actual allocation of 'capacity' floats, starting at 'base'.
// All offsets and strides are element counts. The logical origin may lie
// inside it. The caller is responsible for lifetime and truthful capacity.
struct matrix_view {
    float *base;
    std::size_t capacity;
    int64_t offset;
    int64_t rows, cols, row_stride, col_stride;
};

enum class axis { row, column, reduction, unit };

struct projected_input {
    matrix_view view;
    axis first, second;
};

enum class dynamic_path { invalid, empty, scalar, packed_scalar, vector_tiles };

struct dynamic_domain {
    int64_t rows, cols, depth;
};

// Describes the RVV bodies in one application, never a cache of CPU state.
// The scalar body is mandatory and implicit. The caller owns the matching
// kernel table and supplies a callback that maps all four fields of a tile
// to its linked body. A catalog alone proves neither ISA nor independence.
class dynamic_variants {
    using tile = schedule::register_tile;
    using list = std::vector<tile>;
    inline static constexpr std::array<tile, 3> defaults{{{4,2}, {4,4}, {6,2}}};
    std::shared_ptr<const list> custom;

    static bool same(tile a, tile b) {
        return a.rows == b.rows && a.groups == b.groups &&
               a.unroll_rows == b.unroll_rows && a.unroll_groups == b.unroll_groups;
    }

public:
    // The old API and its candidate order remain the default. only({})
    // describes a scalar-only application. Allocate a custom list once,
    // before dispatch; prepared options retain an immutable, owning copy.
    dynamic_variants() = default;
    // Intentionally copy even from an rvalue. Moving the shared pointer
    // alone would give a moved-from scalar-only catalog the default tiles.
    dynamic_variants(const dynamic_variants &) noexcept = default;
    dynamic_variants &operator=(const dynamic_variants &) noexcept = default;
    static dynamic_variants only(const list &requested) {
        // A moved vector can retain aliases into its original allocation.
        // Keep accepted keys private so preparation cannot be invalidated.
        auto linked = requested;
        for (auto t : linked)
            if (!schedule::register_detail::valid_dynamic_tile(t))
                throw std::invalid_argument("Invalid dynamic tile");
        // Canonical ordering breaks ties independently of link order.
        std::sort(linked.begin(), linked.end(), [](tile a, tile b) {
            if (a.rows != b.rows) return a.rows < b.rows;
            if (a.groups != b.groups) return a.groups < b.groups;
            if (a.unroll_rows != b.unroll_rows) return a.unroll_rows;
            return a.unroll_groups > b.unroll_groups;
        });
        if (std::adjacent_find(linked.begin(), linked.end(), same) != linked.end())
            throw std::invalid_argument("Duplicate dynamic tile");
        dynamic_variants result;
        result.custom = std::make_shared<const list>(std::move(linked));
        return result;
    }
    std::size_t size() const { return custom ? custom->size() : defaults.size(); }
    tile at(std::size_t i) const { return custom ? custom->at(i) : defaults.at(i); }
    bool contains(tile candidate) const {
        for (std::size_t i = 0; i < size(); ++i)
            if (same(at(i), candidate)) return true;
        return false;
    }
};

struct dynamic_options {
    schedule::policy mode = schedule::policy::original;
    schedule::register_tile tile{4, 2};
    schedule::cell_contract contract = schedule::cell_contract::unknown;
    bool reads_initial_output = false;
    // Number of distinct input streams and target budgets. This is a
    // cost hint, independent of the safety contract and view checks.
    schedule::tile_resources resources;
};

// Keep the original five-field aggregate, including its constexpr and
// trivial-copy properties, independent of the owning catalog. A linked
// request cannot be sliced or implicitly sent through the legacy API.
struct linked_dynamic_options {
    schedule::policy mode;
    schedule::register_tile tile;
    schedule::cell_contract contract;
    bool reads_initial_output;
    schedule::tile_resources resources;
    const dynamic_variants linked;

    explicit linked_dynamic_options(const dynamic_variants &catalog, const dynamic_options &base = {})
        : mode(base.mode), tile(base.tile), contract(base.contract),
          reads_initial_output(base.reads_initial_output), resources(base.resources), linked(catalog) {}
};

struct dynamic_result {
    dynamic_path path = dynamic_path::invalid;
    const char *reason = "invalid-domain";
    int status = -EINVAL;
    schedule::register_tile tile{0, 0};
    int row_blocks = 0, col_blocks = 0;
    unsigned vlen_bits = 0;
};

namespace dispatch_detail {

struct span {
    uintptr_t begin = 0, end = 0;
    bool dense = true;
    bool aligned = true;
};

inline int64_t dimension(dynamic_domain d, axis a) {
    switch (a) {
    case axis::row: return d.rows;
    case axis::column: return d.cols;
    case axis::reduction: return d.depth;
    case axis::unit: return 1;
    }
    return -1;
}

// The generated buffers use 32-bit signed byte addressing. Check products
// by division before narrowing; no pointer arithmetic on invalid metadata.
inline bool valid_shape(int64_t a, int64_t b) {
    return a >= 0 && b >= 0 && a <= INT32_MAX && b <= INT32_MAX &&
           (!b || a <= INT32_MAX / int(sizeof(float)) / b);
}

inline bool bounded(matrix_view v, span &out) {
    if (!valid_shape(v.rows, v.cols) || v.offset < 0 ||
        uint64_t(v.offset) > v.capacity) return false;
    if (!v.rows || !v.cols) return true;
    if (!v.base || v.row_stride <= 0 || v.col_stride <= 0) return false;
    // A rectangular lattice collides iff the shortest non-zero solution
    // to dr * row_stride == dc * col_stride fits in both axes.
    const int64_t g = std::gcd(v.row_stride, v.col_stride);
    if (v.rows > v.col_stride / g && v.cols > v.row_stride / g) return false;
    const auto addr = reinterpret_cast<uintptr_t>(v.base);
    if (addr % alignof(float) || v.capacity > (UINTPTR_MAX - addr) / sizeof(float) ||
        v.capacity > std::size_t(PTRDIFF_MAX) / sizeof(float)) return false;
    uint64_t remaining = v.capacity - uint64_t(v.offset);
    if (!remaining) return false;
    --remaining;
    if (uint64_t(v.rows - 1) > remaining / uint64_t(v.row_stride)) return false;
    remaining -= uint64_t(v.rows - 1) * uint64_t(v.row_stride);
    if (uint64_t(v.cols - 1) > remaining / uint64_t(v.col_stride)) return false;
    remaining -= uint64_t(v.cols - 1) * uint64_t(v.col_stride);
    out.begin = addr + std::size_t(v.offset) * sizeof(float);
    out.end = addr + (v.capacity - remaining) * sizeof(float);
    out.dense = v.row_stride == v.cols && v.col_stride == 1;
    out.aligned = out.begin % 32 == 0;
    return true;
}

inline bool overlaps(span a, span b) {
    return a.begin < b.end && b.begin < a.end;
}

inline std::size_t elements(matrix_view v) {
    return std::size_t(v.rows) * std::size_t(v.cols);
}

inline void copy(matrix_view v, float *compact, bool gather) {
    for (int64_t i = 0; i < v.rows; ++i) {
        for (int64_t j = 0; j < v.cols; ++j) {
            auto &entry = v.base[v.offset + i * v.row_stride + j * v.col_stride];
            if (gather) *compact = entry;
            else entry = *compact;
            ++compact;
        }
    }
}

inline bool prebuilt(schedule::register_tile t) {
    return dynamic_variants{}.contains(t);
}

// A symbolic kernel always contains one interior body and two bounded
// strip loops, even when the current shape has no residual elements.
inline bool within_budget(schedule::register_tile t, const schedule::tile_resources &r) {
    const int bodies = (t.unroll_rows ? t.rows : 1) * (t.unroll_groups ? t.groups : 1);
    return bodies + 2 <= r.code_budget &&
           schedule::register_detail::register_use(t, r) <= r.registers;
}

// Static plans also handle shapes consisting entirely of strips. This
// symbolic builder needs at least one complete tile in both dimensions.
template<bool Linked>
inline schedule::register_tile choose_tile(int m, int n, int k,
                                           const schedule::tile_resources &resources,
                                           const dynamic_variants &linked) {
    using namespace schedule::register_detail;
    schedule::register_tile tile{0, 0};
    if (!valid_resources(resources) || !fits_buffer(m,n) || k < 2 ||
        m < 2 || n < 16 || !linked.size()) return tile;
    int64_t best = plain_score(m,n,8,resources);
    // The original automatic API uses static code-size estimates. The
    // linked API charges the two emitted strip loops via within_budget.
    auto model = resources;
    if (Linked) model.code_budget = std::numeric_limits<int>::max();
    for (std::size_t i = 0; i < linked.size(); ++i) {
        const auto t = linked.at(i);
        if (m < t.rows || n < 8*t.groups || (Linked && !within_budget(t, resources))) continue;
        const auto e = score_tile(m,n,k,8,t,model);
        if (!e.rejected && e.score < best) {
            best = e.score;
            tile = t;
        }
    }
    return tile;
}

inline schedule::register_tile complete_tile(int m, int n, int k,
                                             const schedule::tile_resources &resources = {}) {
    return choose_tile<false>(m,n,k,resources,{});
}

template<bool Linked, class Options>
inline void prepare(dynamic_domain d, Options &options, const dynamic_variants &linked) {
    if (!dispatch_detail::valid_shape(d.rows, d.cols) || d.depth < 0 || d.depth > INT32_MAX ||
        options.mode != schedule::policy::automatic ||
        !schedule::register_detail::valid_resources(options.resources))
        throw std::invalid_argument("Expected bounded dimensions and automatic policy");
    options.tile = choose_tile<Linked>(int(d.rows),int(d.cols),int(d.depth),options.resources,linked);
    options.mode = options.tile.rows ? schedule::policy::explicit_tile : schedule::policy::original;
}

template<bool Linked, std::size_t N, class Options, class Call>
dynamic_result invoke_2d(dynamic_domain domain, const std::array<projected_input, N> &inputs,
                         matrix_view output, const Options &options, const dynamic_variants &linked,
                         Call &call) {
    using schedule::policy;
    dynamic_result result;
    if (domain.depth < 0 || domain.depth > INT32_MAX ||
        output.rows != domain.rows || output.cols != domain.cols ||
        !valid_shape(domain.rows, domain.cols)) return result;
    if ((options.mode != policy::original && options.mode != policy::automatic &&
         options.mode != policy::explicit_tile) ||
        (options.mode == policy::explicit_tile && !schedule::register_detail::valid_dynamic_tile(options.tile)) ||
        ((options.mode == policy::automatic || (Linked && options.mode == policy::explicit_tile)) &&
         !schedule::register_detail::valid_resources(options.resources))) {
        result.reason = "invalid-policy-or-tile";
        return result;
    }
    if (options.mode == policy::explicit_tile && !linked.contains(options.tile)) {
        result.reason = Linked ? "tile-not-linked" : "invalid-policy-or-tile";
        return result;
    }
    for (const auto &op : inputs) {
        if (op.view.rows != dimension(domain, op.first) ||
            op.view.cols != dimension(domain, op.second) ||
            !valid_shape(op.view.rows, op.view.cols)) {
            result.reason = "input-shape";
            return result;
        }
    }
    if (!domain.rows || !domain.cols) return {dynamic_path::empty, "empty-output", 0};

    span dst;
    if (!bounded(output, dst)) {
        result.reason = "output-bounds-or-stride";
        return result;
    }
    std::array<span, N> sources{};
    bool pack = !dst.dense;
    bool aligned = dst.aligned;
    for (std::size_t i = 0; i < N; ++i) {
        auto &s = sources[i];
        if (!bounded(inputs[i].view, s)) {
            result.reason = "input-bounds-or-stride";
            return result;
        }
        if (overlaps(dst, s)) {
            result.reason = "possible-output-alias";
            return result;
        }
        pack |= !s.dense;
        aligned &= s.aligned;
        // AOT arguments may be marked noalias. Copy overlapping read spans
        // even when the logical elements themselves do not overlap.
        for (std::size_t j = 0; j < i; ++j) pack |= overlaps(s, sources[j]);
    }

    result = {dynamic_path::scalar, "original-policy", 0};
    if (pack) {
        result = {dynamic_path::packed_scalar, "pack-strides-or-shared-reads", 0};
    } else if (options.mode != policy::original) {
        if (options.contract != schedule::cell_contract::independent_dense_no_alias) {
            result.reason = "unproven-independent-cells";
        } else if (domain.depth < 2) {
            result.reason = "short-reduction";
        } else if (!aligned) {
            result.reason = "unaligned-origin";
        } else if (!linked.size()) {
            result.reason = "no-linked-tiles";
        } else {
            auto tile = options.tile;
            if (options.mode == policy::automatic)
                tile = choose_tile<Linked>(int(domain.rows), int(domain.cols), int(domain.depth),
                                           options.resources, linked);
            if (!tile.rows || domain.rows < tile.rows || domain.cols < tile.groups * 8) {
                result.reason = "no-complete-tile";
            } else if (Linked && !within_budget(tile, options.resources)) {
                result.reason = "tile-resource-limit";
            } else if ((result.vlen_bits = rvv_bits()) < 256) {
                result.reason = "thread-vector-unavailable";
            } else {
                result.path = dynamic_path::vector_tiles;
                result.reason = "complete-tiles-and-bounded-tails";
                result.tile = tile;
                result.row_blocks = int(domain.rows) / tile.rows;
                result.col_blocks = int(domain.cols) / (tile.groups * 8);
            }
        }
    }

    std::array<const float *, N> data{};
    std::array<float, N> empty{};
    std::array<std::vector<float>, N> buffers;
    std::vector<float> out;
    float *dest = output.base + output.offset;
    try {
        for (std::size_t i = 0; i < N; ++i) {
            const auto v = inputs[i].view;
            if (!elements(v)) data[i] = &empty[i];
            else if (pack) {
                buffers[i].resize(elements(v));
                copy(v, buffers[i].data(), true);
                data[i] = buffers[i].data();
            } else data[i] = v.base + v.offset;
        }
        if (pack) {
            out.resize(elements(output));
            dest = out.data();
            if (options.reads_initial_output) copy(output, dest, true);
        }
    } catch (const std::bad_alloc &) {
        return {dynamic_path::invalid, "packing-allocation", -ENOMEM};
    }
    const dynamic_result &selected = result;
    result.status = call(selected, data, dest);
    if (result.status) result.reason = "implementation-failed";
    else if (pack) copy(output, dest, false);
    return result;
}

}  // namespace dispatch_detail

// Hoist only the cost calculation. Prepare again when the domain, policy
// or available variants change. No pointer, CPU state or permission is cached.
inline dynamic_options preselect_dynamic(dynamic_domain d, dynamic_options options) {
    dispatch_detail::prepare<false>(d,options,{});
    return options;
}

inline linked_dynamic_options preselect_linked_dynamic(dynamic_domain d,
                                                      const linked_dynamic_options &options) {
    auto prepared = options;
    dispatch_detail::prepare<true>(d,prepared,prepared.linked);
    return prepared;
}

// Call a dense implementation once. No probe on an original-policy path.
// A dynamic tile implementation must cover both tails and all K, just as the
// scalar callback does. Only vector_tiles may call an RVV object. The callback
// takes (const dynamic_result &, array<const float *, N>, float *). It returns
// an int status. An error after starting it is never retried in place.
// The caller must match the operand projections, initial-value contract,
// AOT variants and loop semantics. Pin to compatible CPUs before dispatch.
template<std::size_t N, class Call>
dynamic_result dispatch_2d(dynamic_domain domain, const std::array<projected_input, N> &inputs,
                           matrix_view output, dynamic_options options, Call call) {
    return dispatch_detail::invoke_2d<false>(domain,inputs,output,options,{},call);
}

// Take the immutable snapshot by reference. No registry or callback copies
// are needed on repeated calls with linked or preselected options.
template<std::size_t N, class Call>
dynamic_result dispatch_linked_2d(dynamic_domain domain, const std::array<projected_input, N> &inputs,
                                  matrix_view output, const linked_dynamic_options &options, Call &&call) {
    return dispatch_detail::invoke_2d<true>(domain,inputs,output,options,options.linked,call);
}

}  // namespace runtime
}  // namespace tiramisu
