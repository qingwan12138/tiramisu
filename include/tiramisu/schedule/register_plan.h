#pragma once

// This part has no Halide or Tiramisu dependency. A dispatcher may rank
// prebuilt kernels after checking their ABI, bounds and runtime contracts.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace tiramisu {
namespace schedule {

struct register_tile {
    int rows;
    int groups;
    bool unroll_rows = true;
    bool unroll_groups = true;
};

enum class cell_contract { unknown, independent_dense_no_alias };
enum class policy { original, explicit_tile, automatic };
enum class decision { applied, unchanged, invalid };

// One logical read per stream, classified by variation across a tile.
// Defaults model a row broadcast and a vector shared across rows.
struct tile_resources {
    int row_reads = 1;
    int column_reads = 1;
    int cell_reads = 0;
    int lmul = 1;
    int registers = 32;
    int code_budget = 64;  // Sum of unrolled group bodies over all regions.
};

// Caller-supplied build and deployment identity for offline measurements.
// Include toolchain flags in compiler and a hardware revision in device.
struct cache_identity {
    std::string compiler, tiramisu, halide, llvm, isl, device, semantics, layout;
    int threads = 0;
};

struct plan_options {
    policy mode = policy::original;
    register_tile tile{0, 0};
    bool required = false;
    int row_min = 0;
    int col_min = 0;
    tile_resources resources;
    cache_identity identity;
    std::string cached_record;
};

struct tile_estimate {
    std::string variant;
    register_tile tile;
    int registers = 0;
    int code_size = 0;
    int64_t score = 0;  // Relative static work, never measured cycles.
    std::string rejected;
};

struct plan_result {
    decision state = decision::unchanged;
    register_tile tile{0, 0};
    int lanes = 0;
    std::string variant = "plain";
    std::string reason;
    std::string assumptions;
    std::string version = "ordered-f32-v1";
    std::vector<tile_estimate> candidates;
    std::string cache_key;
    bool cache_hit = false;
};

namespace register_detail {

inline bool valid_tile(register_tile t) {
    return t.rows > 0 && t.rows <= 24 && t.groups > 0 && t.groups <= 24 / t.rows;
}

inline std::string variant_name(register_tile t) {
    return "r" + std::to_string(t.rows) + "g" + std::to_string(t.groups);
}

inline bool valid_resources(const tile_resources &r) {
    return (r.lmul == 1 || r.lmul == 2 || r.lmul == 4 || r.lmul == 8) &&
           r.registers > 0 && r.registers <= 32 && r.code_budget > 0 &&
           r.row_reads >= 0 && r.row_reads <= 32 &&
           r.column_reads >= 0 && r.column_reads <= 32 &&
           r.cell_reads >= 0 && r.cell_reads <= 32;
}

// Bound byte offsets as well as element counts for the ordinary Halide ABI.
inline bool fits_buffer(int rows, int cols) {
    return rows > 0 && cols > 0 && int64_t(rows) * cols <= INT32_MAX / 4;
}

struct rectangle {
    int i, blocks_i, height, j, blocks_j, groups, width;
    int64_t bottom() const { return i + int64_t(blocks_i) * height; }
    int64_t right() const { return j + int64_t(blocks_j) * groups * width; }
};

// Exact mixed-radix decomposition. K is deliberately absent from the
// partition. Every rectangle executes the entire K range in increasing order.
inline std::vector<rectangle> partition(int rows, int cols, int lanes, register_tile t) {
    std::vector<rectangle> result;
    if (!valid_tile(t) || !fits_buffer(rows, cols) || lanes < 2 || lanes > 256 ||
        (lanes & (lanes - 1)) != 0) return result;
    const int width = t.groups * lanes;
    auto strip = [&](int i, int blocks, int h) {
        if (!blocks || !h) return;
        if (cols >= width)
            result.push_back({i, blocks, h, 0, cols / width, t.groups, lanes});
        const int extra = (cols % width) / lanes;
        if (extra)
            result.push_back({i, blocks, h, cols - cols % width, 1, extra, lanes});
        int left = cols % lanes;
        if (lanes >= 4 && left >= lanes / 2) {
            result.push_back({i, blocks, h, cols - left, 1, 1, lanes / 2});
            left -= lanes / 2;
        }
        if (left) result.push_back({i, blocks, h, cols - left, 1, 1, left});
    };
    strip(0, rows / t.rows, t.rows);
    strip(rows - rows % t.rows, 1, rows % t.rows);

    // Disjoint subsets of a finite box whose areas sum to the box area.
    int64_t area = 0;
    for (const auto &r : result) {
        if (r.i < 0 || r.j < 0 || r.bottom() > rows || r.right() > cols ||
            r.bottom() <= r.i || r.right() <= r.j) return {};
        for (const auto &s : result) {
            if (&r == &s) break;
            if (r.i < s.bottom() && s.i < r.bottom() &&
                r.j < s.right() && s.j < r.right()) return {};
        }
        area += (r.bottom() - r.i) * (r.right() - r.j);
    }
    return area == int64_t(rows) * cols ? result : std::vector<rectangle>{};
}

inline tile_estimate estimate(int rows, int cols, int depth, int lanes,
                              register_tile t, const tile_resources &r) {
    tile_estimate e{variant_name(t), t, 0, 0, 0, ""};
    const int h = t.unroll_rows ? t.rows : 1;
    const int g = t.unroll_groups ? t.groups : 1;
    // Live accumulators, shared input vectors, broadcasts, one mask and two
    // temporaries. Cell-specific loads can be consumed a group at a time.
    e.registers = r.lmul * (h * g + r.column_reads * g +
                            r.row_reads + r.cell_reads + 2) + 1;
    if (e.registers > r.registers) e.rejected = "register-pressure";
    const auto regions = partition(rows, cols, lanes, t);
    if (regions.empty()) e.rejected = "invalid-partition";
    for (const auto &p : regions) {
        const int body = (t.unroll_rows ? p.height : 1) *
                         (t.unroll_groups ? p.groups : 1);
        e.code_size += body;
        const bool vector = p.width == lanes || 2 * p.width == lanes;
        const int groups = p.groups * (vector ? 1 : p.width);
        const int accumulators = p.height * groups;
        const int loads = r.row_reads * p.height + r.column_reads * groups +
                          r.cell_reads * accumulators;
        const int64_t tiles = int64_t(p.blocks_i) * p.blocks_j;
        // Integer weights keep tie breaking independent of floating point
        // modes. Amortize setup/writeback over K, charge for fragmented tails
        // and for input slabs exceeding a conservative 32 KiB budget.
        const int64_t slab = int64_t(depth) * (r.row_reads * p.height +
                              (r.column_reads + r.cell_reads * p.height) *
                              p.groups * p.width);
        const int setup = (32 * accumulators + 80) / depth;
        const int spill_risk = std::max(0, e.registers - 22);
        const int footprint = slab > 8192 ? 2 : 0;
        const int tail = p.width == lanes ? 0 : 4;
        e.score += tiles * (12 + 8 * loads + setup +
                            (12 + spill_risk + footprint + tail) * accumulators);
        e.score += 16 * body;
    }
    if (e.code_size > r.code_budget) e.rejected = "code-size";
    return e;
}

inline void select(plan_result &p, const tile_estimate &e, const std::string &why) {
    p.state = e.variant == "plain" ? decision::unchanged : decision::applied;
    p.tile = e.tile;
    p.variant = e.variant;
    p.reason = why;
}

}  // namespace register_detail

// Ranking alone cannot establish legality. This is an explicit request for
// a cost suggestion among the original schedule and three initial tiles.
inline plan_result rank_tiles(int rows, int cols, int depth, int lanes,
                              const tile_resources &r = {}) {
    using namespace register_detail;
    plan_result p;
    p.lanes = lanes;
    p.assumptions = "cost-only; caller checks legality, layout and target";
    if (rows < 0 || cols < 0 || depth < 0 || lanes < 2 || lanes > 256 ||
        (lanes & (lanes - 1)) || !valid_resources(r) ||
        (rows && cols && !fits_buffer(rows, cols))) {
        p.state = decision::invalid;
        p.reason = "invalid-shape-width-or-resources";
        return p;
    }
    if (!rows || !cols || depth < 2 || cols < lanes) {
        p.reason = !rows || !cols ? "empty-output" :
                   depth < 2 ? "short-reduction" : "short-columns";
        return p;
    }
    // One column vector per group, scalar residue, and a row broadcast.
    // Keeping C in memory in the original loop incurs two transfers per K.
    const int64_t units = int64_t(rows) * (cols / lanes + cols % lanes);
    const int reads = r.column_reads + r.cell_reads;
    const int64_t plain = units * (28 + 8 * reads) + int64_t(rows) * (8 * r.row_reads + 4);
    p.candidates.push_back({"plain", {0, 0}, 0, 1, plain, ""});
    std::size_t best = 0;
    for (auto tile : {register_tile{4, 2}, register_tile{4, 4}, register_tile{6, 2}}) {
        p.candidates.push_back(estimate(rows, cols, depth, lanes, tile, r));
        const auto &e = p.candidates.back();
        if (e.rejected.empty() && e.score < p.candidates[best].score)
            best = p.candidates.size() - 1;
    }
    select(p, p.candidates[best], best ? "minimum-estimated-work" : "prefer-original");
    return p;
}

// Persist a single complete record in a caller-chosen file. A cache hit must
// match a freshly generated canonical record byte for byte, including the
// repeated choice. Truncation, trailing data and malformed fields are misses.
// Only write trusted offline choices. This format does not authenticate files.
inline std::string cache_record(const plan_result &p, const std::string &choice) {
    if (p.cache_key.empty() || p.state == decision::invalid) return {};
    for (const auto &candidate : p.candidates) {
        if (choice == candidate.variant && candidate.rejected.empty())
            return p.version + "\n" + choice + "\n" + p.cache_key + "\n" + choice + "\n";
    }
    return {};
}

}  // namespace schedule
}  // namespace tiramisu
