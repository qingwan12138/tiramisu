#include <iostream>
#include <regex>
#include <utility>
#include <vector>
#include "register_block.h"

using namespace tiramisu;

// NAME M N K MODE. The symbol never controls scheduling. The register-tile
// parameters are read from MODE, e.g. r4g2 for four rows and two vector groups.
int main(int argc, char **argv) try {
    const bool checked = argc >= 7 && std::string(argv[6]) == "--checked";
    if (!checked && argc != 6) return 2;
    const std::string name = argv[1], mode = argv[5];
    const bool search = mode == "search";
    if (search ? argc < 8 : argc > 7) return 2;
    if (!std::regex_match(name, std::regex("[A-Za-z][A-Za-z0-9_]*"))) return 2;
    auto dimension = [](const std::string &arg) {
        if (!std::regex_match(arg, std::regex("[1-9][0-9]{0,4}")) || std::stoi(arg) > 16384)
            throw std::invalid_argument("Expected positive static dimensions <= 16384");
        return std::stoi(arg);
    };
    const int m = dimension(argv[2]), n = dimension(argv[3]), depth = dimension(argv[4]);
    std::smatch parts;
    const bool blocked = std::regex_match(mode, parts, std::regex("r([1-9][0-9]?)g([1-9][0-9]?)"));
    if (!blocked && mode != "plain" && mode != "tiled" && mode != "unrolled" &&
        !(checked && (search || mode == "automatic" || mode == "scalar"))) return 2;
    std::vector<schedule::register_tile> candidates;
    if (search) {
        const std::regex pattern("r([1-9][0-9]?)g([1-9][0-9]?)(-loop-r)?(-loop-g)?");
        for (int i = 7; i < argc; ++i) {
            std::cmatch key;
            if (!std::regex_match(argv[i], key, pattern)) return 2;
            candidates.push_back({std::stoi(key[1].str()), std::stoi(key[2].str()),
                                  !key[3].matched, !key[4].matched});
        }
    }

    init(name);
    using T = Halide::Target;
    auto target = mode == "scalar" ? T(T::Linux, T::RISCV, 64) : spacemit_x100_target();
    if (checked) target.set_feature(T::StrictFloat);
    target.set_feature(Halide::Target::NoRuntime);
    var i("i", 0, m), j("j", 0, n), k("k", 0, depth);
    input a("a", {i, k}, p_float32), b("b", {k, j}, p_float32);
    computation zero("zero", {i, j}, 0.0f);
    buffer x("x", {m, depth}, p_float32, a_input);
    buffer y("y", {depth, n}, p_float32, a_input);
    buffer z("z", {m, n}, p_float32, a_output);
    a.store_in(&x);
    b.store_in(&y);
    zero.store_in(&z);

    schedule::stages keep;
    // Use a shifted reduction axis to exercise non-zero minima. Only the
    // logical coordinate is shifted. The storage and K order are unchanged.
    constexpr int origin = 3;
    auto update = [&](expr row, expr col, expr step) {
        return zero(row, col) + a(row, step - origin) * b(step - origin, col);
    };
    bool applied = false;
    if (checked && (blocked || search || mode == "automatic")) {
        schedule::plan_options opts;
        opts.mode = blocked ? schedule::policy::explicit_tile : schedule::policy::automatic;
        opts.candidates = std::move(candidates);
        if (blocked) opts.tile = {std::stoi(parts[1].str()), std::stoi(parts[2].str())};
        const auto contract = schedule::cell_contract::independent_dense_no_alias;
        const auto plan = schedule::analyze(zero, z, m, n, origin, depth, target, contract, update, opts);
        std::cout << "DECISION " << plan.variant << ' ' << plan.reason << ' ' << plan.version << ' '
                  << plan.lanes << ' ' << plan.tile.rows << ' ' << plan.tile.groups << '\n'
                  << "Assumptions " << plan.assumptions << '\n';
        for (const auto &e : plan.candidates) {
            std::cout << "Candidate " << e.variant << " score=" << e.score << " registers="
                      << e.registers << " bodies=" << e.code_size << " rejected=" << e.rejected << '\n';
        }
        if (plan.state == schedule::decision::invalid)
            throw std::invalid_argument(plan.reason);
        if (plan.state == schedule::decision::applied) {
            applied = schedule::apply(keep, "block", zero, z, m, n, origin, depth,
                                      target, contract, update, plan);
            if (!applied) throw std::logic_error("Stale plan");
        } else if (plan.reason != "short-columns" && plan.reason != "short-reduction" &&
                   plan.reason != "prefer-original") {
            throw std::logic_error("Unexpected fallback: " + plan.reason);
        }
    } else if (blocked) {
        schedule::register_tile tile{std::stoi(parts[1].str()), std::stoi(parts[2].str())};
        if (tile.rows * tile.groups > 24) return 2;
        if (schedule::register_block(keep, "test", zero, z, m, n, origin, depth, target,
                                     tile, schedule::cell_contract::unknown, update) || !keep.empty())
            throw std::logic_error("Unproven independence changed the schedule");
        applied = schedule::register_block(keep, "block", zero, z, m, n, origin, depth, target,
                                          tile, schedule::cell_contract::independent_dense_no_alias, update);
        if (!applied && depth >= 2 && n >= target.natural_vector_size<float>())
            throw std::logic_error("Expected register blocking");
    }
    if (!applied) {
        // The original i,k,j schedule and its two 4x4 variants. Tile only
        // complete i,k rectangles. A final K strip runs after the aligned
        // part and the final row strip spans the entire reduction.
        computation *prev = &zero;
        auto old = [&](int i0, int i1, int k0, int k1, bool tile) {
            if (i0 == i1 || k0 == k1) return;
            const std::string id = "update" + std::to_string(keep.size());
            var r(id + "row", i0, i1), c(id + "col", 0, n), t(id + "step", k0, k1);
            keep.emplace_back(new computation(id, {r, c, t}, zero(r, c) + a(r, t) * b(t, c)));
            auto &u = *keep.back();
            u.interchange(c, t);
            var ro(id + "ro"), ko(id + "ko"), ri(id + "ri"), ki(id + "ki");
            if (tile) u.tile(r, t, 4, 4, ro, ko, ri, ki);
            const bool vector = u.vectorize(c, target);
            if (vector && tile && mode == "unrolled") u.tag_unroll_level(ki);
            prev->then(u, computation::root);
            u.store_in(&z, {r, c});
            prev = &u.get_last_update();
        };
        if ((mode == "tiled" || mode == "unrolled") && m >= 8 && depth >= 8 &&
            n >= target.natural_vector_size<float>()) {
            const int mr = m - m % 4, kr = depth - depth % 4;
            old(0, mr, 0, kr, true);
            old(0, mr, kr, depth, false);
            old(mr, m, 0, depth, false);
        } else {
            old(0, m, 0, depth, false);
        }
    }
    std::cout << "symbol=" << name << " schedule=" << mode << " register_block=" << applied << '\n';
    tiramisu::codegen({&x, &y, &z}, name + ".o", target);
    global::get_implicit_function()->dump_halide_stmt();
    return 0;
} catch (const Halide::Error &error) {
    std::cerr << error.what() << '\n';
    return 1;
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
