// Compile from outside the source tree using only the public installation.
#include <fstream>
#include <iostream>
#include <iterator>
#include <tiramisu/schedule/register_block.h>
#include "shape.h"

using namespace tiramisu;
namespace sch = tiramisu::schedule;

namespace {
void check(bool ok, const std::string &why) {
    if (!ok) throw std::runtime_error(why);
}
constexpr auto contract = sch::cell_contract::independent_dense_no_alias;
}

int main(int argc, char **argv) try {
    if (argc != 2) return 2;
    const std::string mode = argv[1];
    init("checked_reduction");
    auto *f = global::get_implicit_function();
    auto target = spacemit_x100_target();
    target.set_feature(Halide::Target::NoRuntime);
    const auto relaxed = target;
    target.set_feature(Halide::Target::StrictFloat);

    var i("i", row_origin, row_origin + rows), j("j", col_origin, col_origin + cols);
    var r("r", 0, rows), c("c", 0, cols), k("k", 0, depth);
    input a("a", {r, k}, p_float32), b("b", {k, c}, p_float32);
    input prior("prior", {i, j}, p_float32);
    computation seed("seed", {i, j}, prior(i, j) * 0.5f);
    buffer x("x", {rows, depth}, p_float32, a_input);
    buffer y("y", {depth, cols}, p_float32, a_input);
    buffer z("z", {rows, cols}, p_float32, a_output);
    a.store_in(&x);
    b.store_in(&y);
    prior.store_in(&z, {i - row_origin, j - col_origin});
    seed.store_in(&z, {i - row_origin, j - col_origin});
    auto update = [&](expr row, expr col, expr step) {
        return seed(row, col) + a(row - row_origin, step - step_origin) *
               b(step - step_origin, col - col_origin) * 1.5f;
    };

    sch::stages keep;
    sch::plan_options options;
    options.mode = sch::policy::automatic;
    options.row_min = row_origin;
    options.col_min = col_origin;
    // Deliberate fixture identities. No hardware measurement is implied.
    options.identity = {"compiler-A", "compiler-revision-A", "halide-A", "llvm-A",
                        "isl-A", "device-A", "scaled-product", "dense", 1};
    auto analyze = [&](const sch::plan_options &o) {
        return sch::analyze(seed, z, rows, cols, step_origin, depth, target, contract, update, o);
    };
    auto apply = [&](const sch::register_plan &p, const std::string &prefix) {
        return sch::apply(keep, prefix, seed, z, rows, cols, step_origin, depth, target,
                          contract, update, p);
    };
    auto unchanged = [&](const sch::register_plan &p, const char *why) {
        check(p.state == sch::decision::unchanged && p.reason == why && keep.empty(),
              std::string("Expected ") + why + ", got " + p.reason);
    };

    if (mode == "predicate") seed.add_predicate(i < expr(row_origin + rows - 1));
    else if (mode == "multiple")
        seed.add_definitions("{seed[ii,jj]: 20<=ii<22 and 5<=jj<44}", expr(0.0f), true, p_float32, f);
    else if (mode == "tagged") seed.tag_unroll_level(0);
    else if (mode == "overlap") seed.store_in(&z, {i - row_origin, expr(0)});
    else if (mode == "reordered") seed.interchange(i, j);
    else if (mode == "seed-let") seed.mark_as_let_statement();
    else if (mode == "seed-library") seed.mark_as_library_call();
    else if (mode == "seed-drop") seed.drop_rank_iter(i);
    else if (mode == "input-let") a.mark_as_let_statement();
    else if (mode == "input-library") a.mark_as_library_call();
    else if (mode == "input-drop") a.drop_rank_iter(r);
    else if (mode == "manual") global::set_auto_data_mapping(false);
    else if (mode == "edge") seed.after(a, computation::root);
    else if (mode == "cycle") {
        seed.after(seed, computation::root);
        return 2;
    }

    auto *before = isl_map_copy(seed.get_schedule());
    auto original = [&] {
        check(keep.empty() && f->get_computation_by_name("candidate0").empty() &&
              isl_map_is_equal(before, seed.get_schedule()) == isl_bool_true, "graph changed");
    };
    if (mode == "predicate") unchanged(analyze(options), "predicated-seed");
    else if (mode == "multiple") unchanged(analyze(options), "multiple-definitions");
    else if (mode == "tagged") unchanged(analyze(options), "existing-schedule-tag");
    else if (mode == "overlap") unchanged(analyze(options), "non-dense-output-domain-or-map");
    else if (mode == "reordered") unchanged(analyze(options), "transformed-seed");
    else if (mode == "seed-let" || mode == "seed-library" || mode == "seed-drop")
        unchanged(analyze(options), "special-seed");
    else if (mode == "input-let" || mode == "input-library" || mode == "input-drop")
        unchanged(analyze(options), "special-load");
    else if (mode == "manual") unchanged(analyze(options), "manual-data-mapping");
    else if (mode == "edge") unchanged(analyze(options), "nontrivial-ordering");
    else if (mode == "constant") {
        // Declared after the iteration domains, so the ISL seed stays static.
        constant fixed("tiramisuStep", expr(step_origin));
        auto fixed_column = [&](expr u, expr v, expr t) {
            return seed(u, v) + a(u - row_origin, static_cast<expr>(fixed) - step_origin) *
                   b(t - step_origin, v - col_origin);
        };
        unchanged(sch::analyze(seed, z, rows, cols, step_origin, depth, target, contract,
                               fixed_column, options), "symbolic-context");
    } else if (mode == "occupied") {
        const auto checked = analyze(options);
        var occupied(p_float32, "candidate0r");
        check(checked.state == sch::decision::applied && !apply(checked, "candidate"),
              "predeclared iterator");
        check(!sch::register_block(keep, "candidate", seed, z, rows, cols, step_origin,
                                   depth, target, {4, 2}, contract, update), "legacy iterator collision");
    } else if (mode == "check" || mode == "emit" || mode == "search") {
        const auto checked = analyze(options);
        check(checked.state == sch::decision::applied, "Expected a tile, got " + checked.reason);
        check(checked.lanes == 8 && !checked.cache_hit && !checked.cache_key.empty(),
              "Wrong width or cache state");
        original();
        const std::string choice = "r6g2";
        check(checked.variant != choice, "offline fixture must override the cost minimum");
        const auto record = sch::cache_record(checked, choice);
        check(!record.empty() && sch::cache_record(checked, "r99g1").empty(), "cache candidates");
        auto search = options;
        search.candidates = {{4,2}, {3,2}, {3,2,false,true}};
        search.cached_record = record;
        const auto ranked = analyze(search);
        check(ranked.version == "ordered-f32-v2" && !ranked.cache_hit &&
              ranked.candidates.size() == 4 && ranked.cache_key != checked.cache_key,
              "static search did not isolate its candidates");
        search.cached_record = sch::cache_record(ranked, "r3g2-loop-r");
        const auto loop = analyze(search);
        check(loop.cache_hit && loop.state == sch::decision::applied &&
              loop.tile.rows == 3 && !loop.tile.unroll_rows && loop.tile.unroll_groups,
              "loop policy lost on cache lookup");
        std::swap(search.candidates[0], search.candidates[1]);
        check(!analyze(search).cache_hit, "candidate reordering must invalidate the cache");
        auto changed = loop;
        changed.options.candidates = search.candidates;
        check(!apply(changed, "candidate"), "stale candidate order accepted");
        search.candidates.pop_back();
        check(!analyze(search).cache_hit, "removed variant hit the cache");
        search.candidates.push_back(search.candidates[0]);
        check(analyze(search).state == sch::decision::invalid, "duplicate variant accepted");
        int invoked = 0;
        auto observe = [&](expr u, expr v, expr t) { ++invoked; return update(u, v, t); };
        auto invalid_before_fallback = [&](const char *reason) {
            auto reject = [&](int m, int n, int k, const Halide::Target &for_target,
                              sch::cell_contract layout) {
                auto plan = sch::analyze(seed, z, m, n, step_origin, k,
                                         for_target, layout, observe, search);
                check(plan.state == sch::decision::invalid && plan.reason == reason && !invoked &&
                      plan.candidates.empty(), "invalid search masked by " + plan.reason);
            };
            reject(rows, 7, depth, target, contract);
            reject(rows, cols, 1, target, contract);
            reject(0, cols, depth, target, contract);
            reject(rows, cols, depth, relaxed, contract);
            reject(rows, cols, depth, target, sch::cell_contract::unknown);
            reject(rows, cols, depth, target, contract);
            original();
        };
        invalid_before_fallback("duplicate-tile");
        search.candidates = {{0,1}};
        invalid_before_fallback("invalid-tile");
        search.mode = sch::policy::explicit_tile;
        check(analyze(search).state == sch::decision::invalid, "ambiguous modes accepted");
        original();
        if (mode == "search") {
            check(apply(loop, "candidate") && !keep.empty(), "apply searched plan");
            isl_map_free(before);
            tiramisu::codegen({&x, &y, &z}, "checked_reduction.o", target);
            std::cout << "PASS: installed generator " << loop.version << " " << loop.variant << '\n';
            return 0;
        }
        if (mode == "emit") {
            std::ifstream file("offline.record", std::ios::binary);
            options.cached_record.assign(std::istreambuf_iterator<char>(file), {});
            const auto cached = analyze(options);
            check(cached.cache_hit && cached.variant == choice, "offline cache round trip");
            check(apply(cached, "candidate") && !keep.empty(), "apply failed");
            isl_map_free(before);
            tiramisu::codegen({&x, &y, &z}, "checked_reduction.o", target);
            std::cout << "PASS: installed generator " << cached.version << " " << cached.variant
                      << " " << cached.assumptions << '\n';
            return 0;
        }

        unchanged(analyze({}), "original-policy");
        unchanged(sch::analyze(seed, z, rows, cols, step_origin, depth, relaxed, contract,
                               update, options), "requires-strict-float");
        unchanged(sch::analyze(seed, z, rows, cols, step_origin, depth, target,
                               sch::cell_contract::unknown, update, options), "unknown-layout-or-alias");
        const Halide::Target scalar(Halide::Target::Linux, Halide::Target::RISCV, 64);
        unchanged(sch::analyze(seed, z, rows, cols, step_origin, depth, scalar,
                               contract, update, options), "requires-rv64-linux-rvv");
        auto bad = options;
        bad.mode = sch::policy::explicit_tile;
        bad.tile = {INT32_MAX, 2};
        check(analyze(bad).state == sch::decision::invalid, "invalid tile");
        bad.tile = {4, 2};
        bad.resources.registers = 4;
        unchanged(analyze(bad), "register-pressure");
        bad.required = true;
        check(analyze(bad).state == sch::decision::invalid, "required plan");
        bad = options;
        bad.row_min = INT32_MAX;
        check(analyze(bad).state == sch::decision::invalid, "overflowing origin");
        check(sch::analyze(seed, z, rows, cols, INT32_MAX, depth, target,
                           contract, update, options).state == sch::decision::invalid, "K overflow");
        auto reject = [&](auto value, const char *why) {
            unchanged(sch::analyze(seed, z, rows, cols, step_origin, depth, target,
                                   contract, value, options), why);
            original();
        };
        reject([&](expr u, expr v, expr) { return seed(u, v - 1); }, "cross-cell-dependence");
        reject([&](expr u, expr v, expr) { return prior(u - 1, v); }, "cross-cell-dependence");
        reject([&](expr u, expr v, expr t) { return seed(u, v) + a(u, t); }, "out-of-bounds-read");
        reject([&](expr u, expr v, expr t) { return seed(u, v) + a(u + INT32_MAX, t); },
               "index-overflow");
        reject([&](expr u, expr v, expr t) { return seed(u, v) + a(u * t, t); }, "non-affine-index");
        reject([&](expr u, expr v, expr t) {
            return seed(u, v) + a((u - row_origin) * (expr(2) - expr(1)), t - step_origin);
        }, "non-affine-index");
        var fixed_step("tiramisuStep"), fixed_row("tiramisuRow"), same_name("@tiramisu.index");
        reject([&](expr u, expr v, expr) {
            return seed(u, v) + a(u - row_origin, fixed_step - step_origin);
        }, "symbolic-index");
        reject([&](expr, expr v, expr) { return prior(fixed_row, v); }, "cross-cell-dependence");
        reject([&](expr, expr v, expr) { return prior(same_name, v); }, "cross-cell-dependence");
        reject([&](expr, expr v, expr) {
            return prior(expr(o_call, "@tiramisu.index", {expr(0), expr(uint64_t(0))}, p_int32), v);
        }, "cross-cell-dependence");
        reject([&](expr u, expr v, expr t) {
            return seed(u, v) + a(u - row_origin, ((t * 0) * INT32_MAX) * 2);
        }, "index-overflow");
        reject([&](expr u, expr v, expr) { return seed(u, v) + prior(u, v); },
               "expected-one-accumulator-read");
        reject([&](expr u, expr v, expr) {
            return seed(u, v) + a(expr(o_access, "lookup", {u}, p_int32), v);
        }, "indirect-index");

        auto forged = checked;
        forged.tile.rows += 1;
        check(!apply(forged, "candidate") && !apply(checked, "not valid"), "forged plan");
        original();
        auto alternative = [&](expr u, expr v, expr t) {
            return prior(u, v) + b(t - step_origin, v - col_origin);
        };
        check(!sch::apply(keep, "candidate", seed, z, rows, cols, step_origin, depth, target,
                          contract, alternative, checked), "changed expression");
        original();

        options.cached_record = record;
        check(analyze(options).cache_hit, "cache lookup");
        const auto shorter = sch::analyze(seed, z, rows, cols, step_origin, depth - 1,
                                           target, contract, update, options);
        check(shorter.state == sch::decision::applied && !shorter.cache_hit, "changed K extent");
        auto miss = [&](const sch::plan_options &o) {
            const auto result = analyze(o);
            check(!result.cache_hit && result.variant == checked.variant, "stale cache reused");
        };
        for (auto member : {&sch::cache_identity::compiler, &sch::cache_identity::tiramisu,
                            &sch::cache_identity::halide, &sch::cache_identity::llvm,
                            &sch::cache_identity::isl, &sch::cache_identity::device,
                            &sch::cache_identity::semantics, &sch::cache_identity::layout}) {
            auto other = options;
            other.identity.*member = "changed";
            miss(other);
            other.identity.*member = "";
            miss(other);
        }
        auto other = options;
        other.identity.threads = 2;
        miss(other);
        other = options;
        other.resources.code_budget -= 1;
        miss(other);
        other = options;
        for (const auto &bad_record : {record + "x", record.substr(1), "bad-" + record,
                                       record.substr(0, record.size() - 1)}) {
            other.cached_record = bad_record;
            miss(other);
        }
        other.cached_record = record;
        other.cached_record[other.cached_record.find(choice) + 1] = '4';
        miss(other);
        other.cached_record = record;
        other.cached_record[0] = 'X';
        miss(other);
        other.cached_record = sch::cache_record(checked, "plain");
        auto plain = analyze(other);
        check(plain.cache_hit && plain.state == sch::decision::unchanged, "cached baseline");
        check(!sch::analyze(seed, z, rows, cols, step_origin, depth, target, contract,
                            alternative, options).cache_hit, "changed access or semantics");
        auto changed_target = target;
        changed_target.set_feature(Halide::Target::LargeBuffers);
        check(!sch::analyze(seed, z, rows, cols, step_origin, depth, changed_target,
                            contract, update, options).cache_hit, "changed target");
        // A callback failure in the legacy path occurs after one stage and
        // its tags have been inserted. No stage may survive that exception.
        int calls = 0;
        auto fail = [&](expr u, expr v, expr t) {
            if (++calls == 2) throw std::runtime_error("injected");
            return update(u + row_origin, v + col_origin, t);
        };
        try {
            sch::register_block(keep, "candidate", seed, z, rows, cols, step_origin, depth,
                                target, {4, 2}, contract, fail);
            throw std::runtime_error("expected failure");
        } catch (const std::runtime_error &e) {
            check(std::string(e.what()) == "injected", e.what());
        }
        original();
        check(apply(checked, "candidate"), "reusing a rolled-back stage name");
        std::ofstream file("offline.record", std::ios::binary);
        file << record;
        file.close();
        check(file.good(), "record write");
        isl_map_free(before);
        std::cout << "PASS: legality, stale plans, exception rollback and cache invalidation\n";
        return 0;
    } else return 2;
    original();
    isl_map_free(before);
    std::cout << "PASS: unchanged graph for " << mode << '\n';
    return 0;
} catch (const Halide::Error &e) {
    std::cerr << e.what() << '\n';
    return 1;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
