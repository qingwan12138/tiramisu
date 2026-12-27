#pragma once

#include <tiramisu/schedule/register_plan.h>
#include <tiramisu/tiramisu.h>
#include <isl/val.h>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <utility>

namespace tiramisu {
namespace schedule {

using stages = std::vector<std::unique_ptr<computation>>;

// A choice is a description, not authority to rewrite the graph. apply()
// rechecks it against the current bindings, target and update expression.
struct register_plan : plan_result {
    plan_options options;
    std::string signature;
};

namespace register_detail {

inline bool valid_prefix(const std::string &s) {
    auto letter = [](char c) { return ('A' <= c && c <= 'Z') || ('a' <= c && c <= 'z'); };
    if (s.empty() || !letter(s.front())) return false;
    for (char c : s)
        if (!letter(c) && !(c >= '0' && c <= '9') && c != '_') return false;
    return true;
}

inline bool vector_target(const Halide::Target &target) {
    return supports_riscv_cpu_target(target) && target.has_feature(Halide::Target::RVV);
}

inline bool extent(const expr &e, int &n) {
    if (!e.is_integer()) return false;
    if (e.get_data_type() == p_uint64 && e.get_uint64_value() > INT32_MAX) return false;
    const auto value = e.get_int_val();
    if (value < 1 || value > INT32_MAX) return false;
    n = static_cast<int>(value);
    return true;
}

inline bool shape(const buffer &b, int &rows, int &cols) {
    return b.get_n_dims() == 2 && extent(b.get_dim_sizes()[0], rows) &&
           extent(b.get_dim_sizes()[1], cols) && fits_buffer(rows, cols);
}

inline void field(std::string &s, const std::string &v) {
    s += std::to_string(v.size()) + "#" + v;
}

inline std::string key(const register_plan &p) {
    const auto &id = p.options.identity;
    if (id.threads < 1) return {};
    std::string result;
    for (const auto *part : {&id.compiler, &id.tiramisu, &id.halide, &id.llvm, &id.isl,
                             &id.device, &id.semantics, &id.layout}) {
        if (part->empty() || part->find_first_not_of(" \t\r\n") == std::string::npos)
            return {};
        field(result, *part);
    }
    field(result, std::to_string(id.threads));
    field(result, p.signature);
    return result;
}

// These tokens exist only in the analysis expression. Their operation is
// distinct from a captured variable or invariant, even one of the same name.
// Scope the token to one live analysis (or the expression frozen by apply).
// Neither the marker nor the local cookie reaches a cache record or codegen.
inline expr token(int axis, const void *owner) {
    const auto cookie = static_cast<uint64_t>(reinterpret_cast<std::uintptr_t>(owner));
    return expr(o_call, "@tiramisu.index", {expr(axis), expr(cookie)}, p_int32);
}

inline int token_axis(const expr &e, const void *owner) {
    if (e.get_expr_type() != e_op || e.get_op_type() != o_call ||
        e.get_data_type() != p_int32 || e.get_name() != "@tiramisu.index" ||
        e.get_arguments().size() != 2) return -1;
    const auto &cookie = e.get_arguments().back();
    if (!cookie.is_integer() || cookie.get_data_type() != p_uint64 ||
        cookie.get_uint64_value() != reinterpret_cast<std::uintptr_t>(owner)) return -1;
    const auto &axis = e.get_arguments().front();
    if (!axis.is_integer() || axis.get_data_type() != p_int32) return -1;
    const int value = axis.get_int32_value();
    return value >= 0 && value < 3 ? value : -1;
}

struct range {
    int64_t lo, hi;
    unsigned axes;
    int64_t magnitude;  // Bound on partial sums in the int-based ISL access builder.
};

struct access_analysis {
    const computation &seed;
    const buffer &out;
    int rows, cols, first, count, row_min, col_min;
    std::string names[2];
    int output_reads = 0;
    int input_reads = 0;
    tile_resources resources;
    std::string signature;
    bool inspecting_seed = true;
    const void *owner = this;

    int axis(const expr &e) const {
        if (!inspecting_seed) return token_axis(e, owner);
        if (e.get_expr_type() != e_var || e.get_data_type() != p_int32) return -1;
        if (e.get_name() == names[0]) return 0;
        if (e.get_name() == names[1]) return 1;
        return -1;
    }

    // Every intermediate must fit the signed loop index. Restrict products
    // to an integer constant times an affine expression.
    const char *bound(const expr &e, range &v) {
        if (e.get_data_type() != p_int32) return "index-type";
        if (e.is_integer()) {
            const auto value = e.get_int_val();
            field(signature, "literal" + std::to_string(value));
            // Even a zero term can be visited with a large nested coefficient.
            v = {value, value, 0, std::max<int64_t>(1, value < 0 ? -value : value)};
        } else if (const int d = axis(e); d >= 0) {
            field(signature, "axis" + std::to_string(d));
            const int origins[] = {row_min, col_min, first};
            const int sizes[] = {rows, cols, count};
            const int64_t origin = origins[d];
            // A tiled index expands to block, group, lane and origin terms.
            // Bound their absolute sum for any valid tile and vector width.
            const int64_t magnitude = inspecting_seed || d == 2 ? 1 :
                (origin < 0 ? -origin : origin) + sizes[d] + 25 * 256 + 2;
            v = {origin, origin + sizes[d] - 1, 1u << d, magnitude};
        } else if (e.get_expr_type() == e_var) {
            return "symbolic-index";
        } else if (e.get_expr_type() == e_op && e.get_n_arg() == 2) {
            field(signature, "binary" + std::to_string(e.get_op_type()));
            range a{}, b{};
            if (auto error = bound(e.get_operand(0), a)) return error;
            if (auto error = bound(e.get_operand(1), b)) return error;
            if (e.get_op_type() == o_add)
                v = {a.lo + b.lo, a.hi + b.hi, a.axes | b.axes, a.magnitude + b.magnitude};
            else if (e.get_op_type() == o_sub)
                v = {a.lo - b.hi, a.hi - b.lo, a.axes | b.axes, a.magnitude + b.magnitude};
            // get_constraint_for_access only lowers a literal factor.
            else if (e.get_op_type() == o_mul &&
                     (e.get_operand(0).is_integer() || e.get_operand(1).is_integer())) {
                if (e.get_operand(0).is_integer()) std::swap(a, b);
                v = {a.lo * b.lo, a.hi * b.lo, a.axes, a.magnitude * b.magnitude};
                if (v.lo > v.hi) std::swap(v.lo, v.hi);
            } else return "non-affine-index";
        } else return "indirect-index";
        if (v.lo < INT32_MIN || v.hi > INT32_MAX || v.magnitude > INT32_MAX)
            return "index-overflow";
        return nullptr;
    }
};

inline bool same_cell(const expr &a, const expr &b, const access_analysis &s) {
    return s.axis(a) == 0 && s.axis(b) == 1;
}

// Compare the actual ISL domain and storage map, including nonzero origins,
// with one complete rectangular box translated to dense buffer coordinates.
inline bool dense_box(const computation &c, isl_map *access, int rows, int cols, int i, int j) {
    auto *domain = c.get_iteration_domain();
    if (isl_set_dim(domain, isl_dim_param) != 0 || isl_set_dim(domain, isl_dim_set) != 2 ||
        isl_map_dim(access, isl_dim_param) != 0) return false;
    const auto ri = std::to_string(i), cj = std::to_string(j);
    const std::string box = "{ [x,y] : " + ri + " <= x < " + std::to_string(int64_t(i) + rows) +
                            " and " + cj + " <= y < " + std::to_string(int64_t(j) + cols) + " }";
    auto *ctx = isl_set_get_ctx(domain);
    auto *expected = isl_set_read_from_str(ctx, box.c_str());
    expected = isl_set_set_tuple_name(expected, c.get_name().c_str());
    const bool complete = isl_set_is_equal(expected, domain) == isl_bool_true;
    isl_set_free(expected);
    if (!complete) return false;
    const std::string relation = "{ [x,y] -> [x - (" + ri + "), y - (" + cj + ")] }";
    auto *identity = isl_map_read_from_str(ctx, relation.c_str());
    identity = isl_map_set_tuple_name(identity, isl_dim_in, c.get_name().c_str());
    identity = isl_map_set_tuple_name(identity, isl_dim_out, isl_map_get_tuple_name(access, isl_dim_out));
    identity = isl_map_intersect_domain(identity, isl_set_copy(domain));
    auto *actual = isl_map_intersect_domain(isl_map_copy(access), isl_set_copy(domain));
    const bool exact = isl_map_is_equal(actual, identity) == isl_bool_true;
    isl_map_free(actual);
    isl_map_free(identity);
    return exact;
}

}  // namespace register_detail

// Keep inspection, guarded scheduling and rollback of private graph state
// together, without changing the semantics of unrelated low-level tags.
struct graph_reader {
    static bool ordinary(const computation &c) {
        return !c.is_let_stmt() && !c.is_library_call() && !c.should_drop_rank_iter() &&
               !c._is_nonblock_or_async && !c.wait_access_map;
    }

    // A new ordered-output chain starts after all input views are bound.
    // Later appends may add only the stages owned by that same chain.
    static std::size_t ordered_inputs(const function &f, const stages &keep) {
        if (f.context_set || !f.invariants.empty() || f.use_low_level_scheduling_commands ||
            f.ordered_stages.size() != keep.size() ||
            !global::is_auto_data_mapping_set() || global::get_loop_iterator_data_type() != p_int32)
            throw std::invalid_argument("Unsupported ordered output context");
        std::size_t inputs = 0;
        for (auto *c : f.body) {
            if (!c->should_schedule_this_computation()) {
                if (!binding(*c) || !ordinary(*c) || !c->get_associated_let_stmts().empty() ||
                    c->get_predicate().is_defined() || c->is_inline_computation() ||
                    c->has_multiple_definitions())
                    throw std::invalid_argument("Expected ordinary bound input views");
                ++inputs;
            }
        }
        if (inputs + keep.size() != f.body.size())
            throw std::invalid_argument("Unexpected scheduled writer");
        for (std::size_t i = 0; i < keep.size(); ++i)
            if (f.ordered_stages[i].stage != keep[i].get())
                throw std::invalid_argument("Ordered output chain changed");
        return inputs;
    }

    static bool ordered_input_map(const computation &source, int outer, int inner = 0) {
        auto *map = source.get_access_relation();
        if (!map || source.should_schedule_this_computation()) return false;
        if (inner) return register_detail::dense_box(source, map, outer, inner, 0, 0);
        auto *domain = source.get_iteration_domain();
        if (isl_set_dim(domain, isl_dim_param) || isl_set_dim(domain, isl_dim_set) != 1 ||
            isl_map_dim(map, isl_dim_param) || isl_map_dim(map, isl_dim_out) != 1) return false;
        const std::string text = "{ [i] -> [i] : 0 <= i < " + std::to_string(outer) + " }";
        auto *expected = isl_map_read_from_str(isl_set_get_ctx(domain), text.c_str());
        expected = isl_map_set_tuple_name(expected, isl_dim_in, source.get_name().c_str());
        expected = isl_map_set_tuple_name(expected, isl_dim_out, isl_map_get_tuple_name(map, isl_dim_out));
        auto *full = isl_map_domain(isl_map_copy(expected));
        auto *actual = isl_map_intersect_domain(isl_map_copy(map), isl_set_copy(domain));
        const bool dense = isl_set_is_equal(full, domain) == isl_bool_true &&
                           isl_map_is_equal(actual, expected) == isl_bool_true;
        isl_set_free(full);
        isl_map_free(expected);
        isl_map_free(actual);
        return dense;
    }

    static bool names_available(const function &f, const std::string &id) {
        if (!f.get_computation_by_name(id).empty() || f.get_buffers().count(id)) return false;
        const auto tags = f.ordered_tags(id);
        if (!tags.allowed || !tags.vectors.empty() || !tags.unrolls.empty()) return false;
        for (const char *suffix : {"io", "jo", "k", "r", "g", "v"})
            if (var::declared_vars.count(id + suffix)) return false;
        return true;
    }

    static const char *changed_schedule(computation &seed) {
        auto *f = seed.get_function();
        for (auto *c : f->get_computations())
            if (c != &seed && c->should_schedule_this_computation()) return "other-writer";
        const auto &name = seed.get_name();
        for (int d = 0; d < seed.get_loop_levels_number(); ++d) {
            if (f->should_vectorize(name, d) || f->should_parallelize(name, d) ||
                f->should_unroll(name, d) || f->should_distribute(name, d) ||
                f->should_map_to_gpu_block(name, d) || f->should_map_to_gpu_thread(name, d))
                return "existing-schedule-tag";
        }
        auto *identity = seed.gen_identity_schedule_for_iteration_domain();
        const bool original = isl_map_is_equal(seed.get_schedule(), identity) == isl_bool_true;
        isl_map_free(identity);
        return original ? nullptr : "transformed-seed";
    }

    // Low-level symbolic builder. Its caller proves the access functions
    // and runtime dimensions. Reject graph state that would change ordering.
    static bool dynamic_seed(computation &seed, const buffer &out) {
        auto *f = global::get_implicit_function();
        if (!f || f != seed.get_function() || !seed.get_schedule() ||
            !seed.should_schedule_this_computation() || seed.is_inline_computation() ||
            seed.has_multiple_definitions() || seed.get_predicate().is_defined() ||
            !ordinary(seed) || binding(seed) != &out || f->use_low_level_scheduling_commands ||
            !global::is_auto_data_mapping_set() || global::get_loop_iterator_data_type() != p_int32 ||
            f->starting_computations.size() != 1 || !f->starting_computations.count(&seed))
            return false;
        for (const auto &edge : f->sched_graph)
            if (!edge.second.empty()) return false;
        for (const auto &edge : f->sched_graph_reversed)
            if (!edge.second.empty()) return false;
        return seed.get_loop_levels_number() == 2 && !changed_schedule(seed);
    }

    static bool free_symbol(const std::string &name) {
        auto *f = global::get_implicit_function();
        if (!f || var::declared_vars.count(name) || !f->get_computation_by_name(name).empty() ||
            f->get_buffers().count(name)) return false;
        const auto tags = f->ordered_tags(name);
        if (!tags.allowed || !tags.vectors.empty() || !tags.unrolls.empty()) return false;
        for (const auto &inv : f->invariants)
            if (inv.get_name() == name) return false;
        return true;
    }

    static const buffer *binding(const computation &c) {
        auto *access = c.get_access_relation();
        if (!access || !isl_map_get_tuple_name(access, isl_dim_out)) return nullptr;
        const auto &buffers = c.get_function()->get_buffers();
        const auto at = buffers.find(isl_map_get_tuple_name(access, isl_dim_out));
        return at == buffers.end() ? nullptr : at->second;
    }

    static const char *check_seed(computation &seed, const buffer &out,
                                  register_detail::access_analysis &s) {
        using namespace register_detail;
        auto *f = global::get_implicit_function();
        if (!f || !seed.get_schedule() || f != seed.get_function() ||
            !seed.should_schedule_this_computation() || seed.is_inline_computation() ||
            f->use_low_level_scheduling_commands) return "unsupported-schedule";
        if (seed.has_multiple_definitions()) return "multiple-definitions";
        if (seed.get_predicate().is_defined()) return "predicated-seed";
        if (!ordinary(seed)) return "special-seed";
        if (!global::is_auto_data_mapping_set()) return "manual-data-mapping";
        if (!f->invariants.empty() || f->context_set) return "symbolic-context";
        if (f->starting_computations.size() != 1 || !f->starting_computations.count(&seed))
            return "nontrivial-ordering";
        for (const auto &edges : f->sched_graph)
            if (!edges.second.empty()) return "nontrivial-ordering";
        for (const auto &edges : f->sched_graph_reversed)
            if (!edges.second.empty()) return "nontrivial-ordering";
        if (seed.get_data_type() != p_float32 || out.get_elements_type() != p_float32)
            return "non-fp32-output";
        if (!seed.get_associated_let_stmts().empty()) return "indirect-seed";
        if (out.get_argument_type() != a_output || binding(seed) != &out)
            return "missing-output-binding";
        int rows, cols;
        if (!shape(out, rows, cols)) return "symbolic-or-unsupported-output";
        if (s.rows != rows || s.cols != cols) return "output-shape";
        if (!dense_box(seed, seed.get_access_relation(), rows, cols, s.row_min, s.col_min))
            return "non-dense-output-domain-or-map";
        if (auto reason = changed_schedule(seed)) return reason;
        for (int d = 0; d < 2; ++d) {
            auto *axis = isl_set_get_dim_name(seed.get_iteration_domain(), isl_dim_set, d);
            if (!axis) return "unnamed-seed-axis";
            s.names[d] = axis;
        }
        return nullptr;
    }

    static const char *inspect(const expr &e, register_detail::access_analysis &s) {
        using namespace register_detail;
        if (!e.is_defined() || e.get_data_type() != p_float32) return "non-fp32-expression";
        // Preserve binary32 constant bits (including signed zero) in the key.
        if (e.get_expr_type() == e_val) {
            const float v = e.get_float32_value();
            uint32_t bits;
            std::memcpy(&bits, &v, sizeof(bits));
            field(s.signature, "constant" + std::to_string(bits));
            return nullptr;
        }
        if (e.get_expr_type() != e_op) return "unbound-value";
        const auto op = e.get_op_type();
        field(s.signature, "op" + std::to_string(op));
        if (op != o_access) {
            if (op == o_cond || op == o_select) return "conditional-update";
            if ((op != o_add && op != o_sub && op != o_mul && op != o_min && op != o_max) ||
                e.get_n_arg() != 2) return "unsupported-operation";
            if (auto error = inspect(e.get_operand(0), s)) return error;
            return inspect(e.get_operand(1), s);
        }
        auto defs = s.seed.get_function()->get_computation_by_name(e.get_name());
        if (defs.size() != 1 || defs.front()->has_multiple_definitions()) return "ambiguous-load";
        auto &src = *defs.front();
        if (!ordinary(src)) return "special-load";
        if (src.get_predicate().is_defined() || src.is_inline_computation())
            return "predicated-or-inline-load";
        const auto *b = binding(src);
        if (!b || !src.get_associated_let_stmts().empty()) return "unresolved-load";
        if (src.get_data_type() != p_float32 || b->get_elements_type() != p_float32)
            return "non-fp32-input";
        const auto &a = e.get_access();
        if (a.size() != 2) return "unsupported-rank";
        field(s.signature, src.get_name());
        field(s.signature, b->get_name());
        if (b == &s.out) {
            if (&src == &s.seed && s.inspecting_seed) return "cyclic-seed";
            if (!same_cell(a[0], a[1], s)) return "cross-cell-dependence";
            if (&src != &s.seed && (src.should_schedule_this_computation() ||
                !dense_box(src, src.get_access_relation(), s.rows, s.cols, s.row_min, s.col_min)))
                return "overlapping-output-access";
            ++s.output_reads;
            return nullptr;
        }
        if (src.should_schedule_this_computation() || b->get_argument_type() != a_input)
            return "mutable-input";
        int rows, cols;
        if (!shape(*b, rows, cols)) return "symbolic-or-oversized-input";
        if (!dense_box(src, src.get_access_relation(), rows, cols, 0, 0))
            return "non-dense-input";
        range r{}, c{};
        if (auto error = s.bound(a[0], r)) return error;
        if (auto error = s.bound(a[1], c)) return error;
        if (r.lo < 0 || c.lo < 0 || r.hi >= rows || c.hi >= cols) return "out-of-bounds-read";
        field(s.signature, std::to_string(rows));
        field(s.signature, std::to_string(cols));
        if (!s.inspecting_seed) {
            if (++s.input_reads > 32) return "too-many-inputs";
            const unsigned varying = r.axes | c.axes;
            if ((varying & 3) == 3) ++s.resources.cell_reads;
            else if (varying & 2) ++s.resources.column_reads;
            else ++s.resources.row_reads;
        }
        return nullptr;
    }

    static bool exact_axes(computation &stage, const std::vector<var> &axes) {
        if (stage.get_loop_levels_number() != static_cast<int>(axes.size())) return false;
        auto *schedule = stage.get_schedule();
        auto *domain = isl_set_apply(isl_set_copy(stage.get_iteration_domain()), isl_map_copy(schedule));
        if (isl_set_is_box(domain) != isl_bool_true || isl_set_is_empty(domain) != isl_bool_false) {
            isl_set_free(domain);
            return false;
        }
        auto *first = isl_set_lexmin(isl_set_copy(domain));
        auto *last = isl_set_lexmax(domain);
        bool valid = true;
        for (int d = 0; d < static_cast<int>(axes.size()) && valid; ++d) {
            auto axis = axes[d];
            const int level = loop_level_into_dynamic_dimension(d);
            const auto *name = isl_map_get_dim_name(schedule, isl_dim_out, level);
            auto *lo = isl_set_plain_get_val_if_fixed(first, isl_dim_set, level);
            auto *hi = isl_set_plain_get_val_if_fixed(last, isl_dim_set, level);
            valid = name && axis.get_name() == name && isl_val_is_int(lo) == isl_bool_true &&
                    isl_val_is_int(hi) == isl_bool_true &&
                    isl_val_cmp_si(lo, axis.get_lower().get_int_val()) == 0 &&
                    isl_val_cmp_si(hi, axis.get_upper().get_int_val() - 1) == 0;
            isl_val_free(lo);
            isl_val_free(hi);
        }
        isl_set_free(first);
        isl_set_free(last);
        return valid;
    }

    // Half-width groups and fixed inner lanes of symbolic domains are not
    // candidates for automatic vectorize(). Still bind the actual axis.
    static void guard_vector(computation &stage, const var &axis, int width) {
        const auto before = stage.get_function()->vector_dimensions.size();
        stage.tag_vector_level(axis, width);
        stage.record_vector_coordinates(before);
    }

    // Capture every dynamic axis, including K in scalar remainders. No
    // transformation is allowed to change these coordinates after planning.
    static void guard_ordered(computation &stage, const Halide::Target &target) {
        auto &f = *stage.get_function();
        const auto last = stage.get_loop_levels_number() - 1;
        auto coordinates = last >= 0 ? stage.vector_coordinates(last) : nullptr;
        // The seed is registered before appending any update. Capture its
        // existing inputs once, then only the output map of each new stage.
        std::vector<function::ordered_binding> bindings;
        for (auto *source : f.body) {
            if (source != &stage && !f.ordered_stages.empty()) continue;
            if (auto *map = source->get_access_relation()) {
                const auto *storage = binding(*source);
                if (!storage) throw std::invalid_argument("Unknown ordered buffer");
                bindings.push_back({source, std::shared_ptr<isl_map>(isl_map_copy(map), isl_map_free),
                                    storage, storage->get_dim_sizes(), storage->get_elements_type(),
                                    storage->get_argument_type()});
            }
        }
        auto tags = f.ordered_tags(stage.get_name());
        if (!coordinates || !stage.get_access_relation() || !tags.allowed ||
            (!f.ordered_stages.empty() && f.ordered_stages.front().target != target.to_string()))
            throw std::runtime_error("Invalid ordered stage or target");
        f.ordered_stages.push_back({&stage, stage.get_name(), target.to_string(), last,
                                    stage.expression_revision, std::move(coordinates),
                                    std::move(bindings), std::move(tags)});
    }

    // New, uniquely named stages only append to the body and tag lists.
    // Preserve graph edges, implicit buffers and start nodes on exceptions.
    // Fatal compiler diagnostics still require an isolated generator process.
    template<class Build>
    static void construct(stages &keep, function &f, Build build) {
        const auto size = keep.size(), body = f.body.size();
        const auto vectors = f.vector_dimensions.size(), unrolls = f.unroll_dimensions.size();
        const auto ordered = f.ordered_stages.size();
        auto starts = f.starting_computations;
        auto forward = f.sched_graph;
        auto reverse = f.sched_graph_reversed;
        auto buffers = f.buffers_list;
        auto variables = var::declared_vars;
        try {
            build();
        } catch (...) {
            f.body.resize(body);
            f.vector_dimensions.resize(vectors);
            f.unroll_dimensions.resize(unrolls);
            f.ordered_stages.resize(ordered);
            f.starting_computations.swap(starts);
            f.sched_graph.swap(forward);
            f.sched_graph_reversed.swap(reverse);
            f.buffers_list.swap(buffers);
            var::declared_vars.swap(variables);
            keep.resize(size);
            throw;
        }
    }
};

namespace register_detail {

template<class Update>
register_plan inspect_problem(computation &seed, buffer &out, int rows, int cols, int first, int count,
                              const Halide::Target &target, cell_contract contract,
                              Update &update, const plan_options &options, expr *frozen) {
    register_plan p;
    p.options = options;
    const bool search = !options.candidates.empty();
    if (search) p.version = "ordered-f32-v2";
    auto stop = [&](const char *reason, bool invalid = false) {
        p.state = invalid || options.required ? decision::invalid : decision::unchanged;
        p.reason = reason;
        return p;
    };
    if (rows < 0 || cols < 0 || first < 0 || count < 0) return stop("negative-extent-or-origin", true);
    if (int64_t(first) + count > INT32_MAX || int64_t(options.row_min) + rows > INT32_MAX ||
        int64_t(options.col_min) + cols > INT32_MAX ||
        (rows && cols && !fits_buffer(rows, cols))) return stop("index-overflow", true);
    if (search && options.mode != policy::automatic) return stop("candidates-require-automatic", true);
    if (search) {
        if (auto error = candidate_error(options.candidates)) return stop(error, true);
    }
    if (options.mode == policy::original) return stop("original-policy");
    if (options.mode != policy::automatic && options.mode != policy::explicit_tile)
        return stop("invalid-policy", true);
    if (options.mode == policy::explicit_tile && !valid_tile(options.tile))
        return stop("invalid-tile", true);
    if (!valid_resources(options.resources)) return stop("invalid-resources", true);
    if (!rows || !cols) return stop("empty-output");
    if (count < 2) return stop("short-reduction");
    if (!vector_target(target)) return stop("requires-rv64-linux-rvv");
    // Loop order alone does not forbid reassociation in a scalar tail.
    if (!target.has_feature(Halide::Target::StrictFloat)) return stop("requires-strict-float");
    const int lanes = target.natural_vector_size<float>();
    p.lanes = lanes;
    if (lanes < 2 || lanes > 256 || (lanes & (lanes - 1))) return stop("unsupported-width");
    if (cols < lanes) return stop("short-columns");
    if (contract != cell_contract::independent_dense_no_alias) return stop("unknown-layout-or-alias");
    if (global::get_loop_iterator_data_type() != p_int32) return stop("index-type");
    access_analysis s{seed, out, rows, cols, first, count, options.row_min, options.col_min,
                      {}, 0, 0, options.resources, {}, true};
    s.resources.row_reads = s.resources.column_reads = s.resources.cell_reads = 0;
    if (auto error = graph_reader::check_seed(seed, out, s)) return stop(error);
    field(s.signature, "f32-input-accumulator-output/dense-row-major/ordered-k");
    field(s.signature, target.to_string());
    for (int v : {rows, cols, first, count, options.row_min, options.col_min, lanes,
                  s.resources.lmul, s.resources.registers, s.resources.code_budget})
        field(s.signature, std::to_string(v));
    if (auto error = graph_reader::inspect(seed.get_expr(), s)) return stop(error);
    if (s.output_reads > 1) return stop("multiple-seed-reads");
    s.inspecting_seed = false;
    s.output_reads = 0;
    if (frozen) s.owner = frozen;
    const expr value = update(token(0, s.owner), token(1, s.owner), token(2, s.owner));
    if (auto error = graph_reader::inspect(value, s)) return stop(error);
    if (s.output_reads != 1) return stop("expected-one-accumulator-read");
    if (frozen) *frozen = value;
    p.signature = std::move(s.signature);
    if (options.mode == policy::explicit_tile) {
        auto candidate = estimate(rows, cols, count, lanes, options.tile, s.resources);
        p.candidates.push_back(candidate);
        if (!candidate.rejected.empty()) return stop(candidate.rejected.c_str());
        select(p, candidate, "explicit-tile");
    } else {
        if (search) {
            static_cast<plan_result &>(p) =
                rank_static_tiles(rows, cols, count, lanes, options.candidates, s.resources);
            if (p.state == decision::invalid) return p;
            // Candidate order breaks ties and is part of the cache identity.
            field(p.signature, p.version);
            for (const auto &e : p.candidates) field(p.signature, e.variant);
        } else {
            static_cast<plan_result &>(p) = rank_tiles(rows, cols, count, lanes, s.resources);
        }
        p.cache_key = key(p);
        if (!p.cache_key.empty() && !options.cached_record.empty()) {
            for (const auto &e : p.candidates) {
                if (e.rejected.empty() && cache_record(p, e.variant) == options.cached_record) {
                    select(p, e, "offline-choice");
                    p.cache_hit = true;
                    break;
                }
            }
        }
        if (options.required && p.state == decision::unchanged) p.state = decision::invalid;
    }
    p.assumptions = "checked: dense maps, bounded affine reads, one self-update, ordered K; "
                    "caller: pure symbolic callback, dense runtime strides, no input/output alias";
    return p;
}

// Use the expression that passed analysis. Do not call user code again while
// materializing the rectangles.
inline expr instantiate(const expr &e, const expr &i, const expr &j, const expr &k,
                        const void *owner) {
    switch (token_axis(e, owner)) {
        case 0: return i;
        case 1: return j;
        case 2: return k;
    }
    if (e.get_expr_type() == e_op && e.get_op_type() == o_call)
        throw std::logic_error("Unexpected call in a checked index");
    return e.apply_to_operands([&](const expr &arg) { return instantiate(arg, i, j, k, owner); });
}

template<class Update>
bool build(stages &keep, const std::string &prefix, computation &seed, buffer &out,
           int rows, int cols, int first, int count, const Halide::Target &target,
           register_tile tile, Update &update, bool ordered = false) {
    const int lanes = target.natural_vector_size<float>();
    const auto regions = partition(rows, cols, lanes, tile);
    auto *f = global::get_implicit_function();
    if (!f || !valid_prefix(prefix) || regions.empty()) return false;
    for (std::size_t n = 0; n < regions.size(); ++n)
        if (!graph_reader::names_available(*f, prefix + std::to_string(keep.size() + n)))
            return false;
    keep.reserve(keep.size() + regions.size());
    graph_reader::construct(keep, *f, [&] {
        computation *previous = &seed;
        if (ordered) graph_reader::guard_ordered(seed, target);
        for (const auto &p : regions) {
            const std::string id = prefix + std::to_string(keep.size());
            std::vector<var> axes;
            auto axis = [&](const char *suffix, int extent) -> expr {
                if (extent == 1) return expr(0);
                axes.emplace_back(id + suffix, 0, extent);
                return axes.back();
            };
            // io, jo, k, row, vector group, lane. ISL elides singleton axes.
            const expr io = axis("io", p.blocks_i);
            const expr jo = axis("jo", p.blocks_j);
            var k(id + "k", first, first + count);
            axes.push_back(k);
            const int row_level = static_cast<int>(axes.size());
            const expr r = axis("r", p.height);
            const int group_level = static_cast<int>(axes.size());
            const expr g = axis("g", p.groups);
            const expr v = axis("v", p.width);
            const expr i = io * p.height + r + p.i;
            const expr j = jo * (p.groups * p.width) + g * p.width + v + p.j;
            keep.emplace_back(new computation(id, axes, update(i, j, k)));
            auto &stage = *keep.back();
            stage.store_in(&out, {i, j});
            if (!graph_reader::exact_axes(stage, axes))
                throw std::runtime_error("Register tile has stale loop levels or bounds");
            if (p.width == lanes && !stage.vectorize(axes.back(), target))
                throw std::runtime_error("Expected a complete independent vector group");
            if (p.width > 1 && p.width * 2 == lanes)
                graph_reader::guard_vector(stage, axes.back(), p.width);
            if (p.height > 1 && tile.unroll_rows) stage.tag_unroll_level(row_level);
            if (p.groups > 1 && tile.unroll_groups) stage.tag_unroll_level(group_level);
            previous->then(stage, computation::root);
            if (ordered) graph_reader::guard_ordered(stage, target);
            previous = &stage;
        }
    });
    return true;
}

}  // namespace register_detail

// Analyze a single ordered FP32 reduction before adding any updates. The
// seed initializes C exactly once. The callback takes logical i, j, k and
// must be pure. Treat these as opaque symbolic integers. Do not branch on
// their names, representation or identity. Only the caller knows the
// physical runtime buffers. A declined transform does not validate the
// original program or authorize an out-of-bounds access.
template<class Update>
register_plan analyze(computation &seed, buffer &out, int rows, int cols, int first, int count,
                      const Halide::Target &target, cell_contract contract, Update update,
                      const plan_options &options = {}) {
    return register_detail::inspect_problem(seed, out, rows, cols, first, count, target,
                                            contract, update, options, nullptr);
}

// False means no stage was registered. Retain keep, the planned target and
// the root-ordered stage chain through codegen. Apply any user scheduling
// before planning. Generate in a dedicated process and publish files only
// after successful verification.
template<class Update>
bool apply(stages &keep, const std::string &prefix, computation &seed, buffer &out,
           int rows, int cols, int first, int count, const Halide::Target &target,
           cell_contract contract, Update update, const register_plan &plan) {
    if (plan.state != decision::applied) return false;
    expr frozen;
    auto fresh = register_detail::inspect_problem(seed, out, rows, cols, first, count,
                                                  target, contract, update, plan.options, &frozen);
    if (fresh.state != decision::applied || fresh.variant != plan.variant ||
        fresh.lanes != plan.lanes || fresh.version != plan.version ||
        fresh.signature != plan.signature || fresh.tile.rows != plan.tile.rows ||
        fresh.tile.groups != plan.tile.groups || fresh.tile.unroll_rows != plan.tile.unroll_rows ||
        fresh.tile.unroll_groups != plan.tile.unroll_groups) return false;
    auto emit = [&](const expr &i, const expr &j, const expr &k) {
        return register_detail::instantiate(frozen,
            plan.options.row_min ? i + plan.options.row_min : i,
            plan.options.col_min ? j + plan.options.col_min : j, k, &frozen);
    };
    return register_detail::build(keep, prefix, seed, out, rows, cols, first, count,
                                  target, fresh.tile, emit, true);
}

// Source-compatible v1 API. Its contract covers the whole update, including
// any operations outside the checked subset above. No automatic selection.
template<class Update>
bool register_block(stages &keep, const std::string &prefix, computation &seed,
                    buffer &out, int rows, int cols, int first, int count,
                    const Halide::Target &target, register_tile tile,
                    cell_contract contract, Update update) {
    int m, n;
    if (contract != cell_contract::independent_dense_no_alias ||
        first < 0 || count < 2 || first > INT32_MAX - count ||
        !register_detail::valid_tile(tile) || !register_detail::shape(out, m, n) ||
        out.get_elements_type() != p_float32 || out.get_argument_type() != a_output ||
        rows != m || cols != n || !register_detail::vector_target(target) ||
        cols < target.natural_vector_size<float>()) return false;
    return register_detail::build(keep, prefix, seed, out, rows, cols, first, count,
                                  target, tile, update);
}

}  // namespace schedule
}  // namespace tiramisu
