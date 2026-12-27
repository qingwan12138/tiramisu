#pragma once

#include <tiramisu/schedule/register_block.h>

namespace tiramisu {
namespace schedule {

// Counts refer to disjoint output cells, independent of the reduction depth.
struct ordered_output_schedule {
    int lanes = 1;
    int full_vectors = 0;
    int half_vectors = 0;
    int scalar_outputs = 0;
    std::string reason;
    bool vectorized() const { return full_vectors || half_vectors; }
};

// An opt-in builder for a chain of ordered FP32 or FP64 reductions producing
// dense 1D buffers. Only independent output cells can share an RVV group.
// Declare and bind all input views first and retain this object until codegen.
// Each append creates a seed, then its updates. A later append may consume a
// completed output through an ordinary, dense input view (including a temporary).
class ordered_output_chain {
    function *owner_;
    Halide::Target target_;
    stages keep_;
    std::vector<const buffer *> written_;
    std::size_t inputs_;

    static void require(bool condition, const char *reason) {
        if (!condition) throw std::invalid_argument(reason);
    }

    bool written(const buffer *b) const {
        return std::find(written_.begin(), written_.end(), b) != written_.end();
    }

    static int elements(const buffer &b, int axis) {
        int n;
        require(register_detail::extent(b.get_dim_sizes()[axis], n), "invalid-static-extent");
        return n;
    }

    static bool fits(primitive_t type, int rows, int cols) {
        return int64_t(rows) * cols <= INT32_MAX / (type == p_float32 ? 4 : 8);
    }

    void inspect(const expr &value, register_detail::access_analysis &s) const {
        const auto type = s.out.get_elements_type();
        require(value.is_defined() && value.get_data_type() == type, "element-type");
        if (value.get_expr_type() == e_val) return;
        require(value.get_expr_type() == e_op, "unsupported-value");
        const auto op = value.get_op_type();
        if (op != o_access) {
            require((op == o_add || op == o_sub || op == o_mul || op == o_min || op == o_max) &&
                    value.get_n_arg() == 2, "unsupported-operation");
            inspect(value.get_operand(0), s);
            inspect(value.get_operand(1), s);
            return;
        }

        const auto sources = owner_->get_computation_by_name(value.get_name());
        require(sources.size() == 1, "ambiguous-load");
        auto &source = *sources.front();
        const auto *b = graph_reader::binding(source);
        require(b && source.get_data_type() == type && b->get_elements_type() == type, "element-type");
        const auto &indices = value.get_access();
        if (&source == &s.seed) {
            require(!s.inspecting_seed && indices.size() == 1 && s.axis(indices[0]) == 0,
                    "invalid-accumulator");
            ++s.output_reads;
            return;
        }
        if (b == &s.out) {
            require(s.inspecting_seed && s.out.get_argument_type() == a_output &&
                    indices.size() == 1 && s.axis(indices[0]) == 0, "output-read");
            ++s.output_reads;
        } else {
            require(b->get_argument_type() == a_input || written(b), "uninitialized-input");
        }
        const int rank = b->get_n_dims();
        require((rank == 1 || rank == 2) && indices.size() == std::size_t(rank), "input-rank");
        const int rows = elements(*b, 0), cols = rank == 1 ? 0 : elements(*b, 1);
        require(fits(type, rows, cols ? cols : 1), "index-overflow");
        require(graph_reader::ordered_input_map(source, rows, cols), "non-dense-input");
        for (int d = 0; d < rank; ++d) {
            register_detail::range bounds{};
            if (auto error = s.bound(indices[d], bounds)) throw std::invalid_argument(error);
            require(bounds.lo >= 0 && bounds.hi < (d ? cols : rows), "out-of-bounds");
        }
    }

    ordered_output_schedule choose(int outputs, int count, primitive_t type) const {
        ordered_output_schedule p;
        p.scalar_outputs = outputs;
        if (!count) p.reason = "seed-only";
        else if (count == 1) p.reason = "single-step";
        else if (!target_.has_feature(Halide::Target::RVV)) p.reason = "original-target";
        else {
            p.lanes = type == p_float32 ? target_.natural_vector_size<float>() :
                                          target_.natural_vector_size<double>();
            require(p.lanes >= 4 && p.lanes <= 256 && !(p.lanes & (p.lanes - 1)), "vector-width");
            p.full_vectors = outputs / p.lanes;
            p.half_vectors = (outputs % p.lanes) / (p.lanes / 2);
            p.scalar_outputs = outputs % (p.lanes / 2);
            p.reason = p.vectorized() ? "independent-output-groups" : "short-output";
        }
        return p;
    }

public:
    ordered_output_chain(const Halide::Target &target, cell_contract contract)
        : owner_(global::get_implicit_function()), target_(target) {
        using T = Halide::Target;
        require(owner_ && !target.has_unknowns() && !target.has_feature(T::JIT) &&
                ((target.arch == T::RISCV && supports_riscv_cpu_target(target)) ||
                 (target.arch == T::X86 && !target.has_feature(T::RVV))), "unsupported-target");
        require(target.has_feature(T::StrictFloat), "requires-strict-float");
        require(contract == cell_contract::independent_dense_no_alias, "unknown-layout-or-alias");
        inputs_ = graph_reader::ordered_inputs(*owner_, keep_);
    }

    ordered_output_chain(const ordered_output_chain &) = delete;
    ordered_output_chain &operator=(const ordered_output_chain &) = delete;

    // initialize(index) and update(accumulator, index, k) must be pure
    // symbolic callbacks. They are evaluated once each, except that count=0
    // omits update altogether. K visits [first,first+count) in increasing order.
    // The original schedule is emitted for a short output or a non-RVV target.
    // Invalid inputs throw std::invalid_argument before publishing any stages.
    template<class Init, class Update>
    ordered_output_schedule append(const std::string &prefix, buffer &out, int first, int count,
                                   Init initialize, Update update) {
        using namespace register_detail;
        require(owner_ == global::get_implicit_function() &&
                inputs_ == graph_reader::ordered_inputs(*owner_, keep_), "changed-inputs");
        require(valid_prefix(prefix), "invalid-prefix");
        require(first >= 0 && count >= 0 && int64_t(first) + count <= INT32_MAX, "invalid-k-range");
        require(!written(&out), "duplicate-writer");
        require(out.get_n_dims() == 1 &&
                (out.get_argument_type() == a_output || out.get_argument_type() == a_temporary),
                "invalid-output");
        const auto type = out.get_elements_type();
        require(type == p_float32 || type == p_float64, "element-type");
        const int n = elements(out, 0);
        require(fits(type, n, 1), "index-overflow");
        const auto plan = choose(n, count, type);
        const auto regions = regions_for(1, n, plan.lanes, {1, 1});
        require(!plan.vectorized() || !regions.empty(), "invalid-output-partition");
        const auto seed_name = prefix + "Seed";
        require(graph_reader::free_symbol(seed_name) && graph_reader::free_symbol(prefix + "Index"),
                "occupied-name");
        const int pieces = !count ? 0 : plan.vectorized() ? int(regions.count) : 1;
        for (int r = 0; r < pieces; ++r) {
            const auto name = prefix + "Part" + std::to_string(r);
            for (const char *suffix : {"", "Block", "Step", "Lane"})
                require(graph_reader::free_symbol(name + suffix), "occupied-name");
        }

        graph_reader::construct(keep_, *owner_, [&] {
            auto *previous = keep_.empty() ? nullptr : keep_.back().get();
            var index(prefix + "Index", 0, n);
            const expr initial = initialize(index);
            require(initial.is_defined() && initial.get_data_type() == type, "element-type");
            keep_.emplace_back(new computation(seed_name, {index}, initial));
            auto &seed = *keep_.back();
            seed.store_in(&out, {index});
            require(graph_reader::binding(seed) == &out, "invalid-output-binding");
            access_analysis s{seed, out, n, 1, first, count, 0, 0, {}, 0, 0, {}, {}, true};
            s.names[0] = index.get_name();
            inspect(initial, s);
            require(s.output_reads <= 1, "multiple-output-reads");
            if (previous) previous->then(seed, computation::root);
            graph_reader::guard_ordered(seed, target_);
            previous = &seed;

            if (count) {
                s.inspecting_seed = false;
                s.output_reads = 0;
                const expr i = token(0, s.owner), k = token(2, s.owner);
                const expr frozen = update(seed(i), i, k);
                inspect(frozen, s);
                require(s.output_reads == 1, "expected-one-accumulator");
                for (int r = 0; r < pieces; ++r) {
                    const auto name = prefix + "Part" + std::to_string(r);
                    std::vector<var> axes;
                    var step(name + "Step", first, first + count);
                    expr output = index;
                    bool vector = false;
                    int width = 1;
                    if (!plan.vectorized()) {
                        axes = {index, step};
                    } else {
                        const auto &piece = regions.pieces[r];
                        width = piece.width;
                        output = expr(piece.j);
                        if (piece.blocks_j > 1) {
                            axes.emplace_back(name + "Block", 0, piece.blocks_j);
                            output = output + axes.back() * width;
                        }
                        axes.push_back(step);
                        if (width > 1) {
                            axes.emplace_back(name + "Lane", 0, width);
                            output = output + axes.back();
                        }
                        vector = width == plan.lanes || width * 2 == plan.lanes;
                    }
                    const auto rhs = instantiate(frozen, output, expr(0), step, s.owner);
                    keep_.emplace_back(new computation(name, axes, rhs));
                    auto &stage = *keep_.back();
                    stage.store_in(&out, {output});
                    require(graph_reader::exact_axes(stage, axes), "inexact-schedule");
                    if (vector) graph_reader::guard_vector(stage, axes.back(), width);
                    previous->then(stage, computation::root);
                    graph_reader::guard_ordered(stage, target_);
                    previous = &stage;
                }
            }
            written_.push_back(&out);
        });
        return plan;
    }
};

}  // namespace schedule
}  // namespace tiramisu
