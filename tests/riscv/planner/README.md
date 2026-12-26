# Ordered FP32 register planning

This optional generator API is installed as
`<tiramisu/schedule/register_block.h>`. The older `register_block(...)`
entry point still accepts a user contract and its original callback. That
entry point does not establish a dependence proof or require strict floating
point. The checked interface defaults to `policy::original`.

## Use in an external generator

Construct the inputs, output, and a separate seed first. Bind their buffers
before the following call. In this example the seed is a zero at each output
cell. A different seed may initialize C from its previous value once, as in
[the complete external generator](generator.cpp). Keep the callback pure
and treat its indices as opaque symbolic integers. Never branch on their
names, expression kinds or object identity. All candidates, including the
baseline, must use the same numerical semantics.

```cpp
namespace sch = tiramisu::schedule;
auto target = tiramisu::spacemit_x100_target();
target.set_feature(Halide::Target::StrictFloat);
sch::plan_options options;
options.mode = sch::policy::automatic;
const auto contract = sch::cell_contract::independent_dense_no_alias;
auto update = [&](tiramisu::expr i, tiramisu::expr j, tiramisu::expr k) {
    return seed(i, j) + a(i, k) * b(k, j);
};
sch::stages keep;
const auto plan = sch::analyze(seed, z, m, n, 0, depth, target, contract, update, options);
if (plan.state == sch::decision::invalid) throw std::invalid_argument(plan.reason);
if (plan.state == sch::decision::applied) {
    if (!sch::apply(keep, "tile", seed, z, m, n, 0, depth, target, contract, update, plan))
        throw std::runtime_error("Stale plan or conflicting stage name");
} else {
    // Construct the original ordered update here.
}
// Retain keep through tiramisu::codegen(..., target).
```

Select `policy::explicit_tile` with `options.tile = {4, 2}` to request a
specific tile. Set `options.required = true` to turn unsupported requests
into errors. The analysis reads the graph without adding stages. Its
`applied` decision means a tile has been selected. Only `apply` changes the
schedule. It validates the current graph again and builds from the checked
expression. Failed preflight leaves the graph unchanged. C++ exceptions
during stage construction restore graph membership, scheduling edges,
buffer bindings and tags. Use a fresh generator process per candidate to
isolate global names, compiler diagnostics and backend state. Never publish
a partial object or resume a failed code generation on the same graph.

## Scope of checks

* One original, scheduled, untagged seed is the sole writer. Its ISL domain
  and store must be a complete rectangle translated to zero-based storage.
  Supply `options.row_min` and `options.col_min` for nonzero logical origins.
  The reduction begins at `first` and executes `count` steps in order.
* Input, accumulator and result are FP32. The checked expression subset
  includes constants, add, subtract, multiply, min and max. One direct
  read of the current output cell carries the recurrence. Other reads are
  bound to unscheduled, dense, two-dimensional inputs. The analyzer checks
  affine index intervals, intermediate overflow and bounds. Only a literal
  integer factor is accepted for multiplication in a subscript. The planner
  rejects indirect addressing, invariants, existing scheduling edges, manual
  data mapping, special calls, predicates and ambiguous definitions.
  Conservative interval bounds can reject some valid affine expressions.
  An unchanged plan only declines the rewrite. Validate the original
  program independently, especially after an out-of-bounds diagnostic.
* The callback contract asserts purity, dense row-major runtime storage and
  disjoint read-only inputs and output. The generator cannot inspect future
  runtime pointers or strides. Pass `cell_contract::unknown` if these facts
  cannot be guaranteed. A device caller must separately check vector
  capability before executing RVV code.
* `StrictFloat` is required for the checked interface because a sequential
  loop alone does not constrain floating-point reassociation in scalar tails.
  The cost model uses target-width groups, unrolled body counts, register
  pressure, estimated data reuse, residual work and reduction length.
  `plan.candidates` records costs and exclusions. The model predicts relative
  work only. No benchmark runs at startup. The standalone
  `<tiramisu/schedule/register_plan.h>` exports `rank_tiles` for ranking
  already validated implementations. It performs no graph or CPU checks.

## Optional offline record

Set `options.identity` to the actual compiler and flags, Tiramisu revision,
Halide, LLVM and ISL revisions, device profile, operation semantics, layout
and thread count in that order. Keep the same identity across analysis and
offline selection. After checking a chosen variant, persist
`sch::cache_record(plan, chosen_variant)` as binary data. An empty result
means the identity or choice was ineligible. To opt into reuse, load that
file into `options.cached_record` before analysis. The analyzer recomputes
each eligible canonical record using the current policy version, target,
width, budget, shape, offsets, expressions, mappings and supplied identity.
Only an exact match sets `plan.cache_hit`. Missing or corrupted records
fall back to deterministic ranking. Use trusted local records and update
the device profile when the deployment changes.

## Test from a new directory

After `bash tests/riscv/build-kit.sh x100`, run

```bash
bash tests/riscv/planner/build.sh "$PWD/build/rvv-x100/planner"
```

This compiles a standalone ranking test and generator against the install,
exercises rejected schedules, name collisions and cache invalidation, then
runs a second process to override the static choice with an offline fixture.
It checks the emitted RV64 object, links with the scalar runtime, tests
capability guards, and executes the scaled reduction twice and an
order-sensitive cancellation test at VLEN 256 and 512 under QEMU. Only a
successful run renames the staging directory to `verified` and copies the verified static
binary to `board/check_planner`. On a verified X100 core run
`HL_NUM_THREADS=1 taskset -c "$CPU" ./check_planner`. The fixture contains
no performance measurements.
