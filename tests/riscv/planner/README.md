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

## Searching a caller-defined list

With `policy::automatic`, leave `options.candidates` empty for the
`ordered-f32-v1` choices. Supply a nonempty list before `analyze` to opt
into `ordered-f32-v2`. This list includes one rolled row loop.

~~~cpp
options.candidates = {{4,2}, {4,3}, {5,3}, {3,2,false,true}};
options.resources.registers = 24;
options.resources.code_budget = 48;
~~~

Each entry is a row count and a number of target-width vector groups,
with two flags to unroll the row and group loops. Both flags default to
true. The standalone equivalent is `sch::rank_static_tiles(m,n,k,lanes,
options.candidates,resources)`. Derive the counts in `resources` from the
expression if using the standalone function. Analysis does this itself.
Rows and groups are positive and their product is at most 24. A duplicate
including the flags is invalid, even for an input requiring fallback.
The original schedule is always considered, wins ties and remains the
default when no policy was requested. Other ties follow list order.

The static model checks the largest actual region for register pressure
and sums the generated bodies across the complete partition. A rolled
inner loop may force a load and store of the accumulator inside K. The
model charges that pair when the loop survives specialization. Later
compiler changes can alter register allocation, loop structure and memory
traffic. Treat the scores as a filter and validate costs on the deployment
target. Changing candidate order, membership or unrolling invalidates an
offline record. A key such as `r3g2-loop-r` denotes the rolled row loop.
No shape, operator name or measurement is consulted outside the supplied
problem parameters and optional record.

Keep the checked stage sequence, input mappings, seed, expressions,
schedule tags, target and root order intact through object generation.
The check includes physical buffer dimensions and associated let
statements. Restoring an access map after storage folding can leave
a different dense stride. Such a change invalidates the schedule.
Build a new plan before changing the graph. Low-level callers must
regenerate the time-space domain, ISL AST and Halide statement together.
Manual RVV vector tags require a matching loop in the emitted AST. An
eliminated outer dimension can move a tag onto a different loop even
when the two extents are equal. Ask the target-aware API to vectorize
an independent axis, or keep the original serial schedule.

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
successful run renames the staging directory to `verified`. On a verified
X100 core run all three binaries from `board`.

~~~bash
export HL_NUM_THREADS=1
for test in check_planner check_ordered check_search; do
    taskset -c "$CPU" "./$test" || exit $?
done
~~~

These cover the original cache, ordered stages and a v2 offline choice
with a rolled row loop. The fixture contains no performance measurements.
For a custom set the installed example in [block_generator.cpp](../block_generator.cpp)
accepts `NAME M N K search --checked r4g2 r4g3 r3g2-loop-r`. Run it from a
fresh output directory with the installed compiler and dependencies.
