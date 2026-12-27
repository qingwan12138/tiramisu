# Bounded symbolic FP32 updates

An installed external generator emits a seed and an ordered update over a
runtime rectangle. `schedule::emit_dynamic_update` is a low-level template for
a trusted, pure callback and a fresh graph. Supply int32 M, N, K and counts
MB and NB. At invocation, the runtime passes the number of complete row and
column blocks. The generated interior is followed by a right strip excluding
the bottom rows, then a full-width bottom strip. There is a separate scalar
implementation with no V. All run the same seed exactly once, including for
empty reductions. There is no generated dispatch by operator name.

The caller must prove that the seed and update use the stated output
coordinates, each output reads only its own prior value and read-only inputs,
the projections are accurate and the callbacks have no side effects.
The builder checks binding, types, initial schedule and reserved names.
After emission, keep the recorded seed, stage order, coordinates, vector
axis, unroll labels, serial K and target intact through code generation.
These checks also apply to scalar stages. Use a separate generator process.
See `generator.cpp` for the complete installed header example. The static
checked API still rejects symbolic domains.

`runtime::dispatch_2d` accepts views with base, actual allocation capacity,
element offset, outer/inner extents and positive strides. Each read descriptor
projects two axes of (row, column, reduction, unit). A call validates shapes,
address bounds, injectivity and overlap before any writes. The storage owner
guarantees allocation lifetime, capacities and the initial-value contract.
Dense means unit column stride and row stride equal to logical width.
The fast path needs 32-byte aligned origins, independent cells, a complete
tile, at least two ordered reduction steps, and usable VLEN >= 256 on this
thread. Pin to compatible CPUs. Options default to the original scalar path.
Automatic mode ranks only linked complete tiles. It never runs benchmarks.
Set `dynamic_options::resources` to the expected number of row, column
and cell streams and the deployment register and code budgets. Defaults
assume one row broadcast and one shared column vector. These counts are
estimates. The layout and alias checks are independent of the cost calculation.

## Binding the available AOT bodies

The five-field `dynamic_options` aggregate, `dispatch_2d` and
`preselect_dynamic` retain their original signatures and behavior.
They use r4g2, r4g4 and r6g2 with both unroll flags set. Their automatic
mode uses static region costs. In explicit mode, budgets are only hints
and have no effect. Width, layout, bounds, alias, independence and exact
tile checks apply regardless of any cost hint.

A scalar body is always required. For a different set, register
only the variants actually emitted and linked for this update. For example
the additional product body built here uses `{3,2,false,true}`.

~~~cpp
using namespace tiramisu;
runtime::dynamic_options base;
base.mode = schedule::policy::automatic;
base.contract = schedule::cell_contract::independent_dense_no_alias;
const auto variants = runtime::dynamic_variants::only({{3,2,false,true}, {4,2}});
const runtime::linked_dynamic_options options(variants,base);
auto fixed = runtime::preselect_linked_dynamic(domain,options);
auto result = runtime::dispatch_linked_2d(domain,inputs,output,fixed,callback);
~~~

The declaration is an owning snapshot. `only({})` means scalar only.
Both `options` and `fixed` can be passed to `dispatch_linked_2d`.
The linked request has no implicit conversion to or from the original
aggregate. A prepared request retains its immutable catalog. Moving
either a catalog or a request keeps both objects restricted to that set.
Construct another request to change the set.
Rows and groups must each be at least two and their product at most 24.
An invalid or duplicate key throws `std::invalid_argument` at construction.
Keys include both unroll flags. Equal scores keep the scalar first, then
ascending rows and groups and unrolled axes first, irrespective of link
order. The callback must map the entire key to its matching linked body
and use a scalar entry for every scalar path. See `extended.h` for an
example on a restricted set. The runtime cannot inspect callback code
or establish independence from a registration. A missing explicit key
is an error before any writes. No alternate body is silently substituted.

The linked API enforces resource limits for explicit and automatic requests. A malformed
resource description rejects either request. A legal but over-budget explicit
tile selects the scalar path. Automatic selection skips over-budget tiles.
In particular, a dynamic body uses one copy per unrolled row and group,
plus two bounded strip loops. An unrolled r4g2 therefore costs 10 units even
when a strip is empty. For example, a budget of nine can admit an exact
4×2 tile in the original automatic API and reject it in the linked API.
With residual strips a budget of ten can admit the same linked tile even
when a static plan would need more bodies. This affects non-default budgets.

For a repeated shape with the original interface, set automatic mode and
call `auto fixed = runtime::preselect_dynamic(domain, base)` once. Pass
`fixed` to `dispatch_2d` each time. Preparation records a schedule
preference. Every call rechecks the actual views, the independence contract,
complete tiles and any required thread-local V capabilities. Recalculate the
preference if the domain, linked set, budgets or contract change. Invalid automatic
planning arguments throw `std::invalid_argument` before any kernel call.
Creating a custom list may allocate. Subsequent ranking and preparation
use fixed local scratch space and do not allocate diagnostic strings or
regions on the heap. Packing still needs temporary buffers and reports
allocation failures with `-ENOMEM`. Both modes leave the original default
unchanged.

Padded rows, positive non-unit strides or overlapping read spans use a
packed scalar call. The packer copies the initial output only if requested
and scatters on success. Negative or zero strides on live views, overlapping
logical cells, oversized or invalid spans and possible read/write aliases
return errors. Empty outputs skip all access. Zero-size inputs need no live
data, but the low-level dense implementation receives non-null placeholders.
No callback is replayed after error. A failed direct call may have written
some output. The caller must not retry an in-place accumulation blindly.

From a fresh X100 and block build run `bash tests/riscv/extensions.sh dispatch`.
QEMU checks no V and VLEN 128/256/512 and actual linked entry paths. Run
`taskset -c "$cpu" ./check_dynamic` in the verified dispatch folder on K3.
Each architecture executes 3 examples × 21 shapes/layouts × 2 guard
placements × 5 requests × 2 consecutive updates. This is 1,260 checks,
including 120 no-op calls and 180 packed calls. Dyadic inputs make the
reference exact. Separate invalid metadata and post-write failure cases
must also pass. The three operators are product, a scaled update reading C,
and squared distance. The dynamic ABI is identical across all shapes.

The default command also runs 540 separate checks before printing the
original counts. To report only the new checks, run
`taskset -c "$cpu" ./check_dynamic --extended`. The cases use a
16×40 output, K=8 or K=0, three layouts, both guard placements and two
consecutive calls. Product, scaled product and distance distinguish
reversed K on their first call. A second product distinguishes fused
and separately rounded multiply/add. The remaining cases cover NaNs,
signed zeros, infinities, subnormal values and repeated seed-only updates.
NaNs are compared by classification and zero by sign. Every layout
checks untouched padding. Three product cases also use the separately
linked partially unrolled r3g2 body with explicit, automatic and prepared
requests. At VLEN 256 or 512 the report includes 204 vector calls, of
which 54 use that body, 156 dense scalar and 180 packed calls. Without
V or at VLEN 128 the counts are 360 dense scalar and 180 packed. The extra
object is excluded from the twelve-object timing experiment below.

## Measuring dispatch and symbolic kernels

The optional `dynamic-cost-v1` experiment freezes five inputs per operation
before timing. They cover a complete 48×96×64 rectangle, 37×71×53 with
two residual strips, 7×17×5, 5×7×11 with no full column group, and
19×37×17 with offset 2, column step 2 and row pitch 2×width+3. The five
cases are regression and engineering checks, outside the static holdout.
All six requests share an ABI and the 12 AOT objects from the correctness
test. They are original RV64GC, three explicit tiles, automatic on each
call and the same preference prepared once. An explicit request may run
the scalar implementation. `profiles.csv` records actual paths checked
in a separate untimed build at VLEN 256 and 512. The board must match it.

On a verified X100 in the dispatch directory, choose a new private directory
for logs. Use one eligible CPU, one Halide thread and no concurrent work.
Check each command's exit code. Only proceed to timing after all correctness
checks have succeeded.

~~~bash
set -euo pipefail
export HL_NUM_THREADS=1
mkdir samples
taskset -c "$CPU" ./bench_dynamic > samples/actual.csv 2> samples/verify.log
cmp profiles.csv samples/actual.csv
for i in 1 2 3; do
    taskset -c "$CPU" ./bench_dynamic --measure > "samples/$i.csv" 2> "samples/$i.log"
done
~~~

Every process checks all 90 decisions on exact dyadic data. Each request
gets three warmups, 24 balanced rounds and 16 calls per batch. Each call
uses one of 16 independent output buffers with identical initial data.
This includes descriptor construction, dispatch, any packing and the AOT
call. One-time preparation, resetting and verifying every destination and
its padding are outside the timed interval. The seeded operation reads
its own initial output exactly once per call. Its odd numerator over 32
keeps the output distinguishable from the seed at every position.
The board program checks
the actual device, pinning and governor. The QEMU checker refuses timing.

Use the driver digest from the trusted build log, verified profiles and
full source commit on the workstation. Each CSV has 2,160 observations.

~~~bash
python3 -I report-dynamic.py --commit "$SHA" --cpu "$CPU" --driver-sha256 "$DRIVER" \
    --pair samples/1.csv samples/1.log --pair samples/2.csv samples/2.log \
    --pair samples/3.csv samples/3.log > report.csv
~~~

The separate threads.cpp check shares the same preselected requests across
two callers. Its RV64GC driver simulates per-thread Linux capability and
V-state responses, including current versus next-exec policy, and uses
the QEMU vlenb CSR only when permitted. It checks dispatch decisions and
query counts. The numeric and protected-page cases use the actual AOT
objects in check_dynamic.

Preserve all samples, return statuses, system snapshots and per-file
digests. Repeat with fresh processes in another directory. The reporter
provides paired time ratios within each round, within-process MAD and
median and MAD over process medians. Compare preselection separately with
per-call ranking. There was no older symbolic RVV variant for this ABI.
Do not mix these observations with the static workloads or use them to
enable automatic selection by default.
