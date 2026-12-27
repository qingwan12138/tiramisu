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
The builder checks binding, types, initial schedule and reserved names. Use
a separate generator process. See `generator.cpp` for the complete installed
header example. The static checked API still rejects symbolic domains.

`runtime::dispatch_2d` accepts views with base, actual allocation capacity,
element offset, outer/inner extents and positive strides. Each read descriptor
projects two axes of (row, column, reduction, unit). A call validates shapes,
address bounds, injectivity and overlap before any writes. The storage owner
guarantees allocation lifetime, capacities and the initial-value contract.
Dense means unit column stride and row stride equal to logical width.
The fast path needs 32-byte aligned origins, independent cells, a complete
tile, at least two ordered reduction steps, and usable VLEN >= 256 on this
thread. Pin to compatible CPUs. Options default to the original scalar path.
Automatic mode ranks only prebuilt complete tiles. It never runs benchmarks.
Set `dynamic_options::resources` to the expected number of row, column
and cell streams and the deployment register and code budgets. Defaults
assume one row broadcast and one shared column vector. This is a hint.
The layout and alias checks are independent of the cost calculation.

For a repeated shape, set `options.mode = schedule::policy::automatic` and
call `auto fixed = runtime::preselect_dynamic(domain, options)` once. Pass
`fixed` to `dispatch_2d` each time. The result contains only a schedule
preference. Every call rechecks the actual views, the independence contract,
complete tiles and any required thread-local V capabilities. Recalculate the
preference if the domain, budgets or contract change. Invalid automatic
planning arguments throw `std::invalid_argument` before any kernel call.
Preparation may allocate. Direct dispatch reports allocation failures with
`-ENOMEM`. Both modes leave the original default unchanged.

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

Preserve all samples, return statuses, system snapshots and per-file
digests. Repeat with fresh processes in another directory. The reporter
provides paired time ratios within each round, within-process MAD and
median and MAD over process medians. Compare preselection separately with
per-call ranking. There was no older symbolic RVV variant for this ABI.
Do not mix these observations with the static workloads or use them to
enable automatic selection by default.
