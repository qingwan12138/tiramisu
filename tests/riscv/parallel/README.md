# Explicit X100 output-block parallelism

This Linux C++17 application computes dense FP32 C = A B. Each worker runs
serial Tiramisu AOT slabs of 96 rows with 128 output columns and K = 96.
Workers share a read-only B. They own disjoint complete rows of C, preserve
the generated order of K and construct private Halide buffer descriptors.
The program links the standard kit's wide plain scalar and RVV objects,
both NoRuntime, with the RV64GC runtime from gemm_plain_scalar.o.
Its new dispatch API is opt-in. Existing callers retain their original
single-thread behavior.

## Runtime audit and scope

Tiramisu's computation::parallelize resolves a variable to a loop level in
src/tiramisu_core.cpp. The parallel tag records a computation name and depth.
function::should_parallelize in src/tiramisu_function.cpp matches that pair.
src/tiramisu_codegen_halide.cpp also checks membership of the current
ISL subtree before emitting a Halide ForType::Parallel loop. The caller
must establish independence and tag the final loop after reordering.

Halide 14's HalideRuntime.h exposes global thread-count and parallel-task
hooks. A thread count alone cannot prove which CPUs will execute a kernel or
whether all workers have checked their vector state before the first write.
The separate parallel_audit process builds a tagged 37 by 71 integer
operation for RV64GC, checks the resulting runtime reference during the
build, and requests 1, 2 and 1 threads from the default Halide pool while
checking each result. This establishes functional behavior of the marker.
It does not measure simultaneous occupancy. Only the audit changes its own
Halide pool size. The X100 application uses one external team around serial
kernels. Its build rejects nested parallel-runtime references.

## Using the installed interface

Compile the caller with C++17, -pthread, -march=rv64gc, -mabi=lp64d and
-fno-lto. Include <tiramisu/riscv_parallel.h>. For example, after defining
two callbacks with the signature int(tiramisu::runtime::block_range), use

~~~cpp
using namespace tiramisu::runtime;
auto candidates = x100_cpus();
std::vector<int> requested;
if (thread_count > 0 && thread_count <= candidates.size())
    requested.assign(candidates.begin(), candidates.begin() + thread_count);
auto result = parallel_x100_blocks(blocks, requested, serial, vectorized, 2);
if (result.status) return result.status;
~~~

Each CPU ID requests one worker. Each callback processes [begin,end) and
uses the zero-based worker index for private state. The callback object is
shared. Keep the input buffers, policy and caller's affinity stable during
the call. Require independent output blocks, disjoint inputs and outputs,
thread-safe kernels and no nested pool. Keep any dependent phases serial.
The serial callback runs on the caller for all blocks on fallback. Pass
an empty CPU list to force it. The minimum blocks per worker is a caller
policy, default 1. This application uses 2 to avoid tiny partitions. This is
a structural cutoff, with no claim of an optimal performance crossover.

Discovery intersects Linux's active inherited mask with readable online
state and the exact NUL-terminated spacemit,x100 device-tree token. A CPU
without an online attribute can still qualify through the active mask and
successful pin. CPU IDs must fit cpu_set_t. Each fresh worker checks its
own inherited mask, pins only itself, verifies the singleton mask and
current CPU, then checks the model and rvv_bits() on that thread. The
existing HWCAP, current V policy and vlenb order remains unchanged.
All workers must report exactly 256 usable bits and pass the barrier.
An empty workload returns immediately. Empty or duplicate selections,
a short job, startup failure or rejected preflight take the serial path.
A partial launch cancels and joins its workers before fallback.

After release each worker checks its binding before and after running.
Any kernel error, unexpected affinity change or exception returns a
failure. Output may be partial. Discard it before any explicit retry,
especially for updates with an initial value. No automatic replay occurs.
As for any userspace pinning policy, external hotplug or policy changes
during a kernel cannot be made safe by boundary checks alone.

## Build and check

From a clean Ubuntu 24.04 x86-64 build environment as in ../X100.md run

~~~bash
JOBS=2 bash tests/riscv/build-kit.sh x100
bash tests/riscv/parallel/build.sh "$PWD/build/parallel"
~~~

The second argument must name a new absolute directory. The script verifies
the installed headers and matching standard kit, runs native threading and
analysis tests, checks the scalar audit, ELF attributes and linked entry
points, and runs correctness-only QEMU tests with V off and VLEN 128,
256 and 512. A separate QEMU binary checks each thread's actual vector
state without claiming a K3 model and rejects --measure. It also forces
one worker's rejection and verifies scalar results with no RVV callback.
The board binary has no device-tree override. QEMU with V off must exercise
its scalar path and exit 77. Keep the whole build directory for the
symbol table, disassembly and QEMU translation log.

The native runtime test covers changing team sizes, disjoint concurrent
jobs, maximum-size partition arithmetic, failed launches, probe exceptions,
kernel errors, changes after release and the prohibition on replay. Linux
also checks the caller's mask before and after a child pins itself.

## Board verification and optional timing

Check the commit and outer package digest against the trusted build log.
On the authorized board enter the verified board directory with its
inherited CPU mask intact. Use an empty private output directory. Run

~~~bash
export HL_NUM_THREADS=1
./parallel_audit
./parallel_gemm 2> verify.log
~~~

Expect exit zero and the final marker PASS: X100 parallel GEMM on stderr.
An unsuitable board runs a scalar check and exits 77. A failed numeric,
worker or configuration check exits 1. A usage error exits 2.

The matrix uses ascending prefixes of the allowed, online, successfully
probed X100 set for 1, 2, 4 and all eligible cores, skipping unavailable
sizes and duplicates. The checks cover exact and fractional inputs with
read-only mappings, both guard-page placements, a NaN output sentinel,
two consecutive invocations, uneven partitions, an excluded CPU when
available, a small-job fallback, 32 team restarts and two concurrent
callers with independent data. The fractional tolerance uses a double
reference and an operation-count bound on the sum of absolute products.
Each slab also alternates rows with a cancellation sequence at the
beginning or end of K. Adding 1 to 2^24 in FP32 rounds back to 2^24
under round-to-nearest-even. Subtracting 2^24 and adding a small
row-specific integer must give precisely that integer. This test can
detect reassociation that a well-conditioned input would miss.

Only after verification on an idle physical board collect independent
processes. Preserve raw logs, exit codes, timestamps, binary and package
digests, and before/after system snapshots with the private results.

~~~bash
set -euo pipefail
umask 077
mkdir measurements
for i in 1 2 3; do
    ./parallel_gemm --measure > "measurements/$i.csv" 2> "measurements/$i.log"
done
~~~

On the workstation, use Python 3.9 or newer with the verified full Git SHA.
Set KIT and DRIVER to the expected SHA-256 digests of X100-SHA256SUMS and
driver-inputs.txt from the trusted build. The example assumes an inherited
CPU mask of 0 through 7, all eligible, and CPU 8 as the first excluded ID.
Use the corresponding values from the recorded mask and hardware inventory.

~~~bash
python3 -I verify-log.py --self-test
identity=(--commit "$SHA" --kit-sha256 "$KIT" --driver-sha256 "$DRIVER" --cpus 0,1,2,3,4,5,6,7)
python3 -I verify-log.py "${identity[@]}" --excluded 8 verify.log
for i in 1 2 3; do
    python3 -I verify-log.py "${identity[@]}" --excluded 8 \
        --samples "measurements/$i.csv" "measurements/$i.log"
done
python3 -I report-parallel.py --self-test
python3 -I report-parallel.py --strict "${identity[@]}" measurements/{1,2,3}.csv
~~~

The log check requires the complete ordered matrix, both fallback checks,
restarts, concurrent callers and final success. It rejects unexpected
diagnostics, including failed CPU probes. With --samples it also checks
every raw batch via the adjacent report-parallel.py and matches the run ID,
CPU order, kernel, governors, validation of both inputs and the final CPU
probes. Keep the two trusted scripts together. Confirm actual hardware
and zero exit status independently.

Use --strict for scaling reports. It requires the trusted kit and driver
digests, expected CPU list, at least three distinct processes, multiple
CPUs, and known kernel and governors. It exits with an error before
printing any CSV when these conditions fail. Omitting --strict permits
smaller diagnostic series and reports missing prerequisites on stderr.
Both modes reject malformed data, changed environments, repeated run
IDs and copies of a full elapsed-time series under different IDs.
The scaling reporter reads only the CSV files. Check each paired log
with verify-log.py as shown above before using the aggregate rows.

The driver-inputs.txt manifest binds the driver,
two kernels and runtime objects, flags, compiler and linker versions.
Check the final executable hashes in build-info.txt separately against
the verified package. Each parallel-v1 record
includes CPU order, kernel release, governors in CPU order, standard kit
digest, driver digest, process identity, seed, shape and batch details. The two workloads
use 2 and 8 times max(8, eligible CPUs) slabs. With eight CPUs this gives
M = 1536 and 6144. The program verifies each timed input before three
warmups per variant and 24 balanced, rotated rounds of 16 calls per batch.
Each correctness call, warmup and timing batch starts with a fresh NaN
output sentinel. The driver checks all output elements after each of
these units. It excludes the reset and check from elapsed batch time.
Elapsed wall time includes launch, affinity, preflight, synchronization,
private descriptors, kernel execution and join. Each worker_ns field is
the sum of that worker's active callback times across the batch. Sample
count is 48 times the number of distinct thread counts.

For each shape the reporter computes median call time and median absolute
deviation (MAD), paired T1/Tp within each round, efficiency T1/(p Tp),
throughput 2MNK per median nanosecond in GFLOP/s and maximum divided by
mean active worker time. A value of one means balanced active time.
Aggregate rows give each process median equal weight and show between-run
MAD. The reporter rejects missing, duplicated, reordered or mismatched
samples. File checks cannot establish hardware provenance. Keep slow runs
and interpret speedups only within this driver, workload and verified
environment. Disable the experiment by omitting this API or passing an
empty CPU list.
