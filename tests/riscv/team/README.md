# Reusing an explicit X100 team

Include <tiramisu/riscv_team.h> in a C++17 caller compiled for RV64GC,
LP64D with -pthread and -fno-lto. Choose a CPU list explicitly. The
existing parallel_x100_blocks entry point still launches a fresh team for
each top-level parallel call. Existing serial callers keep their defaults.

~~~cpp
using namespace tiramisu::runtime;
x100_team team(requested_cpus);
for (auto &job : jobs) {
    auto result = team.run(job.blocks(),
        [&](block_range r) { return job.scalar(r.begin, r.end); },
        [&](block_range r) { return job.rvv(r.begin, r.end, r.worker); },
        2);
    if (result.status) return result.status;
}
~~~

Each serial and vector callback takes one block_range and returns int.
A team copies a fixed, ordered list of distinct CPU IDs. One sleeping worker
owns each slot. Slot i executes on requested_cpus[i]. The team starts
lazily at the first eligible call. A balanced half-open partition gives
the first few slots one extra block when needed. No reduction dimension
is partitioned by this API.

## What the caller guarantees

Use independent output blocks, distinct destinations, no read/write
overlap and private mutable state for each worker. Worker indices are
local to one invocation. Concurrent submissions must have independent
storage. All workers invoke the same callback object. Use thread-safe
serial kernels, and keep code, buffers and captures live until run returns.
Do not depend on arbitrary persistent thread-local state or mutate a
worker's affinity, vector policy or the team's lifetime in a callback.
Avoid worker-local cleanup that waits on another submission.

The caller and assigned CPUs must remain compatible throughout the job.
Keep CPU masks and vector policy stable during each call. Use the same
Linux cpuset and resource domain for the team's lifetime. Restrict the
calling process to compatible CPUs on heterogeneous hardware. The runtime
does no CPU reservation. Device hotplug or arbitrary policy changes during
an instruction stream cannot be made safe by boundary checks alone.

Concurrent top-level calls on one team are serialized. Different teams
can run concurrently. A direct synchronous call back into the same team
uses the nested serial body on that thread. Nested parallel launches fail
preflight and return parallel_path::preflight with the serial status.
This preserves the existing six parallel_path values and result layout.
The team checks its submitter and active workers before waiting, even
across shared libraries with separate thread-local flags. Build both
modules against the same SDK and C++ ABI.

Calls into another team or parallel_x100_blocks use the callback flag.
They take the nested serial path only when both sites share that flag.
Avoid cross-team nesting through independently loaded or hidden modules.
The serial body must be valid on the calling thread. Asynchronous cycles,
waiting for work on the same busy team from another thread, destruction
during run and reuse across fork are outside the contract. Join submitting
threads before destroying the team. Destruction joins all sleeping workers.

## Checks and failures

* An empty domain returns success without entering a callback. The cutoff
  is a caller policy on the minimum number of blocks per worker, default
  one. A small job takes the serial path. An empty or invalid CPU list
  also falls back to serial.
* On each eligible call the submitting thread must still be allowed every
  requested CPU and have usable VLEN 256. A restricted submitter cannot
  borrow workers from a wider mask. Every new worker pins only itself
  within its inherited mask. All workers check their own binding,
  online state, exact X100 device-tree token, current V policy and usable
  VLEN 256 every round. They follow the HWCAP, V-state and vlenb sequence.
  No thread enables V or widens its affinity.
* Workers restore the submitting thread's floating-point environment and
  verify its effective rounding mode before release. Flags raised by a
  worker are not merged onto the submitting thread. Changing rounding
  modes does not confer new numerical guarantees on the generated kernel.
* No vector callback starts before the entire team has approved the job.
  A partial launch is cancelled and joined. A worker preflight failure
  retires the team before serial fallback. Callers rejected before waking
  the workers leave a dormant team intact. Construction may allocate and
  throw. A failure to launch workers inside run takes the startup fallback.
* After release, workers recheck binding and V availability at callback
  boundaries. A failed kernel, exception or lost binding may leave partial
  writes. The team retires and returns the kernel status, -ECANCELED or
  -EIO, choosing the lowest failing slot if necessary. No callback is
  retried. Discard or restore the output before any application retry.
  A subsequent valid job may start new workers. Inspect path, status and
  workers on every return.

## Build and verification

From a clean Linux checkout after the standard X100 build, use a new
absolute output directory. The script verifies the installed headers,
standard kit, serial NoRuntime kernels, RV64GC caller, single runtime and
linked entry paths. It runs native fault, reuse, concurrency and rounding
tests for the new team along with the original threading regression.
The host suite also checks queued failures and direct recursion from
both a serial fallback and worker callbacks through a hidden shared library.

~~~bash
bash tests/riscv/team/build.sh "$PWD/build/team"
~~~

A separate QEMU checker tests real per-thread vector capability with V off
and VLEN 128, 256 and 512. It exercises both the exact width condition and
the same AOT body's compatibility with wider V implementations. One worker
is deliberately denied after a successful call. This checker cannot time
jobs or identify an X100. The board executable has no policy override.
On an unsuitable device it verifies scalar output and exits 77.

Use a verified private board folder on an idle K3. Check the package,
binary, driver and standard kit hashes against the build log before use.
Keep the inherited mask for this process. The checking program restricts
only its own child threads and verifies the caller mask on return.
It exercises ascending and cyclically shifted worker orders, six workers
when available, a non-contiguous reversed subset when available, both
guard placements, ordered cancellation, exact and fractional data,
simultaneous callers on shared and disjoint teams, exclusion after warmup,
small work, partial failures, recovery and no replay.

~~~bash
set -euo pipefail
export HL_NUM_THREADS=1
sha256sum -c SHA256SUMS
./check_team > verify.out 2> verify.log
~~~

Check exit status zero and the complete log before timing. Use the
trusted source commit, X100-SHA256SUMS digest, driver-inputs.txt digest
and actual ascending allowed X100 IDs on the workstation.

~~~bash
id=(--commit "$SHA" --kit-sha256 "$KIT" --driver-sha256 "$INPUTS" --cpus "$CPUS")
python3 -I report-team.py --verify-log verify.log "${id[@]}"
~~~

## Paired wall time and callback accounting

Both methods link the same two wide AOT objects and one RV64GC runtime.
A slab has 96 rows, N=128 and K=96. For u=max(8, allowed X100 count) the
two regression inputs contain 2u and 8u slabs. Freeze the new 4u+3 case
before seeing performance. It checks a different shape with a remainder.
Keep it outside any tuning set. The cutoff stays at two slabs per worker.
Eligible counts are the distinct prefixes of size 1, 2, 4 and all. The
second mapping rotates the order of a given prefix one place to the left.
It uses the exact same CPU set, and is omitted for a single worker. No
CPU ID, shape or winning thread count is selected by the library.

Make two separate collections on an idle board, each with three fresh
processes. Preserve all exit codes, private raw files, per-file digests,
environment and before/after load, thermal and frequency snapshots.
Reconfirm availability between collections. Keep the same mask and
governors. Run sequentially.

~~~bash
set -euo pipefail
export HL_NUM_THREADS=1
for phase in first retest; do
    mkdir "$phase"
    for i in 1 2 3; do
        ./check_team --measure > "$phase/$i.csv" 2> "$phase/$i.log"
    done
    (cd "$phase"; sha256sum *.csv *.log > SHA256SUMS)
done
~~~

Every method starts with one separately recorded first call and three
warmups. The 24 rounds form 12 pairs. Rotate the thread-count groups and
the variants within each group between pairs. In the second round of each
pair, keep each slot's CPU list fixed and exchange the two methods.
Reverse the whole order for the next pair, then advance the rotation.
Each method leads 12 times for every worker count and mapping. The two
methods have identical position histograms. All variants have the same
mean position. The two mappings do not exhaust all CPU permutations.
Every batch uses 16 independent freshly poisoned outputs. All outputs and
guard regions are checked outside timing. There are 1,008 batches per
process with eight eligible CPUs. Both methods use the same arrays and
per-callback timestamp instrumentation within this driver. Do not merge
these observations with parallel-v1, which used a single reset per batch.
Team construction and destruction are outside timing. The first call
includes lazy startup and is descriptive. First calls are not balanced
steady-state samples.

For each individual invocation the worker slots record their observed CPU
and wall-clock interval around the actual AOT callback. The driver checks
CPU order, all statuses and the exact timing identity. The sum of before
(first callback start minus dispatch start), active (union of all callback
intervals), gaps (uncovered time inside their envelope) and after (dispatch
return minus final callback end) equals elapsed. Start skew is the spread
of worker start times. Wall intervals include preemption. Time outside
callbacks includes scheduling, preflight, synchronization and measurement
overhead. No field isolates a single system call or proves a hardware
cause. Worker times are reported in CPU order.

On the workstation verify both SHA256SUMS files, the log/CSV pairs and
the two groups together. Pass each group in chronological order. A backward
wall-clock step can invalidate the lower bound on consecutive run starts.
Keep the affected files and collect a fresh series in that case. A single
pair may be checked separately.

~~~bash
python3 -I report-team.py --pair first/1.csv first/1.log "${id[@]}"
python3 -I report-team.py --verify-log verify.log --first first --retest retest \
    "${id[@]}" > comparison.csv
~~~

A row compares fresh / reuse in the same round, shape, worker count and
CPU order. A value above one favors reuse. Each process contributes its
median ratio and median absolute deviation (MAD). Each phase reports the
median across three processes, the median within-process MAD and the MAD
of process medians. Time columns are per call in nanoseconds. Additional
columns show same-method T1/Tp, efficiency, throughput, active-worker
imbalance, and ascending / current order within the same method. Component
medians need not sum to the median elapsed time.

Before collection, define a repeatable change as both phases having all
three process medians on the same side of one, agreement between the two
method orders and a median difference from one greater than twice the
larger of the two MAD measures. Report slower and noisy cases as well.
This is a descriptive engineering rule. Retain explicit selection and
the existing serial default regardless of these particular workloads.
