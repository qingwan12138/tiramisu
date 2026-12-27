# CPU AOT support and validation

The supported workflow builds generators on x86-64 Linux, emits Halide C
interfaces and ELF objects, and links a standalone Linux executable.
Tiramisu, ISL and the compiler part of Halide stay on the host. LLVM emits
standard RISC-V instructions. All new policies are opt-in. Existing CPU
programs can keep the overloads without a target.

## Build profiles

| Use | Isolated x86-64 host | Code that can run on the target |
| --- | --- | --- |
| [Portable AOT](README.md) | Ubuntu 22.04, Clang/LLVM 13, pinned Halide 14 | RV64GC Linux, little-endian ELF64 LP64D, no V requirement |
| [X100 AOT](X100.md) | Ubuntu 24.04, Clang/LLVM 14, private patched export of the same Halide | RV64GC controls plus RVV 1.0 with Zvl256b, LP64D |
| [Optional prototypes](x100-micro/README.md) | Clang 18 for a separate intrinsic check in the X100 build | Independent RVV experiment with a raw pointer interface |
| [Upgrade assessment](toolchain/README.md) | Ubuntu 24.04, LLVM 18, unmodified Halide 18.0.0 | Probe only. Keep the production compiler and dependencies unchanged. |

This scope excludes RV32, bare metal, other ABIs, GPU, MPI, JIT, native
compiler bootstrap on a board and vendor-specific extensions. No target
hardware performance is inferred from emulation. Differences between
compilers, ABIs, drivers and floating point contracts preclude combining
their speed ratios.

### Clean installation

Use separate fresh checkouts of a single full commit for the two profiles.
The original x86 tests use AVX and SSE4.1. Start in a disposable environment
with the package lists in [the workflow](../../.github/workflows/riscv.yml).
Install Clang 18 alongside LLVM 14 for the full X100 sequence below.
The basic X100 kit alone does not require it. The block build includes
the intrinsic test and supplies inputs to selection and dynamic dispatch.
Do not export `HL_LLVM_ARGS`, `HL_TARGET` or a cached installation into the
build. Keep the install trees together.

~~~bash
git clone --branch riscv --single-branch https://github.com/qingwan12138/tiramisu.git cpu-aot
cd cpu-aot
git checkout --detach "$SHA"
test "$(git rev-parse HEAD)" = "$SHA"
test -z "$(git status --porcelain)"
unset HL_LLVM_ARGS HL_TARGET RISCV_CACHED_PREFIX
# In the scalar checkout only
JOBS=2 bash tests/riscv/build-kit.sh scalar
JOBS=2 bash tests/riscv/coverage/scalar.sh
~~~

The second command tests all 149 portable CPU cases and all 104 matrix
cases independently on the host and RV64GC. It uses the installed,
unpatched toolchain and creates `build/riscv/portable/portable-rv64gc.tar.xz`.
See the [scalar kit instructions](README.md#extended-scalar-coverage).

In the separate X100 checkout at the same SHA run

~~~bash
set -euo pipefail
unset HL_LLVM_ARGS HL_TARGET RISCV_CACHED_PREFIX
export JOBS=2
bash tests/riscv/build-kit.sh x100
bash tests/riscv/block-aot.sh
bash tests/riscv/extensions.sh planner matrix dispatch parallel selection team legacy legacy-x100 large ordered-output
~~~

On a disposable non-root Linux host with OpenSSH client and server
installed, run the pipe transport test separately. It uses a simulated
inventory and temporary identities, with no network listener. Leave
`RUNNER_TEMP` unset to use a private directory under the user's home.

~~~bash
bash tests/riscv/test-k3-kit.sh build/rvv-x100/ready --openssh
~~~

Both jobs check the pinned Halide gitlink
`07dddb7309647145344deceac65069448f515138` and archive the corresponding
`3rdParty/isl` tree. The X100 job applies
[the patch](../../utils/rvv/halide14-x100.patch) in a private export with
zero patch fuzz. It requires an X86 and RISCV enabled LLVM. The generator
and installation go into `build/` and `build/host-install/`. Dependencies
go into `build/riscv/prefix/` or `build/rvv-x100/prefix/`. A normal hosted
build can restore a matching prefix. The push commit marker `[fresh-deps]`
bypasses both restoration and saving of the dependency caches.

### Use the installed compiler

An [external CMake project](external/README.md) can import
`Tiramisu::tiramisu` from the installed CPU SDK. Keep the generator's C++
headers and shared library together and rebuild the generator when upgrading.
The C++ class layout can change across source revisions. The generated C
interface uses Halide buffer descriptors on the target.

[stencil_generator.cpp](stencil_generator.cpp) and
[installed.sh](installed.sh) form an external example. From the X100
checkout, this compiles the example with installed headers and runs its
cross-linked checks. Use a new output directory.

~~~bash
bash tests/riscv/installed.sh "$PWD/build/host-install" \
    "$PWD/build/rvv-x100/prefix" x100 "$(mktemp -d)"
~~~

A generator includes `<tiramisu/tiramisu.h>`. Select one of these typed
targets for each fresh generator process. Give each generated function a
different name with `tiramisu::init`. Keep role, rank, layout and argument
order identical across variants.

~~~cpp
using T = Halide::Target;
T portable(T::Linux, T::RISCV, 64);
T vector = tiramisu::spacemit_x100_target();
vector.set_feature(T::NoRuntime);
for (auto *target : {&portable, &vector}) {
    target->set_feature(T::StrictFloat);
    if (!tiramisu::supports_riscv_cpu_target(*target)) return 1;
}
// In the vector process, after binding the computation to src and dst
tiramisu::codegen({&src, &dst}, "vector.o", vector);
~~~

Use the vector factory only with the X100 build. A generator targeting
RV64GC alone needs only `portable`. The compiler checks OS, architecture,
bit width, backend, feature set and scheduling width. The RISC-V profile
accepts only RVV, NoRuntime, LargeBuffers, StrictFloat, Debug, NoAsserts and
NoBoundsQuery as optional feature flags. Bounds and ABI obligations remain
with the caller. Do not opt out of checks to get a failing application to
run. A known mismatch between loop extent and vector tag width is an
error. RVV target-width tags compare the dynamic schedule prefix at
lowering for every tagged stage, including for fusion and equal-width
axis swaps. This conservative check also includes the iteration domain
and parameter context. Finish specialization and outer loop shifts first.
Integer-width tags also check their saved coordinates on RVV targets.
A later split of a strictly inner loop may partition the statement if
the tagged prefix still matches and the new map is a subset. An outer
unroll that only partitions an existing tile may retain an inner tag if
the two domains are disjoint and their coordinate maps reconstruct the
exact original prefix. A real outer split still moves the tagged axis.
An unproven vector extent or
mismatched unroll factor preserves the actual extent and skips the requested
transformation. Apply interchanges and tiles before final tagging.

The target-width vectorization overload chooses 32/16/8/4 lanes for
8/16/32/64-bit elements on X100. It only requests a schedule. It cannot
prove arbitrary dependences. An unchanged schedule compiled for RVV can
still contain vector instructions. For a non-V fallback always emit an
independent RV64GC object. Compile the dispatcher without V or LTO and link
one RV64GC runtime. Use NoRuntime on all other objects. Check the final
executable as well as the objects.

~~~bash
riscv64-linux-gnu-g++ -std=c++17 -O2 -march=rv64gc -mabi=lp64d \
    -static -fno-lto -Ibuild/host-install/include -Ibuild/rvv-x100/prefix/include \
    caller.cpp portable.o vector.o -pthread -ldl -lm -o application
riscv64-linux-gnu-readelf -hA portable.o vector.o application
~~~

Here `caller.cpp` is the application's RV64GC driver. It may use
`tiramisu::runtime::select_x100_kernel(scalar, vector)` from
`<tiramisu/riscv_runtime.h>` with two non-null functions of identical type.
Probe on the calling thread, keep the thread on compatible CPUs, and avoid
RVV metadata calls or static initializers before dispatch. The runtime reads
Linux HWCAP first, then the current thread's V permission, then `vlenb`.
An unsupported policy query (EINVAL) retains the older HWCAP rule.
Permission failures, disabled V, missing V and VLEN below 256 choose
scalar. The generic vector path can run on wider devices. Hardware X100
reports require a verified device-tree token and exactly 256 bits.

### Manual storage maps

Leave automatic data mapping enabled when accesses use iteration
coordinates. If you call `global::set_auto_data_mapping(false)`, specify
accesses in the coordinates of the schedule after removing its leading
redundancy dimension. For example, the schedule
`{writer[i]->writer[0,0,i,0]}` takes a manual access such as
`{writer[a,i,b]->dst[i]}`. The map must use the scheduled tuple and
select a single address for each executed point. The installed
`target-contract` test checks valid maps, rejects a one-coordinate
manual input and rejects multiple output addresses before emitting AOT
files. Callers still need to ensure the access covers each executed point
and stays within the supplied buffer.

## Policies and coverage

| Facility | Contract and independent checks |
| --- | --- |
| [Frozen legacy suite](coverage/legacy/README.md) | [199 numbered entries](coverage/legacy/cpu-v1.csv), 149 applicable host, RV64GC and separately retargeted X100 tests. Every exclusion has a reason and restoration condition. Legality-only checks are marked separately. |
| [CPU lowering and large buffers](large/README.md) | 64-bit dense loads and stores, signed loop iterators, mixed-width parameters, affine offsets, ordered tails and scoped temporaries. Shape limits and ISA guards are checked separately. |
| [Ordered output chains](ordered-output/README.md) | Independent output cells, FP32 and FP64, with ordered reductions and staged consumers. Verify full vectors, half vectors and scalar tails. |
| [Operator matrix](coverage/matrix/README.md) | [104 cases](coverage/matrix/cases.csv) per configuration. Host x86-64, RV64GC with V off and VLEN 128, X100 with VLEN 256 and 512. Both scalar and vector paths on an eligible board. |
| [Checked register planner](planner/README.md) | Installed C++17 template. Static dense 2D FP32, single ordered self-update, bounded affine reads, explicit caller contract, checked partition and conservative fallback. |
| [Symbolic applications](dispatch/README.md) | Trusted update builder and validated runtime views. Separate scalar object, complete tiles and two non-overlapping strips. Positive strides can use packing. Unsupported aliases fail before the call. |
| [Static selection](selection/README.md) | Original, explicit and automatic policies, deterministic ranking, optional versioned offline record. Compare 88 objects on 11 shapes with the same StrictFloat contract. Five held-out shapes. |
| [Parallel blocks](parallel/README.md) | Opt-in output partition, one level of parallelism, per-worker preflight and pinning. No replay of partial output. The original single-thread path remains available. |
| [Reusable team](team/README.md) | Optional persistent workers with a common preflight before each batch. The verifier checks that both parallel drivers link the same scalar, vector and runtime objects. |
| [Earlier register-block control](REGISTER-BLOCK.md) | Six shapes, six requests per shape, separate numerical contract. The compatibility header forwards to the installed implementation. |

The checked planner requires `StrictFloat` on all comparable variants.
This avoids reassociation of ordered floating reductions, including
residual scalar loops. The older pipeline and legacy control can contract
or reorder operations. See the matrix for the exact IEEE cases, numeric
bounds and negative tests. The public planner is a generator abstraction.
It accepts a restricted expression subset and requires caller guarantees
on future layouts, aliasing and callback purity. It does not rewrite
arbitrary pipelines. Do not resume a partially constructed generator after
an exception. Recreate it from the original definition in a fresh process.

## Verify the packages

Check the Actions run ID, full head SHA and the archive digests from the
trusted job records. Extract the artifact ZIPs in separate directories.
The scalar archive is `rv64gc-lp64d.tar.gz`. The X100 kit has eight files
including `K3-SHA256SUMS`. Its digest differs from the inner manifest and
the ZIP hash. The block archive has a separate sidecar and manifest.
The `cpu-applications` artifact has `board.tar.xz` and `evidence.tar.xz`,
each with its own digest. Use the matching checkout's Python 3.9+
checker and the two distinct trusted SHA-256 values.
Keep the matching checkout's `dispatch/report-dynamic.py` next to the
checker in its original subdirectory for the dynamic path checks.

~~~bash
python3 -I tests/riscv/check-apps.py "$APPS/evidence.tar.xz" \
    --commit "$SHA" --digest "$EVIDENCE_DIGEST" --evidence
python3 -I tests/riscv/check-apps.py "$APPS/board.tar.xz" \
    --commit "$SHA" --digest "$BOARD_DIGEST"
python3 -I "$KIT/k3.py" --check --commit "$SHA" --digest "$KIT_DIGEST"
~~~

A failed job may include diagnostic evidence. Require a successful build
and a matching board package before deployment. Use a private transfer,
recheck all digests on receipt, and follow [the standard kit](X100.md)
and [block guide](REGISTER-BLOCK.md). On the board, with `CPU` chosen by
`--probe` and a fresh directory, run

~~~bash
set -euo pipefail
umask 077
export HL_NUM_THREADS=1
bash "$KIT/k3.sh" --check
bash "$KIT/k3.sh" --probe
bash "$KIT/k3.sh" "$CPU"
printf '%s  %s\n' "$BOARD_DIGEST" "$APPS/board.tar.xz" | sha256sum -c -
mkdir applications
cd applications
tar -xJf "$APPS/board.tar.xz"
sha256sum --strict --quiet -c SHA256SUMS
test "$(head -n 1 build-info.txt)" = "Tiramisu $SHA"
taskset -c "$CPU" bash legacy/run.sh
taskset -c "$CPU" bash legacy-x100/run.sh
taskset -c "$CPU" large/wide_rv64
taskset -c "$CPU" large/wide_x100
taskset -c "$CPU" ordered-output/check_ordered_output
taskset -c "$CPU" bash matrix/run.sh
taskset -c "$CPU" planner/check_planner
taskset -c "$CPU" planner/check_ordered
taskset -c "$CPU" planner/check_search
taskset -c "$CPU" dispatch/check_dynamic
taskset -c "$CPU" dispatch/check_dynamic --extended
taskset -c "$CPU" dispatch/bench_dynamic > ../paths.csv 2> ../paths.log
cmp dispatch/profiles.csv ../paths.csv
taskset -c "$CPU" selection/select_compare
taskset -c "$CPU" parallel/parallel_audit
parallel/parallel_gemm 2> ../parallel.log
team/check_team > ../team.out 2> ../team.log
sha256sum --strict --quiet -c SHA256SUMS
~~~

Use absolute paths for `KIT` and `APPS`. Preserve each command, exit code,
stdout and stderr separately with environment snapshots and hashes. Keep
the inherited CPU mask intact for the parallel application. Verify exact
ordered results with the matching module checkers. Run performance tests
serially on idle hardware only after correctness passes. Use the module
guides for the frozen rotation, warmups, paired ratios, median absolute
deviations and independent retests. Never enable an automatic policy on
the strength of a single result. Preserve slow samples.

## Failure handling and rollback

| Symptom | Action |
| --- | --- |
| Build profile or artifact mismatch | Stop. Confirm the gitlink, ISL tree, private patch, compiler version, full SHA, package digest and application manifest. Rebuild from an empty checkout. |
| Exit 77 | Inspect the allowed mask, online status, compatible token, V permission and width. Keep unsupported runs out of performance tables. Check the independent scalar package. |
| Exit 2 or 127 | Check arguments, architecture, executable mode and availability of required command-line tools. |
| SIGILL | Keep the binary, target flags, fault log and entry disassembly. Recheck the dispatcher, shared runtime and actual host or target ISA. |
| Guard fault, wrong output or callback error | Save the input, IR, assembly and first failing case. Discard partial output before rerunning on an independent reference. Never blindly replay an in-place update. |
| Unstable or negative paired gain | Keep the old default. Report within- and between-process variation and the worst workload. |

To disable the changes in an application, omit the scheduling helpers or
select `policy::original`, bypass the cache and omit the parallel wrapper
or pass an empty CPU list. Select the standalone RV64GC implementation to
eliminate any dependence on V. For a version rollback, use a separate clean
checkout of the last accepted commit, such as
`ce9bda60129c6f3de7189f99dec52468eb7633b8`. Rebuild with its own scripts
and dependencies. Recheck its own hashes, device probe and numerical output.
Do not mix manifests or reuse new driver statistics on the old kit.
Use a reviewed revert commit for shared branch changes.
