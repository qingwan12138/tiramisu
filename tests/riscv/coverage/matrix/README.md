# CPU operator matrix v1

`cases.csv` freezes 104 logical cases for **each** of x86-64 Linux, RV64GC
LP64D and X100. The LF-normalized SHA-256 is
`10ff5eff8c2cc1ecdf2ffe0c97b757b361ba732ca996f86f23a6cc99a6fd19d3`.
The build checks the digest before compilation. Retain failures, unbuilt
cases and incomplete runs in the denominator. Version the manifest to
change the scope. The original CPU tests in [legacy](../legacy/) and
the [target rejection tests](../../rvv.sh) have separate counts.

## Reproduce

For the independent LLVM 13 host and scalar build, follow
[extended scalar coverage](../../README.md#extended-scalar-coverage).
Its summary has only the two baseline rows. It skips the supplementary
native diagnostic and never builds an X100 table. The X100 board log
from that package's `bash matrix/run.sh` can be verified with
`python3 -I tests/riscv/coverage/matrix/matrix.py --scalar-board-log matrix.log "$COMMIT"`.
The full-profile verifier still requires both tables.

Start from a clean Linux checkout after
[`bash tests/riscv/build-kit.sh x100`](../../X100.md). From the repository root,
choose a new absolute directory and run

```bash
out="$PWD/build/rvv-x100/matrix-local"
JOBS=2 bash tests/riscv/coverage/matrix/build.sh "$out"
cat "$out/summary.csv"
```

Each AOT object is generated in its own host process using installed
Tiramisu, ISL and Halide headers. All functions have distinct symbols.
Only the first host and scalar kernels include a runtime. The RV64GC
caller and every X100 object share the single scalar runtime. The caller
uses the emitted C `_argv` interface and verifies target features, argument
roles, types and ranks before each call. Build checks cover the ELF ABI,
runtime definitions, scalar instructions, vector stores at full widths,
and a QEMU translation trace for the linked vector schedule.
The X100 disassembly audit rejects unordered floating-point horizontal
sums, including widening forms and older aliases. Run
`python3 -I matrix.py --self-test` in this directory to exercise the
rejection tests without building. The build also runs `oracle-test.cpp`
on the host to reject a finite sentinel and a deliberately reordered sum.

The host reference uses the explicit x86-64 Linux baseline for both the
generator's output and the caller. Each host object must carry this target
with only its prescribed runtime and floating point flags. The audit
rejects AVX instructions. All 104 reference cases keep the same inputs,
guard pages, schedules and checks on machines with different extensions.

An additional diagnostic reproduces the native lowering of `pt_i16_15`
under `native/` with the same function name and ABI. A prior native build
terminated with SIGILL in this case. Its object contained VMOVW, which
needs AVX512_FP16 even for an integer kernel. That run did not record the
faulting PC. The diagnostic saves raw instruction bytes, target metadata,
CPUID leaves 1 and 7, XCR0 and the Linux feature intersection across CPUs.
Before linking or calling the native object, it checks OS support and
processor state, including the FP16 bit when VMOVW is present. Unknown or
absent features produce `NOT_RUN` in `native/status.txt` with the reasons.
An eligible probe must pass the same guarded test. Its status is separate
from the portable denominator.

`objects.csv` records build status and per-object hashes. `results.csv`
retains each id for each execution configuration. In `summary.csv`, the
host uses 0 as a placeholder for VLEN. The two scalar QEMU runs use V
disabled and VLEN 128. Both must reject an X100 request with exit 77.
The vector runs use VLEN 256 and 512 with agnostic lanes enabled at 512.
Each row reports built, executed, passed, failed and unexecuted counts.
Require `verified=1` and a successful build. Missing records, wrong counts,
dispatch failures and invalid traces fail the build. No runs are timed.

On a fatal host signal, keep the original log, negative exit status and
signal name. SIGILL, SIGBUS, SIGSEGV and SIGFPE also report the instruction
pointer and image base for disassembly. Unentered host cases run in separate
processes with logs in `host/remaining/`. The initial failure still fails
verification. On a build failure, inspect the target subdirectory for the object's
`.cmd`, `.exit`, `.ir`, `.elf` and `.asm` files. An id can be selected for
diagnosis after linking. For example, from the output directory run

```bash
HL_NUM_THREADS=1 ./check-host host gemm_odd
HL_NUM_THREADS=1 qemu-riscv64 -cpu rv64,v=false ./board/matrix rv64 gemm_odd
HL_NUM_THREADS=1 qemu-riscv64 -cpu rv64,v=true,vext_spec=v1.0,vlen=256,elen=64 \
    ./board/matrix x100 gemm_odd
```

## Hardware verification

After matching the trusted archive digest and full commit, use the existing
board launcher to verify the X100 model and online CPU mask. Keep all files
in the `board` directory together. Run the following in that directory on
the chosen CPU, saving stdout and stderr separately in new files.

```bash
taskset -c "$CPU" bash run.sh > matrix.log 2> matrix.err
```

The launcher verifies its local checksums. The scalar caller requires usable
VLEN 256 before starting, rechecks before any X100 metadata call, and exits
77 if the guard fails. Verify exit 0 and both final lines
`PASS matrix-v1 rv64 104/104` and `PASS matrix-v1 x100 104/104`.
Check the complete unmodified stdout on the host with

```bash
python3 -I tests/riscv/coverage/matrix/matrix.py --board-log matrix.log "$COMMIT"
```

The checker validates the commit, width, ordered ids, statuses and totals.
Keep the actual board identity, affinity record and exit status with the
log. The log alone cannot establish hardware origin.

## Semantics and limits

| Cases | Checked contract |
| --- | --- |
| 70 pointwise | Signed and unsigned 8/16/32/64-bit integers and FP32/64 at lengths 1, W−1, W, W+1, 2W−1, 2W, 2W+1 for W = 256 / element bits. Each id checks add, multiply, select, multiply-add and conversion together. The first four request target-width vectorization on X100. Short inputs keep the original schedule. |
| 2 IEEE | StrictFloat FP32 and FP64 copy, multiply and ordered row sums. Bitwise copy includes quiet NaN, infinities, negative zero and subnormals. Arithmetic requires NaN classification, infinity sign and signed zero. An order-sensitive cancellation row must sum to 1. |
| 5 layouts | Copy, transpose, offset slice, padded source and destination rows, and stride-2 reads with stride-3 writes. Generated accesses encode the physical pitches explicitly. The caller rejects conflicting dynamic strides. Every unwritten output cell must keep its sentinel. |
| 6 reductions | FP64 row and column sums, batched dots, finite min and max, and an in-place row update with a half-scaled seed. |
| 8 linear algebra | GEMV, BICG, ATAX, 2mm = (AB)C, 3mm = (AB)(CD), and three scaled GEMMs with K starting at 3. GEMM uses 1.5 AB + 0.5 C at 3×15×7, 37×71×53 and 5×7×11. |
| 4 neighborhoods | Valid five-point stencil, two weighted Jacobi steps with shrinking halos, stride-2 3×3 convolution and channel-last 3×3 depthwise convolution with 11 channels. |
| 9 schedules | Split, interchange, tile, unroll, row fusion, vectorization, parallel tag, predicated tail, and disjoint definitions. Refused vectorization must leave the schedule and definition count unchanged. Parallel tagging uses one Halide worker here. |

Integer pairs include extremal values with bounded partners so all signed
operations are defined. The conversions widen integers through 32 bits,
convert 64-bit integers to double, and exchange FP32 and FP64. FP64 inputs
to the FP32 cast fit in the destination type. Arithmetic on signaling NaNs,
NaN extrema, payload propagation by arithmetic, and floating exception flags
are outside this scope.

Each argument has two inaccessible guard pages. Separate runs place its
payload against each end. Inputs are read-only and outputs use sentinels.
Floating outputs with finite expectations start each call with quiet NaNs.
The IEEE cases use two finite markers outside their result set because
NaN is a valid result there. Two consecutive calls reuse each allocation.
Seeded updates apply the initial scaling once per invocation. The finite floating tests use exact
dyadic samples and mixed-sign elevenths. Seed 3119 gains 7 at the end
guard, 19 for fractional samples and the input ordinal within a case.
The pointwise and layout families use their own deterministic integer
formulas. The reference evaluates the actual rounded inputs in long double.
For fractions it propagates the sum of absolute monomials M and operation
depth d through every stage. Addition takes the larger input depth plus
one and multiplication takes their sum plus one. The absolute error bound
is M × dε / (1 − dε) with the tested type's machine epsilon, including
headroom for long-double rounding. Exact cases require equality.

## Ordered arithmetic

All 20 IEEE, reduction, linear algebra and neighborhood cases request
StrictFloat on all three targets. The caller checks the target metadata.
The 16 non-IEEE cases involving sums have additional inputs in `order.h`.
These are extra calls to the same generated functions, with the same
manifest and case IDs. Finite min and max use the original exact checks.

For precision p including the leading bit, the cancellation inputs use
H = 2^(p+1) and the sequence H, 1, −H, 1. Under round-to-nearest, a
left-to-right sum returns 1. Cancelling the large terms first returns 2.
Scaled GEMM uses 1.5 times each term and must return 1.5 for a zero seed.
Test both ends of K, including the short-column GEMM. Exercise each
intermediate product and the final sum separately for ATAX, 2mm and 3mm.
For the stencils, the four neighbors of the central point carry the
sequence. Compare the entire output with a stepwise FP32 reference.
The caller disables contraction. These inputs require exact equality and
complement the error-bound checks. They can detect reassociation on the
tested paths without proving the order of every possible expression.
