# X100 FP32 GEMM register blocking experiment

This optional experiment compares the Tiramisu plain RVV kernels with
hand-written 4×16, 4×32 and 6×16 RVV tiles. Each tile reuses B across rows
and accumulates in K order before storing C. The last three columns of the
36×67×52 case use VL=3. The other cases are 64×64×64 and 96×128×96 (M×N×K).

First follow [X100.md](../X100.md) to check the full kit, probe the available
X100 cores and pass the standard untimed checks. Keep the verified outer
manifest and the matching unpacked inner directory from that run. The
ordinary kit runs without a board compiler. This separate experiment uses
a Linux RV64 C++17 compiler with RVV 1.0 intrinsics (tested with GCC 15)
and the host's existing Bash, coreutils, cmp and taskset.

Copy this source directory outside the kit. In a private working directory,
set `INNER` to the unpacked inner directory, `OUTER` to the checked kit
and `CPU` to a single eligible CPU number from the probe. Use a fresh
build directory. Only bind within the original allowed CPU list.

```bash
bash x100-micro/build.sh "$INNER" "$OUTER/X100-SHA256SUMS" build-micro
cd build-micro
sha256sum -c build.sha256
HL_NUM_THREADS=1 taskset -c "$CPU" ./compare
```

The RV64GC driver checks single-core affinity, the device tree and
usable VLEN=256 before entering vector code. Exit 77 indicates an
unsupported configuration. It checks both scalar and RVV AOT calls and
all three prototypes twice with exact and fractional data. Inputs are
read-only and each matrix is placed against a guard page at both ends
in separate runs. The prototypes require disjoint dense row-major buffers.

Only on an idle board, repeat the checks and collect timings with

```bash
HL_NUM_THREADS=1 taskset -c "$CPU" ./compare --measure > samples.csv
```

Keep output private. Each shape has 24 rounds of four rotated versions
and 16 calls per batch, after three warmups per version. The CSV has 288
batches. Divide elapsed_ns by calls. For a paired speedup, divide the
AOT time by the prototype time in the same shape and round before taking
the median. Repeat in independent processes with separate output files.
The AOT path uses Halide buffers and the prototypes take raw pointers.
The measured differences include both interfaces. The scalar calls are
correctness checks only. This CSV has a separate schema from the kit's
official benchmark and should be analyzed separately.
