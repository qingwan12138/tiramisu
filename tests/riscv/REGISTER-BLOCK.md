# Optional RVV register blocking for independent FP32 reductions

Include `<tiramisu/schedule/register_block.h>` from the installed package.
The old `register_block.h` in this directory forwards to that header.
This v1 helper
constructs a schedule before lowering. It does not change any existing
schedule or the default target. See `block_generator.cpp` for the full call.

For checked, ordered reductions use [the planner](planner/README.md) and
[the static selection experiment](selection/README.md). The legacy v1
driver preserves its original floating point contract, which can permit
reassociation in residual loops. Keep its timing series separate.

## Contract

Supply a separate seed computation and a pure update expression callback
of the logical row, column and reduction index. The example computes C=AB
with a zero seed. Keep the original seed for a scaled initial value. Each
cell must depend only on its own previous value and read-only, disjoint
inputs. The caller must establish dense contiguous columns, independent
output cells, valid indexing, no aliasing and a single unconditional
definition. Pass the unknown contract if any proof is missing, including
predicated or multiply defined updates. Keep the stages alive through
codegen. A false return leaves the original path available. Use the
original generator for symbolic bounds, other layouts or unsupported types.

The tile specifies rows and groups of target-width vectors. The order is
row tile, column tile, sequential reduction, row, group and lane.
Independent row and group unrolling can each be disabled. A separate
region covers residual rows, complete vector groups and sub-vector columns.
Residual columns use a complete half-width group when available and
an independent scalar remainder. No load is padded past a row boundary.
An entire short row falls back to the original schedule. The reduction
can have a nonzero origin. Neither the symbol nor the problem size selects
an optimization. Inspect the IR and the function's assembly for reuse,
stores in the reduction loop and spills. Register residency is not guaranteed.

## Reproduce

Use a clean Ubuntu 24.04 x86-64 checkout with the dependencies in
[the X100 guide](X100.md) and clang-18 for the separate hand-written
intrinsic verification. The AOT backend remains LLVM 14.

```bash
JOBS=2 bash tests/riscv/build-kit.sh x100
bash tests/riscv/block-aot.sh
```

The second script builds the verification-only QEMU programs and a separate
board archive in `build/rvv-x100/block-ready`. The hosted workflow uploads
the latter as `x100-block-aot`. Match the archive digest against the trusted
build log. After standard kit verification and CPU probing, run in a fresh
private directory on the board with CPU set to an eligible X100.

```bash
set -eu
umask 077
sha256sum -c x100-block-aot.tar.gz.sha256
mkdir run
tar -xzf x100-block-aot.tar.gz -C run
cd run
sha256sum --strict --quiet -c SHA256SUMS
head -1 build-info.txt
export HL_NUM_THREADS=1
taskset -c "$CPU" ./block_compare
# Only on an idle board after all checks passed
for n in 1 2 3; do
    taskset -c "$CPU" ./block_compare --measure > "$n.csv" 2> "$n.log"
done
```

Return the results privately. Verify hashes, logs and exit statuses.
On the host, set COMMIT to the full verified build commit and use

```bash
python3 -I report-block.py --commit "$COMMIT" --cpu "$CPU" 1.csv 2.csv 3.csv
```

All six versions use the same Halide ABI, scalar runtime and inputs.
The reporter picks the fastest of plain, tiled and unrolled by median
of run medians per shape, then pairs its timing with each version within
each round. Keep short-column fallback measurements separate from vector
speedups. The original kit and the hand-written experiment have distinct
formats. To disable the experiment, omit the helper and use the existing
schedule and runtime dispatch. The board comparison requires VLEN=256
and exits 77 on an unsuitable core.
