# Ordered reductions with a one-dimensional output

`ordered_output_chain` is an opt-in, installed C++17 builder for independent
FP32 or FP64 output cells. It handles one or more reductions connected by
root-level ordering edges. It makes no decisions based on operator names.

```cpp
#include <tiramisu/schedule/ordered_output.h>
using namespace tiramisu;

int main() {
    init("rows");
    auto target = spacemit_x100_target();
    target.set_feature(Halide::Target::StrictFloat);
    var i("i", 0, 5), k("k", 0, 17);
    input a("a", {i, k}, p_float32), x("x", {k}, p_float32);
    buffer m("m", {5, 17}, p_float32, a_input);
    buffer v("v", {17}, p_float32, a_input), y("y", {5}, p_float32, a_output);
    a.store_in(&m);
    x.store_in(&v);
    schedule::ordered_output_chain chain(
        target, schedule::cell_contract::independent_dense_no_alias);
    auto choice = chain.append("rowsProduct", y, 0, 17,
        [](expr) { return expr(0.0f); },
        [&](expr acc, expr row, expr step) { return acc + a(row, step) * x(step); });
    tiramisu::codegen({&m, &v, &y}, "rows.o", target);
    return 0;
}
```

Each append takes a fresh name prefix, output buffer, first reduction index,
step count, initializer and update. Both callbacks must be pure and operate
on opaque symbolic expressions. The builder evaluates each once and reuses
the checked expression for each region. With zero steps only the initializer
runs. The result reports the natural width used for planning, full and half
vector counts, scalar output count and selection reason. The example uses
four independent lanes plus one scalar output on an eight-lane target.

## Contract

* Declare and bind all inputs before constructing the chain. Keep its
  buffers, input views and chain alive through code generation. Use the same
  target with `StrictFloat` throughout. Do not add other scheduled writers
  or edit the chain after appending stages.
* Each output is a positive static one-dimensional buffer. The reduction
  range is nonnegative and fits signed 32-bit indices. The storage checks
  also bound byte offsets. Supported input views have rank one or two,
  zero minima, exact rectangular domains and identity storage maps.
* The caller guarantees dense runtime storage and distinct physical storage
  for distinct input and output buffers. A view of the current output may
  be used once at the same index during initialization. The update reads
  its supplied accumulator exactly once. A completed output or temporary
  may feed a subsequent stage through an input view bound before the chain.
* Values use a single element type, literals, direct loads and binary
  addition, subtraction, multiplication, minimum or maximum. The checker
  bounds affine indices with integer coefficients. Unsupported operations,
  cross-cell reads of an active output, multiple writers and unresolved
  inputs raise `std::invalid_argument`. A failed append rolls back stages
  created by the builder. Discard the generator process on fatal compiler
  diagnostics.
* Full groups, an optional half group and a bounded scalar residue partition
  the output. A single cell, a length shorter than half width, a single
  step and non-RVV targets retain output-major traversal. Each cell visits
  K in increasing order. The compiler does not horizontally reduce K.
  Choosing the original schedule on an RVV target still allows backend
  vectorization. Use an independent RV64GC object on processors without V.

## Reproduce

After building the X100 kit and installing the host library and headers,
choose a new absolute output directory.

```sh
out="$PWD/build/rvv-x100/ordered-output-local"
bash tests/riscv/ordered-output/build.sh "$out"
```

The script compiles the external generator against the installation and
checks rejected expressions and rollback. It generates 16 cases for each
of x86-64 Linux, RV64GC and X100. These cases supplement the frozen operator
matrix. They exercise lengths 1, 3, 4, 5, 7, 8, 9, 15, 16 and 17, shifted
reduction origins, seed-only and single-step updates, two related outputs,
a temporary consumed after the last tail, a seeded FP64 sum and a squared
distance. The driver reuses the matrix guard-page and long-double oracles.
Cancellation probes at both ends test accumulation order, including the
second stage of the temporary pipeline.

IR and object audits check expected output group widths, scalar isolation,
and separate vector multiplication and addition in vectorized kernels.
A QEMU translation trace is limited to the linked 5-by-17 row-product
symbol. These checks do not establish a performance gain.

The RV64GC driver links one scalar runtime. QEMU checks no V, VLEN 128,
256 and 512. Copy only `board/check_ordered_output` to an authorized test
directory. Run it without arguments to test both paths, or select
`rv64` or `x100`. The X100 suite exits 77 before reading kernel metadata
if the calling thread has less than 256 usable vector bits. A complete
run prints both `PASS ordered-output rv64 16/16` and
`PASS ordered-output x100 16/16`.
