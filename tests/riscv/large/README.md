# Dense CPU offsets beyond INT32_MAX

A 64-bit Halide target with `Target::LargeBuffers` can address buffers whose
total data size exceeds the ordinary signed 32-bit byte limit. Individual
extents and dense element strides must still fit in halide_dimension_t.
Use nonnegative integer dimensions. A dense 64K x 64K uint8 buffer is
representable, as is a 65540 x 65536 buffer. Adding a third, outer
dimension to the square would require a stride of
2^32 elements and is rejected.

The compiler checks known extents, inner products and the target's byte
limit without overflowing a signed intermediate. It folds pure integer
arithmetic in dimensions. Static accesses requiring large offsets widen
the operands before multiplication. Ordinary loads and stores with
symbolic dimensions use wide element strides and sums. For dynamic inputs,
the caller must supply valid extents, strides, byte counts and accessible
storage. The view dispatcher retains its own stricter bounds. This test
does not establish support for arbitrary layouts, external-call index
arguments, accelerators, MPI, or large temporary allocations.

ISL access maps can use integer division and remainders even on small
buffers. Intermediate numerators must fit signed 64 bits. The resulting
coordinates, iterator values, loop extents and ordinary affine arithmetic
outside a widened expression must fit their declared types. The
regression checks exact division beyond the 24-bit FP32
significand, a product above INT32_MAX followed by division and modulo,
a symbolic extent and floor division with a negative numerator. It
uses an independent integer oracle and repeats each call at a new origin.

Run from a CPU build with a fresh output directory.

~~~bash
bash tests/riscv/large/run.sh build/host-install build/rvv-x100/prefix x100 /absolute/new-dir
~~~

For the portable build, use `build/riscv/prefix scalar`. The runner reserves
two sparse virtual ranges of just over 6 GiB each on 64-bit Linux and
touches only a few pages.
It requires sufficient virtual address space. Each range has a 2 GiB
prefix so a sign-extended 32-bit offset hits a sentinel. At offsets above
4 GiB a second check protects the low 32-bit alias. The test copies
32 selected cells and checks the next untouched cell and both addressing
boundaries. The symbolic kernel gets two row strides from the same ABI.
Check the 256- and 512-bit runs under QEMU, and require a guarded refusal
with V disabled and at 128 bits. On an eligible X100 run both
`large/wide_rv64` and `large/wide_x100` from a verified application kit.
