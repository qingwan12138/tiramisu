# Dense offsets, signed iterators and CPU lowering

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

## Loop and access contracts

After `init` and before constructing iterators, use
`global::set_loop_iterator_type(p_int64)` for signed 64-bit CPU loops.
The older spelling `set_loop_iterator_default_data_type` forwards to the
same setting. The default remains `p_int32`. When the signed one-past
endpoint or extent may exceed 32 bits, the CPU loop uses zero-based
physical counters. Logical iterators retain their declared signed width.
For long or dynamic ranges the compiler groups the unsigned distance
into bounded loops and visits the groups in order. A closed upper bound
of `INT32_MAX` or `INT64_MAX` needs no signed one-past value. This does not widen the
buffer ABI, make overflowing user arithmetic valid or change device loops.
Use bounds, intermediate expressions and conversions representable in
the selected types. In particular, use 64-bit iterators for large origins,
even when the accessed buffer has only a few elements.

The additional checks exercise these cases.

* The square kernel crosses the signed 32-bit result boundary. Shifted
  loops include empty ranges, origins on both sides of 32-bit limits and
  values near both signed 64-bit endpoints. Full-range execution is not
  part of this test.
* A runtime offset in an affine read can occur before or after an index,
  in multiple dimensions and in multiple terms of a subscript. The same
  two-dimensional object is called with 27 different parameter tuples.
* A vectorized tile followed by outer unrolling handles both tails and
  their corner. The parallel-tagged version here uses `HL_NUM_THREADS=1`.
  The [worker team suite](../team/README.md) covers concurrent execution.
* `compute_at` accepts root or a shared loop depth including zero.
  `store_at(consumer, level)` resolves the named loop in the consumer.
  Nonuniform inputs exercise the producer, both endpoints and the inner
  stencil while a temporary is live at root or within a row. The tests
  place storage before and after scheduling, retain an earlier root
  dependency, and compare with a manually specified schedule. Temporary
  indices are relative to the storage domain's lower bounds.
* Duplicated producer points test a predicate, two distinct neighbors and
  a varying displacement. Redundant computation requires a pure producer.
  Check that storage covers every consumer. Disjoint pieces sharing one
  affine coordinate system can contribute boundary reads.
* Signed mixed-width bounds exercise vectorized, unrolled, parallel and
  ordinary loops. An explicit 64-bit input to a remainder operation
  crosses both 32-bit limits while the result stays within seven elements.
* Order-sensitive recurrences check that full groups precede their tail
  and the tail retains the statement predicate. A nested unroll checks
  44 runtime shapes with independent row-major reference computations.
  A separate consumer reads the complete result after a split, with the
  ordering edge added either before or after the split.
* Two 3 × 8 tiled programs each check 14,553 rectangles with symbolic
  signed origins and lengths, including zero extents and tile coordinates
  outside the exact consecutive-integer range of FP32. The first writes
  every active point. The second has a predicate. Check all four edges,
  inactive cells, guard regions and the input, and require both an
  unrolled row axis and a vectorized column axis in the IR.

* A vectorized interval uses four lower and four upper constraints. Each
  can win independently. Its values encode both bounds returned by
  `utility::get_bound`. Check 225 combinations including ties, inverted
  bounds and groups just below and above the vector width.

Each successful driver invocation covers 46 generated entry points and
30,298 calls with independent checks. The generator also has 20 rejection
cases, including invalid placement levels, conflicting orders, cycles,
malformed schedule tuples and a consumer that does not read the producer.
These are supplementary regressions, outside the frozen CPU and operator
inventories.

## Reproduction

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
