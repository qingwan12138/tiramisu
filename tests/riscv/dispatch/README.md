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
