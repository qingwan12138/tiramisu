# Isolated compiler upgrade assessment

This test decides whether the current patch can simply be dropped and
the compiler prefix replaced. The supported builds remain the pinned
Halide 14 tree with LLVM 13 for RV64GC, and a private patched export with
LLVM 14 for X100.

The [workflow](../../../.github/workflows/riscv.yml) runs a separate job
on pushes carrying the marker `[probe-18]`. Its fresh Ubuntu 24.04 container
installs LLVM and Clang 18 with LLD. It fetches unmodified
[Halide 18.0.0](https://github.com/halide/Halide/tree/8c651b459a4e3744b413c23a29b5c5d968702bb7)
and builds against the same ISL tree as the production compiler. The source
revision, prefixes, toolchain and artifacts are isolated. Reproduce from
an otherwise unused source checkout with the assessment job's packages
using `JOBS=3 bash tests/riscv/toolchain/assess.sh`.

Read `assessment/logs/status.csv` and each individual diagnostic. A
successful assessment means the experiment ran and its outcomes were
checked. It does not authorize an upgrade.

| Check | Observed with LLVM 18.1.3 | Consequence |
| --- | --- | --- |
| scalar | Plain RV64 Linux NoRuntime fails with a missing vector_bits diagnostic | This profile cannot replace the existing scalar target unchanged. |
| unspecified | Adding RVV without an explicit width fails with the same diagnostic | Rework the target factory before any migration. |
| vector | RVV with vector_bits 256 compiles, reports eight FP32 lanes and emits RVV stores | One object passes ELF64 LP64D, V 1.0, Zvl256b and instruction checks. |
| bridge | The Tiramisu library build fails on changed Halide internal APIs | Port the IR bridge and retest the full application matrix before changing dependencies. |

The bridge log includes the moved `Parameter` type and a changed
`For::make` signature. Keep that log along with `versions.txt`, target
diagnostics and disassemblies. A standalone probe cannot establish
application ABI compatibility, safe non-V entry, functional equivalence
or hardware performance.
