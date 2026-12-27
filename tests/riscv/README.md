# RV64 Linux ahead-of-time compilation

See [CPU AOT support and validation](SUPPORT.md) for the supported profiles,
installed scheduling and dispatch APIs, coverage manifests, application
packages, opt-in parallelism, limitations and rollback procedure.

Tiramisu and Halide run on an x86-64 Linux host. LLVM emits RV64GC objects
using the LP64D ABI. A RISC-V linker combines them with a small C++ harness.
The resulting executable runs without the host compiler libraries. These
single-threaded tests target the scalar baseline for SpacemiT K3 X100.
The baseline uses LLVM 13. See the [X100 guide](X100.md) for the separate
LLVM 14 build, RVV 1.0 tests and vector board package.

## Try the board package

The **RISC-V AOT** workflow on the `riscv` branch publishes the
`rv64gc-lp64d` artifact after scalar validation. Check the matching X100
and application jobs independently before claiming full coverage.
Extract the GitHub artifact and copy its tarball to an RV64GC Linux board.
In an empty directory on the board, run

```sh
tar -xzf rv64gc-lp64d.tar.gz
sha256sum -c SHA256SUMS
HL_NUM_THREADS=1 ./check_aot
```

A successful run exits with zero and ends with `PASS: 8 AOT kernels`.
The archive includes each kernel's object and C header, the test harness
source, dimensions, matching Halide runtime headers and a build record with
commit IDs, tool versions and ELF attributes. The same binary can run on the host with
`HL_NUM_THREADS=1 qemu-riscv64 -cpu rv64 ./check_aot`.
Emulated results establish functional correctness only. Record the board,
OS, CPU core selection and commit separately when validating on hardware.

To relink the packaged objects from the extracted directory on the host, run

```sh
riscv64-linux-gnu-g++ -std=c++17 -O2 -march=rv64gc -mabi=lp64d -static -I. \
  runner.cpp *.o -pthread -ldl -lm -o relinked
HL_NUM_THREADS=1 qemu-riscv64 -cpu rv64 ./relinked
```

The `gemm_swapped.o` test specifically requests `Target::NoRuntime`. It
uses the runtime supplied by the other objects in this link. For a separate
application, link a matching Halide runtime or omit the feature.

## Extended scalar coverage

After `bash tests/riscv/build-kit.sh scalar` in the same checkout, run
`JOBS=2 bash tests/riscv/coverage/scalar.sh` once. The scalar job uses
the installed LLVM 13 profile with unmodified Halide for both the
[149 portable CPU cases](coverage/legacy/) and the [104 operator cases](coverage/matrix/).
Both suites run on x86-64 and in QEMU. On Ubuntu 22.04, QEMU 6.2 lacks
the stable `v` CPU property. The scalar tests use `-cpu rv64` and check
the absence of V in the large-buffer caller and zero usable VLEN in the
matrix caller. The matrix link must have no X100 functions and must
reject an X100 request with exit 77.

Use the `portable-rv64gc` workflow artifact or the local
`build/riscv/portable/portable-rv64gc.tar.xz`. Check the archive digest
against the build log. Validate it on the host with
`python3 -I -B tests/riscv/check-apps.py "$ARCHIVE" --commit "$SHA" --digest "$DIGEST" --modules matrix legacy`.
In a fresh directory on an RV64GC Linux board run

~~~bash
tar -xJf "$ARCHIVE"
sha256sum --strict --quiet -c SHA256SUMS
test "$(head -n 1 build-info.txt)" = "Tiramisu $SHA"
bash legacy/run.sh
HL_NUM_THREADS=1 ./matrix/matrix rv64
~~~

Expect `149/149 failed=0` and `PASS matrix-v1 rv64 104/104`. The separate
`bash matrix/run.sh` mode for X100 board validation requires VLEN 256.
It still executes only the scalar table in this package.

## Select the target in a generator

For a generator that already defines its inputs, computation and buffers,
pass a typed target as the third argument.

```cpp
using Target = Halide::Target;
const Target rv64(Target::Linux, Target::RISCV, 64);
tiramisu::codegen({&x, &y, &z}, "add.o", rv64);
```

This writes `add.o` and `add.o.h`. The same overload is available on
`tiramisu::function`. Both `codegen` forms and `gen_halide_obj` reject
strings, target pointers and standalone Halide OS, architecture or feature
enums in Boolean argument positions. These values could otherwise enable
CUDA or Python output by accident. The caller controls the full feature
set. For instance, use
`rv64.with_feature(Target::LargeBuffers)` when needed. The RISC-V CPU
profile requires 64-bit Linux, LP64D and a matching backend. Use
`tiramisu::supports_riscv_cpu_target(rv64)` to check the requested
feature set before code generation. JIT, RV32 and host-only features
are rejected on this path.

If the generator has already produced its Halide statement, use
`f.gen_halide_obj("add.o", rv64)` to keep the exact features, including
`NoRuntime` or `RVV` when set. For X100, use the same
`tiramisu::spacemit_x100_target()` for scheduling and object emission.
The existing low-level call
`f.gen_halide_obj("add.o", rv64.os, rv64.arch, rv64.bits)` uses the
specified triple after statement generation. The RISC-V path accepts
only the CPU backend, including when an explicit hardware architecture
is passed after the triple. It retains the legacy `LargeBuffers`
default. Only x86 triples receive the historical AVX and
SSE4.1 defaults. Calls without a target continue to use the host.
`f.get_halide_ir(args, rv64)` checks the same target requirements as
CPU AOT generation before lowering the statement. It returns intermediate
IR. Verify the final architecture and ABI on the object itself.

To check an installed SDK, run the following command on the x86-64
build host. It exercises overload resolution, target rejection, IR preview
and ELF output in a new subdirectory of the specified output directory.

```bash
bash tests/riscv/target-contract/run.sh build/host-install \
    build/rvv-x100/prefix x100 build/installed/target-contract
```

For a scalar build, use `build/riscv/prefix scalar` in place of
`build/rvv-x100/prefix x100`.

## Reproduce from a clean Linux checkout

Use a dedicated x86-64 Ubuntu 22.04 environment with AVX and SSE4.1 for
the host tests. The package list is in `.github/workflows/riscv.yml`.
The build uses the recorded Halide submodule commit, the committed ISL
tree and Ubuntu's LLVM and Clang 13.0.1 packages. It does not use
`install_submodules.sh`, which follows remote branches. It only initializes
the Halide submodule and writes build products under `build/riscv`.

To rebuild the complete scalar package from a fresh checkout with no
existing `build/`, use `JOBS=2 bash tests/riscv/build-kit.sh scalar`. The
verified archive is `build/riscv/rv64gc-lp64d.tar.gz`. The full script
also tests the installed compiler and existing x86 examples.

For only the generator and its CTest cases, start in a separate clean
checkout. From the project root, run

```bash
JOBS=2 bash tests/riscv/build-deps.sh
prefix="$PWD/build/riscv/prefix"
cmake -S . -B build/riscv/host -G Ninja \
  -DWITH_PYTHON_BINDINGS=OFF -DWITH_RISCV_TESTS=ON \
  -DCMAKE_PREFIX_PATH="$prefix" -DISL_INCLUDE_DIRECTORY="$prefix/include" \
  -DISL_LIB_DIRECTORY="$prefix/lib"
cmake --build build/riscv/host --parallel 2 --target riscv_aot_generator
ctest --test-dir build/riscv/host -L riscv --no-tests=error --verbose
```

The default `LLVM_CONFIG=llvm-config-13` must report X86 and RISCV in
`--targets-built`. CI uses the distribution's shared LLVM with all
backends. For a custom component build with matching Clang, set
`HALIDE_SHARED_LLVM=OFF` and point `LLVM_CONFIG` at that installation.
Use a fresh build directory when switching toolchains. The cross compiler
and emulator default to `riscv64-linux-gnu-g++` and `qemu-riscv64`.
Override them with `RISCV_CXX` and `QEMU_RISCV64` at test time.

## What the tests check

* Each architecture runs integer vector addition through the high-level
  and legacy interfaces, plus an unrolled version with a tail.
* GEMM computes `C = 1.5 A B + 0.5 C` with plain, tiled and interchanged
  loops. The interchanged RV64 case uses `NoRuntime`. Tests inspect both
  the metadata and the presence or absence of the `halide_malloc` definition.
* 2mm computes `D = 1.5 (A B) C + 0.5 D` with a temporary buffer, both
  with and without scheduling. Rectangular shapes exercise partial tiles.
* Small binary fractions allow exact element-wise comparisons. The
  generator checks loop positions and the harness checks Halide metadata.
* The tests inspect each ELF file, check LP64D, reject malformed and JIT
  targets, and generate a host object immediately after a cross object in
  one process to catch target leakage.

The CTest outputs are under `build/riscv/host/tests/riscv/{host,rv64}`.
CI configures the host in `build/` so the existing x86 tests 12, 104 and
109 can also use their hard-coded output paths.
The default project build leaves `WITH_RISCV_TESTS` off. This path does
not change Python bindings, auto-scheduler execution or GPU compilation.
