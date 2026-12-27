# Use the installed CPU generator from another CMake project

Build the generator on the x86-64 Linux host. The installed
`Tiramisu::tiramisu` target carries its public include directories, C++17
requirement and link dependencies. The consumer needs CMake 3.22 or newer.

```cmake
find_package(Tiramisu CONFIG REQUIRED)
add_executable(generator generator.cpp)
target_link_libraries(generator PRIVATE Tiramisu::tiramisu)
```

For an existing X100 build, use the following commands from the source
root. The generator writes `affine.o` and `affine.o.h` in its working
directory.

```bash
host="$PWD/build/host-install"
deps="$PWD/build/rvv-x100/prefix"
cmake --install build --prefix "$host"
cmake -S tests/riscv/external -B build/external-example \
    -DCMAKE_PREFIX_PATH="$host;$deps"
cmake --build build/external-example
(cd build/external-example && ./generator x100)
```

For a scalar build use the matching `build/riscv/prefix` and run
`./generator rv64`. Both builds also support `./generator host`.
Choose the dependency prefix from the same build. The stock LLVM 13
profile and the X100 LLVM 14 profile can share the same Halide library
name even though only the latter supports X100 RVV.

The Linux CPU package is installed under `lib/cmake/Tiramisu`. Keep each
dependency's public headers and shared libraries together. The package
looks under the supplied prefixes for `include/Halide.h` and
`include/isl/map.h` and their matching shared libraries in `lib`,
`lib64` or the platform library subdirectory. A minimal SDK can omit
Halide's own CMake modules. After moving the SDK, configure a fresh
consumer build with the new prefixes. The host still needs the matching
system LLVM runtime.

## Keep headers and library together

Build the `tiramisu` target before installing. The CPU build checks the
contents of its public headers even when a copied file keeps its original
timestamp. Unchanged headers leave the compilation prerequisite untouched.
Installation checks those headers and the last linked library before
copying SDK files. Use `cmake --install build --strip` if stripping is
needed, so the manifest describes the final installed library.

Keep `lib/cmake/Tiramisu/TiramisuSHA256SUMS` with the exported targets.
`find_package` expects each installed header and the shared library exactly
once under its canonical relative path and checks the contents against the
manifest. A mismatch calls for a fresh installation from one build and a
fresh consumer build. Runtime library overrides can still change the loaded
library after configuration. To verify the files independently on Linux, run

```bash
(cd "$host" && sha256sum --strict -c lib/cmake/Tiramisu/TiramisuSHA256SUMS)
```

## Check relocation and generated objects

The test copies the SDK into fresh directories with spaces in their names
and rejects mismatched headers and libraries with preserved timestamps.
It rejects duplicate, missing and noncanonical entries while allowing
the same manifest entries in a different order.
It checks dependency discovery, the loaded host libraries, ELF attributes
and all 35 output values including the vector tail. The host executable
runs directly. RV64 binaries run under QEMU with the toolchain from the
corresponding RISC-V build. Only the generated object and the small
runtime harness are linked for the target CPU.

```bash
bash tests/riscv/external/run.sh build/host-install \
    build/rvv-x100/prefix x100 build/installed/external
```

Use `build/riscv/prefix scalar` for the scalar build. The X100 test also
checks the emitted vector store, runs at VLEN 256 and 512, and expects
the runtime guard to return 77 when V is disabled.
