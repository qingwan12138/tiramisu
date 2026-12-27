#!/usr/bin/env bash
# Do not install over either supported build. Preserve diagnostics even
# when the pinned newer compiler cannot build the Tiramisu IR bridge.
set -euo pipefail
export LC_ALL=C
unset HL_LLVM_ARGS HL_TARGET
ulimit -c 0
cd "$(dirname "$0")/../../.."
root=$PWD
sha=$(git rev-parse HEAD)
pin=8c651b459a4e3744b413c23a29b5c5d968702bb7
work=$root/assessment
mkdir "$work" "$work/logs" "$work/halide"
out=$work/logs
prefix=$work/prefix
jobs=${JOBS:-3}
[[ $(llvm-config-18 --version) == 18.* ]]
git -C "$work/halide" init -q
git -C "$work/halide" fetch --no-tags --depth=1 https://github.com/halide/Halide.git "$pin"
git -C "$work/halide" checkout --detach FETCH_HEAD
test "$(git -C "$work/halide" rev-parse HEAD)" = "$pin"
{
    echo "Tiramisu $sha"
    echo "Upstream Halide $pin"
    echo "ISL $(git rev-parse HEAD:3rdParty/isl)"
    llvm-config-18 --version
} | tee "$out/versions.txt"

cmake -S "$work/halide" -B "$work/halide-build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$prefix" -DCMAKE_INSTALL_LIBDIR=lib \
    -DCMAKE_CXX_FLAGS_RELEASE="-O1 -DNDEBUG" -DLLVM_DIR="$(llvm-config-18 --cmakedir)" \
    -DClang_DIR="$(llvm-config-18 --libdir)/cmake/clang" -DHalide_SHARED_LLVM=ON \
    -DTARGET_X86=ON -DTARGET_RISCV=ON -DTARGET_WEBASSEMBLY=OFF \
    -DWITH_TESTS=OFF -DWITH_TUTORIALS=OFF -DWITH_PYTHON_BINDINGS=OFF -DWITH_UTILS=OFF
cmake --build "$work/halide-build" --parallel "$jobs"
cmake --install "$work/halide-build"
mkdir "$work/isl"
git archive HEAD:3rdParty/isl | tar -x -C "$work/isl"
(
    cd "$work/isl"
    touch aclocal.m4 configure Makefile.am Makefile.in doc/Makefile.in interface/Makefile.in isl_config.h.in
    ./configure --prefix="$prefix" --with-int=imath --disable-static
    make -j "$jobs"
    make install
) > "$out/isl.log" 2>&1
cd "$out"
g++ -std=c++17 "$root/tests/riscv/toolchain/probe.cpp" -I"$prefix/include" -L"$prefix/lib" \
    -lHalide -ldl -pthread -o "$work/probe"
echo 'check,exit' > status.csv
probe() {
    local mode=$1 rc=0
    LD_LIBRARY_PATH="$prefix/lib" "$work/probe" "$mode" > "$mode.log" 2>&1 || rc=$?
    cat "$mode.log"
    echo "$mode,$rc" | tee -a status.csv
    if (( rc == 0 )); then
        readelf -hA "$mode.o" > "$mode.elf"
        grep -Eq 'Class: +ELF64' "$mode.elf"
        llvm-objdump-18 -d --mattr=+m,+a,+f,+d,+c,+v "$mode.o" > "$mode.asm"
        grep -Eq 'Machine: +RISC-V' "$mode.elf"
        grep -Fq 'double-float ABI' "$mode.elf"
        if [[ $mode == vector ]]; then
            grep -Eq '_v1p0_.*zvl256b' "$mode.elf"
            grep -Eq 'vseti?vli' "$mode.asm"
            grep -Eq 'vse32.v' "$mode.asm"
        elif [[ $mode == scalar ]]; then
            ! grep -Eq '_v[0-9]|_zve|_zvl' "$mode.elf" || exit 1
        fi
    else
        # Record an explicit upstream rejection separately from a broken
        # compiler invocation, launch failure, crash or unexpected diagnostic.
        [[ $mode != vector && $rc == 1 && ! -s "$mode.o" ]]
        grep -q 'No vector_bits was specified' "$mode.log"
    fi
}
probe scalar
probe unspecified
probe vector

# Measure API compatibility, not just LLVM support for an instruction set.
cmake -S "$root" -B "$work/tiramisu" -G Ninja -DWITH_PYTHON_BINDINGS=OFF -DWITH_TESTS=OFF \
    -DCMAKE_PREFIX_PATH="$prefix" -DISL_INCLUDE_DIRECTORY="$prefix/include" -DISL_LIB_DIRECTORY="$prefix/lib"
rc=0
cmake --build "$work/tiramisu" --target tiramisu --parallel "$jobs" > bridge.log 2>&1 || rc=$?
echo "bridge,$rc" | tee -a status.csv
if (( rc != 0 )); then
    grep -m10 'error:' bridge.log
    echo "::warning::Newer Halide API rejected the current bridge. See bridge.log. Do not promote this toolchain."
fi
cat status.csv
echo "Probe only. The supported build matrix is unchanged."
