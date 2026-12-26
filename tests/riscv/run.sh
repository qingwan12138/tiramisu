#!/usr/bin/env bash
# The generator always runs on x86. Only the output and this tiny harness target RV64.
set -euo pipefail
export LC_ALL=C HL_NUM_THREADS=1
src=$(cd "$(dirname "$0")" && pwd)
generator=$1
include=$2
platform=$3
mkdir -p "$4"
cd "$4"

case "$platform" in
    host)
        cxx=${CXX:-g++}
        flags=()
        runner=()
        machine="Advanced Micro Devices X86-64"
        ;;
    rv64)
        cxx=${RISCV_CXX:-riscv64-linux-gnu-g++}
        flags=(-march=rv64gc -mabi=lp64d -static)
        runner=("${QEMU_RISCV64:-qemu-riscv64}" -cpu rv64)
        machine="RISC-V"
        ;;
    *) exit 2 ;;
esac

check_elf() {
    local header expected=${2:-$machine}
    header=$(readelf -h "$1")
    if ! grep -Eq 'Class: +ELF64' <<< "$header" ||
       ! grep -Eq "Machine: +$expected$" <<< "$header" ||
       [[ $expected == RISC-V && $header != *"double-float ABI"* ]]; then
        echo "Wrong target or ABI for $1" >&2
        echo "$header" >&2
        exit 1
    fi
}

check_rejection() {
    local log
    rm -f "$1.o" "$1.o.h"
    if log=$("$generator" rv64 "$1" 2>&1) || [[ $log != *"$2"* || -e $1.o || -e $1.o.h ]]; then
        echo "Unexpected result for $1: $log" >&2
        exit 1
    fi
    echo "Rejected invalid target: $1"
}

if [[ $platform == rv64 ]]; then
    check_rejection wrong_arch_rvv "RVV requires a RISC-V architecture"
    check_rejection unknown "AOT requires a known OS"
    check_rejection bad_bits "AOT requires a known OS"
    check_rejection bad_jit "AOT cannot use the Halide JIT feature"
    for mode in bad_rv32 bad_os bad_abi foreign_feature; do
        check_rejection "$mode" "Unsupported RISC-V CPU target"
    done
    rm -f after_cross.o after_cross.o.h
fi

objects=()
for name in add_plain add_legacy add_unrolled gemm_plain gemm_tiled gemm_swapped two_mm_plain two_mm_scheduled; do
    echo "Generating $platform/$name"
    rm -f "$name.o" "$name.o.h"
    "$generator" "$platform" "$name"
    test -s "$name.o.h"
    check_elf "$name.o"
    objects+=("$name.o")
done

if [[ $platform == rv64 ]]; then
    # Verify NoRuntime in the symbol table as well as the metadata. gemm_swapped
    # links against the shared weak runtime provided by the other objects.
    runtime_symbols=$(riscv64-linux-gnu-nm -g --defined-only gemm_plain.o)
    kernel_symbols=$(riscv64-linux-gnu-nm -g --defined-only gemm_swapped.o)
    if ! grep -Eq ' halide_malloc$' <<< "$runtime_symbols" ||
         grep -Eq ' halide_malloc$' <<< "$kernel_symbols"; then
        echo "Unexpected Halide runtime definitions in GEMM objects" >&2
        exit 1
    fi
    check_elf after_cross.o "Advanced Micro Devices X86-64"
    rm -f after_cross.o after_cross.o.h
fi

"$cxx" -std=c++17 -O2 "${flags[@]}" -I"$include" -I. "$src/runner.cpp" \
    "${objects[@]}" -pthread -ldl -lm -o check_aot
check_elf check_aot
"${runner[@]}" ./check_aot
