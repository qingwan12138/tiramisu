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
    local header
    header=$(readelf -h "$1")
    if ! grep -Eq 'Class: +ELF64' <<< "$header" ||
       ! grep -Eq "Machine: +$machine$" <<< "$header" ||
       [[ $platform == rv64 && $header != *"double-float ABI"* ]]; then
        echo "Wrong target or ABI for $1" >&2
        echo "$header" >&2
        exit 1
    fi
}

objects=()
for name in add_plain add_legacy add_unrolled gemm_plain gemm_tiled gemm_swapped two_mm_plain two_mm_scheduled; do
    echo "Generating $platform/$name"
    rm -f "$name.o" "$name.o.h"
    "$generator" "$platform" "$name"
    test -s "$name.o.h"
    check_elf "$name.o"
    objects+=("$name.o")
done

"$cxx" -std=c++17 -O2 "${flags[@]}" -I"$include" -I. "$src/runner.cpp" \
    "${objects[@]}" -pthread -ldl -lm -o check_aot
check_elf check_aot
"${runner[@]}" ./check_aot
