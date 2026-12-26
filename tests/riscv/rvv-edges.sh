#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C HL_NUM_THREADS=1
src=$(cd "$(dirname "$0")" && pwd)
generator=$1
include=$2
edges="$PWD/edges"
mkdir -p "$edges"
cd "$edges"

"$generator" rvv_fallbacks
objects=()
for n in 1 7 8 9 16 17; do
    name="rvv_add_i32_$n"
    rm -f "$name.o" "$name.o.h"
    "$generator" "$name"
    if (( n >= 8 )); then
        "${LLVM_OBJDUMP:-llvm-objdump-14}" -d --mattr=+m,+a,+f,+d,+c,+v \
            --section=".text.$name" "$name.o" > "$name.asm"
        grep -Eq 'vadd\.vv' "$name.asm"
    fi
    objects+=("$name.o")
done
"${RISCV_CXX:-riscv64-linux-gnu-g++}" -std=c++17 -O2 -march=rv64gc -mabi=lp64d -static \
    -I"$include" -I. "$src/rvv_edges.cpp" "${objects[@]}" -pthread -ldl -lm -o check_edges
for bits in 256 512; do
    echo "Checking guarded RVV edges at VLEN=$bits"
    cpu="rv64,v=true,vext_spec=v1.0,vlen=$bits,elen=64,rvv_ta_all_1s=on,rvv_ma_all_1s=on"
    "${QEMU_RISCV64:-qemu-riscv64}" -cpu "$cpu" ./check_edges
done
