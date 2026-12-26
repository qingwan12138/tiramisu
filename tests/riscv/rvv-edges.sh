#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C HL_NUM_THREADS=1
src=$(cd "$(dirname "$0")" && pwd)
generator=$1
include=$2
qemu=${QEMU_RISCV64:-qemu-riscv64}
edges="$PWD/edges"
mkdir -p "$edges"
cd "$edges"

"$generator" rvv_fallbacks
# A stale depth tag must fail cleanly for both overrun and truncation.
for n in 3 16; do
    name="rvv_stale_tag_$n"
    rm -f "$name.o" "$name.o.h"
    rc=0
    "$generator" "$name" > "$name.log" 2>&1 || rc=$?
    if [[ $rc != 1 || -e $name.o || -e $name.o.h ]] ||
       ! grep -Fq "Vector width 8 does not match loop extent" "$name.log"; then
        echo "Expected a stale vector tag diagnostic for $name, got exit $rc" >&2
        cat "$name.log" >&2
        exit 1
    fi
done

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
    -I"$include" -I"$src/../../include/tiramisu" -I. "$src/rvv_edges.cpp" "${objects[@]}" \
    -pthread -ldl -lm -o check_edges
for bits in 256 512; do
    echo "Checking guarded RVV edges at VLEN=$bits"
    cpu="rv64,v=true,vext_spec=v1.0,vlen=$bits,elen=64,rvv_ta_all_1s=on,rvv_ma_all_1s=on"
    "$qemu" -cpu "$cpu" ./check_edges 2>&1 | tee "edges-$bits.log"
    grep -Fxq "Edge VLEN=$bits" "edges-$bits.log"
    grep -Fxq 'PASS: 6 RVV lengths guarded at both ends' "edges-$bits.log"
done
for cpu in rv64,v=false rv64,v=true,vext_spec=v1.0,vlen=128,elen=64; do
    rc=0
    "$qemu" -cpu "$cpu" ./check_edges || rc=$?
    if [[ $rc != 77 ]]; then
        echo "Expected check_edges to skip on $cpu, got exit $rc" >&2
        exit 1
    fi
done
