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
# Reject overrun, truncation and equal-width swaps. Restoring the original
# schedule is valid even after two interchanges.
expect_stale_tag() {
    local name=$1 diagnostic=$2 rc=0
    rm -f "$name.o" "$name.o.h"
    "$generator" "$name" > "$name.log" 2>&1 || rc=$?
    if [[ $rc != 1 || -e $name.o || -e $name.o.h ]] ||
       ! grep -Fq "$diagnostic" "$name.log"; then
        echo "Expected a stale vector tag diagnostic for $name, got exit $rc" >&2
        cat "$name.log" >&2
        exit 1
    fi
}
for n in 3 16; do
    expect_stale_tag "rvv_stale_tag_$n" "Vector width 8 does not match loop extent"
done
expect_stale_tag rvv_stale_tag_8 "Vector axis changed for fill at level 1"
expect_stale_tag rvv_context_stale "Vector axis changed for ctxfill at level 1"
expect_stale_tag rvv_split_16 "Vector axis changed for splitfill at level 2"
expect_stale_tag rvv_split_17 "Vector axis changed for _splitfill_update_0 at level 2"
for name in rvv_stale_outer rvv_outer_stale rvv_outer_split; do
    expect_stale_tag "$name" "Vector axis changed for outerfill at level 2"
done
# Compile-only check of both tail domains and the surviving two-lane axis.
rm -f rvv_outer_11.o rvv_outer_11.o.h
"$generator" rvv_outer_11 > rvv_outer_11.log 2>&1 || {
    cat rvv_outer_11.log >&2
    exit 1
}
test -s rvv_outer_11.o
test -s rvv_outer_11.o.h
for stage in first second; do
    expect_stale_tag "rvv_fused_$stage" "Vector axis changed for $stage at level 1"
done
objects=()
for name in rvv_restored_tag rvv_fused_ok rvv_context_ok; do
    rm -f "$name.o" "$name.o.h"
    "$generator" "$name"
    test -s "$name.o"
    test -s "$name.o.h"
    objects+=("$name.o")
done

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
    grep -Fxq 'PASS: 3 RVV schedules guarded at both ends' "edges-$bits.log"
done
for cpu in rv64,v=false rv64,v=true,vext_spec=v1.0,vlen=128,elen=64; do
    rc=0
    "$qemu" -cpu "$cpu" ./check_edges || rc=$?
    if [[ $rc != 77 ]]; then
        echo "Expected check_edges to skip on $cpu, got exit $rc" >&2
        exit 1
    fi
done
