#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C HL_NUM_THREADS=1
src=$(cd "$(dirname "$0")" && pwd)
generator=$1
include=$2
mkdir -p "$3"
cd "$3"
qemu=${QEMU_RISCV64:-qemu-riscv64}
cxx=${RISCV_CXX:-riscv64-linux-gnu-g++}
objdump=${LLVM_OBJDUMP:-llvm-objdump-14}

objects=()
for name in rvv_add_i8 rvv_add_u16 rvv_add_i64; do
    rm -f "$name.o" "$name.o.h"
    "$generator" "$name"
    test -s "$name.o.h"
    objects+=("$name.o")
    riscv64-linux-gnu-readelf -hA "$name.o" > "$name.elf"
    grep -q 'double-float ABI' "$name.elf"
    grep -Eq 'Tag_RISCV_arch: .*_v1p0_.*zvl256b' "$name.elf"
    "$objdump" -d --mattr=+m,+a,+f,+d,+c,+v --no-show-raw-insn \
        --section=".text.$name" "$name.o" > "$name.asm"
done

"$cxx" -std=c++17 -O2 -march=rv64gc -mabi=lp64d -static -I"$include" -I"$src/../../include/tiramisu" -I. \
    "$src/rvv_types.cpp" "${objects[@]}" -pthread -ldl -lm -o check_rvv_types

for bits in 256 512; do
    cpu="rv64,v=true,vext_spec=v1.0,vlen=$bits,elen=64,rvv_ta_all_1s=on,rvv_ma_all_1s=on"
    "$qemu" -cpu "$cpu" ./check_rvv_types | tee "types-$bits.log"
    grep -Fxq "Integer VLEN=$bits" "types-$bits.log"
    grep -Fxq 'PASS: 3 RVV integer widths' "types-$bits.log"
done
for cpu in rv64,v=false rv64,v=true,vext_spec=v1.0,vlen=128,elen=64; do
    rc=0
    "$qemu" -cpu "$cpu" ./check_rvv_types || rc=$?
    if [[ $rc != 77 ]]; then
        echo "Expected safe rejection on $cpu, got exit $rc" >&2
        exit 1
    fi
done

# Check both the compiled symbol and just the blocks reached in that symbol.
for obj in "${objects[@]}"; do
    name=${obj%.o}
    bits=${name##*[iu]}
    range=$(riscv64-linux-gnu-nm -S --defined-only check_rvv_types |
        awk -v n="$name" '$3 == "T" && $4 == n {print "0x" $1 "+0x" $2}')
    [[ $range =~ ^0x[0-9a-f]+\+0x[0-9a-f]+$ ]]
    "$qemu" -cpu rv64,v=true,vext_spec=v1.0,vlen=256,elen=64 \
        -d in_asm -dfilter "$range" -D "$name.trace" ./check_rvv_types
    for file in "$name.asm" "$name.trace"; do
        # AVL=32 exceeds vsetivli's five-bit immediate and needs a register.
        if ! grep -Eq "vseti?vli.*e$bits,[[:space:]]*m1," "$file" ||
           ! grep -Fq "vle$bits.v" "$file" || ! grep -Fq "vse$bits.v" "$file" ||
           ! grep -Fq 'vadd.vv' "$file"; then
            echo "Missing RVV $bits-bit addition, load, store or vector width in $file" >&2
            head -n 120 "$file" >&2
            exit 1
        fi
    done
done
