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
for name in rvv_add_i32 rvv_gemm_f32 rvv_2mm_f64; do
    echo "Generating $name"
    rm -f "$name.o" "$name.o.h"
    "$generator" "$name"
    test -s "$name.o.h"
    objects+=("$name.o")
    riscv64-linux-gnu-readelf -hA "$name.o" > "$name.elf"
    grep -E 'Class:|Machine:|Flags:|Tag_RISCV_arch' "$name.elf"
    grep -Eq 'Class: +ELF64' "$name.elf"
    grep -Eq 'Machine: +RISC-V' "$name.elf"
    grep -q 'double-float ABI' "$name.elf"
    grep -Eq 'Tag_RISCV_arch: .*_v1p0_.*zvl256b' "$name.elf"
    "$objdump" -d --mattr=+m,+a,+f,+d,+c,+v --no-show-raw-insn \
        --section=".text.$name" "$name.o" > "$name.asm"
    grep -E '[[:space:]]v[a-z]+' "$name.asm" | head -n 16 || true
done

# The harness and its capability check must run on a scalar CPU, too.
"$cxx" -std=c++17 -O2 -march=rv64gc -mabi=lp64d -static -I"$include" -I. \
    "$src/rvv_runner.cpp" "${objects[@]}" -pthread -ldl -lm -o check_rvv

for bits in 256 512; do
    cpu="rv64,v=true,vext_spec=v1.0,vlen=$bits,elen=64"
    if [[ $bits == 512 ]]; then cpu+=",rvv_ta_all_1s=on,rvv_ma_all_1s=on"; fi
    "$qemu" -cpu "$cpu" ./check_rvv | tee "$bits.log"
    grep -Fxq "VLEN=$bits" "$bits.log"
    grep -Fxq "PASS: 3 RVV kernels" "$bits.log"
done
for cpu in rv64,v=false rv64,v=true,vext_spec=v1.0,vlen=128,elen=64; do
    rc=0
    "$qemu" -cpu "$cpu" ./check_rvv || rc=$?
    if [[ $rc != 77 ]]; then
        echo "Expected safe rejection on $cpu, got exit $rc" >&2
        exit 1
    fi
done

# Check the exact kernel symbol twice: once in the relocatable object, then
# in the translation blocks reached by QEMU for the linked executable.
check_vector_code() {
    local name=$1 file=$2 bits=32
    [[ $name != rvv_2mm_f64 ]] || bits=64
    grep -Eq 'vset(i)?vli' "$file" &&
    grep -Eq "vle$bits\\.v" "$file" &&
    grep -Eq "vse$bits\\.v" "$file" || return 1
    if [[ $name == rvv_add_i32 ]]; then
        grep -Eq 'vadd\.vv' "$file"
    else
        # Multiplication alone could be just the initial scaling of C or D.
        grep -Eq 'vfm(acc|add)\.v[fv]' "$file" ||
            { grep -Eq 'vfmul\.v[fv]' "$file" && grep -Eq 'vfadd\.v[fv]' "$file"; }
    fi
}
for name in rvv_add_i32 rvv_gemm_f32 rvv_2mm_f64; do
    range=$(riscv64-linux-gnu-nm -S --defined-only check_rvv |
        awk -v n="$name" '$3 == "T" && $4 == n {print "0x" $1 "+0x" $2}')
    [[ $range =~ ^0x[0-9a-f]+\+0x[0-9a-f]+$ ]]
    "$qemu" -cpu rv64,v=true,vext_spec=v1.0,vlen=256,elen=64 \
        -d in_asm -dfilter "$range" -D "$name.trace" ./check_rvv
    grep -E '[[:space:]]v[a-z]+' "$name.trace" | head -n 16 || true
    for file in "$name.asm" "$name.trace"; do
        if ! check_vector_code "$name" "$file"; then
            echo "Missing expected RVV arithmetic or memory operations in $file" >&2
            head -n 120 "$file" >&2
            exit 1
        fi
        echo "Verified RVV operations in $file"
    done
done
