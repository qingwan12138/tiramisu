#!/usr/bin/env bash
# Generate matched scalar/RVV pairs. CI validates correctness only.
set -euo pipefail
export LC_ALL=C HL_NUM_THREADS=1
src=$(cd "$(dirname "$0")" && pwd)
generator=$1
include=$2
qemu=${QEMU_RISCV64:-qemu-riscv64}
objdump=${LLVM_OBJDUMP:-llvm-objdump-14}
objects=()
for isa in scalar rvv; do
    for schedule in {,wide_,tail_}{plain,tiled,unrolled}; do
        name="gemm_${schedule}_$isa"
        echo "Generating $name"
        rm -f "$name.o" "$name.o.h"
        "$generator" "$name"
        test -s "$name.o.h"
        riscv64-linux-gnu-readelf -hA "$name.o" > "$name.elf"
        grep -Eq 'Machine: +RISC-V' "$name.elf"
        grep -q 'double-float ABI' "$name.elf"
        "$objdump" -d --mattr=+m,+a,+f,+d,+c,+v --no-show-raw-insn \
            --section=".text.$name" "$name.o" > "$name.asm"
        grep -Fq "<$name>:" "$name.asm"
        if [[ $isa == rvv ]]; then
            grep -Eq 'Tag_RISCV_arch: .*_v1p0_.*zvl256b' "$name.elf"
            grep -Eq 'vsetivli[[:space:]]+zero, *8,' "$name.asm"
            grep -Eq 'vseti?vli.*e32, *m1,' "$name.asm"
            grep -Eq 'vfm(acc|add)\.v[fv]' "$name.asm"
            grep -Eq 'vse32\.v' "$name.asm"
        elif grep -Eq '_v[0-9]|_zve|_zvl' "$name.elf" || grep -Eq '[[:space:]]v[a-z]+' "$name.asm"; then
            echo "Unexpected vector code in the scalar baseline $name" >&2
            exit 1
        fi
        symbols=$(riscv64-linux-gnu-nm -g --defined-only "$name.o")
        if [[ $name == gemm_plain_scalar ]]; then
            grep -Eq ' halide_malloc$' <<< "$symbols"
        elif grep -Eq ' halide_malloc$' <<< "$symbols"; then
            echo "Only gemm_plain_scalar should define the shared runtime" >&2
            exit 1
        fi
        objects+=("$name.o")
    done
done
"${RISCV_CXX:-riscv64-linux-gnu-g++}" -std=c++17 -O2 -march=rv64gc -mabi=lp64d -static \
    -I"$include" -I"$src/../../include/tiramisu" -I. "$src/x100_compare.cpp" "${objects[@]}" \
    -pthread -ldl -lm -o x100_compare

# Include V-disabled and short-vector CPUs. Never pass --benchmark to QEMU.
for bits in 0 128 256 512; do
    cpu=rv64,v=false
    if (( bits )); then cpu="rv64,v=true,vext_spec=v1.0,vlen=$bits,elen=64"; fi
    "$qemu" -cpu "$cpu" ./x100_compare | tee "compare-$bits.log"
    grep -Fxq "VLEN=$bits" "compare-$bits.log"
    if (( bits >= 256 )); then
        grep -Fxq "PASS: 18 GEMM variants" "compare-$bits.log"
    else
        grep -Fxq "PASS: 9 scalar GEMM variants" "compare-$bits.log"
    fi
done
