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
# Exercise disabled Linux per-thread policy even on QEMU versions that do
# not emulate PR_RISCV_V_GET_CONTROL. Only this fixture wraps libc queries.
"$cxx" -std=c++17 -O2 -march=rv64gc -mabi=lp64d -static -I"$src/../../include" \
    "$src/rvv_probe_test.cpp" -Wl,--wrap=getauxval,--wrap=prctl -o check_probe
"$qemu" -cpu rv64,v=false ./check_probe 0
for bits in 128 256 512; do
    "$qemu" -cpu "rv64,v=true,vext_spec=v1.0,vlen=$bits,elen=64" ./check_probe "$bits"
done

# Prevent a caller's LLVM options from silently disabling fixed vector lowering.
(
    ulimit -c 0
    mkdir -p reject
    cd reject
    for flag in -riscv-v-vector-bits-min=128 -riscv-v-fixed-length-vector-elen-max=16; do
        rm -f rvv_add_i32.o
        rc=0
        HL_LLVM_ARGS="$flag" "$generator" rvv_add_i32 > reject.log 2>&1 || rc=$?
        if [[ $rc != 1 ]]; then
            echo "Expected a clean rejection of $flag, got exit $rc" >&2
            exit 1
        fi
        grep -F 'Remove conflicting HL_LLVM_ARGS' reject.log
        test ! -e rvv_add_i32.o
    done
)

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
"$cxx" -std=c++17 -O2 -march=rv64gc -mabi=lp64d -static -I"$include" -I"$src/../../include/tiramisu" -I. \
    "$src/rvv_runner.cpp" "${objects[@]}" -pthread -ldl -lm -o check_rvv

# Probe the exact X100 width without entering the RVV kernels or metadata.
# Normal correctness runs below continue to accept wider vectors.
for bits in 0 128 256 512; do
    cpu=rv64,v=false
    if [[ $bits != 0 ]]; then cpu="rv64,v=true,vext_spec=v1.0,vlen=$bits,elen=64"; fi
    rc=0
    "$qemu" -cpu "$cpu" ./check_rvv --probe > probe.out 2> probe.err || rc=$?
    if ! printf 'VLEN=%s\n' "$bits" | cmp -s - probe.out; then
        echo "Unexpected probe output for $cpu" >&2
        cat probe.out probe.err >&2
        exit 1
    fi
    expected=77
    if [[ $bits == 256 ]]; then expected=0; fi
    if [[ $rc != "$expected" ]]; then
        echo "Expected probe exit $expected on $cpu, got $rc" >&2
        cat probe.err >&2
        exit 1
    fi
    if [[ $rc == 77 ]]; then
        grep -Fxq "SKIP: X100 probe requires VLEN=256, got VLEN=$bits" probe.err
    fi
done
check_usage() {
    local rc=0
    "$qemu" -cpu rv64,v=false ./check_rvv "$@" > probe.out 2> probe.err || rc=$?
    [[ $rc == 2 && ! -s probe.out ]]
    grep -Fxq 'Usage: check_rvv [--probe]' probe.err
}
check_usage --unknown
check_usage --probe extra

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
    local lanes=$((256 / bits))
    # LLVM can set VL while loading an index vector, then switch to the
    # element type with vsetvli zero,zero (same VLMAX, keeping VL).
    grep -Eq "vsetivli[[:space:]]+zero,[[:space:]]*$lanes," "$file" &&
    grep -Eq "vseti?vli.*e$bits,[[:space:]]*m1," "$file" &&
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
            echo "Missing expected RVV width, arithmetic or memory operations in $file" >&2
            head -n 120 "$file" >&2
            exit 1
        fi
        echo "Verified RVV operations in $file"
    done
done

bash "$src/rvv-edges.sh" "$generator" "$include"
bash "$src/x100-compare.sh" "$generator" "$include"
