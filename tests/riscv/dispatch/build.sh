#!/usr/bin/env bash
# One executable per ISA family, with no installed compiler on the target.
set -euo pipefail
unset CDPATH
export LC_ALL=C HL_NUM_THREADS=1
ulimit -c 0
[[ $# == 1 && $1 == /* && ! -e $1 && ! -L $1 ]]
src=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$src/../../.." && pwd)
host=$root/build/host-install
deps=$root/build/rvv-x100/prefix
runtime=$root/build/rvv-x100/block-work/inner/gemm_plain_scalar.o
test -s "$runtime"
cc=${CXX:-g++}
rv=${RISCV_CXX:-riscv64-linux-gnu-g++}
qemu=${QEMU_RISCV64:-qemu-riscv64}
mkdir -- "$1"
cd "$1"
flags=(-std=c++17 -O2 -fno-lto -I"$host/include" -I"$deps/include")
libs=(-pthread -ldl -lm)
"$cc" -std=c++17 -O2 -Wall -Wextra -Werror -I"$host/include" "$src/view-test.cpp" -o view_test
./view_test
"$cc" "${flags[@]}" "$src/generator.cpp" -o generator -L"$host/lib" -L"$deps/lib" \
    -Wl,-rpath-link,"$deps/lib" -ltiramisu -lHalide -lisl "${libs[@]}"
objects=()
for mode in host scalar r4g2 r4g4 r6g2; do
    for example in product scaled distance; do
        name=dynamic_${example}_$mode
        echo "Generating $name"
        LD_LIBRARY_PATH="$host/lib:$deps/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
            ./generator "$example" "$mode" > "$name.ir" || { tail -50 "$name.ir"; exit 1; }
        test -s "$name.o.h"
        if [[ $mode == host ]]; then continue; fi
        objects+=("$name.o")
        riscv64-linux-gnu-readelf -hA "$name.o" > "$name.elf"
        grep -Eq 'Class: +ELF64' "$name.elf"
        grep -Eq 'Machine: +RISC-V' "$name.elf"
        grep -Fq 'double-float ABI' "$name.elf"
        llvm-objdump-14 -d --mattr=+m,+a,+f,+d,+c,+v --section=".text.$name" \
            --no-show-raw-insn "$name.o" > "$name.asm"
        symbols=$(riscv64-linux-gnu-nm -g --defined-only "$name.o")
        if grep -Eq ' halide_malloc$' <<< "$symbols"; then exit 1; fi
        if [[ $mode == scalar ]]; then
            ! grep -Eq '_v[0-9]|_zve|_zvl' "$name.elf" || exit 1
        else
            grep -Eq 'Tag_RISCV_arch: .*_v1p0_.*zvl256b' "$name.elf"
            grep -Eq 'vset(i?vli|vl)' "$name.asm"
            grep -Eq 'vf(add|macc|madd)\.v[fv]' "$name.asm"
            ! grep -Eq 'vfw?redu?sum' "$name.asm" || exit 1
        fi
    done
    if [[ $mode == host ]]; then
        "$cc" "${flags[@]}" -DDYNAMIC_HOST "$src/check.cpp" dynamic_*_host.o \
            "${libs[@]}" -o host
        ./host | tee host.log
    fi
done
"$rv" "${flags[@]}" -march=rv64gc -mabi=lp64d -static "$src/check.cpp" \
    "${objects[@]}" "$runtime" "${libs[@]}" -o check_dynamic
riscv64-linux-gnu-nm -S --defined-only check_dynamic > symbols.txt
[[ $(grep -Ec ' halide_malloc$' symbols.txt) == 1 ]]
for symbol in _start main; do
    riscv64-linux-gnu-objdump -d --disassemble="$symbol" check_dynamic > "$symbol.asm"
    ! grep -Eq '[[:space:]]v[a-z0-9_.]+[[:space:]]' "$symbol.asm" || exit 1
done
for bits in 0 128 256 512; do
    cpu=rv64,v=false
    if (( bits )); then cpu="rv64,v=true,vext_spec=v1.0,elen=64,vlen=$bits"; fi
    "$qemu" -cpu "$cpu" -d in_asm -D "$bits.trace" ./check_dynamic | tee "$bits.log"
    grep -Fxq "PASS: dynamic-v1 VLEN=$bits checks=1260 empty=120 packed=180" "$bits.log"
done
python3 -I "$src/check-path.py"
mkdir board
cp check_dynamic "$src"/README.md board/
