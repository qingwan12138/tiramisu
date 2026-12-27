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
"$cc" -std=c++17 -O2 -Wall -Wextra -Werror -I"$host/include" "$src/linked-test.cpp" -o linked_test
./linked_test
thread_flags=(-std=c++17 -O2 -pthread -fno-lto -Wall -Wextra -Werror -I"$host/include")
"$cc" "${thread_flags[@]}" "$src/threads.cpp" -o threads_host
timeout 30 ./threads_host 0 | tee threads-host.log
"$rv" "${thread_flags[@]}" -march=rv64gc -mabi=lp64d -static "$src/threads.cpp" \
    -Wl,--wrap=getauxval,--wrap=prctl -o threads_rv
riscv64-linux-gnu-readelf -hA threads_rv > threads.elf
if grep -Eq '_v[0-9]|_zve|_zvl' threads.elf; then exit 1; fi
"$cc" "${flags[@]}" "$src/generator.cpp" -o generator -L"$host/lib" -L"$deps/lib" \
    -Wl,-rpath-link,"$deps/lib" -ltiramisu -lHalide -lisl "${libs[@]}"
objects=()
for mode in host scalar r4g2 r4g4 r6g2 r3g2loop; do
    for example in product scaled distance; do
        if [[ $mode == r3g2loop && $example != product ]]; then continue; fi
        name=dynamic_${example}_$mode
        echo "Generating $name"
        LD_LIBRARY_PATH="$host/lib:$deps/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
            ./generator "$example" "$mode" > "$name.ir" || { tail -50 "$name.ir"; exit 1; }
        test -s "$name.o.h"
        if [[ $mode == host ]]; then continue; fi
        # Keep the extra application-specific registry outside the original
        # dynamic-cost-v1 experiment and its twelve-object manifest.
        if [[ $mode != r3g2loop ]]; then objects+=("$name.o"); fi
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
        ./host --extended | tee extended-host.log
        grep -Fxq 'PASS: dynamic-extended-v1 VLEN=0 checks=540 scalar=360 packed=180 vector=0 custom=0' extended-host.log
    fi
done
"$rv" "${flags[@]}" -march=rv64gc -mabi=lp64d -static "$src/check.cpp" \
    "${objects[@]}" dynamic_product_r3g2loop.o "$runtime" "${libs[@]}" -o check_dynamic
riscv64-linux-gnu-nm -S --defined-only check_dynamic > symbols.txt
[[ $(grep -Ec ' halide_malloc$' symbols.txt) == 1 ]]
for symbol in _start main; do
    riscv64-linux-gnu-objdump -d --disassemble="$symbol" check_dynamic > "$symbol.asm"
    ! grep -Eq '[[:space:]]v[a-z0-9_.]+[[:space:]]' "$symbol.asm" || exit 1
done
for bits in 0 128 256 512; do
    cpu=rv64,v=false
    if (( bits )); then cpu="rv64,v=true,vext_spec=v1.0,elen=64,vlen=$bits"; fi
    timeout 30 "$qemu" -cpu "$cpu" ./threads_rv "$bits" | tee "threads-$bits.log"
    "$qemu" -cpu "$cpu" -d in_asm -D "$bits.trace" ./check_dynamic | tee "$bits.log"
    grep -Fxq "PASS: dynamic-v1 VLEN=$bits checks=1260 empty=120 packed=180" "$bits.log"
    "$qemu" -cpu "$cpu" ./check_dynamic --extended | tee "extended-$bits.log"
    counts='scalar=360 packed=180 vector=0 custom=0'
    if (( bits >= 256 )); then counts='scalar=156 packed=180 vector=204 custom=54'; fi
    grep -Fxq "PASS: dynamic-extended-v1 VLEN=$bits checks=540 $counts" "extended-$bits.log"
done
python3 -I "$src/check-path.py"
mkdir board
sha=$(git -C "$root" rev-parse HEAD)
rvflags=("${flags[@]}" -march=rv64gc -mabi=lp64d -static)
"$rv" "${rvflags[@]}" -DDYNAMIC_VALIDATE_ONLY "$src/measure.cpp" "${objects[@]}" "$runtime" \
    "${libs[@]}" -o check_cost
cpu=rv64,v=true,vext_spec=v1.0,elen=64
for bits in 256 512; do
    "$qemu" -cpu "$cpu,vlen=$bits" ./check_cost > "cost-$bits.csv"
done
cmp cost-256.csv cost-512.csv
cp cost-256.csv board/profiles.csv
python3 -I "$src/report-dynamic.py" --self-test
python3 -I "$src/report-dynamic.py" --check-profiles board/profiles.csv
"$rv" "${rvflags[@]}" -DDYNAMIC_SHA=\"$sha\" -c "$src/measure.cpp" -o driver.o
{
    echo "Tiramisu $sha"
    "$rv" --version
    riscv64-linux-gnu-ld --version
    sha256sum driver.o "${objects[@]}"
    (cd "$(dirname "$runtime")"; sha256sum gemm_plain_scalar.o)
    (cd board; sha256sum profiles.csv)
} > board/driver-inputs.txt
digest=$(sha256sum board/driver-inputs.txt | cut -d' ' -f1)
printf 'extern "C" const char dynamic_inputs[] = "%s";\n' "$digest" > identity.cpp
"$rv" "${rvflags[@]}" driver.o identity.cpp "${objects[@]}" "$runtime" "${libs[@]}" -o board/bench_dynamic
riscv64-linux-gnu-nm --defined-only board/bench_dynamic > cost-symbols.txt
[[ $(grep -Ec ' halide_malloc$' cost-symbols.txt) == 1 ]]
for symbol in _start main; do
    riscv64-linux-gnu-objdump -d --disassemble="$symbol" board/bench_dynamic > "cost-$symbol.asm"
    grep -Fq "<$symbol>:" "cost-$symbol.asm"
    ! grep -Eq '[[:space:]]v[a-z0-9_.]+[[:space:]]' "cost-$symbol.asm" || exit 1
done
expect() {
    local expected=$1 rc=0
    shift
    "$@" || rc=$?
    [[ $rc == "$expected" ]]
}
expect 77 "$qemu" -cpu rv64,v=false ./check_cost
expect 77 "$qemu" -cpu "$cpu,vlen=128" ./check_cost
expect 2 "$qemu" -cpu "$cpu,vlen=256" ./check_cost --measure
expect 77 "$qemu" -cpu rv64,v=false board/bench_dynamic
cp check_dynamic "$src"/{README.md,report-dynamic.py} board/
echo "PASS: dynamic-cost-v1 profiles SHA256 $(sha256sum board/profiles.csv | cut -d' ' -f1) driver $digest"
