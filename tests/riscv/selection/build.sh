#!/usr/bin/env bash
set -euo pipefail
unset CDPATH CPATH CPLUS_INCLUDE_PATH LIBRARY_PATH HL_TARGET HL_LLVM_ARGS
export LC_ALL=C HL_NUM_THREADS=1
ulimit -c 0
[[ $# == 1 && $1 == /* && ! -e $1 && ! -L $1 ]]
src=$(cd "$(dirname "$0")" && pwd)
[[ ! -e $src/../selection.inc && ! -L $src/../selection.inc ]]
root=$(cd "$src/../../.." && pwd)
host=$root/build/host-install
work=$root/build/rvv-x100
generator=$work/block-work/generator
deps=$work/prefix
inner=$work/block-work/inner
sha=$(git -C "$root" rev-parse HEAD)
test "$(head -1 "$inner/build-info.txt")" = "Tiramisu $sha"
mkdir "$1"
cd "$1"
python3 -I "$src/check-code.py" --self-test
python3 -I "$src/report-select.py" --self-test
# One fresh generator process per candidate. Stop on the first invalid plan.
LD_LIBRARY_PATH="$host/lib:$deps/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
    python3 -I "$src/generate.py" "$generator"

cc=${RISCV_CXX:-riscv64-linux-gnu-g++}
qemu=${QEMU_RISCV64:-qemu-riscv64}
flags=(-std=c++17 -O2 -march=rv64gc -mabi=lp64d -static -I. -I"$inner" -DBLOCK_SELECTION)
link() {
    "$cc" "${flags[@]}" -DBLOCK_COMMIT=\"$sha\" "$src/../block_compare.cpp" \
        "$inner/gemm_plain_scalar.o" block_*.o -pthread -ldl -lm "$@"
}
link -DBLOCK_VERIFY_ONLY -o check
link -o select_compare
riscv64-linux-gnu-readelf -hA select_compare > select.elf
grep -q 'double-float ABI' select.elf
riscv64-linux-gnu-nm -S --defined-only select_compare > board-symbols.txt
[[ $(grep -Ec ' halide_malloc$' board-symbols.txt) == 1 ]]
for s in _start main; do
    riscv64-linux-gnu-objdump -d --disassemble="$s" select_compare > "$s.asm"
    grep -Fq "<$s>:" "$s.asm"
    ! grep -Eq '[[:space:]]v[a-z0-9_.]+[[:space:]]' "$s.asm" || exit 1
done
expect() {
    local expected=$1 rc=0
    shift
    "$@" || rc=$?
    [[ $rc == "$expected" ]]
}
cpu=rv64,v=true,vext_spec=v1.0,elen=64
expect 77 "$qemu" -cpu rv64,v=false ./check
expect 77 "$qemu" -cpu "$cpu,vlen=128" ./check
expect 2 "$qemu" -cpu "$cpu,vlen=256" ./check --measure
expect 77 "$qemu" -cpu rv64,v=false ./select_compare
expect 77 "$qemu" -cpu "$cpu,vlen=128" ./select_compare
plans_sha=$(sha256sum plans.csv | cut -d' ' -f1)
for bits in 256 512; do
    trace=()
    if (( bits == 256 )); then trace=(-d in_asm -D translated.log); fi
    rc=0
    "$qemu" -cpu "$cpu,vlen=$bits" "${trace[@]}" ./check > "$bits.log" 2>&1 || rc=$?
    tail -n 4 "$bits.log"
    [[ $rc == 0 && $(grep -c '^PASS block_' "$bits.log") == 88 ]]
    grep -Fxq "PASS: 88 AOT selections plans=$plans_sha" "$bits.log"
done
riscv64-linux-gnu-nm -S --defined-only check > symbols.txt
python3 -I "$src/check-code.py" symbols.txt translated.log block_*.o
mkdir board
cp select_compare plans.csv "$src"/{shapes.csv,report-select.py,README.md} board/
echo "PASS: select-v1 guarded static candidates, checked decisions and execution paths"
