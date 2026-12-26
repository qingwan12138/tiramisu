#!/usr/bin/env bash
# Run after build-kit.sh x100. All generator invocations use a new process.
set -euo pipefail
unset CDPATH
export LC_ALL=C HL_NUM_THREADS=1
if [[ $# != 1 || $1 != /* || -e $1 || -L $1 ]]; then
    echo "Usage: bash tests/riscv/planner/build.sh ABSOLUTE_NEW_DIRECTORY" >&2
    exit 2
fi
src=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$src/../../.." && pwd)
host="$root/build/host-install"
deps="$root/build/rvv-x100/prefix"
runtime="$root/build/tests/riscv/x100/gemm_plain_scalar.o"
test -s "$runtime"
mkdir -- "$1"
cd "$1"
mkdir staging
cd staging
cp "$src"/{generator.cpp,rank.cpp,shape.h,check.cpp} .

cxx=${CXX:-g++}
"$cxx" -std=c++17 -Wall -Wextra -Wpedantic -Werror -O2 -I"$host/include" rank.cpp -o rank
./rank
"$cxx" -std=c++17 -O2 -I"$host/include" -I"$deps/include" generator.cpp \
    -L"$host/lib" -L"$deps/lib" -Wl,-rpath-link,"$deps/lib" \
    -ltiramisu -lHalide -lisl -pthread -ldl -o generator
for mode in predicate multiple tagged overlap reordered seed-let seed-library seed-drop \
            input-let input-library input-drop manual edge cycle constant occupied check emit; do
    echo "Installed register planner: $mode"
    LD_LIBRARY_PATH="$host/lib:$deps/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ./generator "$mode"
done
test -s checked_reduction.o.h
riscv64-linux-gnu-readelf -hA checked_reduction.o > checked_reduction.elf
grep -Eq 'Class: +ELF64' checked_reduction.elf
grep -Eq 'Machine: +RISC-V' checked_reduction.elf
grep -q 'double-float ABI' checked_reduction.elf
grep -Eq 'Tag_RISCV_arch: .*_v1p0_.*zvl256b' checked_reduction.elf
riscv64-linux-gnu-nm -g --defined-only checked_reduction.o > symbols.txt
if grep -q ' halide_malloc$' symbols.txt; then
    echo "Duplicate runtime" >&2
    exit 1
fi
"${RISCV_CXX:-riscv64-linux-gnu-g++}" -std=c++17 -O2 -march=rv64gc -mabi=lp64d -static \
    -I"$host/include" -I"$deps/include" check.cpp checked_reduction.o "$runtime" \
    -pthread -ldl -lm -o check
qemu=${QEMU_RISCV64:-qemu-riscv64}
for cpu in rv64,v=false rv64,v=true,vext_spec=v1.0,vlen=128,elen=64; do
    rc=0
    "$qemu" -cpu "$cpu" ./check || rc=$?
    [[ $rc == 77 ]]
done
for bits in 256 512; do
    "$qemu" -cpu "rv64,v=true,vext_spec=v1.0,vlen=$bits,elen=64" ./check
done
cd ..
mv staging verified
mkdir board
cp verified/check board/check_planner
cmp verified/check board/check_planner
echo "PASS: installed planner, RV64GC relink and guarded RVV execution"
