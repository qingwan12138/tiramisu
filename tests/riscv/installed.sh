#!/usr/bin/env bash
# Build a user generator against an installation, outside the CMake build tree.
set -euo pipefail
export LC_ALL=C HL_NUM_THREADS=1
src=$(cd "$(dirname "$0")" && pwd)
host=$(realpath "$1")
deps=$(realpath "$2")
mode=$3
mkdir -p "$4"
cd "$4"
cp "$src"/stencil_{generator.cpp,size.h,check.cpp} .
cxx=${CXX:-g++}
"$cxx" -std=c++17 -O2 -I"$host/include" -I"$deps/include" stencil_generator.cpp \
    -L"$host/lib" -L"$deps/lib" -Wl,-rpath-link,"$deps/lib" \
    -ltiramisu -lHalide -lisl -pthread -ldl -o generator
LD_LIBRARY_PATH="$host/lib:$deps/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ./generator "$mode"

flags=()
if [[ $mode != host ]]; then
    cxx=${RISCV_CXX:-riscv64-linux-gnu-g++}
    flags=(-march=rv64gc -mabi=lp64d -static)
fi
if [[ $mode == rv64 ]]; then
    # Only the explicitly scalar object can omit the vector guard on RV64.
    flags+=(-DSTENCIL_SCALAR)
elif [[ $mode == x100 ]]; then
    "${LLVM_OBJDUMP:-llvm-objdump-14}" -d --mattr=+m,+a,+f,+d,+c,+v --no-show-raw-insn \
        --section=.text.stencil stencil.o > stencil.asm
    grep -Eq 'vf(add|macc|madd)\.v[fv]' stencil.asm
    grep -Fq 'vse32.v' stencil.asm
    riscv64-linux-gnu-readelf -hA stencil.o > stencil.elf
    grep -Eq 'Tag_RISCV_arch: .*_v1p0_.*zvl256b' stencil.elf
fi
"$cxx" -std=c++17 -O2 "${flags[@]}" -I"$host/include/tiramisu" -I"$deps/include" -I. \
    stencil_check.cpp stencil.o -pthread -ldl -lm -o check_stencil
qemu=${QEMU_RISCV64:-qemu-riscv64}
case "$mode" in
    host) ./check_stencil ;;
    # Jammy's QEMU lacks the v property. The plain rv64 model works on both releases.
    rv64) "$qemu" -cpu rv64 ./check_stencil ;;
    x100)
        for bits in 256 512; do
            "$qemu" -cpu "rv64,v=true,vext_spec=v1.0,vlen=$bits,elen=64" ./check_stencil
        done
        for cpu in rv64,v=false rv64,v=true,vext_spec=v1.0,vlen=128,elen=64; do
            rc=0
            "$qemu" -cpu "$cpu" ./check_stencil || rc=$?
            [[ $rc == 77 ]]
        done
        ;;
esac
