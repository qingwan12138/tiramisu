#!/usr/bin/env bash
# Callers touch only selected pages of a sparse address-space reservation.
set -euo pipefail
unset CDPATH
export LC_ALL=C HL_NUM_THREADS=1
ulimit -c 0
if [[ $# != 4 || ( $3 != scalar && $3 != x100 ) ]]; then
    echo "Usage: $0 HOST_INSTALL DEPENDENCY_PREFIX scalar|x100 NEW_DIRECTORY" >&2
    exit 2
fi
src=$(cd "$(dirname "$0")" && pwd)
host=$(realpath "$1")
deps=$(realpath "$2")
mode=$3
test ! -e "$4"
mkdir -p "$4"
cd "$4"
cxx=${CXX:-g++}
inc=(-std=c++17 -O2 -I. -I"$host/include" -I"$deps/include")
"$cxx" "${inc[@]}" "$src/generator.cpp" -L"$host/lib" -L"$deps/lib" \
    -Wl,-rpath-link,"$deps/lib" -ltiramisu -lHalide -lisl -pthread -ldl -o generator
export LD_LIBRARY_PATH="$host/lib:$deps/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
archs=(host rv64)
if [[ $mode == x100 ]]; then archs+=(x100); fi
qemu=${QEMU_RISCV64:-qemu-riscv64}
cross=${RISCV_CXX:-riscv64-linux-gnu-g++}
for arch in "${archs[@]}"; do
    echo "Testing dense large buffers for $arch"
    for mode in copy folded symbolic past quotient muldiv remainder negativeq; do
        if [[ $mode == copy ]]; then ir=ir; name=$arch; else ir=$mode-ir; name=$mode-$arch; fi
        ./generator "$arch" "$ir" >"$name.ir"
        if grep -Eq 'signed_integer_overflow|floor_f(32|64)' "$name.ir"; then cat "$name.ir"; exit 1; fi
        ./generator "$arch" "$mode"
    done
    opts=()
    objs=(large_{copy,folded,symbolic,past,quotient,muldiv,remainder,negativeq}_"$arch".o)
    compiler=$cxx
    if [[ $arch != host ]]; then
        compiler=$cross
        opts=(-static -march=rv64gc -mabi=lp64d -fno-lto)
    fi
    if [[ $arch == x100 ]]; then
        opts+=(-DTEST_RVV)
        objs+=(large_copy_rv64.o)
    fi
    "$compiler" "${inc[@]}" "${opts[@]}" "$src/runner.cpp" "${objs[@]}" \
        -pthread -ldl -lm -o "wide_$arch"
    case "$arch" in
        host) ./wide_host ;;
        # QEMU 6.2 has no stable "v" property. Check HWCAP in the caller.
        rv64) "$qemu" -cpu rv64 ./wide_rv64 --expect-no-v ;;
        x100)
            rc=0
            "$qemu" -cpu rv64,v=true,vext_spec=v1.0,vlen=256,elen=64 ./wide_rv64 --expect-no-v || rc=$?
            [[ $rc == 77 ]]
            for bits in 256 512; do
                "$qemu" -cpu "rv64,v=true,vext_spec=v1.0,vlen=$bits,elen=64" ./wide_x100
            done
            for cpu in rv64,v=false rv64,v=true,vext_spec=v1.0,vlen=128,elen=64; do
                rc=0
                "$qemu" -cpu "$cpu" ./wide_x100 || rc=$?
                [[ $rc == 77 ]]
            done
            ;;
    esac
done
for bad in extent folded-extent negative floating stride output-stride shift-stride bytes small-limit folded-limit; do
    case "$bad" in
        extent|folded-extent|negative) diagnostic='extent exceeds' ;;
        floating) diagnostic='integer extent' ;;
        stride|output-stride|shift-stride) diagnostic='stride exceeds' ;;
        bytes|small-limit|folded-limit) diagnostic='byte count exceeds' ;;
    esac
    mkdir "$bad"
    (
        cd "$bad"
        rc=0
        ../generator rv64 "$bad" >generator.log 2>&1 || rc=$?
        [[ $rc == 1 ]] && grep -Fq "$diagnostic" generator.log || { cat generator.log >&2; exit 1; }
        [[ -z $(find . -name '*.o' -o -name '*.o.h') ]]
    )
    echo "PASS: $bad rejected before output"
done
