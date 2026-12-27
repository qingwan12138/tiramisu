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
"$cxx" -std=c++17 -Wall -Wextra -Wpedantic -Werror -O2 -I"$host/include" "$src/search.cpp" -o search
./search
"$cxx" -std=c++17 -O2 -I"$host/include" -I"$deps/include" generator.cpp \
    -L"$host/lib" -L"$deps/lib" -Wl,-rpath-link,"$deps/lib" \
    -ltiramisu -lHalide -lisl -pthread -ldl -o generator
for mode in predicate multiple tagged overlap reordered seed-let seed-library seed-drop \
            input-let input-library input-drop manual edge cycle constant occupied check emit; do
    echo "Installed register planner: $mode"
    if [[ $mode == cycle ]]; then
        # A self-edge is rejected by after() before the planner sees a graph.
        rc=0
        LD_LIBRARY_PATH="$host/lib:$deps/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
            ./generator cycle >cycle.log 2>&1 || rc=$?
        [[ $rc == 1 ]] && grep -Fq 'Ordering seed after seed would create a scheduling cycle' cycle.log ||
            { cat cycle.log >&2; exit 1; }
        [[ ! -e checked_reduction.o && ! -e checked_reduction.o.h ]]
        echo "PASS: rejected self-edge before analysis"
        continue
    fi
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

mkdir search-aot
(
    cd search-aot
    LD_LIBRARY_PATH="$host/lib:$deps/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ../generator search
    cp ../check.cpp ../shape.h .
    "${RISCV_CXX:-riscv64-linux-gnu-g++}" -std=c++17 -O2 -march=rv64gc -mabi=lp64d -static \
        -I"$host/include" -I"$deps/include" check.cpp checked_reduction.o "$runtime" \
        -pthread -ldl -lm -o check_search
    for bits in 256 512; do
        "$qemu" -cpu "rv64,v=true,vext_spec=v1.0,vlen=$bits,elen=64" ./check_search
    done
    for cpu in rv64,v=false rv64,v=true,vext_spec=v1.0,vlen=128,elen=64; do
        rc=0
        "$qemu" -cpu "$cpu" ./check_search || rc=$?
        [[ $rc == 77 ]]
    done
)

# Check the final schedule, including edits made after apply(). The v1
# generator deliberately omits StrictFloat and still guards its vector axis.
cp "$src"/{ordered.cpp,ordered-check.cpp,manual.cpp} .
for program in ordered manual; do
    "$cxx" -std=c++17 -O2 -I"$host/include" -I"$deps/include" "$program.cpp" \
        -L"$host/lib" -L"$deps/lib" -Wl,-rpath-link,"$deps/lib" \
        -ltiramisu -lHalide -lisl -pthread -ldl -o "$program"
done
schedule_case() (
    local program=$1 kernel=$2 mode=$3 diagnostic=$4 rc=0
    mkdir "$program-$mode"
    cd "$program-$mode"
    LD_LIBRARY_PATH="$host/lib:$deps/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "../$program" "$mode" \
        >generator.log 2>&1 || rc=$?
    if [[ -n $diagnostic ]]; then
        if [[ $rc != 1 || -e $kernel.o || -e $kernel.o.h ]] ||
           ! grep -Fq "$diagnostic" generator.log; then
            echo "Unexpected result for $program $mode, exit $rc, expected '$diagnostic'" >&2
            cat generator.log >&2
            exit 1
        fi
    else
        if [[ $rc != 0 || ! -s $kernel.o || ! -s $kernel.o.h ]]; then
            cat generator.log >&2
            exit 1
        fi
        if [[ $program == ordered && $mode != legacy ]]; then
            "${RISCV_CXX:-riscv64-linux-gnu-g++}" -std=c++17 -O2 -march=rv64gc -mabi=lp64d -static \
                -I. -I"$host/include" -I"$deps/include" ../ordered-check.cpp ordered_cells.o \
                "$runtime" -pthread -ldl -lm -o check_ordered
            for bits in 256 512; do
                "$qemu" -cpu "rv64,v=true,vext_spec=v1.0,vlen=$bits,elen=64" ./check_ordered
            done
            for cpu in rv64,v=false rv64,v=true,vext_spec=v1.0,vlen=128,elen=64; do
                rc=0
                "$qemu" -cpu "$cpu" ./check_ordered || rc=$?
                [[ $rc == 77 ]]
            done
        fi
    fi
    echo "PASS: $program schedule $mode"
)
ordered_case() { schedule_case ordered ordered_cells "$@"; }
for mode in base ast-base domain-reset restore legacy; do ordered_case "$mode" ""; done
ordered_case domain-reverse "Ordered time-space domain changed for tile1"
ordered_case domain-clear "Ordered root order changed for tile0"
ordered_case ast-half "Ordered schedule changed for tile1"
ordered_case ast-reverse "Ordered schedule changed for tile1"
ordered_case ast-input "Ordered access changed for a"
ordered_case legacy-half "Vector axis changed for tile1 at level 2"
ordered_case whole "Ordered schedule changed for tile0"
ordered_case half "Ordered schedule changed for tile1"
ordered_case reverse "Ordered schedule changed for tile1"
ordered_case reverse-tail "Ordered schedule changed for tile1"
ordered_case relaxed "Ordered schedule target mismatch"
ordered_case ir-relaxed "Ordered schedule target mismatch"
ordered_case scalar "Ordered schedule target mismatch"
ordered_case post-k "Ordered annotations changed for tile0"
ordered_case post-vector "Ordered annotations changed for tile1"
ordered_case post-fuse "Ordered stage dependencies changed"
ordered_case post-seed "Ordered stage changed for seed"
ordered_case post-update "Ordered stage changed for tile0"
ordered_case post-output-map "Ordered access changed for seed"
ordered_case post-input-map "Ordered access changed for a"
ordered_case input-stride "Ordered buffer changed for x"
ordered_case output-stride "Ordered buffer changed for z"
ordered_case post-let "Ordered stage changed for tile1"
for mode in base restore split inner host scalar sum-base; do
    schedule_case manual manual_axis "$mode" ""
done
for mode in stale stale-inner inner-stale ir obj after-ast after-stmt; do
    schedule_case manual manual_axis "$mode" "Vector axis changed for fill at level 1"
done
for mode in sum sum-ir; do
    schedule_case manual manual_axis "$mode" "Vector axis changed for update at level 1"
done
# Splitting may rename update zero before the target is known.
schedule_case manual manual_axis sum-split "Vector axis changed for "
cd ..
mv staging verified
mkdir board
cp verified/check board/check_planner
cp verified/ordered-base/check_ordered board/
cp verified/search-aot/check_search board/
cmp verified/check board/check_planner
echo "PASS: installed planner, RV64GC relink and guarded RVV execution"
