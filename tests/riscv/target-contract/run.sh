#!/usr/bin/env bash
# Standalone API checks using installed SDK headers and libraries.
set -euo pipefail
unset CDPATH
export LC_ALL=C HL_NUM_THREADS=1
if [[ $# != 4 || ( $3 != scalar && $3 != x100 ) ]]; then
    echo "usage: $0 HOST_INSTALL DEPENDENCY_PREFIX scalar|x100 OUTPUT_DIRECTORY" >&2
    exit 2
fi
src=$(cd "$(dirname "$0")" && pwd)
host=$(realpath "$1")
deps=$(realpath "$2")
profile=$3
mkdir -p "$4"
cd "$(mktemp -d "$4/check.XXXXXXXX")"

cxx=${CXX:-g++}
flags=(-std=c++17 -I"$host/include" -I"$deps/include")
"$cxx" "${flags[@]}" -fsyntax-only "$src/overloads.cpp"
"$cxx" "${flags[@]}" "$src/generator.cpp" \
    -L"$host/lib" -L"$deps/lib" -Wl,-rpath-link,"$deps/lib" \
    -ltiramisu -lHalide -lisl -pthread -ldl -o generator
export LD_LIBRARY_PATH="$host/lib:$deps/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

reject() {
    local test=$1 expected=$2 action log rc=0
    ./generator supports "$test" || rc=$?
    [[ $rc == 3 ]] || { echo "Unexpected capability result for $test ($rc)" >&2; exit 1; }
    for action in ir object typed; do
        rc=0
        log=$(./generator "$action" "$test" 2>&1) || rc=$?
        if [[ $rc != 1 || $log != *"$expected"* || -e $test.o || -e $test.o.h ||
              -e typed_$test.o || -e typed_$test.o.h ]]; then
            echo "Unexpected $action result for $test ($rc) $log" >&2
            exit 1
        fi
    done
    echo "Rejected $test in the capability query, IR preview and AOT"
}

check_object() {
    local test=$1 header isa=${1#typed_}
    isa=${isa#mapping_}
    [[ -s $test.o && -s $test.o.h ]]
    header=$(readelf -h "$test.o")
    grep -Eq 'Class: +ELF64' <<< "$header"
    if [[ $isa == host || $isa == legacy ]]; then
        grep -Eq 'Machine: +.*X86-64$' <<< "$header"
    else
        grep -Eq 'Machine: +RISC-V$' <<< "$header"
        grep -Fq 'double-float ABI' <<< "$header"
        readelf -A "$test.o" > "$test.attributes"
        if [[ $isa == rvv ]]; then
            grep -Eq 'Tag_RISCV_arch: .*_v1p0_.*zvl256b' "$test.attributes"
        elif grep -Eq 'Tag_RISCV_arch: .*_v[0-9]' "$test.attributes"; then
            echo "Unexpected vector ISA on $test" >&2
            exit 1
        fi
    fi
    echo "Verified $test.o"
}

./generator legacy host
check_object legacy
./generator backend cpu
check_object cpu
for backend in gpu flexnlp; do
    rc=0
    log=$(./generator backend "$backend" 2>&1) || rc=$?
    if [[ $rc != 1 || $log != *"RISC-V AOT requires the CPU backend"* ||
          -e $backend.o || -e $backend.o.h ]]; then
        echo "Unexpected RISC-V backend result for $backend ($rc) $log" >&2
        exit 1
    fi
    echo "Rejected RISC-V with $backend"
done

valid=(host rv64 flags)
if [[ $profile == x100 ]]; then
    valid+=(rvv)
else
    reject rvv "Halide 14 RVV requires"
fi
for test in "${valid[@]}"; do
    if [[ $test != host ]]; then ./generator supports "$test"; fi
    ./generator ir "$test"
    ./generator object "$test"
    check_object "$test"
    ./generator typed "$test"
    check_object "typed_$test"
    if [[ $test != flags ]]; then
        ./generator mapping "$test"
        check_object "mapping_$test"
        for action in rank multiple; do
            if [[ $action == rank ]]; then
                expected="Access domain does not match the scheduled coordinates"
            else
                expected="Expected a single-valued storage access"
            fi
            rc=0
            log=$(./generator "$action" "$test" 2>&1) || rc=$?
            file=${action}_$test.o
            if [[ $rc != 1 || $log != *"$expected"* || -e $file || -e $file.h ]]; then
                echo "Unexpected $action result for $test ($rc) $log" >&2
                exit 1
            fi
            echo "Rejected $action storage mapping for $test before output"
        done
    fi
done
reject unknown "AOT requires a known OS"
reject bits "AOT requires a known OS"
reject jit "AOT cannot use the Halide JIT feature"
reject host_rvv "RVV requires a RISC-V architecture"
for test in rv32 os soft avx cuda; do
    reject "$test" "Unsupported RISC-V CPU target"
done
echo "Target API checks passed ($profile)"
