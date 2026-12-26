#!/usr/bin/env bash
# Run in the same clean Linux checkout immediately after build-kit.sh x100.
set -euo pipefail
unset CDPATH
export LC_ALL=C HL_NUM_THREADS=1
if [[ $# != 1 || $1 != /* || -e $1 || -L $1 ]]; then
    echo "usage: bash tests/riscv/parallel/build.sh /absolute/fresh/output" >&2
    exit 2
fi
src=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$src/../../.." && pwd)
cd "$root"
commit=$(git rev-parse HEAD)
git diff --quiet --ignore-submodules=untracked HEAD --
host="$root/build/host-install"
deps="$root/build/rvv-x100/prefix"
ready="$root/build/rvv-x100/ready"
cmp include/tiramisu/riscv_parallel.h "$host/include/tiramisu/riscv_parallel.h"
cmp include/tiramisu/riscv_runtime.h "$host/include/tiramisu/riscv_runtime.h"
(cd "$ready" && sha256sum --quiet --strict -c K3-SHA256SUMS)
kit=$(sha256sum "$ready/X100-SHA256SUMS" | cut -d' ' -f1)
mkdir -- "$1"
cd -- "$1"
out=$PWD
mkdir board inner
tar -xzf "$ready/x100-rvv1p0-vlen256.tar.gz" -C inner
cmp "$ready/X100-SHA256SUMS" inner/SHA256SUMS
(cd inner && sha256sum --quiet --strict -c SHA256SUMS)
[[ $(head -n 1 inner/build-info.txt) == "Tiramisu $commit" ]]

cxx=${CXX:-g++}
rvcc=${RISCV_CXX:-riscv64-linux-gnu-g++}
qemu=${QEMU_RISCV64:-qemu-riscv64}
flags=(-std=c++17 -O2 -pthread)
arch=(-march=rv64gc -mabi=lp64d -fno-lto -static)
common=("${flags[@]}" -I"$host/include")
rv=("${common[@]}" -Iinner "${arch[@]}")
libs=(-ldl -lm)
runtime=inner/gemm_plain_scalar.o
kernels=(inner/gemm_wide_plain_scalar.o inner/gemm_wide_plain_rvv.o)
expect_exit() {
    local expected=$1 rc=0
    shift
    "$@" || rc=$?
    if (( rc != expected )); then
        printf 'Expected exit %d, got %d for %s\n' "$expected" "$rc" "$*" >&2
        exit 1
    fi
}
check_rv() {
    riscv64-linux-gnu-readelf -hA "$1" > "$1.elf"
    grep -Eq 'Class: +ELF64' "$1.elf"
    grep -Eq 'Machine: +RISC-V' "$1.elf"
    grep -Fq 'double-float ABI' "$1.elf"
}

echo "Parallel worker policy, affinity, faults and stress"
"$cxx" "${common[@]}" -Wall -Wextra -Werror "$src/runtime_test.cpp" -o runtime_test
timeout 90 ./runtime_test
python3 -I "$src/report-parallel.py" --self-test
python3 -I "$src/verify-log.py" --self-test

# Generate one existing parallel tag against the installed compiler. Exercise
# Halide's own pool in its own process before testing the independent dispatcher.
"$cxx" "${common[@]}" -I"$deps/include" "$src/audit_generator.cpp" \
    -L"$host/lib" -L"$deps/lib" -Wl,-rpath-link,"$deps/lib" -ltiramisu -lHalide -lisl -ldl -o generator
LD_LIBRARY_PATH="$host/lib:$deps/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ./generator
test -s parallel_audit.o.h
check_rv parallel_audit.o
! grep -Eq '_v[0-9]|_zve|_zvl' parallel_audit.o.elf || exit 1
riscv64-linux-gnu-nm -u parallel_audit.o > audit-symbols.txt
grep -Eq ' halide_do_(par_for|parallel_tasks)$' audit-symbols.txt
"$rvcc" "${rv[@]}" -I. "$src/audit_check.cpp" parallel_audit.o "$runtime" \
    "${libs[@]}" -o board/parallel_audit
timeout 60 "$qemu" -cpu rv64,v=false ./board/parallel_audit

# The two wide kernels are already serial, both NoRuntime. The square
# RV64GC object supplies the only runtime in each independently linked binary.
riscv64-linux-gnu-nm "${kernels[@]}" > kernel-symbols.txt
if grep -Eq ' halide_(malloc|do_par_for|do_parallel_tasks)$' kernel-symbols.txt; then
    echo "Unexpected nested pool or second runtime" >&2
    exit 1
fi
riscv64-linux-gnu-nm -g --defined-only "$runtime" > runtime-symbols.txt
grep -Eq ' halide_malloc$' runtime-symbols.txt
"$rvcc" "${rv[@]}" -DPARALLEL_VERIFY_ONLY "$src/parallel_gemm.cpp" \
    "${kernels[@]}" "$runtime" "${libs[@]}" -o check_parallel
"$rvcc" "${rv[@]}" -DPARALLEL_COMMIT=\"$commit\" -DPARALLEL_KIT=\"$kit\" \
    -c "$src/parallel_gemm.cpp" -o driver.o
check_rv driver.o
! grep -Eq '_v[0-9]|_zve|_zvl' driver.o.elf || exit 1
# Bind the raw samples to the linked input objects. The separate identity
# object avoids a circular digest. Record the final binary hash independently.
{
    echo "Tiramisu $commit"
    echo "X100-SHA256SUMS $kit"
    echo "Flags ${flags[*]} ${arch[*]} ${libs[*]}"
    "$rvcc" --version
    riscv64-linux-gnu-ld --version
    sha256sum driver.o "${kernels[@]}" "$runtime"
} > board/driver-inputs.txt
driver=$(sha256sum board/driver-inputs.txt | cut -d' ' -f1)
printf 'extern "C" const char parallel_driver_sha256[] = "%s";\n' "$driver" > identity.cpp
"$rvcc" "${rv[@]}" -c identity.cpp -o identity.o
"$rvcc" "${rv[@]}" driver.o identity.o "${kernels[@]}" "$runtime" "${libs[@]}" -o board/parallel_gemm
check_rv board/parallel_gemm
for symbol in _start main gemm_wide_plain_scalar; do
    riscv64-linux-gnu-objdump -d --disassemble="$symbol" board/parallel_gemm > "$symbol.asm"
    grep -Fq "<$symbol>:" "$symbol.asm"
    if grep -Eq '[[:space:]]v[a-z0-9_.]+[[:space:]]' "$symbol.asm"; then
        echo "Vector instruction in $symbol" >&2
        exit 1
    fi
done

expect_exit 2 "$qemu" -cpu rv64,v=false ./check_parallel --measure
expect_exit 77 "$qemu" -cpu rv64,v=false ./board/parallel_gemm
for bits in 0 128 256 512; do
    cpu=rv64,v=false
    if (( bits )); then cpu="rv64,v=true,vext_spec=v1.0,vlen=$bits,elen=64"; fi
    trace=()
    if (( bits == 256 )); then trace=(-d in_asm -D translated.log); fi
    path=scalar
    if (( bits >= 256 )); then path=rvv; fi
    timeout 120 "$qemu" -cpu "$cpu" "${trace[@]}" ./check_parallel 2>&1 | tee "$bits.log"
    grep -Fxq "PASS: verification-only AOT GEMM VLEN=$bits path=$path" "$bits.log"
done
riscv64-linux-gnu-nm -S --defined-only check_parallel > symbols.txt
(cd inner && python3 -I "$src/../check-block-code.py" ../symbols.txt ../translated.log gemm_wide_plain_rvv.o)

cp "$src"/{README.md,report-parallel.py,verify-log.py} board/
cp inner/{LICENSE,Halide-LICENSE.txt} board/
{
    head -n 5 inner/build-info.txt
    echo "X100-SHA256SUMS $kit"
    "$rvcc" --version
    sha256sum "$runtime" "${kernels[@]}" parallel_audit.o driver.o
    (cd board && sha256sum driver-inputs.txt parallel_gemm parallel_audit)
    cat audit-symbols.txt board/parallel_gemm.elf
} > board/build-info.txt
echo "PASS: verified parallel workload in $out/board from $commit"
