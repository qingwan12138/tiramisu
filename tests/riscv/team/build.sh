#!/usr/bin/env bash
# Build and validate a reusable team against one already verified X100 kit.
set -euo pipefail
unset CDPATH
export LC_ALL=C HL_NUM_THREADS=1
ulimit -c 0
if [[ $# != 1 || $1 != /* || -e $1 || -L $1 ]]; then
    echo "usage: bash tests/riscv/team/build.sh /absolute/fresh/output" >&2
    exit 2
fi
src=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$src/../../.." && pwd)
cd "$root"
commit=$(git rev-parse HEAD)
git diff --quiet --ignore-submodules=untracked HEAD --
host=$root/build/host-install
ready=$root/build/rvv-x100/ready
for file in riscv_runtime.h riscv_parallel.h riscv_team.h; do
    cmp "include/tiramisu/$file" "$host/include/tiramisu/$file"
done
(cd "$ready"; sha256sum --quiet --strict -c K3-SHA256SUMS)
kit=$(sha256sum "$ready/X100-SHA256SUMS" | cut -d' ' -f1)
mkdir -- "$1"
cd -- "$1"
mkdir board inner
tar -xzf "$ready/x100-rvv1p0-vlen256.tar.gz" -C inner
cmp "$ready/X100-SHA256SUMS" inner/SHA256SUMS
(cd inner; sha256sum --quiet --strict -c SHA256SUMS)
[[ $(head -n1 inner/build-info.txt) == "Tiramisu $commit" ]]

cc=${CXX:-g++}
rv=${RISCV_CXX:-riscv64-linux-gnu-g++}
qemu=${QEMU_RISCV64:-qemu-riscv64}
flags=(-std=c++17 -O2 -pthread -fno-lto)
arch=(-march=rv64gc -mabi=lp64d -static)
options=("${flags[@]}" -I"$host/include" -Iinner "${arch[@]}")
libs=(-ldl -lm)
runtime=inner/gemm_plain_scalar.o
kernels=(inner/gemm_wide_plain_scalar.o inner/gemm_wide_plain_rvv.o)
expect() {
    local expected=$1 rc=0
    shift
    "$@" || rc=$?
    [[ $rc == "$expected" ]] || { echo "expected $expected, received $rc" >&2; exit 1; }
}
elf() {
    riscv64-linux-gnu-readelf -hA "$1" > "$1.elf"
    grep -Eq 'Class: +ELF64' "$1.elf"
    grep -Eq 'Machine: +RISC-V' "$1.elf"
    grep -Fq 'double-float ABI' "$1.elf"
}

for test in team parallel; do
    "$cc" "${flags[@]}" -Wall -Wextra -Werror -I"$host/include" \
        "$src/../$test/runtime_test.cpp" -o "$test-test"
    timeout 90 "./$test-test"
done
bash "$src/reentry.sh" "$host/include" "$PWD/reentry"
python3 -I "$src/report-team.py" --self-test

riscv64-linux-gnu-nm "${kernels[@]}" > kernels.txt
! grep -Eq ' halide_(malloc|do_par_for|do_parallel_tasks)$' kernels.txt || exit 1
riscv64-linux-gnu-nm -g --defined-only "$runtime" > runtime.txt
grep -Eq ' halide_malloc$' runtime.txt
"$rv" "${options[@]}" "$src/qemu.cpp" "${kernels[@]}" "$runtime" "${libs[@]}" -o qemu_team
"$rv" "${options[@]}" -DTEAM_SHA=\"$commit\" -DTEAM_KIT=\"$kit\" \
    -c "$src/check.cpp" -o driver.o
elf driver.o
! grep -Eq '_v[0-9]|_zve|_zvl' driver.o.elf || exit 1
{
    echo "Tiramisu $commit"
    echo "X100-SHA256SUMS $kit"
    echo "team-v1 16,64,35 blocks on eight cores; 3 warmups 24 rounds 16 separate outputs"
    echo "Flags ${flags[*]} ${arch[*]} ${libs[*]}"
    "$rv" --version
    riscv64-linux-gnu-ld --version
    sha256sum driver.o "${kernels[@]}" "$runtime"
    (cd "$host/include/tiramisu"; sha256sum riscv_runtime.h riscv_parallel.h riscv_team.h)
    (cd "$src"; sha256sum check.cpp workload.h measure.h report-team.py)
    (cd "$src/.."; sha256sum coverage/matrix/guard.h)
} > board/driver-inputs.txt
digest=$(sha256sum board/driver-inputs.txt | cut -d' ' -f1)
printf 'extern "C" const char team_inputs[] = "%s";\n' "$digest" > identity.cpp
"$rv" "${options[@]}" driver.o identity.cpp "${kernels[@]}" "$runtime" "${libs[@]}" -o board/check_team
elf board/check_team
riscv64-linux-gnu-nm --defined-only board/check_team > board-symbols.txt
[[ $(grep -Ec ' halide_malloc$' board-symbols.txt) == 1 ]]
[[ $(grep -Ec ' T gemm_wide_plain_(scalar|rvv)$' board-symbols.txt) == 2 ]]
for symbol in _start main gemm_wide_plain_scalar; do
    riscv64-linux-gnu-objdump -d --disassemble="$symbol" board/check_team > "$symbol.asm"
    grep -Fq "<$symbol>:" "$symbol.asm"
    ! grep -Eq '[[:space:]]v[a-z0-9_.]+[[:space:]]' "$symbol.asm" || exit 1
done
expect 2 "$qemu" -cpu rv64,v=false ./qemu_team --measure
expect 77 "$qemu" -cpu rv64,v=false ./board/check_team
expect 77 "$qemu" -cpu rv64,v=false ./board/check_team --measure
for bits in 0 128 256 512; do
    cpu=rv64,v=false
    if (( bits )); then cpu="rv64,v=true,vext_spec=v1.0,elen=64,vlen=$bits"; fi
    trace=()
    count=0
    if (( bits == 256 )); then
        trace=(-d in_asm -D translated.log)
        count=18
    elif (( bits == 512 )); then
        count=9
    fi
    timeout 180 "$qemu" -cpu "$cpu" "${trace[@]}" ./qemu_team 2>&1 | tee "$bits.log"
    grep -Fxq "PASS: team verification VLEN=$bits vector=$count scalar=$((24-count))" "$bits.log"
done
riscv64-linux-gnu-nm -S --defined-only qemu_team > symbols.txt
(cd inner; python3 -I "$src/../check-block-code.py" ../symbols.txt ../translated.log gemm_wide_plain_rvv.o)
cp "$src"/{README.md,report-team.py} board/
cp inner/{LICENSE,Halide-LICENSE.txt} board/
{
    head -n5 inner/build-info.txt
    echo "X100-SHA256SUMS $kit"
    (cd board; sha256sum driver-inputs.txt check_team report-team.py)
    cat board/check_team.elf
} > board/build-info.txt
(cd board; sha256sum driver-inputs.txt check_team report-team.py README.md build-info.txt > SHA256SUMS)
echo "PASS: team-v1 commit $commit kit $kit inputs $digest"
