#!/usr/bin/env bash
# Run after build-kit.sh x100 in the same standalone host checkout.
set -euo pipefail
unset CDPATH
export LC_ALL=C HL_NUM_THREADS=1
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
src="$root/tests/riscv"
out="$root/build/rvv-x100"
host="$root/build/host-install"
deps="$out/prefix"
work="$out/block-work"
ready="$out/block-ready"
commit=$(git rev-parse HEAD)
git diff --quiet --ignore-submodules=untracked HEAD --
mkdir "$work" "$ready"
cd "$work"
mkdir inner package
tar -xzf "$out/ready/x100-rvv1p0-vlen256.tar.gz" -C inner
cmp "$out/ready/X100-SHA256SUMS" inner/SHA256SUMS
(cd inner && sha256sum --quiet --strict -c SHA256SUMS)
[[ $(head -n 1 inner/build-info.txt) == "Tiramisu $commit" ]]

rvcc=${RISCV_CXX:-riscv64-linux-gnu-g++}
qemu=${QEMU_RISCV64:-qemu-riscv64}
objdump=${LLVM_OBJDUMP:-llvm-objdump-14}
flags=(-std=c++17 -O2 -march=rv64gc -mabi=lp64d -static)
libs=(-pthread -ldl -lm)
cpu256=rv64,v=true,vext_spec=v1.0,vlen=256,elen=64
cpu512=rv64,v=true,vext_spec=v1.0,vlen=512,elen=64,rvv_ta_all_1s=on,rvv_ma_all_1s=on

expect_exit() {
    local wanted=$1 rc=0
    shift
    "$@" || rc=$?
    if (( rc != wanted )); then
        echo "Expected exit $wanted, got $rc from $*" >&2
        exit 1
    fi
}
check_guards() {
    local program=$1
    expect_exit 2 "$qemu" -cpu "$cpu256" "$program" --measure
    expect_exit 77 "$qemu" -cpu rv64,v=false "$program"
    expect_exit 77 "$qemu" -cpu rv64,v=true,vext_spec=v1.0,vlen=128,elen=64 "$program"
}

# Only this translation unit needs the v1.0 intrinsics. The harness and
# shared Halide runtime stay scalar. Never bundle the simulated test driver.
echo "Building x100-micro with Clang RVV intrinsics"
micro="$src/x100-micro"
clang++-18 --target=riscv64-linux-gnu --sysroot=/usr/riscv64-linux-gnu \
    -std=c++17 -O3 -march=rv64gcv_zvl256b -mabi=lp64d -c "$micro/micro.cpp" -o micro.o
"$rvcc" "${flags[@]}" -DMICRO_VERIFY_ONLY -Iinner "$micro/compare.cpp" micro.o \
    inner/gemm_plain_{scalar,rvv}.o inner/gemm_wide_plain_{scalar,rvv}.o \
    inner/gemm_tail_unrolled_scalar.o inner/gemm_tail_plain_rvv.o "${libs[@]}" -o check_micro
check_guards ./check_micro
for cpu in "$cpu256" "$cpu512"; do
    echo "x100-micro guard and numerical checks: $cpu"
    "$qemu" -cpu "$cpu" ./check_micro
done
python3 -I "$src/report-block.py" --self-test

# Use the installed Tiramisu/Halide 14/ISL headers and libraries.
"${CXX:-g++}" -std=c++17 -O2 -I"$host/include" -I"$deps/include" \
    "$src/block_generator.cpp" -L"$host/lib" -L"$deps/lib" -Wl,-rpath-link,"$deps/lib" \
    -ltiramisu -lHalide -lisl -pthread -ldl -o generator
# Check the public generator's explicit search mode outside both frozen
# comparison suites. Invalid lists must leave no object or header.
mkdir planner-cli
(
    cd planner-cli
    export LD_LIBRARY_PATH="$host/lib:$deps/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    expect_exit 2 ../generator empty 4 32 64 search --checked
    expect_exit 2 ../generator trailing 4 32 64 automatic --checked r4g2
    expect_exit 2 ../generator typo 4 32 64 search --checked r4g2-typo
    expect_exit 1 ../generator duplicate 4 7 64 search --checked r4g2 r4g2 >duplicate.log
    grep -q 'duplicate-tile' duplicate.log
    test -z "$(find . -name '*.o' -o -name '*.o.h')"
    ../generator chosen 32 64 64 search --checked r4g3 r3g2-loop-r >chosen.ir
    grep -Eq '^DECISION (r4g3|r3g2-loop-r) minimum-estimated-work ordered-f32-v2 8 ' chosen.ir
    grep -Fq 'Candidate r3g2-loop-r ' chosen.ir
    test -s chosen.o
    test -s chosen.o.h
)
cp inner/{build-info.txt,gemm_plain_scalar.o,HalideBuffer.h,HalideRuntime.h,riscv_runtime.h,LICENSE,Halide-LICENSE.txt} package/
cp "$src"/{block_generator.cpp,register_block.h,block_compare.cpp,report-block.py,check-block-code.py,block-aot.sh} package/
mkdir -p package/tiramisu/schedule
cp "$host"/include/tiramisu/schedule/{register_block.h,register_plan.h} package/tiramisu/schedule/
cd package
objects=()
generate() {
    local name=$1
    echo "Generating $*"
    LD_LIBRARY_PATH="$host/lib:$deps/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
        ../generator "$@" > "$name.ir" || { tail -100 "$name.ir" >&2; exit 1; }
    test -s "$name.ir"
    test -s "$name.o.h"
    riscv64-linux-gnu-readelf -hA "$name.o" > "$name.elf"
    grep -Eq 'Class: +ELF64' "$name.elf"
    grep -Eq 'Machine: +RISC-V' "$name.elf"
    grep -q 'double-float ABI' "$name.elf"
    grep -Eq 'Tag_RISCV_arch: .*_v1p0_.*zvl256b' "$name.elf"
    "$objdump" -d --mattr=+m,+a,+f,+d,+c,+v --no-show-raw-insn \
        --section=".text.$name" "$name.o" > "$name.asm"
    grep -Fq "<$name>:" "$name.asm"
    symbols=$(riscv64-linux-gnu-nm -g --defined-only "$name.o")
    if grep -Eq ' halide_malloc$' <<< "$symbols"; then
        echo "Unexpected duplicate runtime in $name" >&2
        exit 1
    fi
    objects+=("$name.o")
}
for dims in 'square 64 64 64' 'wide 96 128 96' 'tail 36 67 52' \
            'rect 48 80 40' 'odd 37 71 53' 'shortcol 5 7 11'; do
    read -r shape m n k <<< "$dims"
    for variant in plain tiled unrolled r4g2 r4g4 r6g2; do
        generate "block_${shape}_$variant" "$m" "$n" "$k" "$variant"
    done
done
link() {
    "$rvcc" "${flags[@]}" -I. -DBLOCK_COMMIT=\"$commit\" block_compare.cpp \
        gemm_plain_scalar.o "${objects[@]}" "${libs[@]}" "$@"
}
link -DBLOCK_VERIFY_ONLY -o ../check_block
link -o block_compare
check_guards ../check_block
echo "Generated AOT correctness only, VLEN 256 and 512"
"$qemu" -cpu "$cpu256" -d in_asm -D ../translated.log ../check_block
"$qemu" -cpu "$cpu512" ../check_block
riscv64-linux-gnu-nm -S --defined-only ../check_block > ../symbols.txt
python3 -I "$src/check-block-code.py" ../symbols.txt ../translated.log "${objects[@]}"
riscv64-linux-gnu-readelf -hA block_compare >> build-info.txt
echo "Source revision $commit" >> build-info.txt
files=(block_compare build-info.txt block_generator.cpp register_block.h block_compare.cpp
       tiramisu/schedule/register_block.h tiramisu/schedule/register_plan.h
       report-block.py check-block-code.py block-aot.sh gemm_plain_scalar.o
       HalideBuffer.h HalideRuntime.h riscv_runtime.h LICENSE Halide-LICENSE.txt)
for object in "${objects[@]}"; do
    files+=("${object%.o}".{o,o.h,ir,asm,elf,trace})
done
sha256sum "${files[@]}" > SHA256SUMS
tar -czf "$ready/x100-block-aot.tar.gz" SHA256SUMS "${files[@]}"
cd "$ready"
sha256sum x100-block-aot.tar.gz | tee x100-block-aot.tar.gz.sha256
