#!/usr/bin/env bash
# Build after build-kit.sh x100. Keep failed attempts in staging.
set -euo pipefail
unset CDPATH
export LC_ALL=C HL_NUM_THREADS=1
if [[ $# != 1 || $1 != /* || -e $1 || -L $1 ]]; then
    echo "Usage: bash tests/riscv/ordered-output/build.sh ABSOLUTE_NEW_DIRECTORY" >&2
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
cp "$src"/{generator.cpp,spec.h,check.cpp,audit.py} "$src/../coverage/matrix/guard.h" .
cxx=${CXX:-g++}
rvcc=${RISCV_CXX:-riscv64-linux-gnu-g++}
dump=${LLVM_OBJDUMP:-llvm-objdump-14}
qemu=${QEMU_RISCV64:-qemu-riscv64}
flags=(-std=c++17 -O2 -ffp-contract=off -I"$host/include" -I"$deps/include")
"$cxx" "${flags[@]}" generator.cpp -L"$host/lib" -L"$deps/lib" \
    -Wl,-rpath-link,"$deps/lib" -ltiramisu -lHalide -lisl -pthread -ldl -o generator
generate() {
    LD_LIBRARY_PATH="$host/lib:$deps/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ./generator "$@"
}
python3 -I -B audit.py --self-test
generate negative
generate list > cases.txt
for target in host rv64 x100; do
    mkdir "$target"
    if [[ $target == host ]]; then
        header=host/kernels.inc
    else
        header=rv64/kernels.inc
    fi
    while read -r id _; do
        name="oo_${target}_$id"
        echo "Ordered output $name"
        if ! generate "$target" "$id" > "$target/$name.ir" 2>&1; then
            cat "$target/$name.ir" >&2
            exit 1
        fi
        test -s "$name.o" && test -s "$name.o.h"
        mv "$name.o" "$name.o.h" "$target/"
        if [[ $target != host ]]; then
            riscv64-linux-gnu-readelf -hA "$target/$name.o" > "$target/$name.elf"
            grep -Eq 'Machine: +RISC-V' "$target/$name.elf"
            grep -q 'double-float ABI' "$target/$name.elf"
            if [[ $target == x100 ]]; then
                grep -Eq 'Tag_RISCV_arch: .*_v1p0_.*zvl256b' "$target/$name.elf"
            fi
            "$dump" -d --no-show-raw-insn --mattr=+m,+a,+f,+d,+c,+v "$target/$name.o" \
                > "$target/$name.asm"
        fi
        printf '#include "%s/%s.o.h"\n' "$target" "$name" >> "$header"
        printf '    {%s_argv, %s_metadata},\n' "$name" "$name" >> "$target/entries"
    done < cases.txt
    {
        printf 'constexpr matrix::Kernel %s_table[] = {\n' "$target"
        cat "$target/entries"
        echo '};'
    } >> "$header"
done
python3 -I -B audit.py

"$cxx" "${flags[@]}" -march=x86-64 -I. -Ihost check.cpp host/*.o -pthread -ldl -lm -o check_host
./check_host | tee host.log
grep -Fxq 'PASS ordered-output host 16/16' host.log
"$rvcc" "${flags[@]}" -march=rv64gc -mabi=lp64d -static -I. -Irv64 \
    check.cpp rv64/*.o x100/*.o "$runtime" -pthread -ldl -lm -o check_ordered_output
for bits in 0 128 256 512; do
    cpu="rv64,v=true,vext_spec=v1.0,vlen=$bits,elen=64"
    if [[ $bits == 0 ]]; then cpu="rv64,v=false"; fi
    if [[ $bits == 512 ]]; then cpu+=",rvv_ta_all_1s=on,rvv_ma_all_1s=on"; fi
    if (( bits < 256 )); then
        "$qemu" -cpu "$cpu" ./check_ordered_output rv64 > "rv64-$bits.log"
        grep -Fxq 'PASS ordered-output rv64 16/16' "rv64-$bits.log"
        rc=0
        "$qemu" -cpu "$cpu" ./check_ordered_output x100 > "reject-$bits.log" || rc=$?
        [[ $rc == 77 && ! -s reject-$bits.log ]]
    else
        trace=()
        if [[ $bits == 256 ]]; then
            # Restrict the translation trace to GEMV's linked entry point.
            riscv64-linux-gnu-nm -S check_ordered_output > symbols.txt
            read -r address size < <(awk '$3 == "T" && $4 == "oo_x100_gemv" {print $1, $2}' symbols.txt)
            [[ -n $address && -n $size ]]
            trace=(-d in_asm -dfilter "0x$address+0x$size" -D gemv.trace)
        fi
        "$qemu" -cpu "$cpu" "${trace[@]}" ./check_ordered_output x100 > "x100-$bits.log"
        grep -Fxq "ordered-output VLEN=$bits" "x100-$bits.log"
        grep -Fxq 'PASS ordered-output x100 16/16' "x100-$bits.log"
        if [[ $bits == 256 ]]; then python3 -I -B audit.py --trace gemv.trace; fi
    fi
done
cd ..
mv staging verified
mkdir board
cp verified/check_ordered_output board/
cmp verified/check_ordered_output board/check_ordered_output
echo "PASS: ordered outputs on x86-64, RV64GC and guarded RVV"
