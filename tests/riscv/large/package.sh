#!/usr/bin/env bash
# Copy only the cross-linked checks. All three paths are tested by build-kit.
set -euo pipefail
unset CDPATH
[[ $# == 1 && $1 == /* && ! -e $1 && ! -L $1 ]]
out=$1
root=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$root/build/installed/large"
mkdir -p "$out/board"
for arch in rv64 x100; do
    cp "wide_$arch" "$out/board/"
    cp large_{copy,folded,symbolic,past,quotient,muldiv,remainder,negativeq}_"$arch".o "$arch.ir" \
        {folded,symbolic,past,quotient,muldiv,remainder,negativeq}-"$arch".ir "$out/"
    riscv64-linux-gnu-readelf -hA "wide_$arch" > "$out/$arch.elf"
    grep -q 'double-float ABI' "$out/$arch.elf"
    "${LLVM_OBJDUMP:-llvm-objdump-14}" -d --mattr=+m,+a,+f,+d,+c,+v \
        --disassemble-symbols="large_copy_$arch" "wide_$arch" > "$out/$arch.asm"
    grep -Fq "<large_copy_$arch>:" "$out/$arch.asm"
done
if grep -Eq 'Tag_RISCV_arch: .*_(v[0-9]|zve|zvl)' "$out/rv64.elf"; then exit 1; fi
grep -Eq 'Tag_RISCV_arch: .*_v1p0_.*zvl256b' "$out/x100.elf"
grep -Eq '[[:space:]]vle8\.v[[:space:]]' "$out/x100.asm"
grep -Eq '[[:space:]]vse8\.v[[:space:]]' "$out/x100.asm"
for mode in extent folded-extent negative floating stride output-stride shift-stride bytes small-limit folded-limit; do
    cp "$mode/generator.log" "$out/$mode.log"
done
echo "PASS: packaged sparse-address-space checks"
