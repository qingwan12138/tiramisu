#!/usr/bin/env bash
# Exercise the installed SDK from a separate project and two relocated prefixes.
set -euo pipefail
unset CDPATH CMAKE_PREFIX_PATH Tiramisu_DIR Tiramisu_ROOT LD_LIBRARY_PATH
unset CPATH CPLUS_INCLUDE_PATH LIBRARY_PATH HL_TARGET HL_LLVM_ARGS
export LC_ALL=C HL_NUM_THREADS=1
if [[ $# != 4 || ( $3 != scalar && $3 != x100 ) ]]; then
    echo "usage: $0 HOST_INSTALL DEPENDENCY_PREFIX scalar|x100 OUTPUT_DIRECTORY" >&2
    exit 2
fi

src=$(cd "$(dirname "$0")" && pwd -P)
host=$(realpath "$1")
deps=$(realpath "$2")
profile=$3
mkdir -p "$4"
work=$(realpath "$(mktemp -d "$4/consumer.XXXXXXXX")")
sdk="$work/relocated SDK"
mkdir -p "$sdk/host/lib" "$sdk/deps/lib" "$work/example"
cp "$src"/{CMakeLists.txt,generator.cpp,check.cpp} "$work/example/"
cp -aL "$host/include" "$sdk/host/"
cp -a "$host/lib/cmake" "$sdk/host/lib/"
cp -L "$host/lib/libtiramisu.so" "$sdk/host/lib/"
manifest=lib/cmake/Tiramisu/TiramisuSHA256SUMS
(cd "$sdk/host" && sha256sum --quiet --strict -c "$manifest")
cp -aL "$deps/include" "$sdk/deps/"
for lib in Halide isl; do
    file="$deps/lib/lib$lib.so"
    soname=$(readelf -d "$file" | sed -n 's/.*(SONAME).* \[\([^]]*\)\].*/\1/p')
    [[ $soname =~ ^lib(Halide|isl)\.so\.[0-9]+$ ]]
    cp -L "$file" "$sdk/deps/lib/$soname"
    ln -s "$soname" "$sdk/deps/lib/lib$lib.so"
done

if grep -RFq -e "$host" -e "$deps" -e "$(realpath "$src/../../..")" "$sdk/host/lib/cmake/Tiramisu"; then
    echo "An installed CMake file embeds the original build or install path" >&2
    exit 1
fi

cd "$work"
configure=(cmake -S example -DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF
    -DCMAKE_FIND_USE_SYSTEM_PACKAGE_REGISTRY=OFF -DCMAKE_CXX_STANDARD=11)
if "${configure[@]}" -B missing -DCMAKE_PREFIX_PATH="$sdk/host" > missing.log 2>&1 ||
   ! grep -Fq "matching Halide prefix" missing.log; then
    cat missing.log >&2
    exit 1
fi
bad="$work/mixed"
cp -a "$sdk/host" "$bad"
reject_mismatch() {
    if "${configure[@]}" -B "reject-$1" -DCMAKE_PREFIX_PATH="$bad;$sdk/deps" > "$bad/log" 2>&1 ||
       ! grep -Fq "Tiramisu SDK mismatch" "$bad/log"; then
        cat "$bad/log" >&2
        exit 1
    fi
    echo "Rejected mixed SDK ($1)"
}
for part in include/tiramisu/core.h lib/libtiramisu.so; do
    # A copied SDK can have identical mtimes and a different C++ class layout.
    printf '\nchanged\n' >> "$bad/$part"
    touch -r "$sdk/host/$part" "$bad/$part"
    reject_mismatch "${part##*/}"
    cp -p "$sdk/host/$part" "$bad/$part"
done
# All listed hashes still match. Require the exact set of paths, in any order.
awk 'NR==1 { first=$0 } NR==2 { $0=first } 1' "$sdk/host/$manifest" > "$bad/$manifest"
reject_mismatch duplicate
sed '1d' "$sdk/host/$manifest" > "$bad/$manifest"
reject_mismatch missing
sed '1s|  |  ./|' "$sdk/host/$manifest" > "$bad/$manifest"
reject_mismatch alias
tac "$host/$manifest" > "$sdk/host/$manifest"
"${configure[@]}" -B build -DCMAKE_PREFIX_PATH="$sdk/host;$sdk/deps"
cmake --build build --parallel 1
ldd build/generator > loaded.txt
for lib in host/lib/libtiramisu.so deps/lib/libHalide.so deps/lib/libisl.so; do
    if ! grep -Fq "$sdk/$lib" loaded.txt; then
        cat loaded.txt >&2
        exit 1
    fi
done

modes=(host rv64)
if [[ $profile == x100 ]]; then modes+=(x100); fi
for mode in "${modes[@]}"; do
    mkdir "$work/$mode"
    cd "$work/$mode"
    "$work/build/generator" "$mode"
    readelf -hA affine.o > affine.elf
    cxx=${CXX:-c++}
    flags=()
    if [[ $mode == host ]]; then
        grep -Eq 'Machine: +.*X86-64$' affine.elf
    else
        cxx=${RISCV_CXX:-riscv64-linux-gnu-g++}
        flags=(-static -march=rv64gc -mabi=lp64d)
        grep -Eq 'Machine: +RISC-V$' affine.elf
        grep -Fq 'double-float ABI' affine.elf
        if [[ $mode == x100 ]]; then
            flags+=(-DEXTERNAL_RVV)
            grep -Eq 'Tag_RISCV_arch: .*_v1p0_.*zvl256b' affine.elf
            "${LLVM_OBJDUMP:-llvm-objdump-14}" -d --mattr=+m,+a,+f,+d,+c,+v \
                --section=.text.affine affine.o > affine.asm
            grep -Fq 'vse32.v' affine.asm
        elif grep -Eq 'Tag_RISCV_arch: .*_v[0-9]' affine.elf; then
            echo "Unexpected RVV requirement on the scalar object" >&2
            exit 1
        fi
    fi
    "$cxx" -std=c++17 "${flags[@]}" -I"$sdk/host/include" -I"$sdk/deps/include" -I. \
        "$work/example/check.cpp" affine.o -pthread -ldl -lm -o check
    qemu=${QEMU_RISCV64:-qemu-riscv64}
    echo "Checking $mode"
    case "$mode" in
        host) ./check ;;
        rv64) "$qemu" -cpu rv64 ./check ;;
        x100)
            for bits in 256 512; do
                "$qemu" -cpu "rv64,v=true,vext_spec=v1.0,vlen=$bits,elen=64" ./check
            done
            rc=0
            "$qemu" -cpu "rv64,v=false" ./check || rc=$?
            [[ $rc == 77 ]]
            ;;
    esac
done
echo "PASS relocated external project ($profile)"
