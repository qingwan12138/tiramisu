#!/usr/bin/env bash
# Compile the optional experiment against an already verified X100 kit.
set -euo pipefail
umask 077
unset CDPATH
if (( $# != 3 )); then
    echo "Usage: bash build.sh UNPACKED_KIT TRUSTED_X100_SHA256SUMS NEW_BUILD_DIR" >&2
    exit 2
fi
src=$(cd -- "$(dirname -- "$0")" && pwd)
kit=$(cd -- "$1" && pwd)
cmp -- "$2" "$kit/SHA256SUMS"
(cd "$kit" && sha256sum --quiet --strict -c SHA256SUMS && head -1 build-info.txt && sha256sum SHA256SUMS)
mkdir -- "$3"
cd -- "$3"
export TMPDIR="$PWD"
cp -- "$src"/{compare.cpp,micro.cpp,selected_aot.h,build.sh} .
g++ --version
g++ -std=c++17 -O3 -march=rv64gcv_zvl256b -mabi=lp64d -c micro.cpp -o micro.o
g++ -std=c++17 -O2 -march=rv64gc -mabi=lp64d -I"$kit" -c compare.cpp -o compare.o
g++ -march=rv64gc -mabi=lp64d compare.o micro.o \
    "$kit"/gemm_plain_{scalar,rvv}.o "$kit"/gemm_wide_plain_{scalar,rvv}.o \
    "$kit"/gemm_tail_unrolled_scalar.o "$kit"/gemm_tail_plain_rvv.o \
    -pthread -ldl -lm -o compare
sha256sum compare.cpp micro.cpp selected_aot.h build.sh micro.o compare.o compare > build.sha256
cat build.sha256
