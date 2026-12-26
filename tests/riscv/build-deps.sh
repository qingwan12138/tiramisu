#!/usr/bin/env bash
# Build the pinned host dependencies in a dedicated, disposable prefix.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
work="$root/build/riscv"
prefix="$work/prefix"
jobs=${JOBS:-2}
llvm=${LLVM_CONFIG:-llvm-config-13}

"$llvm" --version
targets=" $("$llvm" --targets-built) "
for arch in X86 RISCV; do
    if [[ $targets != *" $arch "* ]]; then
        echo "$llvm lacks $arch. Select an LLVM installation with both X86 and RISCV." >&2
        exit 1
    fi
done

# Never follow the submodule's moving master branch.
pin=$(git rev-parse HEAD:3rdParty/Halide)
if [[ ! -f 3rdParty/Halide/CMakeLists.txt ]]; then
    git submodule update --init --depth 1 -- 3rdParty/Halide
fi
if [[ $(git -C 3rdParty/Halide rev-parse HEAD) != "$pin" ]] ||
   ! git -C 3rdParty/Halide diff --quiet HEAD --; then
    echo "Expected Halide $pin. Use a fresh checkout for this build." >&2
    exit 1
fi

cmake -S 3rdParty/Halide -B "$work/halide" -G Ninja \
    -DCMAKE_INSTALL_PREFIX="$prefix" -DCMAKE_INSTALL_LIBDIR=lib \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS_RELEASE="-O1 -DNDEBUG" \
    -DLLVM_DIR="$("$llvm" --cmakedir)" -DClang_DIR="$("$llvm" --libdir)/cmake/clang" \
    -DHalide_SHARED_LLVM="${HALIDE_SHARED_LLVM:-ON}" -DTARGET_RISCV=ON -DTARGET_X86=ON \
    -DTARGET_WEBASSEMBLY=OFF -DWITH_TESTS=OFF -DWITH_TUTORIALS=OFF \
    -DWITH_PYTHON_BINDINGS=OFF -DWITH_UTILS=OFF
cmake --build "$work/halide" --parallel "$jobs"
cmake --install "$work/halide"

# Keep generated autotools files out of the vendored ISL source tree.
isl_src=$(mktemp -d "$work/isl.XXXXXXXX")
git archive HEAD:3rdParty/isl | tar -x -C "$isl_src"
(
    cd "$isl_src"
    touch aclocal.m4 configure Makefile.am Makefile.in doc/Makefile.in interface/Makefile.in isl_config.h.in
    ./configure --prefix="$prefix" --with-int=imath --disable-static
    make -j "$jobs"
    make install
)
