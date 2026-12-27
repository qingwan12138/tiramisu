#!/usr/bin/env bash
# Build in an isolated, clean x86-64 Linux checkout without a system install.
set -euo pipefail
unset CDPATH
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
export LC_ALL=C HL_NUM_THREADS=1
export JOBS=${JOBS:-2}
profile=${1:-x100}
case "$profile" in
    x100) work=rvv-x100; rvv=ON ;;
    scalar) work=riscv; rvv=OFF ;;
    *) echo "Usage: $0 [x100|scalar]" >&2; exit 2 ;;
esac
[[ $# -le 1 && $JOBS =~ ^[1-9][0-9]*$ ]] || { echo "Use one profile and a positive JOBS." >&2; exit 2; }
commit=$(git rev-parse HEAD)
check_sources() {
    if [[ $(git rev-parse HEAD) != "$commit" ]] || ! git diff --quiet --ignore-submodules=untracked HEAD --; then
        echo "The tracked sources must match $commit to label a kit with this revision." >&2
        exit 1
    fi
}
check_sources
# The existing x86 generators write to source-relative build/. Avoid sharing
# it with another compiler, configuration, running test or previous board kit.
prefix="$root/build/$work/prefix"
if [[ -n ${RISCV_CACHED_PREFIX:-} ]]; then
    # Actions restores only an exact match for the input revisions and LLVM version.
    [[ $RISCV_CACHED_PREFIX == "$prefix" && ! -L build && ! -L build/$work && ! -L $prefix &&
       -f $prefix/include/Halide.h && -f $prefix/include/isl/map.h ]] ||
        { echo "Incomplete or unexpected dependency cache." >&2; exit 1; }
    if [[ -n $(find build -mindepth 1 ! -path "build/$work" ! -path "build/$work/prefix" \
                ! -path "build/$work/prefix/*" -print -quit) ]]; then
        echo "Unexpected files beside the restored prefix. Use a fresh checkout." >&2
        exit 1
    fi
else
    if [[ -e build || -L build ]]; then
        echo "Use a fresh checkout. Existing build/ left untouched." >&2
        exit 1
    fi
    bash tests/riscv/build-deps.sh "$profile"
fi

echo "Building $profile from $commit"
cmake -S . -B build -G Ninja -DWITH_PYTHON_BINDINGS=OFF -DWITH_TESTS=ON -DWITH_RISCV_TESTS=ON \
    -DWITH_RVV_TESTS="$rvv" -DCMAKE_PREFIX_PATH="$prefix" -DISL_INCLUDE_DIRECTORY="$prefix/include" \
    -DISL_LIB_DIRECTORY="$prefix/lib"
targets=(riscv_aot_generator test_12 test_104 test_109)
if [[ $profile == x100 ]]; then targets+=(rvv_generator rvv_types_generator); fi
cmake --build build --parallel "$JOBS" --target "${targets[@]}"
cmake --install build --prefix "$PWD/build/host-install"
printf '%s\n' '#include <tiramisu/riscv_runtime.h>' 'int main() { return tiramisu::runtime::rvv_bits() != 0; }' |
  c++ -std=c++17 -Ibuild/host-install/include -x c++ - -o build/check_probe
./build/check_probe

bash tests/riscv/target-contract/run.sh build/host-install "$prefix" "$profile" build/installed/target-contract
bash tests/riscv/large/run.sh build/host-install "$prefix" "$profile" build/installed/large
bash tests/riscv/external/run.sh build/host-install "$prefix" "$profile" build/installed/external

echo "Testing the installed host compiler with an independent stencil application"
bash tests/riscv/installed.sh build/host-install "$prefix" host build/installed/host
bash tests/riscv/installed.sh build/host-install "$prefix" rv64 build/installed/rv64
if [[ $profile == x100 ]]; then
    bash tests/riscv/installed.sh build/host-install "$prefix" x100 build/tests/riscv/x100/stencil
else
    (
        cd build
        if ./riscv_aot_generator rv64 raw_rvv > reject.log 2>&1; then
          echo "Unpatched Halide accepted a raw RVV target" >&2
          exit 1
        fi
        grep -F "Halide 14 RVV requires" reject.log
        test ! -e raw_rvv.o
    )
fi

ctest --test-dir build -R '^(12|104|109)$' --no-tests=error --output-on-failure
ctest --test-dir build -L riscv --no-tests=error --verbose
check_sources
if [[ $profile == x100 ]]; then
    archive="$root/build/$work/x100-rvv1p0-vlen256.tar.gz"
    ready="$root/build/$work/ready"
    bash tests/riscv/package-x100.sh "$prefix" build/tests/riscv/x100
    bash tests/riscv/test-x100-launcher.sh "$archive"
    fixture="$root/build/$work/synthetic_csv"
    bash tests/riscv/test-x100-csv.sh "$archive" "$fixture"
    bash tests/riscv/prepare-k3.sh "$archive" "$ready"
    K3_TEST_CSV="$fixture" bash tests/riscv/test-k3-kit.sh "$ready"
    check_sources
    echo "Verified board kit: $ready"
    (cd "$ready" && sha256sum K3-SHA256SUMS)
else
    (
        out=build/tests/riscv/rv64
        {
          echo "Tiramisu $commit"
          echo "Halide $(git rev-parse HEAD:3rdParty/Halide)"
          echo "ISL tree $(git rev-parse HEAD:3rdParty/isl)"
          echo "LLVM $(llvm-config-13 --version)"
          riscv64-linux-gnu-g++ --version
          qemu-riscv64 --version
          riscv64-linux-gnu-readelf -hA "$out"/*.o "$out/check_aot"
        } > "$out/build-info.txt"
        cp tests/riscv/{runner.cpp,sizes.h,README.md} LICENSE "$out/"
        cp build/riscv/prefix/include/{HalideRuntime.h,HalideBuffer.h} "$out/"
        cp build/riscv/prefix/share/doc/Halide/LICENSE.txt "$out/Halide-LICENSE.txt"
        cd "$out"
        files=(*.o *.h check_aot build-info.txt runner.cpp LICENSE Halide-LICENSE.txt README.md)
        sha256sum "${files[@]}" > SHA256SUMS
        tar -czf "$root/build/riscv/rv64gc-lp64d.tar.gz" "${files[@]}" SHA256SUMS
    )
    (
        archive="$PWD/build/riscv/rv64gc-lp64d.tar.gz"
        cd "$(mktemp -d)"
        tar -xzf "$archive"
        sha256sum -c SHA256SUMS
        test -x check_aot
        export HL_NUM_THREADS=1
        qemu-riscv64 -cpu rv64 ./check_aot
        riscv64-linux-gnu-g++ -std=c++17 -O2 -march=rv64gc -mabi=lp64d -static -I. \
          runner.cpp *.o -pthread -ldl -lm -o relinked
        qemu-riscv64 -cpu rv64 ./relinked
    )
    check_sources
    sha256sum build/tests/riscv/rv64/build-info.txt build/host-install/lib/libtiramisu.so \
        build/host-install/lib/cmake/Tiramisu/TiramisuSHA256SUMS \
        build/riscv/prefix/{include/Halide.h,include/HalideBuffer.h,include/HalideRuntime.h,lib/libHalide.so,lib/libisl.so} \
        > build/riscv/coverage-inputs.sha256
    echo "Verified RV64 package: $root/build/$work/rv64gc-lp64d.tar.gz"
fi
