#!/usr/bin/env bash
# Independent portable coverage after build-kit.sh scalar, including QEMU 6.2.
set -euo pipefail
unset CDPATH
export LC_ALL=C HL_NUM_THREADS=1
umask 077
ulimit -c 0
[[ $# == 0 && ${JOBS:-2} =~ ^[1-9][0-9]*$ ]] || exit 2
cd "$(dirname "$0")/../../.."
src="$PWD/tests/riscv/coverage"
out="$PWD/build/riscv/portable"
[[ ! -e "$out" && ! -L "$out" ]] || { echo "Use a new scalar build directory." >&2; exit 2; }
grep -Fxq 'WITH_RVV_TESTS:BOOL=OFF' build/CMakeCache.txt
[[ -f build/riscv/prefix/include/Halide.h && -f build/host-install/include/tiramisu/core.h ]]
[[ $(llvm-config-13 --version) == 13.* ]]
sha=$(git rev-parse HEAD)
git diff --quiet --ignore-submodules=untracked HEAD --
inputs=build/riscv/coverage-inputs.sha256
verify_inputs() {
    sha256sum --strict --quiet -c "$inputs"
    (cd build/host-install && sha256sum --strict --quiet -c lib/cmake/Tiramisu/TiramisuSHA256SUMS)
}
verify_inputs
{
    echo "Tiramisu $sha"
    echo "Halide $(git rev-parse HEAD:3rdParty/Halide)"
    echo "ISL tree $(git rev-parse HEAD:3rdParty/isl)"
    echo "LLVM $(llvm-config-13 --version)"
} | cmp - <(head -n 4 build/tests/riscv/rv64/build-info.txt)
mkdir "$out"
mkdir "$out/matrix"
python3 -I -B "$src/legacy/run.py" --check
python3 -I -B "$src/matrix/matrix.py" --scalar "$out/matrix" 2>&1 | tee "$out/matrix.log"
python3 -I -B "$src/legacy/run.py" --scalar "$out/legacy" 2>&1 | tee "$out/legacy.log"
[[ $(git rev-parse HEAD) == "$sha" ]]
git diff --quiet --ignore-submodules=untracked HEAD --
verify_inputs
mkdir "$out/board"
cp LICENSE "$inputs" "$out/board/"
cp build/riscv/prefix/share/doc/Halide/LICENSE.txt "$out/board/Halide-LICENSE.txt"
cd "$out"
cp -a matrix/board board/matrix
cp -a legacy/board board/legacy
cp matrix/build-info.txt board/
echo 'Modules matrix legacy' >>board/build-info.txt
(
    cd board
    [[ -z $(find . -type l -print -quit) ]]
    find . -type f ! -path ./SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
    sha256sum --strict --quiet -c SHA256SUMS
    sha256sum SHA256SUMS
)
XZ_OPT=-2 tar -cJf portable-rv64gc.tar.xz -C board .
sha256sum portable-rv64gc.tar.xz | tee portable-rv64gc.tar.xz.sha256
python3 -I -B "$src/../check-apps.py" portable-rv64gc.tar.xz --commit "$sha" \
    --digest "$(cut -d' ' -f1 portable-rv64gc.tar.xz.sha256)" --modules matrix legacy
echo "PASS: $sha portable LLVM 13 CPU coverage"
