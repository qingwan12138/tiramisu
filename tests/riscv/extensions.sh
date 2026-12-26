#!/usr/bin/env bash
# Build applications only after build-kit.sh x100 in a fresh checkout.
set -euo pipefail
unset CDPATH
cd "$(dirname "$0")/../.."
export LC_ALL=C HL_NUM_THREADS=1
ulimit -c 0
src=$PWD/tests/riscv
base=$PWD/build/rvv-x100
stage=$base/apps
ready=$base/apps-ready
test -s "$base/prefix/include/HalideBuffer.h"
test -f build/host-install/include/tiramisu/core.h
sha=$(git rev-parse HEAD)
git diff --quiet HEAD --
mkdir "$stage" "$ready"
mkdir "$stage"/{evidence,board}
[[ $# -gt 0 ]]
{
    echo "Tiramisu $sha"
    echo "Halide $(git rev-parse HEAD:3rdParty/Halide)"
    echo "ISL tree $(git rev-parse HEAD:3rdParty/isl)"
    echo "Patch $(git rev-parse HEAD:utils/rvv/halide14-x100.patch)"
    echo "LLVM $(llvm-config-14 --version)"
    g++ --version
    riscv64-linux-gnu-g++ --version
    qemu-riscv64 --version
    echo "Modules $*"
    sha256sum "$base/prefix/include/Halide.h" build/host-install/lib/libtiramisu.so
} > "$stage/evidence/build-info.txt"
cp "$stage/evidence/build-info.txt" LICENSE "$stage/board/"
cp "$base/prefix/share/doc/Halide/LICENSE.txt" "$stage/board/Halide-LICENSE.txt"
pack() {
    local kind=$1
    (
        cd "$stage/$kind"
        test -z "$(find . -type l -print -quit)"
        find . -type f ! -path ./SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
        sha256sum --quiet --strict -c SHA256SUMS
        tar -czf "$ready/$kind.tar.gz" .
        cd "$ready"
        sha256sum "$kind.tar.gz" | tee "$kind.tar.gz.sha256"
    )
}
rc=0
for module; do
    case "$module" in
        legacy) build=(python3 -I -B "$src/coverage/legacy/run.py") ;;
        matrix) build=(bash "$src/coverage/matrix/build.sh") ;;
        planner|parallel|selection|dispatch) build=(bash "$src/$module/build.sh") ;;
        *) echo "Unknown module: $module" >&2; exit 2 ;;
    esac
    out=$stage/$module
    log=$stage/evidence/$module.log
    status=0
    "${build[@]}" "$out" 2>&1 | tee "$log" || status=$?
    echo "Application $module exit $status" | tee -a "$log"
    if [[ -d $out ]]; then
        if [[ -d $out/board && $status == 0 ]]; then
            mv "$out/board" "$stage/board/$module"
        fi
        # Keep per-case evidence even when other modules fail. Do not publish
        # temporary host binaries, precompiled headers or a partial board kit.
        (
            cd "$out"
            mkdir "$stage/evidence/$module"
            find . -type f \( -name '*.csv' -o -name '*.log' -o -name '*.elf' \
                -o -name '*.ir' -o -name '*.asm' -o -name '*.trace' -o -name '*.txt' \
                -o -name '*.cpp' -o -name '*.json' -o -name '*.tsv' -o -name '*.o' \
                -o -name '*.cmd' -o -name '*.exit' -o -name '*.inc' \
                -o -name '*.h' -o -name '*.md' \) -print0 |
                xargs -0 -r cp --parents -t "$stage/evidence/$module" --
        )
    fi
    if (( status != 0 )); then rc=1; fi
done
pack evidence
test "$(git rev-parse HEAD)" = "$sha"
git diff --quiet HEAD --
if (( rc == 0 )); then pack board; fi
exit "$rc"
