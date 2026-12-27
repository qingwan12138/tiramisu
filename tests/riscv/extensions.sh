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
python3 -I "$src/check-apps.py" --self-test
{
    echo "Tiramisu $sha"
    echo "Halide $(git rev-parse HEAD:3rdParty/Halide)"
    echo "ISL tree $(git rev-parse HEAD:3rdParty/isl)"
    echo "Patch $(git rev-parse HEAD:utils/rvv/halide14-x100.patch)"
    echo "LLVM $(llvm-config-14 --version)"
    g++ --version
    riscv64-linux-gnu-g++ --version
    qemu-riscv64 --version
    xz --version
    python3 --version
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
        # Most of these executables carry the same static libc/runtime.
        # A single xz stream retains the dictionary across ELF boundaries.
        XZ_OPT="-6 -T1" tar --sort=name --numeric-owner --owner=0 --group=0 \
            -cJf "$ready/$kind.tar.xz" .
        cd "$ready"
        sha256sum "$kind.tar.xz" | tee "$kind.tar.xz.sha256"
    )
}
rc=0
for module; do
    case "$module" in
        legacy) build=(python3 -I -B "$src/coverage/legacy/run.py") ;;
        legacy-x100) build=(python3 -I -B "$src/coverage/legacy/run.py" --x100) ;;
        large) build=(bash "$src/large/package.sh") ;;
        matrix) build=(bash "$src/coverage/matrix/build.sh") ;;
        planner|parallel|selection|dispatch|ordered-output|team) build=(bash "$src/$module/build.sh") ;;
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
validate() {
    local kind=$1 digest
    shift
    digest=$(cut -d ' ' -f 1 "$ready/$kind.tar.xz.sha256")
    python3 -I "$src/check-apps.py" "$ready/$kind.tar.xz" --commit "$sha" --digest "$digest" "$@"
}
validate evidence --evidence --modules "$@"
if (( rc == 0 )); then
    pack board
    validate board --modules "$@"
    if python3 -I "$src/check-apps.py" "$ready/board.tar.xz" --commit "$sha" \
        --digest "$(cut -d ' ' -f 1 "$ready/evidence.tar.xz.sha256")" --modules "$@" 2> "$stage/refusal.log"; then
        echo "Wrong application digest accepted" >&2
        exit 1
    fi
    grep -q 'wrong archive digest' "$stage/refusal.log"
fi
exit "$rc"
