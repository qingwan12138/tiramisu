#!/usr/bin/env bash
# Produce a portable directory alongside the already verified board tarball.
set -euo pipefail
export LC_ALL=C
root=$(cd "$(dirname "$0")/../.." && pwd)
archive=$(realpath "$1")
dest=$2
mkdir -p "$dest"
dest=$(realpath "$dest")
if [[ -n $(find "$dest" -mindepth 1 -maxdepth 1 -print -quit) ]]; then
    echo "Choose an empty directory for the portable kit." >&2
    exit 1
fi
git -C "$root" rev-parse HEAD > "$dest/K3-COMMIT.txt"
tar -xOzf "$archive" SHA256SUMS > "$dest/X100-SHA256SUMS"
cp "$root"/tests/riscv/{k3.sh,k3.py,report-x100.py,HANDOFF.zh-CN.md} "$archive" "$dest/"
cd "$dest"
sha256sum K3-COMMIT.txt X100-SHA256SUMS k3.sh k3.py report-x100.py HANDOFF.zh-CN.md \
    x100-rvv1p0-vlen256.tar.gz > K3-SHA256SUMS
bash k3.sh --check
python3 k3.py --check
sha256sum K3-SHA256SUMS
