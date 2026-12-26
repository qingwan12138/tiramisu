#!/usr/bin/env bash
# Entrypoint for the complete, unmodified GitHub Actions kit.
set -euo pipefail
export LC_ALL=C
umask 077
unset CDPATH
for tool in sha256sum tar gzip mktemp uname dirname; do
    command -v "$tool" >/dev/null || { echo "Missing command: $tool" >&2; exit 127; }
done
cd -- "$(dirname -- "$0")"
archive=x100-rvv1p0-vlen256.tar.gz
files=(K3-COMMIT.txt X100-SHA256SUMS k3.sh k3.py report-x100.py HANDOFF.zh-CN.md "$archive")
actual=$(sha256sum "${files[@]}")
if [[ $actual != "$(<K3-SHA256SUMS)" ]]; then
    echo "Kit checksum mismatch. Restore the original files before running." >&2
    exit 1
fi
commit=$(<K3-COMMIT.txt)
info=$(tar -xOzf "$archive" build-info.txt)
manifest=$(tar -xOzf "$archive" SHA256SUMS)
if [[ ! $commit =~ ^[a-f0-9]{40}$ || ${info%%$'\n'*} != "Tiramisu $commit" ||
      $manifest != "$(<X100-SHA256SUMS)" ]]; then
    echo "The archive, manifest and commit do not match." >&2
    exit 1
fi
echo "Verified kit for Tiramisu $commit"
if [[ $# == 1 && $1 == --check ]]; then exit 0; fi
if [[ $(uname -m) != riscv64 ]]; then
    echo "Run on an RV64 Linux board, or use --check to inspect this kit." >&2
    exit 77
fi
work=$(mktemp -d ./k3-run-XXXXXXXX)
echo "Working directory: $work"
tar -xzf "$archive" -C "$work"
bash "$work/run-x100.sh" "$@"
if [[ ${1:-} == --probe ]]; then exit 0; fi
results=("$work"/x100-results-*.tar.gz)
[[ ${#results[@]} == 1 && -s ${results[0]} ]] || { echo "Expected one result archive." >&2; exit 1; }
sum=$(sha256sum "${results[0]}")
echo "K3_RESULT_SHA256=${sum%% *}"
echo "K3_RESULT=${results[0]}"
