#!/usr/bin/env bash
# Parent launcher binds the process tree to a verified, online X100 CPU.
set -euo pipefail
unset CDPATH
export LC_ALL=C HL_NUM_THREADS=1
[[ $# == 0 ]] || exit 2
cd "$(dirname "$0")"
sha256sum --strict --quiet -c SHA256SUMS
head -n 1 build-info.txt
exec ./matrix board
