#!/usr/bin/env bash
# Run from a clean build-kit.sh x100 checkout with the installed host prefix.
set -euo pipefail
unset CDPATH
export LC_ALL=C HL_NUM_THREADS=1
umask 077
ulimit -c 0
if [[ $# != 1 || $1 != /* || -e $1 || -L $1 ]]; then
    echo "Usage: bash build.sh ABSOLUTE_NEW_DIRECTORY" >&2
    exit 2
fi
src=$(cd "$(dirname "$0")" && pwd)
mkdir -p -- "$(dirname "$1")"
mkdir -- "$1"
python3 -I "$src/matrix.py" "$1"
