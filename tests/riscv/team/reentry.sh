#!/usr/bin/env bash
# Host-only regression against the installed public headers.
set -euo pipefail
unset CDPATH
src=$(cd "$(dirname "$0")" && pwd)
inc=$(realpath "$1")
mkdir -p "$2"
cd "$(mktemp -d "$2/check.XXXXXXXX")"
cxx=${CXX:-g++}
flags=(-std=c++17 -O2 -pthread -fno-lto -Wall -Wextra -Werror -I"$inc"
       -fvisibility=hidden -fvisibility-inlines-hidden)
"$cxx" "${flags[@]}" -DTEAM_REENTRY_PLUGIN -fPIC -shared \
    "$src/reentry.cpp" -o libteam_reentry.so
"$cxx" "${flags[@]}" "$src/reentry.cpp" -L. -lteam_reentry '-Wl,-rpath,$ORIGIN' -o check
timeout 30 ./check
