#!/usr/bin/env bash
# Check the packaged CSV writer against the packaged reader without running a benchmark.
set -euo pipefail
export LC_ALL=C HL_NUM_THREADS=1
if (( $# < 1 || $# > 2 )) || [[ -n ${2:-} && ${2:-} != /* ]]; then
    echo "Usage: $0 archive [absolute_test_binary_path]" >&2
    exit 2
fi
work=$(mktemp -d)
tar -xzf "$1" -C "$work"
cd "$work"

"${RISCV_CXX:-riscv64-linux-gnu-g++}" -std=c++17 -O2 -march=rv64gc -mabi=lp64d -static \
    -DTIRAMISU_TEST_X100_CSV -I. x100_compare.cpp gemm_*_scalar.o gemm_*_rvv.o \
    -pthread -ldl -lm -o test_x100_csv

# Keep the synthetic data in a pipe. Verify 64-bit batch values as well as
# the reader's checks of ordering, fractional per-call times, medians and MAD.
"${QEMU_RISCV64:-qemu-riscv64}" -cpu rv64,v=false ./test_x100_csv | python3 -c '
import runpy
import sys

reader = runpy.run_path("report-x100.py")
batches, _ = reader["statistics"](sys.stdin.read(), "5")
expected = tuple(2**32 + 10000 * i + 100 * (r - 1) + r * p
                 for i in range(3) for r in range(1, 25) for p in range(1, 7))
if batches != expected:
    sys.exit("Unexpected X100 CSV batch values")
'
# Optional CI-only binary for the multi-run rehearsal, outside the board package.
if [[ -n ${2:-} ]]; then cp test_x100_csv "$2"; fi
echo "PASS: X100 C++ CSV writer and Python reader (synthetic data only)"
