#!/usr/bin/env bash
# Run only on an online X100 confirmed by the Linux device tree.
set -euo pipefail
export LC_ALL=C HL_NUM_THREADS=1
cd "$(dirname "$0")"
mode=verify
if [[ ${1:-} == --benchmark ]]; then mode=benchmark; shift; fi
if (( $# > 1 )) || [[ $# == 1 && ! ${1:-} =~ ^[0-9]+$ ]]; then
    echo "Usage: $0 [--benchmark] [linux_cpu_number]" >&2
    exit 2
fi
if [[ $(uname -m) != riscv64 ]]; then
    echo "This launcher requires an RV64 Linux board." >&2
    exit 77
fi
sha256sum --check --quiet SHA256SUMS
cpu=
for dir in /sys/devices/system/cpu/cpu[0-9]*; do
    candidate=${dir##*cpu}
    [[ $# == 0 || $candidate == "${1:-}" ]] || continue
    [[ ! -f $dir/online || $(<"$dir/online") == 1 ]] || continue
    [[ -r $dir/of_node/compatible ]] || continue
    tr '\0' '\n' < "$dir/of_node/compatible" | grep -Fxq spacemit,x100 || continue
    taskset -c "$candidate" true 2>/dev/null || continue
    cpu=$candidate
    break
done
if [[ -z $cpu ]]; then
    echo "No eligible X100 identified. Check the device tree, CPU status and allowed affinity." >&2
    exit 77
fi

result=$(mktemp -d ./x100-results-XXXXXXXX)
echo "Saving logs in $result"
cp build-info.txt "$result/"
head -n 1 build-info.txt
{
    echo "MODEL=spacemit,x100"
    echo "CPU=$cpu"
    echo "KERNEL=$(uname -r)"
    echo "MODE=$mode"
    echo "UTC=$(date -u +%FT%TZ)"
    echo "MANIFEST_SHA256=$(sha256sum SHA256SUMS | cut -d' ' -f1)"
    if [[ -r "$dir/cpufreq/scaling_governor" ]]; then
        echo "GOVERNOR=$(<"$dir/cpufreq/scaling_governor")"
    fi
} | tee "$result/report.txt"

taskset -c "$cpu" ./check_rvv 2>&1 | tee "$result/check.log"
grep -Fxq 'PASS: 3 RVV kernels' "$result/check.log"
if ! grep -Fxq 'VLEN=256' "$result/check.log"; then
    echo "The board did not report the expected X100 VLEN of 256." >&2
    exit 77
fi

files=(build-info.txt report.txt check.log compare.log)
if [[ $mode == benchmark ]]; then
    # Keep the CSV separate from diagnostics. No logging in the timed loop.
    taskset -c "$cpu" ./x100_compare --benchmark > "$result/samples.csv" 2> "$result/compare.log" ||
        { rc=$?; cat "$result/compare.log" >&2; exit "$rc"; }
    cat "$result/compare.log"
    test -s "$result/samples.csv"
    files+=(samples.csv)
else
    taskset -c "$cpu" ./x100_compare 2>&1 | tee "$result/compare.log"
fi
grep -Fxq 'VLEN=256' "$result/compare.log"
grep -Fxq 'PASS: 6 GEMM variants' "$result/compare.log"

(cd "$result" && sha256sum "${files[@]}" > SHA256SUMS)
tar -czf "$result.tar.gz" -C "$result" "${files[@]}" SHA256SUMS
echo "X100 result archive: $result.tar.gz"
sha256sum "$result.tar.gz"
