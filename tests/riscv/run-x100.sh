#!/usr/bin/env bash
# Run only on an online X100 confirmed by the Linux device tree.
set -euo pipefail
cd "$(dirname "$0")"
if [[ $(uname -m) != riscv64 ]]; then
    echo "This launcher requires an RV64 Linux board." >&2
    exit 77
fi
if (( $# > 1 )) || [[ $# == 1 && ! $1 =~ ^[0-9]+$ ]]; then
    echo "Usage: $0 [linux_cpu_number]" >&2
    exit 2
fi
sha256sum --check --quiet SHA256SUMS
for dir in /sys/devices/system/cpu/cpu[0-9]*; do
    cpu=${dir##*cpu}
    [[ $# == 0 || $cpu == "$1" ]] || continue
    [[ ! -f $dir/online || $(<"$dir/online") == 1 ]] || continue
    [[ -r $dir/of_node/compatible ]] || continue
    tr '\0' '\n' < "$dir/of_node/compatible" | grep -Fxq spacemit,x100 || continue
    taskset -c "$cpu" true 2>/dev/null || continue
    echo "SpacemiT X100, Linux CPU $cpu, kernel $(uname -r)"
    head -n 1 build-info.txt
    export HL_NUM_THREADS=1
    exec taskset -c "$cpu" ./check_rvv
done
echo "No eligible X100 identified. Check the device tree, CPU status and allowed affinity." >&2
exit 77
