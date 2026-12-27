#!/usr/bin/env bash
# Run only on an online X100 within the caller's inherited CPU affinity.
set -euo pipefail
export LC_ALL=C HL_NUM_THREADS=1
unset CDPATH

fail() {
    printf 'run-x100: %s\n' "$1" >&2
    exit "${2:-1}"
}

mode=verify
case ${1:-} in
    --probe) mode=probe; shift ;;
    --benchmark) mode=benchmark; shift ;;
esac
if (( $# > 1 )) || [[ $# == 1 && ! ${1:-} =~ ^(0|[1-9][0-9]{0,5})$ ]] ||
   [[ $mode == benchmark && $# != 1 ]]; then
    fail "Usage: $0 [--probe] [linux_cpu_number] or $0 --benchmark linux_cpu_number" 2
fi

commands=(taskset dirname uname tr grep sha256sum)
if [[ $mode != probe ]]; then
    commands+=(mktemp cp head date tee tar gzip)
    if [[ $mode == benchmark ]]; then commands+=(cat); fi
fi
for tool in "${commands[@]}"; do
    command -v "$tool" >/dev/null || fail "Required command '$tool' is missing. Check PATH and board tools." 127
done
# taskset must be able to execute an external true, not the shell builtin.
type -P true >/dev/null || fail "Install the external 'true' command from coreutils." 127
cd -- "$(dirname -- "$0")"
[[ $(uname -m) == riscv64 ]] || fail "This launcher requires an RV64 Linux board." 77

sha256sum --strict --check --quiet SHA256SUMS ||
    fail "Package verification failed. Re-extract the trusted archive into a fresh directory."
for file in check_rvv check_rvv_types x100_compare x100_example check_stencil check_edges; do
    [[ -f $file && -x $file ]] || fail "Expected executable ./$file. Check extraction and mount permissions."
done

# taskset can widen a caller's affinity. Parse the inherited list first and
# reject malformed or missing data before trying to bind any child process.
status=/proc/self/status
[[ -r $status ]] || fail "Cannot read $status. Check the procfs mount."
allowed=
while read -r key value extra; do
    [[ $key == Cpus_allowed_list: ]] || continue
    [[ -z $allowed && -n $value && -z $extra ]] || fail "Invalid Cpus_allowed_list in $status."
    allowed=$value
done < "$status"
[[ -n $allowed ]] || fail "Missing Cpus_allowed_list in $status. Cannot determine inherited affinity."
[[ $allowed != ,* && $allowed != *, && $allowed != *,,* ]] || fail "Invalid Cpus_allowed_list in $status."
IFS=, read -r -a ranges <<< "$allowed"
number='(0|[1-9][0-9]{0,9})'
range_pattern="^$number(-$number)?$"
lower=()
upper=()
previous=-1
for range in "${ranges[@]}"; do
    [[ $range =~ $range_pattern ]] || fail "Invalid Cpus_allowed_list in $status."
    first=${BASH_REMATCH[1]}
    last=${BASH_REMATCH[3]:-$first}
    (( previous < first && first <= last && last <= 2147483647 )) ||
        fail "Invalid Cpus_allowed_list range in $status."
    previous=$last
    lower+=("$first")
    upper+=("$last")
done
inherited() {
    local n=$1 i
    for i in "${!lower[@]}"; do
        if (( lower[i] <= n && n <= upper[i] )); then return 0; fi
    done
    return 1
}

if [[ $mode == probe ]]; then echo "Cpus_allowed_list=$allowed"; fi
cpu=
matched=0
for dir in /sys/devices/system/cpu/cpu[0-9]*; do
    candidate=${dir##*cpu}
    [[ -d $dir && $candidate =~ ^$number$ ]] || continue
    [[ $# == 0 || $candidate == "${1:-}" ]] || continue
    matched=1
    reason=
    if ! inherited "$candidate"; then
        reason="outside inherited Cpus_allowed_list"
    elif [[ -e $dir/online && ( ! -r $dir/online || $(<"$dir/online") != 1 ) ]]; then
        reason="offline or unreadable online state"
    elif [[ ! -r $dir/of_node/compatible ]]; then
        reason="cannot read device tree compatible"
    elif ! tr '\0' '\n' < "$dir/of_node/compatible" | grep -Fx spacemit,x100 >/dev/null; then
        reason="device tree does not identify spacemit,x100"
    elif ! taskset -c "$candidate" true 2>/dev/null; then
        reason="taskset could not bind to this CPU"
    else
        # A compatible device tree cannot establish the thread's Linux V policy.
        # Run only the RV64GC capability check before selecting a CPU.
        rc=0
        width=$(taskset -c "$candidate" ./check_rvv --probe) || rc=$?
        if (( rc == 77 )); then
            reason="X100 requires usable VLEN=256 (reported ${width:-unknown})"
        elif (( rc != 0 )) || [[ $width != VLEN=256 ]]; then
            fail "CPU $candidate: capability probe failed (exit $rc, ${width:-no output})."
        fi
    fi
    if [[ $mode == probe ]]; then
        echo "CPU $candidate: ${reason:-eligible X100 VLEN=256}"
    elif [[ $# == 1 && -n $reason ]]; then
        echo "CPU $candidate: $reason" >&2
    fi
    [[ -z $reason ]] || continue
    cpu=$candidate
    [[ $mode == probe ]] || break
done
if (( !matched && $# )); then fail "CPU $1 is absent from Linux sysfs. Run --probe without a CPU number." 77; fi
[[ -n $cpu ]] || fail "No eligible X100 identified. Run --probe and check CPU numbers, device tree and affinity." 77
if [[ $mode == probe ]]; then exit 0; fi

result=$(mktemp -d ./x100-results-XXXXXXXX) || fail "Cannot create logs. Use a writable package directory."
echo "Saving logs in $result"
cp build-info.txt "$result/"
head -n 1 build-info.txt
manifest=$(sha256sum SHA256SUMS)
kernel=$(uname -r)
timestamp=$(date -u +%FT%TZ)
{
    echo "MODEL=spacemit,x100"
    echo "CPU=$cpu"
    echo "KERNEL=$kernel"
    echo "MODE=$mode"
    echo "EDGE_SCHEDULES=3"
    echo "UTC=$timestamp"
    echo "MANIFEST_SHA256=${manifest%% *}"
    if [[ -r "$dir/cpufreq/scaling_governor" ]]; then
        echo "GOVERNOR=$(<"$dir/cpufreq/scaling_governor")"
    fi
} | tee "$result/report.txt"

taskset -c "$cpu" ./check_rvv 2>&1 | tee "$result/check.log" ||
    fail "check_rvv failed. Inspect $result/check.log for V support and kernel errors." "$?"
grep -Fxq 'PASS: 3 RVV kernels' "$result/check.log" ||
    fail "Missing RVV kernel success marker. Inspect $result/check.log."
grep -Fxq 'VLEN=256' "$result/check.log" ||
    fail "Expected X100 VLEN=256. Check the selected core and Linux V support." 77
taskset -c "$cpu" ./check_rvv_types 2>&1 | tee -a "$result/check.log" ||
    fail "check_rvv_types failed. Inspect $result/check.log." "$?"
grep -Fxq 'PASS: 3 RVV integer widths' "$result/check.log" ||
    fail "Missing RVV integer width success marker. Inspect $result/check.log."
grep -Fxq 'Integer VLEN=256' "$result/check.log" ||
    fail "Integer kernels did not confirm VLEN=256. Inspect $result/check.log." 77

for example in x100_example check_stencil check_edges; do
    taskset -c "$cpu" "./$example" 2>&1 | tee -a "$result/check.log" ||
        fail "$example failed. Inspect $result/check.log." "$?"
done
grep -Fxq 'PASS: application selected rvv' "$result/check.log" ||
    fail "The example did not select the RVV kernel."
grep -Fxq 'PASS: five-point stencil' "$result/check.log" ||
    fail "Missing stencil success marker. Inspect $result/check.log."
grep -Fxq 'Edge VLEN=256' "$result/check.log" ||
    fail "Edge kernels did not confirm VLEN=256. Inspect $result/check.log." 77
grep -Fxq 'PASS: 6 RVV lengths guarded at both ends' "$result/check.log" ||
    fail "Missing edge check success marker. Inspect $result/check.log."
grep -Fxq 'PASS: 3 RVV schedules guarded at both ends' "$result/check.log" ||
    fail "Missing schedule check success marker. Inspect $result/check.log."

files=(build-info.txt report.txt check.log compare.log)
if [[ $mode == benchmark ]]; then
    # Keep the CSV separate from diagnostics. No logging in the timed loop.
    taskset -c "$cpu" ./x100_compare --benchmark > "$result/samples.csv" 2> "$result/compare.log" ||
        { rc=$?; cat "$result/compare.log" >&2; fail "Benchmark failed. Inspect $result/compare.log." "$rc"; }
    cat "$result/compare.log"
    [[ -s $result/samples.csv ]] || fail "Benchmark produced no samples. Inspect $result/compare.log."
    files+=(samples.csv)
else
    taskset -c "$cpu" ./x100_compare 2>&1 | tee "$result/compare.log" ||
        fail "GEMM comparison failed. Inspect $result/compare.log." "$?"
fi
grep -Fxq 'VLEN=256' "$result/compare.log" ||
    fail "GEMM did not confirm VLEN=256. Inspect $result/compare.log." 77
grep -Fxq 'PASS: 18 GEMM variants' "$result/compare.log" ||
    fail "Missing GEMM success marker. Inspect $result/compare.log."

(cd "$result" && sha256sum "${files[@]}" > SHA256SUMS)
tar -czf "$result.tar.gz" -C "$result" "${files[@]}" SHA256SUMS
echo "X100 result archive: $result.tar.gz"
sha256sum "$result.tar.gz"
