#!/usr/bin/env bash
# CI-only launcher fixture. Simulate CPU discovery, never time QEMU or
# publish simulated board reports. Use the real packaged verification binaries.
set -euo pipefail
archive=$(realpath "$1")
sha=$(git rev-parse HEAD)
cd "$(mktemp -d)"
tar -xzf "$archive"
mkdir -p fixture/cpu{0..9}/of_node
for i in 0 2 3 4 5 6 7 9; do printf 'spacemit,x100\0riscv\0' > "fixture/cpu$i/of_node/compatible"; done
echo 0 > fixture/cpu0/online
echo 1 > fixture/cpu4/online
printf 'other,core\0riscv\0' > fixture/cpu1/of_node/compatible
sed -e 's|/sys/devices/system/cpu/|./fixture/|g' \
    -e 's|/proc/self/status|./fixture/status|g' run-x100.sh > fixture.sh
uname() {
    case $1 in
        -m) echo riscv64 ;;
        -r) echo fixture-only ;;
        *) return 1 ;;
    esac
}
taskset() {
    [[ $1 == -c ]] || return 1
    local id=$2 cpu=rv64,v=true,vext_spec=v1.0,vlen=256,elen=64
    shift 2
    echo "$id $*" >> fixture/affinity.log
    [[ $id != 2 ]] || return 1
    [[ $1 != true ]] || return 0
    if [[ $# == 2 && $1 == ./check_rvv && $2 == --probe ]]; then
        if [[ -e fixture/bad-probe ]]; then echo "VLEN=128"; return 0; fi
        case $id in
            5) cpu=rv64,v=false ;;
            6) cpu=rv64,v=true,vext_spec=v1.0,vlen=128,elen=64 ;;
            9) cpu=rv64,v=true,vext_spec=v1.0,vlen=512,elen=64 ;;
        esac
        qemu-riscv64 -cpu "$cpu" "$@"
        return
    fi
    # Never let the fixture start a benchmark, even on an unexpected path.
    [[ $# == 1 ]] || return 1
    case $1 in
        ./check_rvv|./check_rvv_types|./x100_example|./check_stencil|./check_edges|./x100_compare) ;;
        *) return 1 ;;
    esac
    if [[ $1 == ./check_rvv_types && -e fixture/omit-marker ]]; then
        echo "PASS: 3 RVV integer widths (incomplete)"
        return 0
    fi
    qemu-riscv64 -cpu "$cpu" "$1"
}
export -f uname taskset

set_affinity_list() {
    printf 'Name:\tfixture\nCpus_allowed_list:\t%s\n' "$1" > fixture/status
}
expect_exit() {
    local expected=$1 rc=0
    shift
    : > fixture/affinity.log
    "$BASH" fixture.sh "$@" > fixture/stdout 2> fixture/stderr || rc=$?
    if [[ $rc != "$expected" ]]; then
        printf 'Expected exit %s but got %s for %s\n' "$expected" "$rc" "$*" >&2
        cat fixture/stdout fixture/stderr >&2
        exit 1
    fi
}

expect_exit 2 bad
expect_exit 2 --benchmark
expect_exit 2 --benchmark 04
expect_exit 2 --probe --benchmark
expect_exit 2 --benchmark --probe
# Missing dependencies are different from an ineligible CPU.
(
    unset -f taskset
    PATH="$PWD/fixture" expect_exit 127 --probe
)
grep -F "Required command 'taskset' is missing" fixture/stderr

# Never bind any child when the inherited CPU list is missing or malformed.
expect_exit 1 --probe
grep -F 'Cannot read' fixture/stderr
echo 'Name: fixture' > fixture/status
expect_exit 1
grep -F 'Missing Cpus_allowed_list' fixture/stderr
for invalid in '' '4,' ',4' '3,,4' '3,3' '0-4,3' '4-2' '3-4-5' '3 4' '3:x' '4,999999999999999999999'; do
    set_affinity_list "$invalid"
    expect_exit 1 --probe
    grep -Fq 'Invalid Cpus_allowed_list' fixture/stderr
    [[ ! -s fixture/affinity.log ]]
done
set_affinity_list 4
echo 'Cpus_allowed_list: 3' >> fixture/status
expect_exit 1 --probe
[[ ! -s fixture/affinity.log ]]

# CPU 3 qualifies on its own. When outside the inherited mask it must never
# reach taskset, even with an explicit CPU number or a benchmark request.
set_affinity_list 3
expect_exit 0 --probe 3
grep -Fx 'CPU 3: eligible X100 VLEN=256' fixture/stdout
[[ $(<fixture/affinity.log) == $'3 true\n3 ./check_rvv --probe' ]]
set_affinity_list '0-2'
expect_exit 77
[[ $(<fixture/affinity.log) == '2 true' ]]
set_affinity_list '0-2,4-9'
expect_exit 77 0
expect_exit 77 1
expect_exit 77 2
expect_exit 77 3
grep -Fx 'CPU 3: outside inherited Cpus_allowed_list' fixture/stderr
[[ ! -s fixture/affinity.log ]]
expect_exit 77 --benchmark 3
[[ ! -s fixture/affinity.log ]]
expect_exit 77 --probe 3
[[ ! -s fixture/affinity.log ]]
expect_exit 77 --probe 10
grep -F 'CPU 10 is absent from Linux sysfs' fixture/stderr
expect_exit 0 --probe
grep -Fx 'Cpus_allowed_list=0-2,4-9' fixture/stdout
grep -Fx 'CPU 0: offline or unreadable online state' fixture/stdout
grep -Fx 'CPU 1: device tree does not identify spacemit,x100' fixture/stdout
grep -Fx 'CPU 2: taskset could not bind to this CPU' fixture/stdout
grep -Fx 'CPU 3: outside inherited Cpus_allowed_list' fixture/stdout
grep -Fx 'CPU 4: eligible X100 VLEN=256' fixture/stdout
grep -Fx 'CPU 7: eligible X100 VLEN=256' fixture/stdout
grep -Fx 'CPU 8: cannot read device tree compatible' fixture/stdout
[[ $(<fixture/affinity.log) == $'2 true\n4 true\n4 ./check_rvv --probe\n5 true\n5 ./check_rvv --probe\n6 true\n6 ./check_rvv --probe\n7 true\n7 ./check_rvv --probe\n9 true\n9 ./check_rvv --probe' ]]

# All three CPUs identify as X100 and permit binding, but their vector
# capabilities must rule them out before any kernel or measurement starts.
for spec in 5:0 6:128 9:512; do
    id=${spec%:*}
    bits=${spec#*:}
    reason="CPU $id: X100 requires usable VLEN=256 (reported VLEN=$bits)"
    expected=$(printf '%s true\n%s ./check_rvv --probe' "$id" "$id")
    expect_exit 77 --probe "$id"
    grep -Fx "$reason" fixture/stdout
    [[ $(<fixture/affinity.log) == "$expected" ]]
    expect_exit 77 "$id"
    grep -Fx "$reason" fixture/stderr
    [[ $(<fixture/affinity.log) == "$expected" ]]
    expect_exit 77 --benchmark "$id"
    grep -Fx "$reason" fixture/stderr
    [[ $(<fixture/affinity.log) == "$expected" ]]
done

# A successful return with an unexpected width is a broken probe.
: > fixture/bad-probe
expect_exit 1 --probe 4
grep -F 'CPU 4: capability probe failed (exit 0, VLEN=128)' fixture/stderr
[[ $(<fixture/affinity.log) == $'4 true\n4 ./check_rvv --probe' ]]
rm fixture/bad-probe
if compgen -G 'x100-results-*' >/dev/null; then
    echo "Probe or failed selection created results" >&2
    exit 1
fi

: > fixture/omit-marker
expect_exit 1 4
grep -F 'Missing RVV integer width success marker' fixture/stderr
[[ $(<fixture/affinity.log) == $'4 true\n4 ./check_rvv --probe\n4 ./check_rvv\n4 ./check_rvv_types' ]]
rm fixture/omit-marker
expect_exit 0
[[ $(<fixture/affinity.log) == $'2 true\n4 true\n4 ./check_rvv --probe\n4 ./check_rvv\n4 ./check_rvv_types\n4 ./x100_example\n4 ./check_stencil\n4 ./check_edges\n4 ./x100_compare' ]]
reports=(x100-results-*.tar.gz)
[[ ${#reports[@]} == 1 && -f ${reports[0]} ]]
grep -Fx "X100 result archive: ./${reports[0]}" fixture/stdout
tar -xOzf "${reports[0]}" report.txt | grep -Fx 'CPU=4'
python3 report-x100.py "${reports[0]}" --commit "$sha" --manifest SHA256SUMS
python3 report-x100.py --self-test

# Reject a changed file before invoking any kernel.
echo modified >> build-info.txt
expect_exit 1 --probe 4
[[ ! -s fixture/affinity.log ]]
expect_exit 1 4
grep -F 'Package verification failed' fixture/stderr
[[ ! -s fixture/affinity.log ]]
echo "PASS: launcher fixture and offline validation"
