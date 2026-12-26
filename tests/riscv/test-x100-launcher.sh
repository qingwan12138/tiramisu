#!/usr/bin/env bash
# CI-only launcher fixture. Simulate CPU discovery, never time QEMU or
# publish simulated board reports. The two binaries come from the real package.
set -euo pipefail
archive=$(realpath "$1")
sha=$(git rev-parse HEAD)
cd "$(mktemp -d)"
tar -xzf "$archive"
mkdir -p fixture/cpu{0,1,2,3}/of_node
for i in 0 2 3; do printf 'spacemit,x100\0riscv\0' > "fixture/cpu$i/of_node/compatible"; done
echo 0 > fixture/cpu0/online
printf 'other,core\0riscv\0' > fixture/cpu1/of_node/compatible
sed 's|/sys/devices/system/cpu/|./fixture/|g' run-x100.sh > fixture.sh
uname() {
    case $1 in
        -m) echo riscv64 ;;
        -r) echo fixture-only ;;
        *) return 1 ;;
    esac
}
taskset() {
    [[ $1 == -c && $2 != 2 ]] || return 1
    shift 2
    [[ $1 != true ]] || return 0
    [[ $# == 1 && ( $1 == ./check_rvv || $1 == ./x100_compare ) ]] || return 1
    qemu-riscv64 -cpu rv64,v=true,vext_spec=v1.0,vlen=256,elen=64 "$1"
}
export -f uname taskset
expect_exit() {
    local expected=$1 rc=0
    shift
    bash fixture.sh "$@" || rc=$?
    [[ $rc == "$expected" ]] || { echo "Expected $expected but got $rc" >&2; exit 1; }
}
expect_exit 2 bad
expect_exit 77 0
expect_exit 77 1
expect_exit 77 2
expect_exit 77 --benchmark 2
bash fixture.sh
reports=(x100-results-*.tar.gz)
[[ ${#reports[@]} == 1 ]]
tar -xOzf "${reports[0]}" report.txt | grep -Fx 'CPU=3'
python3 report-x100.py "${reports[0]}" --commit "$sha"
python3 report-x100.py --self-test
# Reject a changed file before invoking any kernel.
echo modified >> build-info.txt
expect_exit 1 3
echo "PASS: launcher fixture and offline validation"
