#!/usr/bin/env bash
# Test the exact kit with a simulated machine inventory. Exercise the
# transport with a stub or isolated OpenSSH pipes, never a real board.
set -euo pipefail
kit=$(realpath "$1")
src=$(cd "$(dirname "$0")" && pwd)
commit=$(git rev-parse HEAD)
# OpenSSH checks the parents of the one-use authorized key. Outside a
# hosted runner use a private home directory instead of shared /tmp.
parent=${RUNNER_TEMP:-/tmp}
if [[ ${2:-} == --openssh && -z ${RUNNER_TEMP:-} ]]; then parent=$HOME; fi
parent=$(realpath "$parent")
work=$(mktemp -d "$parent/k3-transport-XXXXXXXX")
trap 'if [[ $work == "$parent"/k3-transport-???????? && -d $work && ! -L $work ]]; then rm -rf -- "$work"; fi' EXIT
cd "$work"
mkdir bin board 'kit with spaces'
cp "$kit"/* 'kit with spaces/'
cat > bin/session <<'STUB'
#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../board"
cmd=$SSH_ORIGINAL_COMMAND
[[ $cmd == 'umask 077 && mkdir k3-x100-'* || $cmd == 'head -c 2097153 k3-x100-'* ||
   $cmd == 'umask 077 && cd k3-x100-'* ]]
[[ $cmd != *--benchmark* || -x ${K3_TEST_CSV:-} ]]
uname() {
    case $1 in -m) echo riscv64 ;; -r) echo fixture-only ;; *) return 1 ;; esac
}
taskset() {
    [[ $1 == -c && $2 == 4 ]] || return 1
    shift 2
    [[ $1 != true ]] || return 0
    if [[ $# == 2 && $1 == ./x100_compare && $2 == --benchmark ]]; then
        # Use only the untimed verifier and the synthetic-only CSV writer.
        # The timing option is never forwarded to a QEMU executable.
        local seed
        seed=$(<"$K3_TEST_COUNTER")
        echo "$((seed + 1))" > "$K3_TEST_COUNTER"
        qemu-riscv64 -cpu rv64,v=true,vext_spec=v1.0,vlen=256,elen=64 ./x100_compare >&2 || return 1
        qemu-riscv64 -cpu rv64,v=false "$K3_TEST_CSV" "$seed"
        return
    fi
    [[ $# == 1 || ( $# == 2 && $1 == ./check_rvv && $2 == --probe ) ]] || return 1
    qemu-riscv64 -cpu rv64,v=true,vext_spec=v1.0,vlen=256,elen=64 "$@"
}
bash() {
    local file=$1
    shift
    if [[ $file == */run-x100.sh ]]; then
        local work=${file%/*}
        mkdir -p "$work/mock/cpu4/of_node"
        printf 'Cpus_allowed_list:\t4\n' > "$work/mock/status"
        printf 'spacemit,x100\0riscv\0' > "$work/mock/cpu4/of_node/compatible"
        # Redirect the two system paths only in a separate test copy.
        sed -e 's|/sys/devices/system/cpu/|./mock/|g' \
            -e 's|/proc/self/status|./mock/status|g' "$file" > "$work/mock-run.sh"
        file="$work/mock-run.sh"
    fi
    command bash "$file" "$@"
}
export -f uname taskset bash
exec /bin/bash -c "$cmd"
STUB
chmod +x bin/session
if [[ ${2:-} == --openssh ]]; then
    bash "$src/test-k3-openssh.sh"
else
    cat > bin/ssh <<'CLIENT'
#!/usr/bin/env bash
set -euo pipefail
[[ " $* " == *" -oBatchMode=yes "* && " $* " == *" -oStrictHostKeyChecking=yes "* ]]
[[ " $* " == *" -oClearAllForwardings=yes "* && ${@: -2:1} == k3-fixture ]]
export SSH_ORIGINAL_COMMAND=${!#}
exec "$(dirname "$0")/session"
CLIENT
fi
chmod +x bin/ssh
export PATH="$PWD/bin:$PATH"
cd 'kit with spaces'
expect() {
    local expected=$1 rc=0
    shift
    "$@" || rc=$?
    if [[ $rc != "$expected" ]]; then
        echo "Expected exit $expected, got $rc for $*" >&2
        exit 1
    fi
}
digest=$(sha256sum K3-SHA256SUMS)
python3 k3.py --check --commit "$commit" --digest "${digest%% *}"
expect 1 python3 k3.py --check --commit bad
expect 1 python3 k3.py --check --digest bad
expect 1 python3 k3.py --check --commit ''
expect 1 python3 k3.py --check --digest ''
expect 2 python3 k3.py --ssh k3-fixture --repeat 2
expect 2 python3 k3.py --ssh k3-fixture --benchmark --repeat 2
expect 2 python3 k3.py --ssh k3-fixture --benchmark
expect 1 python3 k3.py --ssh user@unknown
expect 1 python3 k3.py --ssh k3-fixture --cpu invalid
expect 77 bash k3.sh
python3 k3.py --ssh k3-fixture --probe
expect 77 python3 k3.py --ssh k3-fixture --cpu 2
python3 k3.py --ssh k3-fixture --cpu 4
results=(k3-x100-*-results.tar.gz)
[[ ${#results[@]} == 1 && -s ${results[0]} ]]
python3 k3.py --report "${results[0]}"
expect 1 python3 report-x100.py "${results[0]}" --cpu 2
expect 1 python3 report-x100.py "${results[0]}" --mode benchmark
if [[ -n ${K3_TEST_CSV:-} ]]; then
    # Do not publish fixture archives or synthetic timing values.
    mkdir synthetic
    (
        cd synthetic
        export K3_TEST_COUNTER="$PWD/counter"
        echo 1 > "$K3_TEST_COUNTER"
        python3 ../k3.py --ssh k3-fixture --benchmark --cpu 4 --repeat 3 > fixture-only.log
        grep -q 'Across 3 runs' fixture-only.log
        synthetic=(k3-x100-*-results.tar.gz)
        [[ ${#synthetic[@]} == 3 && $(<counter) == 4 ]]
        python3 ../k3.py --report "${synthetic[@]}" > /dev/null
        expect 1 python3 ../k3.py --report "${synthetic[0]}" "${synthetic[0]}" > /dev/null 2>&1
    )
    echo "PASS: three independent result transfers and aggregation (synthetic only)"
fi
# Corruption must be rejected by both launchers before any transfer or run.
echo changed >> X100-SHA256SUMS
expect 1 python3 k3.py --check
expect 1 bash k3.sh --check
echo "PASS: portable kit, ${2:-offline stub} and host result validation"
