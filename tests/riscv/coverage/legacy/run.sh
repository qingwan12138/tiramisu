#!/usr/bin/env bash
# No timing or compiler required. The X100 set has a per-executable VLEN guard.
set -euo pipefail
cd "$(dirname "$0")"
export LC_ALL=C HL_NUM_THREADS=1
pass=0
fail=0
declare -A seen
isa=rv64
if [[ -f x100.txt ]]; then
    [[ $(<x100.txt) == 'RVV 1.0 Zvl256b' ]]
    isa=x100
fi
while read -r key calls comparisons; do
    [[ $key =~ ^[0-9]{2,3}$ && -z ${seen[$key]+x} ]]
    seen[$key]=1
    rc=0
    log=$(timeout 180 "./test_$key" 2>&1) || rc=$?
    printf '%s\n' "$log"
    if [[ $isa == x100 && $(grep -Fxc 'cpu-v1 X100 VLEN=256' <<< "$log") != 1 ]]; then
        echo "FAIL cpu-v1 $key expected an X100 with VLEN=256, rc=$rc" >&2
        exit 1
    fi
    if [[ $rc == 0 && $(grep -Fc "AOT call succeeded" <<< "$log") == "$calls" &&
           $(grep -Fc " succeeded." <<< "$log") == "$comparisons" &&
           $log != *" failed."* && $log != *"Error:"* ]]; then
        echo "PASS cpu-v1 $key"
        ((pass+=1))
    else
        echo "FAIL cpu-v1 $key rc=$rc" >&2
        ((fail+=1))
    fi
done < expected.txt
echo "cpu-v1 $isa $pass/149 failed=$fail"
[[ $pass == 149 && $fail == 0 ]]
