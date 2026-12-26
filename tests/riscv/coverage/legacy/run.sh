#!/usr/bin/env bash
# CPU-only legacy suite. No timing, compiler, simulation or vector requirements.
set -euo pipefail
cd "$(dirname "$0")"
export LC_ALL=C HL_NUM_THREADS=1
pass=0
fail=0
declare -A seen
while read -r key calls comparisons; do
    [[ $key =~ ^[0-9]{2,3}$ && -z ${seen[$key]+x} ]]
    seen[$key]=1
    rc=0
    log=$(timeout 180 "./test_$key" 2>&1) || rc=$?
    printf '%s\n' "$log"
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
echo "cpu-v1 rv64 $pass/149 failed=$fail"
[[ $pass == 149 && $fail == 0 ]]
