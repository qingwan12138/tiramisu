#!/usr/bin/env python3
"""Validate the complete X100 parallel GEMM stderr and optional paired CSV."""
import argparse
import csv
from pathlib import Path
import re
import runpy


def check_log(lines, commit, kit, driver, cpus, excluded, sample):
    """Require every record once and in the order emitted by parallel_gemm."""
    count = len(cpus)
    if not cpus or cpus != sorted(set(cpus)) or cpus[0] < 0 or cpus[-1] >= 1024:
        raise ValueError("expected a nonempty ascending set of CPU IDs in [0, 1023]")
    if excluded is not None and (excluded in cpus or not 0 <= excluded < 1024):
        raise ValueError("invalid excluded CPU")
    index = 0

    def expect(record):
        nonlocal index
        if index >= len(lines) or lines[index] != record:
            raise ValueError(f"expected {record!r} at line {index + 1}")
        index += 1

    def probe():
        for cpu in cpus:
            expect(f"CPU={cpu} compatible=spacemit,x100 VLEN=256")

    probe()
    for p in (2, 4):
        if p > count:
            expect(f"SKIP: {p} workers exceed the permitted X100 set")
    mode = "measure" if sample is not None else "verify"
    expect(f"Commit={commit} kit={kit} driver={driver} workers={count} mode={mode}")
    teams = sorted({p for p in (1, 2, 4, count) if p <= count})
    blocks = 2 * count + 1
    for high in (0, 1):
        for pattern in ("exact", "fractional", "ordered-k"):
            for p in teams:
                expect(f"PASS: workers={p} blocks={blocks} high={high} pattern={pattern} passes=2")
    expect("PASS: serial threshold=2 blocks per worker")
    if count < 1024:
        if excluded is None:
            match = re.match(r"PASS: CPU=(0|[1-9][0-9]{0,3}) ", lines[index] if index < len(lines) else "")
            if not match or int(match[1]) in cpus or int(match[1]) >= 1024:
                raise ValueError(f"missing or invalid excluded CPU at line {index + 1}")
            excluded = int(match[1])
        expect(f"PASS: CPU={excluded} excluded, whole call scalar, zero vector entries")
    expect("PASS: 32 team restarts and 2 concurrent callers x 8")
    if sample is not None:
        identity, run_id, _ = sample
        ids = "|".join(map(str, cpus))
        kernel, governors = identity[6:8]
        if identity != ["parallel-v1", commit, kit, "spacemit-x100", ids, "256", kernel, governors, driver]:
            raise ValueError("timing CSV and build or CPU set differ")
        expect(f"Run={run_id} CPUs={ids} kernel={kernel} governors={governors} seed=17")
        for factor in (2, 8):
            m = factor * max(8, count) * 96
            expect(f"PASS: timed input M={m} N=128 K=96 validated on every team")
        probe()
    expect("PASS: X100 parallel GEMM")
    if index != len(lines):
        raise ValueError(f"unexpected trailing record at line {index + 1}")
    return 6 * len(teams)


def self_test():
    from unittest import TestCase
    test = TestCase()
    commit, kit, driver = "a"*40, "b"*64, "c"*64
    cpus = list(range(8))
    probe = [f"CPU={i} compatible=spacemit,x100 VLEN=256" for i in cpus]
    summary = f"Commit={commit} kit={kit} driver={driver} workers=8 mode="
    matrix = [f"PASS: workers={p} blocks=17 high={h} pattern={pattern} passes=2"
              for h in range(2) for pattern in ("exact", "fractional", "ordered-k") for p in (1, 2, 4, 8)]
    checks = matrix + [
        "PASS: serial threshold=2 blocks per worker",
        "PASS: CPU=8 excluded, whole call scalar, zero vector entries",
        "PASS: 32 team restarts and 2 concurrent callers x 8",
    ]
    finish = "PASS: X100 parallel GEMM"
    verify = probe + [summary + "verify"] + checks + [finish]
    ids = "0|1|2|3|4|5|6|7"
    governors = "|".join(["test"] * 8)
    run_id = "1700000000000000001-101"
    identity = ["parallel-v1", commit, kit, "spacemit-x100", ids, "256", "linux", governors, driver]
    sample = identity, run_id, {}
    measured = probe + [summary + "measure"] + checks + [
        f"Run={run_id} CPUs={ids} kernel=linux governors={governors} seed=17",
        "PASS: timed input M=1536 N=128 K=96 validated on every team",
        "PASS: timed input M=6144 N=128 K=96 validated on every team",
    ] + probe + [finish]

    def validate(lines, record=None):
        return check_log(lines, commit, kit, driver, cpus, 8, record)

    test.assertEqual(validate(verify), 24)
    test.assertEqual(validate(measured, sample), 24)
    test.assertEqual(check_log(verify, commit, kit, driver, cpus, None, None), 24)
    for cpu in (0, 7, 1024, -1):
        test.assertRaises(ValueError, check_log, verify, commit, kit, driver, cpus, cpu, None)
        bad = [line.replace("CPU=8 excluded", f"CPU={cpu} excluded") for line in verify]
        test.assertRaises(ValueError, check_log, bad, commit, kit, driver, cpus, None, None)
    for bad in ([], [0, 0], [8, 3], [-1], [1024]):
        test.assertRaises(ValueError, check_log, verify, commit, kit, driver, bad, None, None)
    test.assertRaises(ValueError, validate, [finish])
    test.assertRaises(ValueError, validate, measured)
    test.assertRaises(ValueError, validate, verify, sample)
    test.assertRaises(ValueError, validate, measured, (identity, run_id + "9", {}))
    test.assertRaises(ValueError, validate, measured, (identity[:-1] + ["e"*64], run_id, {}))
    for i in range(len(verify)):
        test.assertRaises(ValueError, validate, verify[:i] + verify[i+1:])
        test.assertRaises(ValueError, validate, verify[:i] + verify[i:i+1] + verify[i:])
    for old, new in [("CPU=8 excluded", "CPU=9 excluded"), ("driver=" + driver, "driver=" + "d"*64),
                     ("ordered-k", "exact"), ("VLEN=256", "VLEN=512"), ("blocks=17", "blocks=16")]:
        test.assertRaises(ValueError, validate, [line.replace(old, new) for line in verify])
    test.assertRaises(ValueError, validate, verify[:10] + verify[10:12][::-1] + verify[12:])
    test.assertRaises(ValueError, validate, measured[:-2] + [finish], sample)
    test.assertRaises(ValueError, validate, measured + ["FAIL"], sample)

    # A smaller inherited set skips the 4-worker request and still checks all.
    subset = ["CPU=1 compatible=spacemit,x100 VLEN=256", "CPU=5 compatible=spacemit,x100 VLEN=256",
              "SKIP: 4 workers exceed the permitted X100 set",
              summary.replace("workers=8", "workers=2") + "verify"]
    subset += [row.replace("blocks=17", "blocks=5") for row in matrix
               if "workers=1 " in row or "workers=2 " in row]
    subset += [checks[-3], checks[-2].replace("CPU=8", "CPU=0"), checks[-1], finish]
    test.assertEqual(check_log(subset, commit, kit, driver, [1, 5], 0, None), 12)
    print("PASS: parallel-v1 complete team matrix, exclusions, restarts and paired log identity")


class Once(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        if getattr(namespace, self.dest) is not None:
            parser.error(f"repeated {option_string}")
        setattr(namespace, self.dest, values)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--commit", action=Once, help="full lowercase Git SHA")
    parser.add_argument("--kit-sha256", action=Once, help="expected X100-SHA256SUMS digest")
    parser.add_argument("--driver-sha256", action=Once, help="expected driver-inputs.txt digest")
    parser.add_argument("--cpus", action=Once, help="expected ascending Linux CPU IDs separated by commas")
    parser.add_argument("--excluded", action=Once, type=int, help="first CPU outside the inherited mask")
    parser.add_argument("--samples", action=Once, type=Path, help="raw CSV from the same --measure process")
    parser.add_argument("log", type=Path, nargs="?", help="stderr of one successful process")
    args = parser.parse_args()
    if args.self_test:
        if any(v is not None for k, v in vars(args).items() if k != "self_test"):
            parser.error("--self-test does not accept board records")
        self_test()
        return
    if not args.log or not re.fullmatch("[0-9a-f]{40}", args.commit or ""):
        parser.error("supply --commit and the log path")
    if not all(re.fullmatch("[0-9a-f]{64}", sha or "") for sha in (args.kit_sha256, args.driver_sha256)):
        parser.error("supply --kit-sha256 and --driver-sha256 as lowercase hex")
    ids = (args.cpus or "").split(",")
    if not all(re.fullmatch(r"0|[1-9][0-9]{0,3}", cpu) for cpu in ids):
        parser.error("supply --cpus as a comma-separated list of CPU IDs")
    try:
        for path in (args.log, args.samples):
            if path and path.stat().st_size > 2**22:
                raise ValueError(f"{path} exceeds 4 MiB")
        sample = None
        if args.samples:
            # Use the trusted sibling script, independent of the raw data directory.
            report = Path(__file__).resolve().with_name("report-parallel.py")
            with args.samples.open(encoding="ascii", newline="") as source:
                sample = runpy.run_path(str(report))["read"](source, args.commit)
        lines = args.log.read_text(encoding="ascii").splitlines()
        cases = check_log(lines, args.commit, args.kit_sha256, args.driver_sha256,
                          list(map(int, ids)), args.excluded, sample)
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))
    print(f"PASS: parallel-v1 complete {cases} team cases and required checks")


if __name__ == "__main__":
    main()
