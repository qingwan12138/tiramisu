#!/usr/bin/env python3
"""Validate parallel-v1 raw batches and report matched X100 scaling."""
import argparse
import csv
from io import StringIO
from pathlib import Path
import re
from statistics import median
import sys

HEADER = ("schema,commit,kit_sha256,model,cpus,vlen_bits,kernel,governors,driver_sha256,run_id,seed,"
          "blocks,m,n,k,min_blocks,warmups,round,position,threads,calls,elapsed_ns,worker_ns")
ROUNDS = 24
CALLS = 16


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def counts(n):
    return sorted(set(p for p in (1, 2, 4, n) if p <= n))


def plan(n):
    variants = counts(n)
    width = len(variants)
    for blocks in (2 * max(8, n), 8 * max(8, n)):
        for r in range(ROUNDS):
            for pos in range(width):
                offset = width - 1 - pos if (r // width) % 2 else pos
                p = variants[(r + offset) % width]
                yield blocks, r + 1, pos + 1, p


def positive(field):
    return re.fullmatch(r"[1-9][0-9]{0,18}", field) and int(field) < 2**63


def read(source, commit):
    rows = csv.reader(source, strict=True)
    require(next(rows, None) == HEADER.split(","), "unexpected parallel-v1 header")
    first = next(rows, None)
    require(first and len(first) == 23, "missing first batch")
    identity, run_id = first[:9], first[9]
    schema, revision, digest, model, cpus, bits, kernel, governors, driver = identity
    require(schema == "parallel-v1" and revision == commit and re.fullmatch("[a-f0-9]{64}", digest),
            "unexpected schema, commit or kit manifest")
    require(model == "spacemit-x100" and bits == "256", "not a VLEN=256 X100 run")
    require(re.fullmatch("[a-f0-9]{64}", driver), "bad driver digest")
    ids = cpus.split("|")
    require(all(re.fullmatch(r"0|[1-9][0-9]{0,3}", x) for x in ids), "invalid CPU number")
    numbers = list(map(int, ids))
    require(numbers == sorted(set(numbers)) and numbers[-1] < 1024, "bad CPU order, duplicate or out of range")
    policies = governors.split("|")
    require(len(ids) == len(policies) and all(re.fullmatch(r"[-A-Za-z0-9_+.]{1,127}", x)
                                             for x in [kernel] + policies), "bad kernel or governor")
    require(re.fullmatch(r"[1-9][0-9]{15,18}-[1-9][0-9]{0,9}", run_id), "bad run ID")
    samples = {}
    for index, (blocks, r, pos, p) in enumerate(plan(len(ids)), start=2):
        row = first if index == 2 else next(rows, None)
        fixed = (17, blocks, blocks * 96, 128, 96, 2, 3, r, pos, p, CALLS)
        require(row and len(row) == 23 and row[:-2] == identity + [run_id] + list(map(str, fixed)),
                f"missing or mismatched batch, identity or order at line {index}")
        require(positive(row[-2]), f"invalid elapsed_ns at line {index}")
        elapsed = int(row[-2])
        times = row[-1].split("|")
        require(len(times) == p and all(positive(t) and int(t) <= elapsed for t in times),
                f"invalid per-worker times at line {index}")
        active = list(map(int, times))
        samples.setdefault((blocks, p), []).append((elapsed, p * max(active) / sum(active)))
    require(next(rows, None) is None, "trailing batches")
    return identity, run_id, samples


def stats(values):
    center = median(values)
    return center, median(abs(value - center) for value in values)


def scaling_ready(runs, kit, driver, cpus):
    """Distinguish a useful diagnostic from a fully matched scaling series."""
    identity = runs[0][0]
    return (len(runs) >= 3 and "|" in identity[4] and identity[6] != "unknown" and
            "unknown" not in identity[7].split("|") and
            kit == identity[2] and driver == identity[8] and cpus == identity[4].replace("|", ","))


def summarize(runs):
    seen_runs, seen_series = set(), set()
    for identity, run_id, samples in runs:
        require(identity == runs[0][0], "CPU set, build, kit, kernel or governors changed")
        require(run_id not in seen_runs, "duplicate run ID")
        seen_runs.add(run_id)
        series = tuple(t for group in samples.values() for t, _ in group)
        require(series not in seen_series, "duplicate elapsed samples")
        seen_series.add(series)

    for blocks, p in runs[0][2]:
        shape = (blocks * 96, 128, 96, p)
        operations = 2 * shape[0] * shape[1] * shape[2]
        centers, ratios, imbalance = [], [], []
        for _, run_id, samples in runs:
            values = samples[blocks, p]
            ns, mad = stats([t / CALLS for t, _ in values])
            speed, spread = stats([a / b for (a, _), (b, _) in zip(samples[blocks, 1], values)])
            load, load_mad = stats([x for _, x in values])
            centers.append(ns)
            ratios.append(speed)
            imbalance.append(load)
            yield (run_id, *shape, ns, mad, speed, spread, speed / p, operations / ns, load, load_mad)
        # Equal weight for each process, including the slower ones.
        ns, mad = stats(centers)
        speed, spread = stats(ratios)
        yield ("aggregate", *shape, ns, mad, speed, spread, speed / p, operations / ns, *stats(imbalance))


def self_test():
    from unittest import TestCase
    check = TestCase()
    commit = "a" * 40
    identity = ["parallel-v1", commit, "b" * 64, "spacemit-x100", "0|2|3|5|6|7|8|9",
                "256", "6.18.0", "|".join(["test"] * 8), "c" * 64]
    run_id = "1700000000000000001-432"
    rows = [HEADER.split(",")]
    for blocks in (16, 64):
        for r in range(24):
            for pos in range(4):
                p = (1, 2, 4, 8)[(r + (pos if r // 4 % 2 == 0 else 3 - pos)) % 4]
                elapsed = (1600, 2400, 4000)[r % 3] if p == 1 else (400, 1600, 800)[r % 3]
                times = "|".join(map(str, range(100, 100 + p)))
                fields = (17, blocks, 96 * blocks, 128, 96, 2, 3, r + 1, pos + 1, p, 16, elapsed, times)
                rows.append(identity + [run_id] + list(map(str, fields)))

    def parse(table):
        return read(StringIO("".join(",".join(line) + "\n" for line in table)), commit)

    run = parse(rows)
    expected = [identity[2], identity[8], identity[4].replace("|", ",")]
    check.assertFalse(scaling_ready([run], *expected))
    for i in range(3):
        missing = expected.copy()
        missing[i] = None
        check.assertFalse(scaling_ready([run] * 3, *missing))
    check.assertTrue(scaling_ready([run] * 3, *expected))
    for column, value in [(6, "unknown"), (7, "test|unknown|test|test|test|test|test|test")]:
        altered = identity.copy()
        altered[column] = value
        check.assertFalse(scaling_ready([(altered, run[1], run[2])] * 3, *expected))
    check.assertEqual(len(rows), 193)
    check.assertEqual(counts(1), [1])
    check.assertEqual(counts(3), [1, 2, 3])
    check.assertEqual(counts(4), [1, 2, 4])
    check.assertEqual(counts(5), [1, 2, 4, 5])
    results = list(summarize([run]))
    check.assertEqual(len(results), 16)
    check.assertEqual(results[2][1:5], (1536, 128, 96, 2))
    check.assertEqual(results[2][5:9], (50, 25, 4, 1))  # Median of ratios, distinct from 150/50.
    check.assertAlmostEqual(results[2][9], 2)
    check.assertAlmostEqual(results[2][10], 2 * 1536 * 128 * 96 / 50)
    check.assertAlmostEqual(results[2][11], 101 / 100.5)
    check.assertRaises(ValueError, lambda: list(summarize([run, run])))
    check.assertRaises(ValueError, parse, rows[:-1])
    check.assertRaises(ValueError, parse, rows + rows[-1:])
    check.assertRaises(ValueError, parse, rows[:1] + rows[2:3] + rows[1:2] + rows[3:])
    for column, value in enumerate(["parallel-v2", "f"*40, "no", "qemu", "0|2|2", "512", "", "test", "d"*64,
                                    "0", "18", "0", "12", "129", "1", "0", "4", "1", "0", "0", "9", "0", "99999"]):
        bad = rows[-1].copy()
        bad[column] = value
        check.assertRaises(ValueError, parse, rows[:-1] + [bad])
    for column, value in [(4, "0|0|3|5|6|7|8|9"), (7, "test"), (8, "xyz"), (9, "1"), (21, str(2**63)),
                          (22, "0"), (22, "100|100"), (22, "5000")]:
        bad = rows[1].copy()
        bad[column] = value
        check.assertRaises(ValueError, parse, rows[:1] + [bad] + rows[2:])
    # Distinguish run identities, raw sample copies and build/CPU mismatches.
    def change(table, column, transform):
        return [table[0]] + [r[:column] + [transform(r[column])] + r[column+1:] for r in table[1:]]

    copy = change(rows, 9, lambda _: "1700000000000000002-433")
    check.assertRaises(ValueError, lambda: list(summarize([run, parse(copy)])))
    twice = change(copy, 21, lambda t: str(2 * int(t)))
    mismatch = change(twice, 6, lambda _: "other")
    check.assertRaises(ValueError, lambda: list(summarize([run, parse(mismatch)])))
    other_driver = change(twice, 8, lambda _: "d" * 64)
    check.assertRaises(ValueError, lambda: list(summarize([run, parse(other_driver)])))
    results = list(summarize([run, parse(twice)]))
    check.assertEqual(results[5][5:9], (75, 25, 4, 0))
    print("PASS: parallel-v1 identity, ordering, paired statistics and malformed records")


class Once(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        if getattr(namespace, self.dest) is not None:
            parser.error(f"repeated {option_string}")
        setattr(namespace, self.dest, values)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--strict", action="store_true", help="reject diagnostic-only input")
    parser.add_argument("--commit", action=Once, help="full lowercase Git SHA")
    parser.add_argument("--kit-sha256", action=Once, help="expected X100-SHA256SUMS digest")
    parser.add_argument("--driver-sha256", action=Once, help="expected driver-inputs.txt digest")
    parser.add_argument("--cpus", action=Once, help="expected ascending Linux CPU IDs separated by commas")
    parser.add_argument("files", nargs="*", type=Path)
    args = parser.parse_args()
    if args.self_test:
        if args.strict or args.files or any(v is not None for v in
                                            (args.commit, args.kit_sha256, args.driver_sha256, args.cpus)):
            parser.error("--self-test does not accept board records")
        self_test()
        return
    if not args.files or not re.fullmatch("[0-9a-f]{40}", args.commit or ""):
        parser.error("supply --commit and raw CSV files")
    try:
        runs = []
        for path in args.files:
            require(path.stat().st_size <= 2**22, f"{path} exceeds 4 MiB")
            with path.open(encoding="ascii", newline="") as source:
                run = read(source, args.commit)
                require(args.kit_sha256 is None or run[0][2] == args.kit_sha256, "wrong kit digest")
                require(args.driver_sha256 is None or run[0][8] == args.driver_sha256, "wrong driver digest")
                require(args.cpus is None or run[0][4].replace("|", ",") == args.cpus, "wrong CPU list")
                runs.append(run)
        rows = list(summarize(runs))
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))
    if not scaling_ready(runs, args.kit_sha256, args.driver_sha256, args.cpus):
        reason = ("Scaling requires --kit-sha256, --driver-sha256, --cpus, at least three processes, "
                  "multiple CPUs and known kernel and governors.")
        if args.strict:
            parser.error(reason)
        print("Diagnostic only.", reason, file=sys.stderr)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("run", "m", "n", "k", "threads", "median_ns", "mad_ns", "paired_t1_tp",
                     "speedup_mad", "efficiency", "gflop_s", "max_mean_active", "imbalance_mad"))
    writer.writerows(rows)


if __name__ == "__main__":
    main()
