#!/usr/bin/env python3
"""Check block-v1 CSV files and report matched AOT comparisons, Python 3.9+.

Use only independent runs from the same verified board and executable.
Verify their external manifests and process exit codes before this step.
"""

import argparse
import csv
from io import StringIO
from pathlib import Path
import re
from statistics import median
import sys


SHAPES = (("square", 64, 64, 64), ("wide", 96, 128, 96), ("tail", 36, 67, 52),
          ("rect", 48, 80, 40), ("odd", 37, 71, 53), ("shortcol", 5, 7, 11))
OLD = ("plain", "tiled", "unrolled")
VERSIONS = OLD + ("r4g2", "r4g4", "r6g2")
HEADER = "schema,commit,cpu,vlen_bits,kernel,governor,shape,m,n,k,round,position,variant,calls,elapsed_ns"
ROUNDS, CALLS = 24, 16


def require(condition, message):
    if not condition:
        raise ValueError(message)


def plan():
    for dims in SHAPES:
        for r in range(ROUNDS):
            for p, offset in enumerate((0, 1, 5, 2, 4, 3)):
                version = VERSIONS[(r + offset) % len(VERSIONS)]
                yield [*map(str, dims), str(r + 1), str(p + 1), version, str(CALLS)]


def parse(source, commit, cpu):
    rows = csv.reader(source, strict=True)
    require(next(rows, []) == HEADER.split(","), "invalid block-v1 header")
    samples = {(shape, v): [] for shape, *_ in SHAPES for v in VERSIONS}
    metadata = None
    for i, expected in enumerate(plan(), 2):
        row = next(rows, [])
        if metadata is None:
            require(row[:4] == ["block-v1", commit, cpu, "256"] and len(row) == 15,
                    "unexpected schema, commit, CPU or VLEN")
            metadata = row[:6]
            require(all(x.strip() and x.isprintable() for x in metadata[4:]), "bad kernel or governor")
        require(row[:-1] == metadata + expected, f"wrong identity, shape or order at row {i}")
        require(re.fullmatch(r"[1-9][0-9]{0,18}", row[-1]) and int(row[-1]) < 2**63,
                f"bad elapsed_ns at row {i}")
        samples[expected[0], expected[6]].append(int(row[-1]))
    require(next(rows, None) is None, "trailing rows")
    return metadata, samples


def check_runs(runs):
    seen = set()
    for identity, samples in runs:
        require(identity == runs[0][0], "kernel, governor or CPU differs across runs")
        key = tuple(tuple(series) for series in samples.values())
        require(key not in seen, "duplicate sample series")
        seen.add(key)


def stats(xs):
    center = median(xs)
    return center, median(abs(x - center) for x in xs)


def summarize(runs):
    check_runs(runs)
    for shape, m, n, k in SHAPES:
        # Choose one old kernel per shape, fixed across rounds and runs.
        # The fastest per-round observation would introduce a selection bias.
        def cost(v):
            return median(median(samples[shape, v]) for _, samples in runs)
        base = min(OLD, key=cost)
        for version in VERSIONS:
            centers, ratios = [], []
            for i, (_, samples) in enumerate(runs, 1):
                elapsed = samples[shape, version]
                ns, mad = stats([t / CALLS for t in elapsed])
                speed, spread = stats([t / u for t, u in zip(samples[shape, base], elapsed)])
                centers.append(ns)
                ratios.append(speed)
                yield (i, shape, m, n, k, base, version, ns, mad, speed, spread)
            # Each independent process carries the same weight.
            yield ("aggregate", shape, m, n, k, base, version, *stats(centers), *stats(ratios))


def self_test():
    from unittest import TestCase
    check = TestCase()
    commit = "a" * 40
    meta = ["block-v1", commit, "2", "256", "linux", "test"]
    rows = [HEADER.split(",")]
    for expected in plan():
        elapsed = dict(plain=96, tiled=64, unrolled=80, r4g2=32, r4g4=16, r6g2=128)[expected[6]]
        rows.append(meta + expected + [str(elapsed)])

    def decode(table):
        return parse(StringIO("".join(",".join(row) + "\n" for row in table)), commit, "2")

    run = decode(rows)
    check.assertEqual(len(rows), 865)
    check.assertEqual(len(list(summarize([run]))), 72)
    check.assertEqual(list(summarize([run]))[8][5:], ("tiled", "r4g4", 1, 0, 4, 0))
    check.assertRaises(ValueError, check_runs, [run, run])
    check.assertRaises(ValueError, decode, rows[:-1])
    check.assertRaises(ValueError, decode, rows + rows[-1:])
    check.assertRaises(ValueError, decode, rows[:1] + rows[2:3] + rows[1:2] + rows[3:])
    for index, value in ((1, "b"*40), (2, "1"), (3, "128"), (4, "other"),
                         (12, "unknown"), (13, "8"), (14, "0")):
        invalid = rows[-1].copy()
        invalid[index] = value
        check.assertRaises(ValueError, decode, rows[:-1] + [invalid])
    # Distinguish paired median from division of medians.
    run[1]["square", "r4g4"] = [16, 32, 64] * 8
    run[1]["square", "tiled"] = [64, 16, 80] * 8
    check.assertEqual(list(summarize([run]))[8][-2], 1.25)
    print("PASS: block-v1 parser and paired statistics")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--cpu", help="expected Linux CPU")
    parser.add_argument("--commit", help="expected full Git SHA")
    parser.add_argument("files", nargs="*", type=Path)
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not re.fullmatch(r"[0-9a-f]{40}", args.commit or ""):
        parser.error("expected --commit with the full lowercase SHA")
    if not re.fullmatch(r"0|[1-9][0-9]*", args.cpu or "") or not args.files:
        parser.error("expected --cpu and one or more input files")
    try:
        runs = []
        for path in args.files:
            require(path.stat().st_size <= 2**20, f"{path}: CSV too large")
            with path.open("r", encoding="ascii", newline="") as source:
                runs.append(parse(source, args.commit, args.cpu))
        rows = list(summarize(runs))
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("run", "shape", "m", "n", "k", "best_old", "variant", "median_ns",
                     "mad_ns", "paired_old_over_variant", "ratio_mad"))
    writer.writerows(rows)
    if len(runs) < 3:
        print("Fewer than three runs, diagnostic only.", file=sys.stderr)


if __name__ == "__main__":
    main()
