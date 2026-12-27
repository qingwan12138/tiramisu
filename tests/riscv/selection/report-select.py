#!/usr/bin/env python3
"""Validate select-v1 measurements. Keep the first three fastest-old decisions fixed."""
import argparse
import csv
from fractions import Fraction
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import re
from statistics import median
import sys

VARIANTS = "scalar plain tiled unrolled r4g2 r4g4 r6g2 automatic".split()
OFFSETS = (0, 1, 7, 2, 6, 3, 5, 4)
FIELDS = ("schema,commit,plans,run,cpu,vlen_bits,kernel,governor,shape,m,n,k,choice,"
          "round,position,variant,calls,elapsed_ns")
PLAN_FIELDS = ("shape,m,n,k,split,request,choice,reason,version,lanes,rows,groups,"
               "text_bytes,object_bytes,generation_ns,peak_kib,object_sha256")
TILES = {"plain": ("0", "0"), "r4g2": ("4", "2"), "r4g4": ("4", "4"), "r6g2": ("6", "2")}
HERE = Path(__file__).resolve().parent
SHAPES_SHA = "6911deb6fc3833155801b6a7dc3aa77e413a6018bbd69144a698dff84ad92a68"


def require(ok, why):
    if not ok:
        raise ValueError(why)


def shapes():
    raw = (HERE / "shapes.csv").read_bytes().replace(b"\r\n", b"\n")
    require(sha256(raw).hexdigest() == SHAPES_SHA, "changed shape set")
    return list(csv.DictReader(StringIO(raw.decode("ascii")), strict=True))


def read_file(path):
    require(path.stat().st_size <= 2**22, f"{path} exceeds 4 MiB")
    return path.read_bytes()


def plan_fields(shape, request, choice):
    if request in VARIANTS[:4]:
        return [request, "control", "-", "0", "0", "0"]
    require(choice in TILES, "unknown decision")
    if int(shape["n"]) < 8:
        require(choice == "plain", "short column decision")
        reason = "short-columns"
    elif request == "automatic":
        reason = "prefer-original" if choice == "plain" else "minimum-estimated-work"
    else:
        require(choice == request, "explicit decision mismatch")
        reason = "explicit-tile"
    return [choice, reason, "ordered-f32-v1", "8", *TILES[choice]]


def validate_plans(raw):
    rows = csv.reader(StringIO(raw.decode("ascii")), strict=True)
    require(next(rows, None) == PLAN_FIELDS.split(","), "wrong plans header")
    choices = {}
    objects = set()
    for shape in shapes():
        for request in VARIANTS:
            row = next(rows, [])
            require(len(row) == 17 and row[:6] == [*shape.values(), request] and
                    row[6:12] == plan_fields(shape, request, row[6]) and
                    all(re.fullmatch(r"[1-9]\d{0,18}", v) and int(v) < 2**63 for v in row[12:16]) and
                    int(row[12]) <= int(row[13]) and re.fullmatch("[0-9a-f]{64}", row[16]) and
                    row[16] not in objects, f"bad plan for {shape['shape']} {request}")
            objects.add(row[16])
            if request == "automatic":
                choices[shape["shape"]] = row[6]
    require(next(rows, None) is None, "extra plans")
    return sha256(raw).hexdigest(), choices


def load_plans(file):
    return validate_plans(read_file(file))


def order(choices):
    for item in shapes():
        name = item["shape"]
        for r in range(24):
            for p, delta in enumerate(OFFSETS):
                yield [name, item["m"], item["n"], item["k"], choices[name],
                       str(r+1), str(p+1), VARIANTS[(r+delta) % 8], "16"]


def parse(raw, sha, plans, cpu, choices, series=None):
    reader = csv.reader(StringIO(raw.decode("ascii")), strict=True)
    require(next(reader, None) == FIELDS.split(","), "wrong schema")
    samples = {}
    meta = None
    elapsed = []
    for expected in order(choices):
        row = next(reader, [])
        require(len(row) == 18 and row[:3] == ["select-v1", sha, plans] and
                row[4:6] == [str(cpu), "256"] and row[8:17] == expected, f"bad row {expected}")
        require(re.fullmatch(r"[1-9]\d{0,9}-[1-9]\d{0,18}", row[3]) and
                all(re.fullmatch(r"[a-zA-Z0-9_.+-]{1,127}", v) and v != "unknown"
                    for v in row[6:8]), "unknown or invalid environment")
        require(re.fullmatch(r"[1-9]\d{0,18}", row[17]) and int(row[17]) < 2**63, "invalid time")
        if meta is None:
            meta = row[3:8]
        require(row[3:8] == meta, "mixed measurements")
        elapsed.append(int(row[17]))
        samples.setdefault(row[8], {}).setdefault(row[15], []).append(Fraction(elapsed[-1], 16))
    require(next(reader, None) is None, "extra rows")
    if series is not None:
        require(tuple(elapsed) not in series, "duplicate elapsed samples")
        series.add(tuple(elapsed))
    return meta, samples


def mad(values):
    center = median(values)
    return median(abs(v - center) for v in values)


def aggregate(groups):
    centers = [median(g) for g in groups]
    return median(centers), median(mad(g) for g in groups), mad(centers), min(centers)


def fastest(data):
    return {s: min(VARIANTS[1:4], key=lambda v: median(median(d[s][v]) for d in data))
            for s in data[0]}


def ratios(group, shape, ref, variant):
    # Determine strict threshold crossings before rounding for CSV display.
    return [[Fraction(x) / y for x, y in zip(d[shape][ref], d[shape][variant])] for d in group]


def passes(trials):
    center, within, between, worst = aggregate(trials)
    return worst > 1 and center - 1 > 2 * max(within, between)


def report(data, frozen, choices, run_ids=None):
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("phase,shape,m,n,k,split,choice,reference,candidate,reference_ns,ns,"
                  "within_mad_ns,between_mad_ns,paired,within_mad_ratio,between_mad_ratio,"
                  "worst_process,latency_delta_percent,passes").split(","))
    halves = (("first", data[:3]), ("retest", data[3:]))
    groups = halves if run_ids is None else zip(run_ids, ([d] for d in data))
    for label, group in groups:
        for row in shapes():
            s = row["shape"]
            for ref in dict.fromkeys(("plain", frozen[s])):
                ref_time = aggregate([d[s][ref] for d in group])[0]
                for variant in VARIANTS:
                    times = aggregate([d[s][variant] for d in group])
                    samples = ratios(group, s, ref, variant)
                    speed = aggregate(samples)
                    numbers = (ref_time, *times[:3], *speed, 100 * (1 / speed[0] - 1))
                    out.writerow([label, *row.values(), choices[s], ref, variant,
                                  *map(float, numbers), int(passes(samples))])
    if run_ids is not None:
        return  # Per-process rows are diagnostics, never the two-stage decision.
    allow = all(passes(ratios(group, s, ref, "automatic"))
                for s in frozen for ref in {"plain", frozen[s]} for group in (data[:3], data[3:]))
    print("Automatic threshold met on every case:", allow, file=sys.stderr)


def minimum_end(run_id, samples, previous_end):
    # The single-threaded producer records the monotonic start in ns.
    # The timed batches are disjoint. Warm-ups only increase this bound.
    start = int(run_id.split("-")[1])
    require(start >= previous_end, "overlapping or out-of-order processes")
    return start + sum(int(t * 16) for case in samples.values() for batch in case.values() for t in batch)


def validate(args):
    require(re.fullmatch("[0-9a-f]{40}", args.commit) and 0 <= args.cpu < 1024, "bad identity")
    digest, choices = load_plans(args.plans or HERE / "plans.csv")
    require(len(args.csv) == (3 if args.freeze else 6), "need three initial or six total runs")
    runs, files, data, env, series = [], [], [], None, set()
    end = 0
    for path in args.csv:
        raw = read_file(path)
        meta, values = parse(raw, args.commit, digest, args.cpu, choices, series)
        if env is None:
            env = meta[1:]
        require(env == meta[1:] and meta[0] not in runs, "cross-environment or repeated process")
        end = minimum_end(meta[0], values, end)
        runs.append(meta[0])
        files.append(sha256(raw).hexdigest())
        data.append(values)
    identity = dict(schema="select-v1", sha=args.commit, plans=digest, environment=env,
                    selection_files=files[:3], fastest=fastest(data[:3]))
    if args.freeze:
        with args.freeze.open("x", encoding="utf8") as out:
            print(json.dumps(identity, sort_keys=True, indent=2), file=out)
        print("Frozen old schedules for", len(identity["fastest"]), "shapes")
    else:
        require(json.loads(read_file(args.frozen)) == identity, "altered baseline or different first runs")
        report(data, identity["fastest"], choices, runs if args.by_process else None)


def self_test():
    from unittest import TestCase
    check = TestCase()
    table = [PLAN_FIELDS]
    for item in shapes():
        for key in VARIANTS:
            short = int(item["n"]) < 8
            choice = "plain" if key == "automatic" or short else key
            fields = plan_fields(item, key, choice)
            table.append(",".join([*item.values(), key, *fields, "64", "192", "1", "32", f"{len(table):064x}"]))
    raw = "\n".join(table).encode()
    check.assertEqual(len(validate_plans(raw)[1]), 11)
    for old, new in [(b"request,choice", b"choice,request"), (b"r4g2,r4g2", b"r4g2,r6g2"),
                     (b"ordered-f32-v1", b"ordered-f32-v2"), (b",8,4,2,", b",8,4,8,"),
                     (b"64,192,1,32,", b"64,32,1,32,"), (b"short-columns", b"prefer-original"),
                     (b"00001\n", b"00002\n")]:
        check.assertIn(old, raw)
        check.assertRaises(ValueError, validate_plans, raw.replace(old, new, 1))
    check.assertRaises(ValueError, validate_plans, raw + b"\nextra")
    check.assertRaises(ValueError, validate_plans, raw.rsplit(b"\n", 1)[0])
    sha, plans = "1"*40, "2"*64
    choices = {r["shape"]: "plain" for r in shapes()}
    rows = [FIELDS] + [",".join(["select-v1", sha, plans, "1-1", "0", "256", "kernel",
                                "test", *fields, "32"]) for fields in order(choices)]

    def run(lines):
        return parse("\n".join(lines).encode(), sha, plans, 0, choices)
    _, sample = run(rows)
    end = minimum_end("1-1", sample, 0)
    check.assertEqual(end, 1 + 2112 * 32)
    check.assertRaises(ValueError, minimum_end, f"2-{end-1}", sample, end)
    check.assertEqual(minimum_end(f"2-{end}", sample, end), end + 2112 * 32)
    series = set()
    raw = "\n".join(rows).encode()
    parse(raw, sha, plans, 0, choices, series)
    check.assertRaises(ValueError, parse, raw.replace(b"1-1", b"2-2"), sha, plans, 0, choices, series)
    check.assertRaises(ValueError, parse, raw.replace(b"test", b"unknown"), sha, plans, 0, choices)
    check.assertEqual(aggregate(ratios([{"s": {"plain": [16, 24, 40], "v": [4, 16, 8]}}],
                                       "s", "plain", "v")), (4, 1, 0, 4))
    initial = [{"s": {"plain": [4, 4, 4], "tiled": [1, 5, 5], "unrolled": [6, 2, 6]}}] * 3
    check.assertEqual(fastest(initial), {"s": "plain"})
    # Median gain is exactly 2/9, equal to twice MAD. The gate is strict.
    boundary = [{"s": {"plain": [10000, 11000, 12000] * 8, "v": [9000] * 24}}] * 3
    check.assertFalse(passes(ratios(boundary, "s", "plain", "v")))
    require(len(rows) == 2113 and sample["odd"]["r4g2"] == [2.0] * 24, "wrong sample size")
    require(aggregate([[2, 4, 6], [5, 6, 7], [8, 10, 12]]) == (6, 2, 2, 4), "bad aggregation")
    require(passes([[1.2]]*3) and not passes([[1.2], [0.99], [1.2]]) and
            not passes([[0.1, 1.2, 2.0]]*3), "bad decision")
    for wrong in (rows[1:], rows[:-1], rows + rows[-1:], [rows[0], rows[2], *rows[2:]],
                  [*rows[:2], rows[2].replace("1-1", "1-2"), *rows[3:]],
                  [rows[0], rows[1].replace(",32", ",0"), *rows[2:]],
                  [rows[0], rows[1].replace(sha, "3"*40), *rows[2:]],
                  [rows[0], rows[1].replace(plans, "4"*64), *rows[2:]]):
        try:
            run(wrong)
        except ValueError:
            continue
        raise ValueError("accepted malformed measurement")
    print("PASS: select-v1 order, identity, sample and statistics checks")


class Once(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        if getattr(namespace, self.dest) is not None:
            parser.error(f"repeated {option_string}")
        setattr(namespace, self.dest, values)


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--commit", action=Once)
    p.add_argument("--cpu", type=int, action=Once)
    p.add_argument("--plans", type=Path, action=Once)
    p.add_argument("--by-process", action="store_true", help="show each process instead of phase aggregates")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--freeze", type=Path, action=Once)
    group.add_argument("--frozen", type=Path, action=Once)
    p.add_argument("csv", nargs="*", type=Path)
    args = p.parse_args()
    if args.self_test:
        if (args.csv or args.by_process or args.commit is not None or args.cpu is not None or
                args.plans or args.freeze or args.frozen):
            p.error("--self-test does not accept board records")
        self_test()
    elif args.by_process and not args.frozen:
        p.error("--by-process requires --frozen")
    elif not args.commit or args.cpu is None or not (args.freeze or args.frozen):
        p.error("specify commit, CPU, and --freeze or --frozen")
    else:
        try:
            validate(args)
        except (OSError, KeyError, ValueError, csv.Error, RecursionError) as exc:
            p.error(str(exc))


if __name__ == "__main__":
    main()
