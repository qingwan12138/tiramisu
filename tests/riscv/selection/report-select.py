#!/usr/bin/env python3
"""Validate select-v1 measurements. Keep the first three fastest-old decisions fixed."""
import argparse
import csv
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
HERE = Path(__file__).resolve().parent
SHAPES_SHA = "6911deb6fc3833155801b6a7dc3aa77e413a6018bbd69144a698dff84ad92a68"


def require(ok, why):
    if not ok:
        raise ValueError(why)


def shapes():
    raw = (HERE / "shapes.csv").read_bytes().replace(b"\r\n", b"\n")
    require(sha256(raw).hexdigest() == SHAPES_SHA, "changed shape set")
    return list(csv.DictReader(StringIO(raw.decode("ascii")), strict=True))


def load_plans(file):
    raw = file.read_bytes()
    table = list(csv.DictReader(StringIO(raw.decode("ascii")), strict=True))
    require(len(table) == len(shapes()) * 8, "missing plan")
    choices = {}
    for i, shape in enumerate(shapes()):
        for j, request in enumerate(VARIANTS):
            row = table[8*i+j]
            require(all(row[k] == v for k, v in shape.items()) and row["request"] == request and
                    re.fullmatch("[0-9a-f]{64}", row["object_sha256"]) and
                    all(int(row[key]) > 0 for key in
                        ("text_bytes", "object_bytes", "generation_ns", "peak_kib")), "bad plan")
            if request == "automatic":
                require(row["choice"] in {"plain", *VARIANTS[4:7]}, "unknown decision")
                choices[shape["shape"]] = row["choice"]
    return sha256(raw).hexdigest(), choices


def order(choices):
    for item in shapes():
        name = item["shape"]
        for r in range(24):
            for p, delta in enumerate(OFFSETS):
                yield [name, item["m"], item["n"], item["k"], choices[name],
                       str(r+1), str(p+1), VARIANTS[(r+delta) % 8], "16"]


def parse(raw, sha, plans, cpu, choices):
    reader = csv.reader(StringIO(raw.decode("ascii")), strict=True)
    require(next(reader, None) == FIELDS.split(","), "wrong schema")
    samples = {}
    meta = None
    for expected in order(choices):
        row = next(reader, [])
        require(len(row) == 18 and row[:3] == ["select-v1", sha, plans] and
                row[4:6] == [str(cpu), "256"] and row[8:17] == expected, f"bad row {expected}")
        require(re.fullmatch(r"[1-9]\d*-[1-9]\d*", row[3]) and
                all(re.fullmatch(r"[a-zA-Z0-9_.+-]+", v) for v in row[6:8]), "invalid environment")
        require(re.fullmatch(r"[1-9]\d{0,18}", row[17]) and int(row[17]) < 2**63, "invalid time")
        if meta is None:
            meta = row[3:8]
        require(row[3:8] == meta, "mixed measurements")
        samples.setdefault(row[8], {}).setdefault(row[15], []).append(int(row[17]) / 16)
    require(next(reader, None) is None, "extra rows")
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
    return [[x / y for x, y in zip(d[shape][ref], d[shape][variant])] for d in group]


def passes(trials):
    center, within, between, worst = aggregate(trials)
    return worst > 1 and center - 1 > 2 * max(within, between)


def report(data, frozen, choices):
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("phase,shape,m,n,k,split,choice,reference,candidate,reference_ns,ns,"
                  "within_mad_ns,between_mad_ns,paired,within_mad_ratio,between_mad_ratio,"
                  "worst_process,latency_delta_percent,passes").split(","))
    for label, group in (("first", data[:3]), ("retest", data[3:])):
        for row in shapes():
            s = row["shape"]
            for ref in dict.fromkeys(("plain", frozen[s])):
                ref_time = aggregate([d[s][ref] for d in group])[0]
                for variant in VARIANTS:
                    times = aggregate([d[s][variant] for d in group])
                    samples = ratios(group, s, ref, variant)
                    speed = aggregate(samples)
                    out.writerow([label, *row.values(), choices[s], ref, variant, ref_time,
                                  *times[:3], *speed, 100 * (1 / speed[0] - 1), int(passes(samples))])
    allow = all(passes(ratios(group, s, ref, "automatic"))
                for s in frozen for ref in {"plain", frozen[s]} for group in (data[:3], data[3:]))
    print("Automatic threshold met on every case:", allow, file=sys.stderr)


def validate(args):
    require(re.fullmatch("[0-9a-f]{40}", args.commit) and 0 <= args.cpu < 1024, "bad identity")
    digest, choices = load_plans(args.plans)
    require(len(args.csv) == (3 if args.freeze else 6), "need three initial or six total runs")
    runs, files, data, env = set(), [], [], None
    for path in args.csv:
        raw = path.read_bytes()
        meta, values = parse(raw, args.commit, digest, args.cpu, choices)
        if env is None:
            env = meta[1:]
        require(env == meta[1:] and meta[0] not in runs, "cross-environment or repeated process")
        runs.add(meta[0])
        files.append(sha256(raw).hexdigest())
        data.append(values)
    identity = dict(schema="select-v1", sha=args.commit, plans=digest, environment=env,
                    selection_files=files[:3], fastest=fastest(data[:3]))
    if args.freeze:
        with args.freeze.open("x", encoding="utf8") as out:
            print(json.dumps(identity, sort_keys=True, indent=2), file=out)
        print("Frozen old schedules for", len(identity["fastest"]), "shapes")
    else:
        require(json.loads(args.frozen.read_text()) == identity, "altered baseline or different first runs")
        report(data, identity["fastest"], choices)


def self_test():
    sha, plans = "1"*40, "2"*64
    choices = {r["shape"]: "plain" for r in shapes()}
    rows = [FIELDS] + [",".join(["select-v1", sha, plans, "1-1", "0", "256", "kernel",
                                "test", *fields, "32"]) for fields in order(choices)]

    def run(lines):
        return parse("\n".join(lines).encode(), sha, plans, 0, choices)
    _, sample = run(rows)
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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--commit")
    p.add_argument("--cpu", type=int)
    p.add_argument("--plans", type=Path, default=HERE / "plans.csv")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--freeze", type=Path)
    group.add_argument("--frozen", type=Path)
    p.add_argument("csv", nargs="*", type=Path)
    args = p.parse_args()
    if args.self_test:
        self_test()
    elif not args.commit or args.cpu is None or not (args.freeze or args.frozen):
        p.error("specify commit, CPU, and --freeze or --frozen")
    else:
        try:
            validate(args)
        except (OSError, KeyError, ValueError, csv.Error) as exc:
            p.error(str(exc))


if __name__ == "__main__":
    main()
