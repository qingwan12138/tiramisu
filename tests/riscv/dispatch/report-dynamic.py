"""Validate dynamic-cost-v1 results against the verified build profiles."""
import argparse
import csv
from io import StringIO
from pathlib import Path
import re
from statistics import median
import sys

OPS = ("product", "scaled", "distance")
SHAPES = dict(full=(48,96,64), residual=(37,71,53), small=(7,17,5),
              short=(5,7,11), strided=(19,37,17))
VARIANTS = ("scalar", "r4g2", "r4g4", "r6g2", "automatic", "prepared")
ROTATE = (0,1,5,2,4,3)
HEAD = ("schema,commit,inputs,run,cpu,vlen_bits,kernel,governor,op,shape,m,n,k,"
        "round,position,variant,path,calls,elapsed_ns")
TAG = "dynamic-cost-v1"
HERE = Path(__file__).resolve().parent


def require(test, why):
    if not test:
        raise ValueError(why)


def workloads():
    for op in OPS:
        for shape, dims in SHAPES.items():
            yield [op, shape, *map(str, dims)]


def check_profiles(raw):
    reader = csv.reader(StringIO(raw), strict=True)
    require(next(reader, []) == "op,shape,m,n,k,variant,path".split(","), "bad profiles header")
    profiles = {}
    for fields in workloads():
        op, shape = fields[:2]
        m, n, _ = SHAPES[shape]
        for v, (height, width) in zip(VARIANTS, ((0,0), (4,16), (4,32), (6,16), (0,0), (0,0))):
            row = next(reader, [])
            require(len(row) == 7 and row[:-1] == fields+[v], "missing or reordered decision")
            path = row[-1]
            if shape == "strided":
                require(path == "packed", "expected packing")
            elif v == "prepared":
                require(path == profiles[op,shape,"automatic"], "preselection mismatch")
            elif v == "automatic":
                require(path in {profiles[op,shape,u] for u in VARIANTS[:4]}, "infeasible choice")
            else:
                require(path == (v if m >= height and n >= width else "scalar"), "wrong explicit path")
            profiles[op,shape,v] = path
    require(next(reader, None) is None, "extra decision")
    return profiles


def order(profiles):
    for fields in workloads():
        op, shape = fields[:2]
        for i in range(24):
            for j, offset in enumerate(ROTATE):
                v = VARIANTS[(i+offset) % 6]
                yield fields + [str(i+1), str(j+1), v, profiles[op,shape,v], "16"]


def log(meta, mode):
    return [" ".join((TAG,meta[1],meta[2],meta[3],meta[4],meta[6],meta[7],mode)),
            *(f"PASS {op} {shape} 6 paths x 16 outputs" for op,shape,*_ in workloads()),
            "PASS: 90 dynamic path checks"]


def read(raw, errors, profiles, sha, inputs, cpu):
    reader = csv.reader(StringIO(raw), strict=True)
    require(next(reader, []) == HEAD.split(","), "bad measurement header")
    meta, data, elapsed = None, {}, []
    for expected in order(profiles):
        row = next(reader, [])
        require(len(row) == 19 and row[:3] == [TAG,sha,inputs] and row[8:-1] == expected,
                f"wrong sample {expected}")
        if meta is None:
            meta = row[:8]
            require(re.fullmatch(r"[1-9]\d*-[1-9]\d*", row[3]) and row[4:6] == [str(cpu),"256"] and
                    all(re.fullmatch(r"[a-zA-Z0-9_.+-]+", f) and f != "unknown" for f in row[6:8]),
                    "invalid board metadata")
        require(meta == row[:8], "mixed measurements")
        require(re.fullmatch(r"[1-9]\d{0,18}", row[-1]) and int(row[-1]) < 2**63, "invalid elapsed ns")
        elapsed.append(int(row[-1]))
        data.setdefault((row[8],row[9],row[15]), []).append(elapsed[-1]/16)
    require(next(reader, None) is None, "extra sample")
    require(errors.splitlines() == log(meta,"measure"), "incorrect or incomplete stderr")
    return meta, data, tuple(elapsed)


def mad(values):
    mid = median(values)
    return median(abs(v-mid) for v in values)


def stats(samples):
    medians = [median(seq) for seq in samples]
    return [median(medians), median(mad(seq) for seq in samples), mad(medians), min(medians)]


def aggregate(runs, profiles):
    seen, samples = set(), set()
    for meta, _, key in runs:
        require(meta[3] not in seen and key not in samples, "repeated measurement")
        require(meta[4:] == runs[0][0][4:], "environment changed")
        seen.add(meta[3])
        samples.add(key)
    for fields in workloads():
        op, shape = fields[:2]
        for ref in ("scalar","automatic"):
            for v in VARIANTS if ref == "scalar" else ("prepared",):
                times = [d[op,shape,v] for _,d,_ in runs]
                base = [d[op,shape,ref] for _,d,_ in runs]
                paired = [[x/y for x,y in zip(a,b)] for a,b in zip(base,times)]
                for i,(meta,_,_) in enumerate(runs):
                    yield [meta[3],*fields,ref,v,profiles[op,shape,v],median(base[i]),median(times[i]),
                           mad(times[i]),"",median(paired[i]),mad(paired[i]),"",median(paired[i])]
                yield ["all",*fields,ref,v,profiles[op,shape,v],stats(base)[0],
                       *stats(times)[:3],*stats(paired)]


def self_test():
    from unittest import TestCase
    test = TestCase()
    records = ["op,shape,m,n,k,variant,path"]
    for fields in workloads():
        for v in VARIANTS:
            path = ("packed" if fields[1] == "strided" else
                    "scalar" if fields[1] == "short" or (fields[1] == "small" and v == "r4g4")
                    or v in VARIANTS[4:] else v)
            records.append(",".join(fields+[v,path]))
    profiles = check_profiles("\n".join(records))
    test.assertRaises(ValueError, check_profiles, "\n".join(records[:-1]))
    test.assertRaises(ValueError, check_profiles, "\n".join(records[:1]+records[2:]+records[1:2]))
    meta = [TAG,"a"*40,"b"*64,"12-34","0","256","test","test"]
    rows = [HEAD] + [",".join([*meta,*fields,"128" if fields[-3]=="scalar" else "64"])
                     for fields in order(profiles)]
    errors = "\n".join(log(meta,"measure"))
    def parse(lines, stderr=errors):
        return read("\n".join(lines),stderr,profiles,meta[1],meta[2],0)
    result = parse(rows)
    test.assertEqual(len(rows),2161)
    test.assertEqual(list(aggregate([result],profiles))[3][-4:], [2,0,0,2])
    test.assertEqual(stats([[1,2,4],[5,6,8],[7,9,11]]),[6,1,3,2])
    clone = parse([s.replace("12-34","12-35") for s in rows], errors.replace("12-34","12-35"))
    test.assertRaises(ValueError, lambda: list(aggregate([result,clone],profiles)))
    for bad in [rows[:-1], rows+rows[-1:], rows[:1]+rows[2:3]+rows[1:2]+rows[3:],
                [HEAD,rows[1].replace("128","0"),*rows[2:]],
                [HEAD,rows[1].replace(meta[1],"c"*40),*rows[2:]],
                [HEAD,rows[1].replace(",256,",",128,"),*rows[2:]]]:
        test.assertRaises(ValueError,parse,bad)
    test.assertRaises(ValueError,parse,rows,errors[:-5])
    print("PASS: dynamic-cost-v1 profiles, batches, stderr, duplicate detection and statistics")


def load(path):
    require(0 < path.stat().st_size < 2**22, "invalid file size")
    return path.read_text(encoding="ascii")


class Once(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        if getattr(namespace, self.dest) is not None:
            parser.error(f"repeated {option_string}")
        setattr(namespace, self.dest, values)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--check-profiles", type=Path, action=Once)
    parser.add_argument("--profiles", type=Path, action=Once)
    parser.add_argument("--commit", action=Once)
    parser.add_argument("--driver-sha256", action=Once)
    parser.add_argument("--cpu", type=int, action=Once)
    parser.add_argument("--pair", nargs=2, type=Path, action="append", metavar=("CSV","LOG"))
    args = parser.parse_args()
    if args.self_test or args.check_profiles:
        if args.pair or args.profiles or args.commit is not None or args.driver_sha256 is not None or args.cpu is not None or (
                args.check_profiles and args.self_test):
            parser.error("use one mode")
        if args.self_test:
            return self_test()
        check_profiles(load(args.check_profiles))
        return print("PASS: 90 dynamic profiles")
    require(re.fullmatch("[0-9a-f]{40}", args.commit or "") and
            re.fullmatch("[0-9a-f]{64}", args.driver_sha256 or "") and
            args.cpu is not None and 0 <= args.cpu < 1024 and len(args.pair or []) >= 3,
            "supply build identity, CPU and at least three CSV/log pairs")
    profiles = check_profiles(load(args.profiles or HERE/"profiles.csv"))
    runs = [read(load(path),load(errors),profiles,args.commit,args.driver_sha256,args.cpu)
            for path,errors in args.pair]
    rows = list(aggregate(runs,profiles))
    writer = csv.writer(sys.stdout,lineterminator="\n")
    writer.writerow(("run,op,shape,m,n,k,reference,variant,path,reference_ns,median_ns,within_mad,"
                     "between_mad,paired,within_ratio_mad,between_ratio_mad,worst_process").split(","))
    writer.writerows(rows)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, csv.Error) as exc:
        sys.exit(str(exc))
