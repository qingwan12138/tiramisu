#!/usr/bin/env python3
"""Verify a run-x100.sh result archive without extracting files. Python 3.9+."""

import argparse
import csv
import gzip
import hashlib
import io
import re
import tarfile
import zlib
from statistics import median
from typing import NamedTuple


BASE = {"build-info.txt", "report.txt", "check.log", "compare.log"}
LIMIT = 2 * 1024 * 1024
SHAPES = (("square", 64, 64, 64), ("wide", 96, 128, 96), ("tail", 36, 67, 52))
SCHEDULES = ("plain", "tiled", "unrolled")
ISAS = ("scalar", "rvv")
ROUNDS, CALLS = 24, 16
SCHEDULE_OK = "PASS: 3 RVV schedules guarded at both ends"
SCHEDULE_OBJECTS = {"rvv_restored_tag.o", "rvv_fused_ok.o", "rvv_context_ok.o"}
HEADER = ("shape,m,n,k,kind,schedule,isa,round,position,calls,elapsed_ns,ns_per_call,"
          "median_ns,mad_ns,cpu,vlen_bits")


class Run(NamedTuple):
    metadata: dict
    batches: tuple
    stats: dict


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checksums(files):
    return sorted(f"{hashlib.sha256(data).hexdigest()}  {name}"
                  for name, data in files.items())


def read_archive(source):
    # Bound decompression, including tar headers and padding. Never extract to disk.
    with gzip.GzipFile(fileobj=source, mode="rb") as stream:
        raw = stream.read(LIMIT + 1)
    require(len(raw) <= LIMIT, "uncompressed archive exceeds 2 MiB")
    files = {}
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:") as archive:
        for entry in archive:
            require(entry.name in BASE | {"SHA256SUMS", "samples.csv"}
                    and entry.name not in files, "unexpected or duplicate archive member")
            require(entry.type in (tarfile.REGTYPE, tarfile.AREGTYPE)
                    and not entry.issparse() and 0 <= entry.size <= LIMIT,
                    "expected regular files only")
            with archive.extractfile(entry) as member:
                files[entry.name] = member.read()
        require(len(raw) - archive.offset >= 1024 and not any(raw[archive.offset:]),
                "invalid tar trailer")
    require(BASE | {"SHA256SUMS"} <= files.keys(), "missing required files")
    manifest = files.pop("SHA256SUMS").decode("ascii").splitlines()
    require(sorted(manifest) == checksums(files), "SHA256SUMS mismatch")
    return {name: data.decode("utf-8") for name, data in files.items()}


def order():
    # Match variant_at() in x100_compare.cpp, including the two alternating orders.
    for r in range(ROUNDS):
        for p in range(6):
            pair = p // 2
            index = (r + (2 - pair if r // 6 % 2 else pair)) % 3
            yield r + 1, p + 1, SCHEDULES[index], ISAS[(r + p) % 2]


def summarize(values):
    center = median(values)
    return center, median(abs(t - center) for t in values)


def read_shape(rows, cpu, dimensions, batches):
    prefix = list(map(str, dimensions))
    shape = prefix[0]
    samples = {(s, isa): [] for s in SCHEDULES for isa in ISAS}
    for r, p, schedule, isa in order():
        row = next(rows, [])
        label = f"invalid {shape} sample at round {r}, position {p}"
        require(row[:4] == prefix, label)
        row = row[4:]
        require(len(row) == 12 and
                row[:6] == ["sample", schedule, isa, str(r), str(p), str(CALLS)] and
                row[8:] == ["", "", cpu, "256"], label)
        require(re.fullmatch(r"[1-9][0-9]{0,18}", row[6]) and int(row[6]) < 2**63, label)
        batches.append(int(row[6]))
        ns = batches[-1] / CALLS
        require(row[7] == f"{ns:.6f}", label)
        samples[schedule, isa].append(ns)

    result = {}
    for (schedule, isa), times in samples.items():
        center, mad = summarize(times)
        expected = ["summary", schedule, isa] + [""] * 5 + [
            f"{center:.6f}", f"{mad:.6f}", cpu, "256"]
        require(next(rows, []) == prefix + expected, f"invalid summary for {shape}/{schedule}/{isa}")
        result[schedule, isa] = center, mad

    # Pair the two batches from the same round before computing a median.
    stats = {}
    for s in SCHEDULES:
        ratios = [a / b for a, b in zip(samples[s, "scalar"], samples[s, "rvv"])]
        stats[shape, s] = result[s, "scalar"], result[s, "rvv"], summarize(ratios)
    return stats


def statistics(text, cpu):
    rows = csv.reader(io.StringIO(text), strict=True)
    require(next(rows, []) == HEADER.split(","), "invalid samples.csv header")
    batches, stats = [], {}
    for dimensions in SHAPES:
        stats.update(read_shape(rows, cpu, dimensions, batches))
    require(next(rows, None) is None, "extra samples.csv rows")
    return tuple(batches), stats


def verify(source, expected_commit=None, expected_manifest=None, package=None):
    files = read_archive(source)
    if package is not None:
        require(hashlib.sha256(files["build-info.txt"].encode()).hexdigest() == package["build-info.txt"],
                "build-info.txt differs from the supplied kit")
    match = re.fullmatch(r"Tiramisu ([0-9a-f]{40})", files["build-info.txt"].partition("\n")[0])
    require(match, "invalid build-info.txt commit")
    commit = match.group(1)
    require(expected_commit is None or commit == expected_commit.lower(), "commit mismatch")

    info = {}
    for line in files["report.txt"].splitlines():
        key, sep, value = line.partition("=")
        require(sep and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.-]*", key)
                and key not in info, "invalid or duplicate report.txt key")
        info[key] = value
    cpu, mode, kernel = (info.get(k, "") for k in ("CPU", "MODE", "KERNEL"))
    manifest = info.get("MANIFEST_SHA256", "").lower()
    require(re.fullmatch(r"[0-9a-f]{64}", manifest), "invalid MANIFEST_SHA256")
    require(expected_manifest is None or manifest == expected_manifest, "build manifest mismatch")
    governor = info.get("GOVERNOR")
    require(governor is None or (governor.strip() and governor.isprintable()), "invalid governor")
    require(info.get("MODEL") == "spacemit,x100", "unexpected CPU model")
    require(re.fullmatch(r"[0-9]+", cpu), "invalid CPU number")
    require(kernel.strip() and kernel.isprintable(), "invalid kernel release")
    require(mode in ("verify", "benchmark"), "unknown mode")
    require(("samples.csv" in files) == (mode == "benchmark"), "mode and samples.csv disagree")
    expected = {
        "check.log": ["VLEN=256", "Integer VLEN=256", "PASS: 3 RVV kernels",
                      "PASS: 3 RVV integer widths", "PASS: application selected rvv",
                      "PASS: five-point stencil", "Edge VLEN=256",
                      "PASS: 6 RVV lengths guarded at both ends"],
        "compare.log": ["VLEN=256", "PASS: 18 GEMM variants"],
    }
    # Accept archived kits predating the additional guarded schedules.
    # With a trusted manifest the object set determines the requirement,
    # even if a log or a metadata field is missing.
    declared = info.get("EDGE_SCHEDULES")
    require(declared in (None, "3"), "unsupported edge schedule count")
    guarded = declared == "3" or SCHEDULE_OK in files["check.log"].splitlines()
    if package is not None:
        require(guarded == SCHEDULE_OBJECTS.issubset(package), "wrong schedule checks for supplied kit")
    if guarded:
        expected["check.log"].append(SCHEDULE_OK)
    for name, success in expected.items():
        status = [line for line in files[name].splitlines()
                  if line.startswith(("VLEN=", "Integer VLEN=", "Edge VLEN=", "PASS:", "FAIL", "SKIP"))]
        require(sorted(status) == sorted(success), f"invalid {name}")
    metadata = dict(COMMIT=commit, MANIFEST_SHA256=manifest, CPU=cpu, KERNEL=kernel,
                    MODE=mode, GOVERNOR=governor)
    batches, stats = statistics(files["samples.csv"], cpu) if mode == "benchmark" else ((), {})
    return Run(metadata, batches, stats)


def combine(runs):
    if len(runs) == 1:
        return None
    seen = set()
    for i, run in enumerate(runs, 1):
        require(run.metadata["MODE"] == "benchmark", "multiple archives require benchmark mode")
        for key, value in runs[0].metadata.items():
            require(run.metadata[key] == value, f"run {i}: inconsistent {key}")
        # Compare raw elapsed times, ignoring timestamps, CSV quoting and tar metadata.
        require(run.batches not in seen, f"run {i}: duplicate samples")
        seen.add(run.batches)
    # Each run contributes one median per metric, regardless of its variability.
    return {key: [summarize([run.stats[key][i][0] for run in runs]) for i in range(3)]
            for key in runs[0].stats}


def table(stats):
    print("Shape   MxNxK      Schedule       Scalar         MAD         RVV         MAD    Speedup      MAD")
    for shape, m, n, k in SHAPES:
        dims = f"{m}x{n}x{k}"
        for schedule in SCHEDULES:
            (scalar, smad), (rvv, rmad), (ratio, spread) = stats[shape, schedule]
            print(f"{shape:7} {dims:10} {schedule:10} {scalar:10.3f} {smad:11.3f}"
                  f" {rvv:11.3f} {rmad:11.3f} {ratio:9.3f}x {spread:7.3f}x")


def report(paths, runs, combined, matched):
    info = runs[0].metadata
    print(f"Verified {info['MODE']} results for Tiramisu {info['COMMIT']}")
    source = "matched supplied file" if matched else "reported"
    print(f"Build manifest SHA-256 ({source}): {info['MANIFEST_SHA256']}")
    print(f"SpacemiT X100  CPU {info['CPU']}  Linux {info['KERNEL']}  VLEN=256"
          f"  Governor {info['GOVERNOR'] or 'unreported'}")
    if runs[0].stats:
        print("Per-call ns and paired scalar/RVV speedup, shown as median and MAD.")
        for i, (path, run) in enumerate(zip(paths, runs), 1):
            print(f"Run {i}: {path}")
            table(run.stats)
        if combined:
            print(f"Across {len(runs)} runs: median and MAD of run medians")
            table(combined)


def manifest_digest(source):
    digest = hashlib.sha256()
    for block in iter(lambda: source.read(65536), b""):
        digest.update(block)
    return digest.hexdigest()


def kit_manifest(source):
    raw = source.read(LIMIT + 1)
    require(len(raw) <= LIMIT, "oversized build manifest")
    files = {}
    for line in raw.decode("ascii").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})  ([A-Za-z0-9_.+-]+)", line)
        require(match and match[2] not in files, "invalid or duplicate build manifest entry")
        files[match[2]] = match[1]
    require("build-info.txt" in files and "check_edges" in files, "incomplete build manifest")
    require(SCHEDULE_OBJECTS.intersection(files) in (set(), SCHEDULE_OBJECTS),
            "incomplete guarded schedule set")
    return manifest_digest(io.BytesIO(raw)), files


def self_test():
    from unittest import TestCase

    check = TestCase()
    commit = "a" * 40
    manifest = b"f" * 64 + b"  check_rvv\n"
    digest = hashlib.sha256(manifest).hexdigest()
    check.assertEqual(manifest_digest(io.BytesIO(manifest)), digest)
    files = {
        "build-info.txt": f"Tiramisu {commit}\nHalide test fixture\n",
        "report.txt": ("MODEL=spacemit,x100\nCPU=5\nKERNEL=test\nMODE=verify\nEDGE_SCHEDULES=3\n"
                       f"MANIFEST_SHA256={digest}\n"),
        "check.log": ("VLEN=256\nPASS: 3 RVV kernels\nInteger VLEN=256\nPASS: 3 RVV integer widths\n"
                      "PASS: application selected rvv\nPASS: five-point stencil\n"
                      "Edge VLEN=256\nPASS: 6 RVV lengths guarded at both ends\n"
                      "PASS: 3 RVV schedules guarded at both ends\n"),
        "compare.log": "VLEN=256\nPASS: 18 GEMM variants\n",
    }

    def pack(**overrides):
        data = {k: v.encode() for k, v in {**files, **overrides}.items()}
        data.setdefault("SHA256SUMS", ("\n".join(checksums(data)) + "\n").encode())
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as archive:
            for name, content in data.items():
                entry = tarfile.TarInfo(name)
                entry.size = len(content)
                archive.addfile(entry, io.BytesIO(content))
        buf.seek(0)
        return buf

    def reject(key, value):
        check.assertRaises(ValueError, verify, pack(**{key: value}))

    untimed = verify(pack(), commit.upper(), digest)
    check.assertFalse(untimed.stats)
    base = checksums({"build-info.txt": files["build-info.txt"].encode(), "check_edges": b"driver"})
    extra = checksums({name: b"obj" for name in SCHEDULE_OBJECTS})
    def kit(rows):
        return kit_manifest(io.BytesIO(("\n".join(rows) + "\n").encode()))
    check.assertRaises(ValueError, kit, base + extra[:1])
    check.assertRaises(ValueError, kit, base * 2)
    old_digest, old_kit = kit(base)
    new_digest, new_kit = kit(base + extra)
    old_report = files["report.txt"].replace("EDGE_SCHEDULES=3\n", "")
    old_check = files["check.log"].replace(SCHEDULE_OK + "\n", "")
    verify(pack(**{"check.log": old_check, "report.txt": old_report.replace(digest, old_digest)}),
           commit, old_digest, old_kit)
    verify(pack(**{"report.txt": files["report.txt"].replace(digest, new_digest)}), commit, new_digest, new_kit)
    check.assertRaises(ValueError, verify,
                       pack(**{"check.log": old_check, "report.txt": old_report.replace(digest, new_digest)}),
                       commit, new_digest, new_kit)
    check.assertRaises(ValueError, verify, pack(**{"build-info.txt": files["build-info.txt"] + "changed\n",
                       "report.txt": files["report.txt"].replace(digest, new_digest)}), commit, new_digest, new_kit)
    check.assertRaises(ValueError, verify, pack(), "b" * 40)
    wrong = manifest_digest(io.BytesIO(manifest.rstrip()))
    check.assertRaises(ValueError, verify, pack(), commit, wrong)
    reject("SHA256SUMS", "")
    reject("../report.txt", "")
    reject("report.txt", files["report.txt"].split("MANIFEST_SHA256")[0])
    reject("report.txt", files["report.txt"].replace(digest, "x" * 64))
    reject("check.log", files["check.log"].replace("256", "128"))
    reject("check.log", files["check.log"].replace("Integer VLEN=256", "Integer VLEN=512"))
    reject("check.log", files["check.log"].replace("Edge VLEN=256", "Edge VLEN=128"))
    reject("check.log", files["check.log"].split("PASS: 6 RVV lengths")[0])
    reject("check.log", files["check.log"].split("PASS: 3 RVV schedules")[0])
    reject("check.log", "VLEN=256\nPASS: 3 RVV kernels\n")
    reject("compare.log", "VLEN=256\nPASS: 6 GEMM variants\n")
    reject("compare.log", "VLEN=256\n" + files["compare.log"])
    reject("samples.csv", "")
    files["report.txt"] = files["report.txt"].replace("verify", "benchmark")
    check.assertRaises(ValueError, verify, pack())

    # Distinct scalar times per shape and RVV times per schedule catch mixed groups.
    def fixture(scale):
        lines = [HEADER]
        for index, dimensions in enumerate(SHAPES, 1):
            prefix = ",".join(map(str, dimensions))
            factor = index * scale
            for r, p, s, isa in order():
                ns = ((2, 10, 20)[r % 3] * factor if isa == "scalar" else
                      (1, 8, 4)[r % 3] * (SCHEDULES.index(s) + 1))
                lines.append(f"{prefix},sample,{s},{isa},{r},{p},16,{16 * ns},{ns:.6f},,,5,256")
            for i, s in enumerate(SCHEDULES, 1):
                lines.append(f"{prefix},summary,{s},scalar,,,,,,{10 * factor:.6f},{8 * factor:.6f},5,256")
                lines.append(f"{prefix},summary,{s},rvv,,,,,,{4 * i:.6f},{3 * i:.6f},5,256")
        return "\n".join(lines) + "\n"

    samples = files["samples.csv"] = fixture(1)
    run = verify(pack())
    check.assertEqual(len(run.batches), 432)
    check.assertEqual(run.batches[::144], (160, 320, 480))
    check.assertEqual(len(run.stats), 9)
    # For square/plain the paired median is 2, whereas the ratio of medians is 2.5.
    check.assertEqual(run.stats["square", "plain"], ((10, 8), (4, 3), (2, 0.75)))
    check.assertEqual(run.stats["tail", "tiled"], ((30, 24), (8, 6), (3, 1.125)))
    lines = samples.splitlines(keepends=True)
    reject("samples.csv", "".join(lines[:1] + lines[151:301] + lines[1:151] + lines[301:]))
    reject("samples.csv", "".join(lines[:301]))
    reject("samples.csv", samples.replace("wide,96,128,96,", "wide,96,128,95,", 1))
    reject("samples.csv", samples.replace("tail,36,67,52,summary", "tail,36,64,52,summary", 1))
    reject("samples.csv", samples.replace(",5,256", ",4,256", 1))
    reject("samples.csv", samples.replace(",16,", ",15,", 1))
    reject("samples.csv", samples.replace("sample,plain,rvv", "sample,plain,scalar", 1))
    reject("samples.csv", samples.replace("8.000000,5,256", "9.000000,5,256", 1))
    reject("samples.csv", samples.replace("10.000000,,,", "11.000000,,,", 1))

    again = verify(pack(**{"report.txt": files["report.txt"] + "UTC=later\n"}))
    check.assertRaisesRegex(ValueError, "duplicate", combine, [run, again])
    check.assertRaises(ValueError, combine, [run, untimed])
    files["samples.csv"] = fixture(2)
    second = verify(pack())
    third = verify(pack(**{"samples.csv": fixture(5)}))
    merged = combine([run, second, third])
    check.assertEqual(merged["square", "plain"], [(20, 10), (4, 0), (4, 2)])
    check.assertEqual(merged["wide", "tiled"], [(40, 20), (8, 0), (4, 2)])
    check.assertEqual(merged["tail", "unrolled"], [(60, 30), (12, 0), (4, 2)])
    check.assertEqual(merged["tail", "plain"], [(60, 30), (4, 0), (12, 6)])
    for key in ("COMMIT", "MANIFEST_SHA256", "CPU", "KERNEL", "GOVERNOR"):
        other = second._replace(metadata={**second.metadata, key: "different"})
        check.assertRaisesRegex(ValueError, key, combine, [run, other])
    print("PASS: X100 archive self-test (synthetic data only)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", nargs="*", help="one result .tar.gz or matching benchmark runs")
    parser.add_argument("--commit", help="require this full Tiramisu commit ID")
    parser.add_argument("--manifest", metavar="PATH", help="original board package SHA256SUMS")
    parser.add_argument("--cpu", help="require this Linux CPU number")
    parser.add_argument("--mode", choices=("verify", "benchmark"), help="require this run mode")
    parser.add_argument("--self-test", action="store_true", help="check in-memory fixtures")
    args = parser.parse_args()
    if args.self_test:
        if args.archives or any(v is not None for v in (args.commit, args.manifest, args.cpu, args.mode)):
            parser.error("--self-test must be used alone")
        self_test()
        return
    if not args.archives:
        parser.error("provide a result archive or use --self-test")
    if args.commit is not None and not re.fullmatch(r"[0-9a-fA-F]{40}", args.commit):
        parser.error("--commit requires 40 hexadecimal digits")
    try:
        digest = package = None
        if args.manifest is not None:
            with open(args.manifest, "rb") as source:
                digest, package = kit_manifest(source)
        runs = []
        for path in args.archives:
            with open(path, "rb") as source:
                run = verify(source, args.commit, digest, package)
            require(args.cpu is None or run.metadata["CPU"] == args.cpu, "requested CPU mismatch")
            require(args.mode is None or run.metadata["MODE"] == args.mode, "requested mode mismatch")
            runs.append(run)
        combined = combine(runs)
    except (OSError, EOFError, ValueError, tarfile.TarError, zlib.error, csv.Error) as exc:
        parser.exit(1, f"Invalid X100 result: {exc}\n")
    report(args.archives, runs, combined, digest is not None)


if __name__ == "__main__":
    main()
