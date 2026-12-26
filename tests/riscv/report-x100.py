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


BASE = {"build-info.txt", "report.txt", "check.log", "compare.log"}
LIMIT = 2 * 1024 * 1024
SCHEDULES = ("plain", "tiled", "unrolled")
ISAS = ("scalar", "rvv")
ROUNDS, CALLS = 24, 16
HEADER = ("kind,schedule,isa,round,position,calls,elapsed_ns,ns_per_call,"
          "median_ns,mad_ns,cpu,vlen_bits")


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


def statistics(text, cpu):
    rows = csv.reader(io.StringIO(text), strict=True)
    require(next(rows, []) == HEADER.split(","), "invalid samples.csv header")
    samples = {(s, isa): [] for s in SCHEDULES for isa in ISAS}
    for r, p, schedule, isa in order():
        row = next(rows, [])
        label = f"invalid sample at round {r}, position {p}"
        require(len(row) == 12 and
                row[:6] == ["sample", schedule, isa, str(r), str(p), str(CALLS)] and
                row[8:] == ["", "", cpu, "256"], label)
        require(re.fullmatch(r"[1-9][0-9]{0,18}", row[6]) and int(row[6]) < 2**63, label)
        ns = int(row[6]) / CALLS
        require(row[7] == f"{ns:.6f}", label)
        samples[schedule, isa].append(ns)

    result = {}
    for (schedule, isa), times in samples.items():
        center = median(times)
        mad = median(abs(t - center) for t in times)
        expected = ["summary", schedule, isa] + [""] * 5 + [
            f"{center:.6f}", f"{mad:.6f}", cpu, "256"]
        require(next(rows, []) == expected, f"invalid summary for {schedule}/{isa}")
        result[schedule, isa] = center, mad
    require(next(rows, None) is None, "extra samples.csv rows")

    # Pair the two batches from the same round before computing a median.
    return [(s, *result[s, "scalar"], *result[s, "rvv"],
             median(a / b for a, b in zip(samples[s, "scalar"], samples[s, "rvv"])))
            for s in SCHEDULES]


def verify(source, expected_commit=None):
    files = read_archive(source)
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
    require(info.get("MODEL") == "spacemit,x100", "unexpected CPU model")
    require(re.fullmatch(r"[0-9]+", cpu), "invalid CPU number")
    require(kernel.strip() and kernel.isprintable(), "invalid kernel release")
    require(mode in ("verify", "benchmark"), "unknown mode")
    require(("samples.csv" in files) == (mode == "benchmark"), "mode and samples.csv disagree")
    for name, success in (("check.log", "PASS: 3 RVV kernels"),
                          ("compare.log", "PASS: 6 GEMM variants")):
        status = [line for line in files[name].splitlines()
                  if line.startswith(("VLEN=", "PASS:", "FAIL", "SKIP"))]
        require(sorted(status) == sorted(["VLEN=256", success]), f"invalid {name}")
    results = statistics(files["samples.csv"], cpu) if mode == "benchmark" else []
    return commit, cpu, kernel, mode, results


def report(record):
    commit, cpu, kernel, mode, results = record
    print(f"Verified {mode} archive for Tiramisu {commit}")
    print(f"SpacemiT X100  CPU {cpu}  Linux {kernel}  VLEN=256")
    if results:
        print("Per-call times in ns, median and MAD. Speedup is the median paired scalar/RVV ratio.")
        print("Schedule       Scalar         MAD         RVV         MAD     Speedup")
        for name, scalar, smad, rvv, rmad, ratio in results:
            print(f"{name:10} {scalar:10.3f} {smad:11.3f} {rvv:11.3f} {rmad:11.3f} {ratio:10.3f}x")


def self_test():
    commit = "a" * 40
    files = {
        "build-info.txt": f"Tiramisu {commit}\nHalide test fixture\n",
        "report.txt": "MODEL=spacemit,x100\nCPU=5\nKERNEL=test\nMODE=verify\n",
        "check.log": "VLEN=256\nPASS: 3 RVV kernels\n",
        "compare.log": "VLEN=256\nPASS: 6 GEMM variants\n",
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

    def reject(key, value, expected=commit):
        try:
            verify(pack(**{key: value}), expected)
        except ValueError:
            return
        raise AssertionError(f"accepted invalid fixture for {key}")

    require(verify(pack(), commit.upper())[-1] == [], "verify fixture failed")
    reject("SHA256SUMS", "")
    reject("../report.txt", "")
    reject("build-info.txt", files["build-info.txt"], "b" * 40)
    reject("check.log", files["check.log"].replace("256", "128"))
    reject("samples.csv", "")
    files["report.txt"] = files["report.txt"].replace("verify", "benchmark")
    reject("compare.log", files["compare.log"])

    # Synthetic ratios have median 2, whereas the ratio of medians is 2.5.
    lines = [HEADER]
    for r, p, s, isa in order():
        ns = ((2, 10, 20) if isa == "scalar" else (1, 8, 4))[r % 3]
        lines.append(f"sample,{s},{isa},{r},{p},16,{16 * ns},{ns:.6f},,,5,256")
    for s in SCHEDULES:
        lines.append(f"summary,{s},scalar,,,,,,10.000000,8.000000,5,256")
        lines.append(f"summary,{s},rvv,,,,,,4.000000,3.000000,5,256")
    samples = "\n".join(lines) + "\n"
    files["samples.csv"] = samples
    require(verify(pack())[-1] == [(s, 10, 8, 4, 3, 2) for s in SCHEDULES],
            "benchmark fixture failed")
    reject("samples.csv", samples.replace(",5,256", ",4,256", 1))
    reject("samples.csv", samples.replace(",16,", ",15,", 1))
    reject("samples.csv", samples.replace(lines[1], lines[2], 1))
    reject("samples.csv", samples.replace("8.000000,5,256", "9.000000,5,256", 1))
    reject("samples.csv", samples.replace("10.000000,,,", "11.000000,,,", 1))
    print("PASS: X100 archive self-test (synthetic data only)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", help="X100 result .tar.gz")
    parser.add_argument("--commit", help="require this full Tiramisu commit ID")
    parser.add_argument("--self-test", action="store_true", help="check in-memory fixtures")
    args = parser.parse_args()
    if args.self_test:
        if args.archive or args.commit is not None:
            parser.error("--self-test must be used alone")
        self_test()
        return
    if not args.archive:
        parser.error("provide a result archive or use --self-test")
    if args.commit is not None and not re.fullmatch(r"[0-9a-fA-F]{40}", args.commit):
        parser.error("--commit requires 40 hexadecimal digits")
    try:
        with open(args.archive, "rb") as source:
            record = verify(source, args.commit)
    except (OSError, EOFError, ValueError, tarfile.TarError, zlib.error, csv.Error) as exc:
        parser.exit(1, f"Invalid X100 result: {exc}\n")
    report(record)


if __name__ == "__main__":
    main()
