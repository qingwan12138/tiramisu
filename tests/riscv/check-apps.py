#!/usr/bin/env python3
"""Check an application tar.xz against a trusted CI digest and source revision."""
import argparse
from hashlib import sha256
from pathlib import Path
import re
import sys
import tarfile

REQUIRED = {
    "matrix": {"matrix", "run.sh", "SHA256SUMS", "build-info.txt", "cases.csv"},
    "planner": {"check_planner"},
    "parallel": {"parallel_gemm", "parallel_audit", "driver-inputs.txt", "report-parallel.py",
                 "verify-log.py", "build-info.txt"},
    "dispatch": {"check_dynamic"},
    "selection": {"select_compare", "plans.csv", "shapes.csv", "report-select.py"},
    "legacy": {"run.sh", "expected.txt"},
}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(stream):
    h = sha256()
    for chunk in iter(lambda: stream.read(2**20), b""):
        h.update(chunk)
    return h.hexdigest()


def normalize(name):
    path = name[2:] if name.startswith("./") else name
    require(all(part not in ("", ".", "..") for part in path.split("/")) and
            re.fullmatch(r"[a-zA-Z0-9_./+-]+", path), f"invalid path {name!r}")
    return path


def manifest(raw):
    records = {}
    for line in raw.decode("ascii").splitlines():
        expected, name = line.split("  ", 1)
        name = normalize(name)
        require(name not in records and re.fullmatch("[0-9a-f]{64}", expected),
                f"invalid manifest entry {name}")
        records[name] = expected
    return records


def inventory(path):
    hashes, files = {}, {}
    keep = {"SHA256SUMS", "build-info.txt", "legacy/expected.txt", "matrix/SHA256SUMS",
            "parallel/build-info.txt", "matrix/build-info.txt"}
    # Stream once, so checking a kit does not require several hundred MB of disk.
    with tarfile.open(path, "r|xz") as archive:
        for entry in archive:
            if entry.isdir() and entry.name in (".", "./"):
                continue
            name = normalize(entry.name.rstrip("/") if entry.isdir() else entry.name)
            if entry.isdir():
                continue
            require(entry.isfile() and name not in hashes, f"duplicate or special file {name}")
            with archive.extractfile(entry) as f:
                if name in keep:
                    require(entry.size <= 8*2**20, "metadata too large")
                    files[name] = f.read()
                    hashes[name] = sha256(files[name]).hexdigest()
                else:
                    hashes[name] = digest(f)
    require(hashes.pop("SHA256SUMS", None) and hashes == manifest(files["SHA256SUMS"]),
            "incomplete or mismatched content")
    return hashes, files


def check(path, commit, checksum, modules, evidence=False):
    require(re.fullmatch("[0-9a-f]{40}", commit) and re.fullmatch("[0-9a-f]{64}", checksum),
            "use a full commit and SHA-256")
    with path.open("rb") as f:
        require(digest(f) == checksum, "wrong archive digest")
    hashes, files = inventory(path)
    header = files["build-info.txt"].decode("utf8").splitlines()
    require(header[0] == "Tiramisu " + commit, "wrong revision")
    require(len(modules) == len(set(modules)) and set(modules) <= REQUIRED.keys(), "unknown modules")
    matches = [line.split()[1:] for line in header if line.startswith("Modules ")]
    require(len(matches) == 1 and sorted(matches[0]) == sorted(modules), "wrong module list")
    if evidence:
        require(all(m + ".log" in hashes for m in modules), "missing module log")
    else:
        for mod in modules:
            for name in REQUIRED[mod]:
                require(f"{mod}/{name}" in hashes, f"missing {mod}/{name}")
            key = f"{mod}/build-info.txt"
            if key in files:
                require(files[key].decode().splitlines()[0] == header[0], "mixed kit")
        if "legacy" in modules:
            cases = [line.split()[0] for line in files["legacy/expected.txt"].decode().splitlines()]
            require(len(set(cases)) == len(cases) == 149 and
                    all("legacy/test_" + key in hashes for key in cases), "legacy inventory")
        if "matrix" in modules:
            expected = manifest(files["matrix/SHA256SUMS"])
            require(all(hashes.get("matrix/" + k) == v for k, v in expected.items()), "matrix kit")
        if "parallel" in modules:
            for name in ("parallel_gemm", "parallel_audit", "driver-inputs.txt"):
                require(hashes["parallel/" + name] + "  " + name in
                        files["parallel/build-info.txt"].decode().splitlines(), "wrong parallel identity")
    print(f"PASS: {path.name}, {commit}, {len(hashes)} files, {checksum}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--digest", required=True)
    parser.add_argument("--modules", nargs="+", default=sorted(REQUIRED))
    parser.add_argument("--evidence", action="store_true")
    args = parser.parse_args()
    try:
        check(args.archive, args.commit, args.digest, args.modules, args.evidence)
    except (OSError, ValueError, KeyError, IndexError, tarfile.TarError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
