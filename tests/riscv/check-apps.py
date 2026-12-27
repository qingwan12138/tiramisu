#!/usr/bin/env python3
"""Check an application tar.xz against a trusted CI digest and source revision."""
import argparse
import csv
from hashlib import sha256
from lzma import LZMAError
from pathlib import Path
import re
import runpy
import struct
import tarfile

REQUIRED = {
    "matrix": {"matrix", "run.sh", "SHA256SUMS", "build-info.txt", "cases.csv"},
    "planner": {"check_planner"},
    "parallel": {"parallel_gemm", "parallel_audit", "driver-inputs.txt", "report-parallel.py",
                 "verify-log.py", "build-info.txt"},
    "dispatch": {"check_dynamic", "bench_dynamic", "driver-inputs.txt", "profiles.csv", "report-dynamic.py"},
    "selection": {"select_compare", "plans.csv", "shapes.csv", "report-select.py"},
    "legacy": {"run.sh", "expected.txt"},
}
EVIDENCE = {
    "matrix": ("cases.csv", "summary.csv", "results.csv", "objects.csv"),
    "planner": ("verified/checked_reduction.o", "verified/checked_reduction.elf"),
    "parallel": ("0.log", "128.log", "256.log", "512.log", "driver.o", "parallel_audit.o"),
    "dispatch": ("0.log", "128.log", "256.log", "512.log", "cost-256.csv", "cost-512.csv", "driver.o"),
    "selection": ("plans.csv", "code.csv", "256.log", "512.log"),
    "legacy": ("cpu-v1.csv", "results.csv"),
}
EXECUTABLES = {"matrix/matrix", "planner/check_planner", "dispatch/check_dynamic", "dispatch/bench_dynamic",
               "parallel/parallel_gemm", "parallel/parallel_audit", "selection/select_compare"}
# Frozen inputs. The legacy digest covers all IDs and both expected counts
# written by coverage/legacy/run.py, including additional output checks.
LEGACY_EXPECTED = "fc88ad25569c5f5f4f7f789f0b87264e89b5e65d5b902f0812269516b510d145"
MATRIX_CASES = "10ff5eff8c2cc1ecdf2ffe0c97b757b361ba732ca996f86f23a6cc99a6fd19d3"
SELECT_SHAPES = "6911deb6fc3833155801b6a7dc3aa77e413a6018bbd69144a698dff84ad92a68"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(stream, prefix=b""):
    h = sha256(prefix)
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


def check_elf(name, head, size, mode):
    # Check the published copy as well as the individual build outputs.
    require(mode & 0o100 and len(head) == 64 and head[:7] == b"\x7fELF\x02\x01\x01",
            f"expected executable little-endian ELF64 in {name}")
    kind, machine, version, entry, offset = struct.unpack_from("<HHIQQ", head, 16)
    flags, header, phsize, count = struct.unpack_from("<IHHH", head, 48)
    require((kind, machine, version) == (2, 243, 1) and flags & 0xe == 4 and entry and
            header == 64 and phsize == 56 and count and offset >= header and
            offset + count * phsize <= size, f"expected RV64 LP64D executable in {name}")


def inventory(path, evidence=False):
    hashes, files, members = {}, {}, set()
    keep = {"SHA256SUMS", "build-info.txt", "legacy/expected.txt", "matrix/SHA256SUMS",
            "parallel/build-info.txt", "parallel/driver-inputs.txt", "matrix/build-info.txt"}
    if evidence:
        keep.update(mod + ".log" for mod in REQUIRED)
    else:
        keep.update(("parallel/parallel_gemm", "selection/select_compare",
                     "dispatch/bench_dynamic", "dispatch/driver-inputs.txt", "dispatch/profiles.csv"))
    # Use LZMAFile's bounded reads and visit the members in archive order.
    # No extraction directory or in-memory copy of the legacy suite is needed.
    with tarfile.open(path, "r:xz") as archive:
        for entry in archive:
            if entry.isdir() and entry.name in (".", "./"):
                continue
            name = normalize(entry.name.rstrip("/") if entry.isdir() else entry.name)
            require(name not in members, f"duplicate member {name}")
            members.add(name)
            if entry.isdir():
                continue
            require(entry.isfile(), f"special file {name}")
            if not evidence:
                require(entry.size > 0, f"empty file {name}")
            with archive.extractfile(entry) as f:
                prefix = b""
                if not evidence and (name in EXECUTABLES or name.startswith("legacy/test_")):
                    prefix = f.read(64)
                    check_elf(name, prefix, entry.size, entry.mode)
                if name in keep:
                    require(entry.size <= 16*2**20, f"oversized metadata or driver {name}")
                    files[name] = prefix + f.read()
                    hashes[name] = sha256(files[name]).hexdigest()
                else:
                    hashes[name] = digest(f, prefix)
    require(not any("/".join(path.split("/")[:i]) in hashes
                    for path in members for i in range(1, path.count("/") + 1)), "file used as directory")
    require(hashes.pop("SHA256SUMS", None) and hashes == manifest(files["SHA256SUMS"]),
            "incomplete or mismatched content")
    return hashes, files


def check_evidence(modules, hashes, files):
    require({k for k in hashes if "/" not in k and k.endswith(".log")} ==
            {mod + ".log" for mod in modules}, "missing or unexpected module logs")
    for mod in modules:
        log = files[mod + ".log"].splitlines()
        end = f"Application {mod} exit 0".encode("ascii")
        require(log and log[-1] == end and [r for r in log if r.startswith(b"Application ")] == [end],
                f"diagnostic evidence only: missing, duplicate or failed {mod} result")
        for name in EVIDENCE[mod]:
            key = mod + "/" + name
            require(key in hashes and hashes[key] != sha256(b"").hexdigest(), f"missing or empty {key}")


def embedded(files, path, *ids):
    # These applications print compiled-in build IDs with their results.
    for value in ids:
        require(value.encode("ascii") + b"\0" in files[path], f"mismatched embedded identity in {path}")


def check_parallel(commit, hashes, files):
    build = files["parallel/build-info.txt"].decode().splitlines()
    inputs = files["parallel/driver-inputs.txt"].decode().splitlines()
    require(len(inputs) > 2 and inputs[0] == "Tiramisu " + commit and
            re.fullmatch(r"X100-SHA256SUMS [0-9a-f]{64}", inputs[1]) and
            [line for line in build if line.startswith("X100-SHA256SUMS ")] == [inputs[1]],
            "wrong parallel driver revision or kit")
    expected = {"driver.o", "inner/gemm_plain_scalar.o", "inner/gemm_wide_plain_scalar.o",
                "inner/gemm_wide_plain_rvv.o"}

    def records(lines):
        return manifest("\n".join(line for line in lines if re.match(r"^[a-f0-9]{64}  ", line)).encode())

    objects = records(inputs)
    info = records(build)
    require(objects.keys() == expected and all(info.get(k) == v for k, v in objects.items()),
            "wrong parallel driver objects")
    for name in ("parallel_gemm", "parallel_audit", "driver-inputs.txt"):
        require(info.get(name) == hashes["parallel/" + name], "wrong parallel identity")
    embedded(files, "parallel/parallel_gemm", commit, inputs[1].split()[1], hashes["parallel/driver-inputs.txt"])


def dynamic_profiles(data):
    # Use only the reporter from this trusted checkout. The input archive
    # provides data, never the validation program.
    reporter = Path(__file__).resolve().parent / "dispatch" / "report-dynamic.py"
    return runpy.run_path(str(reporter))["check_profiles"](data.decode("ascii"))


def check_metadata(commit, modules, evidence, hashes, files):
    header = files["build-info.txt"].decode("utf8").splitlines()
    require(header[0] == "Tiramisu " + commit, "wrong revision")
    require(modules and len(modules) == len(set(modules)) and set(modules) <= REQUIRED.keys(),
            "unknown or duplicate modules")
    matches = [line.split()[1:] for line in header if line.startswith("Modules ")]
    require(len(matches) == 1 and sorted(matches[0]) == sorted(modules), "wrong module list")
    require(all(k.split("/")[0] in modules for k in hashes if "/" in k), "unexpected module")
    if evidence:
        check_evidence(modules, hashes, files)
    else:
        for mod in modules:
            for name in REQUIRED[mod]:
                require(f"{mod}/{name}" in hashes, f"missing {mod}/{name}")
            key = f"{mod}/build-info.txt"
            if key in files:
                require(files[key].decode().splitlines()[0] == header[0], "mixed kit")
        if "legacy" in modules:
            require(hashes["legacy/expected.txt"] == LEGACY_EXPECTED, "changed legacy expectations")
            cases = [line.split()[0] for line in files["legacy/expected.txt"].decode().splitlines()]
            require({"legacy/test_" + key for key in cases} ==
                    {k for k in hashes if k.startswith("legacy/test_")}, "legacy inventory")
        if "matrix" in modules:
            expected = manifest(files["matrix/SHA256SUMS"])
            require(expected == {k: hashes["matrix/" + k] for k in REQUIRED["matrix"] - {"SHA256SUMS"}}
                    and expected["cases.csv"] == MATRIX_CASES and
                    files["matrix/build-info.txt"].decode().splitlines()[1] == "matrix-v1 " + MATRIX_CASES,
                    "wrong or incomplete matrix kit")
        if "parallel" in modules:
            check_parallel(commit, hashes, files)
        if "dispatch" in modules:
            inputs = files["dispatch/driver-inputs.txt"].decode().splitlines()
            require(inputs[0] == "Tiramisu " + commit, "wrong dynamic driver revision")
            objects = manifest("\n".join(s for s in inputs if re.match("^[0-9a-f]{64}  ", s)).encode())
            expected = {"driver.o", "gemm_plain_scalar.o", "profiles.csv"}
            expected.update(f"dynamic_{op}_{variant}.o" for op in ("product","scaled","distance")
                            for variant in ("scalar","r4g2","r4g4","r6g2"))
            require(objects.keys() == expected, "incomplete dynamic kernels")
            require(objects["profiles.csv"] == hashes["dispatch/profiles.csv"], "wrong dynamic profiles")
            dynamic_profiles(files["dispatch/profiles.csv"])
            embedded(files, "dispatch/bench_dynamic", commit, hashes["dispatch/driver-inputs.txt"])
        if "selection" in modules:
            require(hashes["selection/shapes.csv"] == SELECT_SHAPES, "changed selection shapes")
            embedded(files, "selection/select_compare", commit, hashes["selection/plans.csv"])


def check(path, commit, checksum, modules, evidence=False):
    require(re.fullmatch("[0-9a-f]{40}", commit) and re.fullmatch("[0-9a-f]{64}", checksum),
            "use a full commit and SHA-256")
    with path.open("rb") as f:
        require(digest(f) == checksum, "wrong archive digest")
    hashes, files = inventory(path, evidence)
    check_metadata(commit, modules, evidence, hashes, files)
    print(f"PASS: {path.name}, {commit}, {len(hashes)} files, {checksum}")


def self_test():
    from unittest import TestCase
    test = TestCase()
    sha = "a" * 40
    header = ("Tiramisu " + sha + "\nModules planner\n").encode()
    success = b"Application planner exit 0\n"
    evidence = {"build-info.txt": header, "planner.log": success}
    evidence.update({"planner/" + k: "e" * 64 for k in EVIDENCE["planner"]})
    check_metadata(sha, ["planner"], True, evidence, evidence)
    test.assertRaises(ValueError, check_metadata, sha, ["planner"], True, {"planner.log": "c"*64},
                      evidence)
    for bad in (b"", success * 2, success + b"FAIL", b"Application planner exit 1\n",
                b"Application matrix exit 0\n"):
        test.assertRaises(ValueError, check_metadata, sha, ["planner"], True, evidence,
                          {**evidence, "planner.log": bad})
    test.assertRaises(ValueError, check_metadata, "b" * 40, ["planner"], True, evidence, evidence)
    test.assertRaises(ValueError, check_metadata, sha, ["planner", "planner"], True, evidence, evidence)
    for bad in ("../a", "./../a", "dir//a", "/tmp/file", "dir/./a"):
        test.assertRaises(ValueError, normalize, bad)
    test.assertRaises(ValueError, manifest, (b"c" * 64 + b"  ./file\n") * 2)
    test.assertRaises(ValueError, dynamic_profiles,
                      b"op,shape,m,n,k,variant,path\n" + b"product,full,48,96,64,scalar,scalar\n" * 90)

    head = bytearray(64)
    head[:7] = b"\x7fELF\x02\x01\x01"
    struct.pack_into("<HHIQQ", head, 16, 2, 243, 1, 65536, 64)
    struct.pack_into("<IHHH", head, 48, 5, 64, 56, 1)
    check_elf("test", head, 120, 0o700)
    for i in (4, 5, 16, 18, 48, 56):
        bad = head.copy()
        bad[i] = 0
        test.assertRaises(ValueError, check_elf, "test", bad, 120, 0o700)
    test.assertRaises(ValueError, check_elf, "test", head, 119, 0o700)
    test.assertRaises(ValueError, check_elf, "test", head, 120, 0o600)
    driver = {"test": (sha + "\0" + "b"*64 + "\0").encode()}
    embedded(driver, "test", sha, "b"*64)
    test.assertRaises(ValueError, embedded, driver, "test", sha, "c"*64)
    matrix = {"build-info.txt": header.replace(b"planner", b"matrix"),
              "matrix/build-info.txt": ("Tiramisu " + sha + "\nmatrix-v1 " + MATRIX_CASES).encode()}
    hashes = {"matrix/" + key: "d" * 64 for key in REQUIRED["matrix"]}
    hashes["matrix/cases.csv"] = MATRIX_CASES
    rows = [f"{hashes['matrix/' + key]}  {key}\n" for key in sorted(REQUIRED["matrix"] - {"SHA256SUMS"})]
    matrix["matrix/SHA256SUMS"] = "".join(rows).encode()
    check_metadata(sha, ["matrix"], False, hashes, matrix)
    for bad in (b"", "".join(rows[1:]).encode()):
        matrix["matrix/SHA256SUMS"] = bad
        test.assertRaises(ValueError, check_metadata, sha, ["matrix"], False, hashes, matrix)
    print("PASS: application identities, manifests, ELF headers and module status")


class Once(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        if getattr(namespace, self.dest) is not None:
            parser.error(f"repeated {option_string}")
        setattr(namespace, self.dest, values)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("archive", type=Path, nargs="?")
    parser.add_argument("--commit", action=Once)
    parser.add_argument("--digest", action=Once)
    parser.add_argument("--modules", nargs="+", action=Once)
    parser.add_argument("--evidence", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        if args.archive or args.commit is not None or args.digest is not None or args.modules or args.evidence:
            parser.error("--self-test does not accept artifacts")
        self_test()
        return
    if not args.archive or not args.commit or not args.digest:
        parser.error("supply archive, --commit and --digest")
    try:
        check(args.archive, args.commit, args.digest, args.modules or sorted(REQUIRED), args.evidence)
    except (OSError, EOFError, LZMAError, ValueError, KeyError, IndexError, csv.Error, tarfile.TarError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
