#!/usr/bin/env python3
"""Check, run or inspect the portable K3 X100 kit. Python 3.9+, standard library."""

import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re
import secrets
import subprocess
import sys
import tarfile
import tempfile

HERE = Path(__file__).resolve().parent
ARCHIVE = "x100-rvv1p0-vlen256.tar.gz"
FILES = ("K3-COMMIT.txt", "X100-SHA256SUMS", "k3.sh", "k3.py", "report-x100.py",
         "HANDOFF.zh-CN.md", ARCHIVE)
LIMIT = 2 * 1024 * 1024


def check_kit(expected_commit, expected_digest):
    files = {}
    for name in (*FILES, "K3-SHA256SUMS"):
        path = HERE / name
        if path.is_symlink() or not path.is_file():
            raise ValueError("Missing regular kit file: " + name)
        files[name] = path.read_bytes()
    digest = sha256(files["K3-SHA256SUMS"]).hexdigest()
    if expected_digest is not None and digest != expected_digest.lower():
        raise ValueError("The kit does not match the supplied SHA-256")
    actual = "".join(f"{sha256(files[name]).hexdigest()}  {name}\n" for name in FILES)
    if actual.encode() != files["K3-SHA256SUMS"]:
        raise ValueError("Kit checksum mismatch. Restore the original files.")
    commit = files["K3-COMMIT.txt"].decode("ascii").strip()
    if not re.fullmatch("[0-9a-f]{40}", commit) or (expected_commit is not None and commit != expected_commit.lower()):
        raise ValueError("Unexpected Tiramisu commit")
    # Verify the contents as well as the outer archive. Never extract to disk.
    with tarfile.open(fileobj=BytesIO(files[ARCHIVE]), mode="r:gz") as archive:
        seen = {}
        for item in archive:
            if (not item.isfile() or not re.fullmatch(r"[\w-][\w.-]*", item.name, re.ASCII)
                    or item.name in seen or item.size > 16 * 1024 * 1024):
                raise ValueError("Unexpected archive member")
            with archive.extractfile(item) as stream:
                data = stream.read()
            if item.name in ("report-x100.py", "HANDOFF.zh-CN.md") and files[item.name] != data:
                raise ValueError("Host and board copies differ: " + item.name)
            seen[item.name] = sha256(data).hexdigest()
            if item.name == "build-info.txt" and data.split(b"\n", 1)[0] != f"Tiramisu {commit}".encode():
                raise ValueError("Archive and kit commits differ")
        needed = {"build-info.txt", "run-x100.sh", "check_rvv", "check_rvv_types",
                  "x100_compare", "x100_example", "check_stencil", "check_edges", "report-x100.py", "HANDOFF.zh-CN.md"}
        if not needed <= seen.keys():
            raise ValueError("Missing board executables or build information")
        manifest = files["X100-SHA256SUMS"]
        if (seen.pop("SHA256SUMS", None) != sha256(manifest).hexdigest()
                or sorted(manifest.decode("ascii").splitlines()) !=
                sorted(f"{value}  {key}" for key, value in seen.items())):
            raise ValueError("Board file checksum mismatch")
    print(f"Verified kit for Tiramisu {commit}\nK3-SHA256SUMS SHA-256: {digest}", flush=True)
    return files, commit


def report(paths, commit, cpu=None, mode=None):
    options = []
    if cpu is not None:
        options.extend(["--cpu", cpu])
    if mode is not None:
        options.extend(["--mode", mode])
    subprocess.run([sys.executable, "-I", str(HERE / "report-x100.py"),
                    "--commit", commit, "--manifest", str(HERE / "X100-SHA256SUMS"),
                    *options, *map(str, paths)], check=True)


def run_remote(args, files, commit):
    # Only accept a concrete, preconfigured OpenSSH alias. Use no shell locally.
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", args.ssh):
        raise ValueError("Use a preconfigured SSH host alias, without a user, port or options")
    if args.cpu is not None and not re.fullmatch(r"0|[1-9][0-9]{0,5}", args.cpu):
        raise ValueError("Use a nonnegative decimal Linux CPU number")
    ssh = ["ssh", "-T", "-oBatchMode=yes", "-oStrictHostKeyChecking=yes",
           "-oClearAllForwardings=yes", "-oForwardAgent=no", "-oControlMaster=no",
           "-oControlPath=none", "-oConnectTimeout=10", args.ssh]
    # Transfer only known kit members, without local usernames, paths or ownership.
    payload = BytesIO()
    with tarfile.open(fileobj=payload, mode="w") as archive:
        for name, data in files.items():
            item = tarfile.TarInfo(name)
            item.size = len(data)
            archive.addfile(item, BytesIO(data))
    folder = "k3-x100-" + secrets.token_hex(8)
    options = " --probe" if args.probe else " --benchmark" if args.benchmark else ""
    if args.cpu is not None:
        options += " " + args.cpu
    if not args.probe:
        # Fail before uploading if this host cannot save the results.
        with tempfile.TemporaryFile(dir=Path.cwd()):
            pass
    print(f"Remote working directory: ~/{folder}", flush=True)
    paths = []
    for index in range(args.repeat or 1):
        command = f"umask 077 && cd {folder}"
        if index == 0:
            command = f"umask 077 && mkdir {folder} && cd {folder} && tar -xf -"
        command += f" && bash k3.sh{options}"
        data = payload.getvalue() if index == 0 else b""
        run = subprocess.run([*ssh, command], input=data, stdout=subprocess.PIPE, timeout=300)
        output = run.stdout.decode("utf-8", errors="replace")
        print(output, end="", flush=True)
        run.check_returncode()
        if args.probe:
            return
        paths.append(fetch(ssh, folder, output, index))
        if len(paths) < (args.repeat or 1):
            report([paths[-1]], commit, args.cpu, "benchmark")
    report(paths, commit, args.cpu, "benchmark" if args.benchmark else "verify")


def fetch(ssh, folder, output, index):
    matches = re.findall(r"^K3_RESULT=\./(k3-run-[A-Za-z0-9]{8}/x100-results-[A-Za-z0-9]{8}\.tar\.gz)$",
                         output, re.MULTILINE)
    hashes = re.findall(r"^K3_RESULT_SHA256=([0-9a-f]{64})$", output, re.MULTILINE)
    if len(matches) != 1 or len(hashes) != 1:
        raise ValueError("Missing or ambiguous result path or digest. Keep the board logs.")
    # Retrieve only the bounded result file in the newly created directory.
    result = subprocess.run([*ssh, f"head -c {LIMIT + 1} {folder}/{matches[0]}"], stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, timeout=60, check=True).stdout
    if len(result) > LIMIT or sha256(result).hexdigest() != hashes[0]:
        raise ValueError("Result transfer mismatch. Check the board logs and SSH startup output.")
    local = Path(f"{folder}-{index + 1:02d}-results.tar.gz").resolve()
    with local.open("xb") as f:
        f.write(result)
    print(f"Saved {local}", flush=True)
    return local


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check", action="store_true", help="validate files locally without SSH")
    action.add_argument("--report", nargs="+", type=Path, help="validate one or more result archives")
    action.add_argument("--ssh", metavar="ALIAS", help="run on this trusted K3 OpenSSH host")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--probe", action="store_true", help="list eligible CPUs only")
    mode.add_argument("--benchmark", action="store_true", help="opt into physical board timings")
    parser.add_argument("--cpu", help="select this Linux CPU number")
    parser.add_argument("--repeat", type=int, help="run independent benchmark sessions on the selected CPU")
    parser.add_argument("--commit", help="require this 40-digit Git commit")
    parser.add_argument("--digest", help="require this SHA-256 of K3-SHA256SUMS")
    args = parser.parse_args()
    if args.benchmark and args.cpu is None:
        parser.error("--benchmark needs an explicit --cpu from --probe")
    if args.repeat is not None and (args.repeat < 1 or not args.benchmark or args.cpu is None):
        parser.error("--repeat needs a positive count, --benchmark and --cpu")
    if args.ssh is None and (args.probe or args.benchmark or args.cpu is not None):
        parser.error("--probe, --benchmark and --cpu require --ssh")
    try:
        files, commit = check_kit(args.commit, args.digest)
        if args.report:
            report([p.resolve() for p in args.report], commit)
        elif args.ssh is not None:
            run_remote(args, files, commit)
    except subprocess.CalledProcessError as exc:
        parser.exit(exc.returncode if 0 < exc.returncode < 256 else 1,
                    f"Command failed with exit {exc.returncode}. See diagnostics above.\n")
    except (OSError, ValueError, EOFError, tarfile.TarError, subprocess.TimeoutExpired) as exc:
        parser.exit(1, f"K3 check failed: {exc}\n")


if __name__ == "__main__":
    main()
