"""Run every registered CPU generator on its original host and as RV64 AOT.

Use under tests/riscv/build-kit.sh's X100 installation. The work directory must
not exist. Do not import host compiler support into a cross-linked wrapper.
"""
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inventory import HERE, TESTS, checked, clean, inputs
from oracles import RECHECK, comparisons, host_test, strengthen

ROOT = TESTS.parent
HOST = ROOT / "build/host-install"
DEP = ROOT / "build/rvv-x100/prefix"
CALL = re.compile(r"^([ \t]*)(\w+\s*\([^;]*?\.raw_buffer\(\)[^;]*\));", flags=re.M)
AOT = re.compile(r'(\b(gen_halide_obj|codegen)\s*\([^;]*?"[^";]*\.o")(\s*\)\s*;)')


def adapt(row):
    key = row["id"]
    gen, wrap, _ = inputs(key)

    def explicit(match):
        target = "Halide::Target::Linux, Halide::Target::RISCV, 64"
        if match[2] == "codegen":
            target = "Halide::Target(" + target + ")"
        return match[1] + ", " + target + match[3]

    code, n = AOT.subn(explicit, clean(gen.read_text()))
    if n != 1:
        raise ValueError(f"unexpected generator {key}: {n} target sites")
    wrapper = clean(wrap.read_text())
    # Runtime::Buffer has no compiler-side names and already is a runtime handle.
    wrapper = re.sub(r',\s*"\w+"\s*\)(?=\s*;)', ")", wrapper)
    wrapper = wrapper.replace(".get()->transposed(", ".transposed(")
    wrapper, n = CALL.subn(r"\1checked_aot(\2);", wrapper)
    if n != row["calls"] or re.search(r"checked_aot\((?:for|if|while)\b", wrapper):
        raise ValueError(f"unexpected AOT wrapper {key}")
    if key in {"183", "184"}:
        # Negative legality assertions. Original drivers leave the input unspecified.
        wrapper = wrapper.replace("checked_aot(", "output_buf0.fill(2);\n    checked_aot(")
    return code, strengthen(row, wrapper)


def check_output(row, target, output):
    if " failed." in output or "Error:" in output:
        raise ValueError("diagnostic in wrapper output")
    if target != "host" and output.count("AOT call succeeded") != row["calls"]:
        raise ValueError("missing AOT call")
    expected = row["comparisons"] if target == "host" else comparisons(row)
    if output.count(" succeeded.") != expected:
        raise ValueError("missing comparison")


def expected_bytes(rows):
    records = io.StringIO()
    for row in rows:
        print(row["id"], row["calls"], comparisons(row), file=records)
    return records.getvalue().encode("ascii")


def check_elf(text):
    required = [r"Class:\s+ELF64", r"Machine:\s+RISC-V", "double-float ABI",
                r"Tag_RISCV_arch:.*rv64i"]
    if not all(re.search(pattern, text) for pattern in required) or re.search(
            r"Tag_RISCV_arch:.*_(v\d|zve|zvl)", text):
        raise ValueError("not a scalar LP64D image")


def invoke(cwd, log, argv, timeout=180, expected=0):
    with log.open("w", encoding="utf8") as f:
        f.write("$ " + " ".join(map(str, argv)) + "\n")
        f.flush()
        status = subprocess.run(argv, cwd=cwd, stdout=f, stderr=subprocess.STDOUT,
                                timeout=timeout).returncode
        f.write(f"\nexit={status}\n")
    if status != expected:
        raise RuntimeError(f"{log.stem}: exit {status}, expected {expected}")
    return log.read_text(errors="replace")


def build(work, rows):
    os.environ.update(HL_NUM_THREADS="1", LC_ALL="C",
                      LD_LIBRARY_PATH=f"{HOST}/lib:{DEP}/lib")
    work.mkdir(parents=True)
    board = work / "board"
    board.mkdir()
    shutil.copy2(HERE / "cpu-v1.csv", work)
    hcc = ["g++", "-std=c++17", "-O0", f"-I{HOST}/include", f"-I{DEP}/include",
           f"-I{TESTS}", "-pthread"]
    libs = [f"-L{HOST}/lib", f"-L{DEP}/lib", f"-Wl,-rpath-link,{DEP}/lib",
            "-ltiramisu", "-lHalide", "-lisl", "-ldl", "-lm"]
    rcc = ["riscv64-linux-gnu-g++", "-std=c++17", "-O2", "-march=rv64gc", "-mabi=lp64d",
           "-I" + str(HERE), f"-I{TESTS}", f"-I{DEP}/include", "-static", "-pthread"]
    # Precompile only the large common header. Keep generator assertions enabled.
    for kind, cc, body in [("host", hcc, "#include <Halide.h>"),
                            ("target", rcc, "#include <tiramisu/utils.h>")]:
        path = work / (kind + ".h")
        path.write_text(body + "\n")
        invoke(work, work / (kind + "-pch.log"), cc + ["-x", "c++-header", path])
        cc += ["-include", path, "-Werror=invalid-pch"]

    def one(row):
        key = row["id"]
        place = work / target / key
        tmp = place / "build"
        tmp.mkdir(parents=True)
        gen, driver, _ = inputs(key)
        output = tmp / f"generated_fct_test_{key}.o"
        exe = place / "test"
        phase = "adapt"
        try:
            if target == "rv64":
                gen, driver = place / gen.name, place / driver.name
                code, wrapper = adapt(row)
                gen.write_text(code)
                driver.write_text(wrapper)
            phase = "compile"
            invoke(place, place / "generator.log", hcc + [gen, *libs, "-o", "generate"])
            phase = "generate"
            invoke(place, place / "generate.log", ["./generate"])
            if not output.stat().st_size:
                raise ValueError("missing output")
            phase = "link"
            if target == "host":
                invoke(place, place / "link.log", hcc + [driver, output, *libs, "-o", exe])
                run = [exe]
            else:
                invoke(place, place / "link.log",
                       rcc + [driver, output, "-ldl", "-lm", "-o", exe])
                phase = "elf"
                for kind, obj in [("kernel", output), ("program", exe)]:
                    check_elf(invoke(place, place / f"{kind}.elf",
                                     ["riscv64-linux-gnu-readelf", "-hA", obj]))
                run = ["qemu-riscv64", "-cpu", "rv64,v=false", exe]
            phase = "execute"
            log = invoke(place, place / "run.log", run)
            phase = "oracle"
            check_output(row, target, log)
            if target == "host" and key in RECHECK:
                # The original host wrapper has already run. Link the same
                # object into a separate positive and missing-write test.
                phase = "host-oracle"
                stronger = place / "checked.cpp"
                source, faults = host_test(key, adapt(row)[1])
                stronger.write_text(source)
                invoke(place, place / "checked-link.log",
                       ["g++", "-std=c++17", "-O2", f"-I{HERE}", f"-I{TESTS}", f"-I{DEP}/include",
                        stronger, output, "-pthread", "-ldl", "-lm", "-o", "checked"])
                check_output(row, "checked", invoke(place, place / "checked.log", ["./checked"]))
                for name in faults:
                    phase = "missing-write-" + name
                    log = invoke(place, place / (phase + ".log"), ["./checked", name], expected=1)
                    if " expected " not in log or " got " not in log:
                        raise ValueError("missing comparison diagnostic after write injection")
            if target == "rv64":
                shutil.copy2(exe, board / ("test_" + key))
            return key, target, "PASS", hashlib.sha256(exe.read_bytes()).hexdigest()
        except (ValueError, RuntimeError, OSError, subprocess.TimeoutExpired) as e:
            print(f"FAIL {target} {key} {phase}: {e}", flush=True)
            if output.exists() and target == "rv64":
                invoke(place, place / "dump.asm", ["riscv64-linux-gnu-objdump", "-d", output])
            return key, target, phase, str(e)

    failed = False
    with (work / "results.csv").open("w", newline="") as report:
        writer = csv.writer(report, lineterminator="\n")
        writer.writerow(["id", "target", "result", "sha256_or_error"])
        for target in ("host", "rv64"):
            print(f"Starting {target}: {len(rows)} frozen CPU cases", flush=True)
            total = 0
            with ThreadPoolExecutor(max_workers=int(os.environ.get("JOBS", "2"))) as pool:
                for record in pool.map(one, rows):
                    writer.writerow(record)
                    report.flush()
                    total += int(record[2] == "PASS")
            print(f"cpu-v1 {target} {total}/{len(rows)}", flush=True)
            failed |= total != len(rows)
    (board / "expected.txt").write_bytes(expected_bytes(rows))
    shutil.copy2(HERE / "run.sh", board)
    return int(failed)


if __name__ == "__main__":
    rows = checked()
    faults = 0
    for item in rows:
        source = adapt(item)[1]
        if item["id"] in RECHECK:
            faults += len(host_test(item["id"], source)[1])
    if len(RECHECK) != 22 or faults != 30 or sum(map(comparisons, rows)) != 162:
        raise ValueError("review the CPU oracle coverage")
    print("cpu-v1 expected.txt SHA256", hashlib.sha256(expected_bytes(rows)).hexdigest())
    if sys.argv[1:] == ["--check"]:
        print(f"Validated {len(rows)} frozen test adaptations and {faults} missing-write checks")
    elif len(sys.argv) == 2 and Path(sys.argv[1]).is_absolute():
        sys.exit(build(Path(sys.argv[1]), rows))
    else:
        sys.exit("usage: run.py --check | NEW_ABSOLUTE_OUTPUT")
