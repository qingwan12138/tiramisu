"""Run every registered CPU generator on its original host and as RV64 AOT.

Use the build-kit.sh X100 installation, or --scalar for LLVM 13. The work directory must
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
CALL = re.compile(r"^([ \t]*)(\w+\s*\([^;]*?\.raw_buffer\(\)[^;]*\));", flags=re.M)
AOT = re.compile(r'(\b(gen_halide_obj|codegen)\s*\([^;]*?"[^";]*\.o")(\s*\)\s*;)')
MAIN = re.compile(r"^int\s+main\s*\(int,\s*char\s*\*\*\)\s*\{", flags=re.M)
GUARD = r"""
    const unsigned bits = tiramisu::runtime::rvv_bits();
    std::printf("cpu-v1 X100 VLEN=%u\n", bits);
    if (bits < 256) return 77;
"""


def adapt(row, x100=False):
    key = row["id"]
    gen, wrap, _ = inputs(key)

    def explicit(match):
        target = "Halide::Target::Linux, Halide::Target::RISCV, 64"
        if x100:
            target = "tiramisu::spacemit_x100_target().with_feature(Halide::Target::NoRuntime)"
            if match[2] == "gen_halide_obj":
                target += ".with_feature(Halide::Target::LargeBuffers)"
        elif match[2] == "codegen":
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
    wrapper = strengthen(row, wrapper)
    if x100:
        wrapper, n = MAIN.subn(lambda match: match[0] + GUARD, wrapper)
        if n != 1:
            raise ValueError(f"unexpected main in wrapper {key}")
        wrapper = "#include <tiramisu/riscv_runtime.h>\n#include <cstdio>\n" + wrapper
    return code, wrapper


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


def check_elf(text, x100=False):
    required = [r"Class:\s+ELF64", r"Machine:\s+RISC-V", "double-float ABI",
                r"Tag_RISCV_arch:.*rv64i"]
    if not all(re.search(pattern, text) for pattern in required):
        raise ValueError("not a RISC-V LP64D image")
    if x100:
        if not re.search(r'Tag_RISCV_arch:.*_v1p0_.*zvl256b', text):
            raise ValueError("missing RVV 1.0 or Zvl256b")
    elif re.search(r"Tag_RISCV_arch:.*_(v\d|zve|zvl)", text):
        raise ValueError("not a scalar LP64D image")


def vector_counts(text):
    # objdump -d --no-show-raw-insn. Count decoded instructions only.
    ops = re.findall(r"^\s*[0-9a-f]+:\s+([a-z.][a-z0-9_.]*)\b", text, flags=re.M)
    if not ops:
        raise ValueError("empty disassembly")
    if "<unknown>" in text or any(op in (".word", ".4byte", ".2byte", ".insn") for op in ops):
        raise ValueError("undecoded instruction")
    setup = sum(op.startswith("vset") for op in ops)
    return setup, sum(op.startswith("v") for op in ops) - setup


def kernel_ranges(definitions, symbols):
    # Include all generated parallel closures. Exclude the generic runtime,
    # the argument trampoline and the metadata query from kernel coverage.
    names = set(re.findall(r"^[0-9a-f]+ T (\w+)$", definitions, flags=re.M))
    entries = [name for name in names if name + "_argv" in names and name + "_metadata" in names]
    if len(entries) != 1:
        raise ValueError("expected a unique exported kernel")
    main = entries[0]
    names -= {main + "_argv", main + "_metadata"}
    ranges = {}
    for line in symbols.splitlines():
        fields = line.split()
        if len(fields) != 4 or fields[2] != "T" or fields[3] not in names:
            continue
        start, size = (int(field, 16) for field in fields[:2])
        if not start or not size or fields[3] in ranges:
            raise ValueError("invalid linked kernel")
        ranges[fields[3]] = (start, start + size)
    intervals = sorted(ranges.values())
    if ranges.keys() != names or any(a[1] > b[0] for a, b in zip(intervals, intervals[1:])):
        raise ValueError("incomplete or overlapping kernels")
    return ranges[main][0], intervals


def kernel_path(definitions, symbols, trace):
    entry, intervals = kernel_ranges(definitions, symbols)
    reached = {}
    for line in trace.splitlines(keepends=True):
        match = re.match(r"\s*0x([0-9a-fA-F]+):", line)
        if not match:
            continue
        pc = int(match[1], 16)
        if not any(start <= pc < stop for start, stop in intervals):
            continue
        word = re.match(r"\s*([0-9a-fA-F]{4}(?:[0-9a-fA-F]{4})?)\s+([a-z][a-z0-9_.]*)\b",
                        line[match.end():])
        if not word or reached.setdefault(pc, line) != line:
            raise ValueError("undecoded or inconsistent kernel trace")
    if entry not in reached:
        raise ValueError("no translated kernel entry")
    text = "".join(reached.values())
    counts = vector_counts(re.sub(r"^(\s*)0x([0-9a-fA-F]+):\s+[0-9a-fA-F]+\s+", r"\1\2: ", text,
                                  flags=re.M))
    if counts[1] and not counts[0]:
        raise ValueError("missing vector setup")
    return text, counts


def check_x100(place, row, output, exe):
    dump = [os.environ.get("LLVM_OBJDUMP", "llvm-objdump-14"), "-d", "--no-show-raw-insn",
            "--mattr=+m,+a,+f,+d,+c,+v"]
    for entry in ("_start", "main"):
        asm = invoke(place, place / (entry + ".asm"), [*dump, "--disassemble-symbols=" + entry, exe])
        if f"<{entry}>:" not in asm or vector_counts(asm) != (0, 0):
            raise ValueError(f"expected RV64GC entry {entry}")
    symbols = invoke(place, place / "symbols.txt", ["riscv64-linux-gnu-nm", "-S", "--defined-only", exe])
    if len(re.findall(" halide_malloc$", symbols, flags=re.M)) != 1:
        raise ValueError("missing or duplicated shared runtime")
    definitions = invoke(place, place / "kernel.txt", ["riscv64-linux-gnu-nm", "--defined-only", output])
    if re.search(r" halide_(malloc|do_par_for)$", definitions, flags=re.M):
        raise ValueError("X100 object includes a runtime")
    kernel = invoke(place, place / "kernel.asm", [*dump, output])
    counts = vector_counts(kernel)
    _, intervals = kernel_ranges(definitions, symbols)
    ranges = ",".join(f"{start:#x}+{stop-start:#x}" for start, stop in intervals)
    reached = ()
    for bits in (0, 128, 256, 512):
        cpu = f"rv64,v=true,vext_spec=v1.0,vlen={bits},elen=64" if bits else "rv64,v=false"
        trace = place / f"kernel-{bits}.trace"
        options = ["-d", "in_asm", "-dfilter", ranges, "-D", trace] if bits != 512 else []
        log = invoke(place, place / f"run-{bits}.log", ["qemu-riscv64", "-cpu", cpu, *options, exe],
                     expected=77 if bits < 256 else 0)
        if re.findall(r"^cpu-v1 X100 VLEN=(\d+)$", log, flags=re.M) != [str(bits)]:
            raise ValueError(f"incorrect VLEN observation for {bits}")
        if bits >= 256:
            check_output(row, "x100", log)
        elif "AOT call" in log or " succeeded." in log or trace.stat().st_size:
            raise ValueError("incompatible CPU executed a kernel")
        if bits == 256:
            text, reached = kernel_path(definitions, symbols, trace.read_text())
            (place / "reached.trace").write_text(text)
            if reached[1] > counts[1]:
                raise ValueError("translated RVV coverage exceeds generated instructions")
    return counts + reached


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


def build(work, rows, x100=False, scalar_only=False):
    if scalar_only and x100:
        raise ValueError("the scalar installation cannot generate X100 objects")
    deps = ROOT / "build" / ("riscv" if scalar_only else "rvv-x100") / "prefix"
    os.environ.update(HL_NUM_THREADS="1", LC_ALL="C",
                      LD_LIBRARY_PATH=f"{HOST}/lib:{deps}/lib")
    work.mkdir(parents=True)
    board = work / "board"
    board.mkdir()
    shutil.copy2(HERE / "cpu-v1.csv", work)
    hcc = ["g++", "-std=c++17", "-O0", f"-I{HOST}/include", f"-I{deps}/include",
           f"-I{TESTS}", "-pthread"]
    libs = [f"-L{HOST}/lib", f"-L{deps}/lib", f"-Wl,-rpath-link,{deps}/lib",
            "-ltiramisu", "-lHalide", "-lisl", "-ldl", "-lm"]
    rcc = ["riscv64-linux-gnu-g++", "-std=c++17", "-O2", "-march=rv64gc", "-mabi=lp64d",
           "-I" + str(HERE), f"-I{TESTS}", f"-I{deps}/include", "-static", "-pthread"]
    runtime = work / "runtime.o"
    if x100:
        # CTest may regenerate the source object. Use one verified snapshot
        # across the complete set instead of reading it at each link.
        source = ROOT / "build/tests/riscv/x100/gemm_plain_scalar.o"
        image = source.read_bytes()
        if not image or image != source.read_bytes():
            raise ValueError("runtime changed while taking a snapshot")
        runtime.write_bytes(image)
        check_elf(invoke(work, work / "runtime.elf", ["riscv64-linux-gnu-readelf", "-hA", runtime]))
        symbols = invoke(work, work / "runtime.txt", ["riscv64-linux-gnu-nm", "--defined-only", runtime])
        for symbol in ("halide_malloc", "halide_do_par_for", "halide_error_buffer_argument_is_null"):
            if len(re.findall(r" " + symbol + "$", symbols, flags=re.M)) != 1:
                raise ValueError("invalid runtime symbol " + symbol)
        print("cpu-v1 RV64GC runtime SHA256", hashlib.sha256(image).hexdigest(), flush=True)
        rcc += ["-fno-lto", f"-I{HOST}/include"]
    coverage = {}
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
            if target != "host":
                gen, driver = place / gen.name, place / driver.name
                code, wrapper = adapt(row, x100)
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
                       rcc + [driver, output, *([runtime] if x100 else []), "-ldl", "-lm", "-o", exe])
                phase = "elf"
                for kind, obj in [("kernel", output), ("program", exe)]:
                    check_elf(invoke(place, place / f"{kind}.elf",
                                     ["riscv64-linux-gnu-readelf", "-hA", obj]), x100)
                run = ["qemu-riscv64", "-cpu", "rv64" if scalar_only else "rv64,v=false", exe]
            phase = "execute"
            if x100:
                coverage[key] = check_x100(place, row, output, exe)
            else:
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
                       ["g++", "-std=c++17", "-O2", f"-I{HERE}", f"-I{TESTS}", f"-I{deps}/include",
                        stronger, output, "-pthread", "-ldl", "-lm", "-o", "checked"])
                check_output(row, "checked", invoke(place, place / "checked.log", ["./checked"]))
                for name in faults:
                    phase = "missing-write-" + name
                    log = invoke(place, place / (phase + ".log"), ["./checked", name], expected=1)
                    if " expected " not in log or " got " not in log:
                        raise ValueError("missing comparison diagnostic after write injection")
            if target != "host":
                shutil.copy2(exe, board / ("test_" + key))
            return key, target, "PASS", hashlib.sha256(exe.read_bytes()).hexdigest()
        except (ValueError, RuntimeError, OSError, subprocess.TimeoutExpired) as e:
            print(f"FAIL {target} {key} {phase}: {e}", flush=True)
            if output.exists() and target != "host":
                invoke(place, place / "dump.asm", ["riscv64-linux-gnu-objdump", "-d", output])
            return key, target, phase, str(e)

    failed = False
    with (work / "results.csv").open("w", newline="") as report:
        writer = csv.writer(report, lineterminator="\n")
        writer.writerow(["id", "target", "result", "sha256_or_error"])
        for target in (("x100",) if x100 else ("host", "rv64")):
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
    if x100:
        if runtime.read_bytes() != image:
            raise ValueError("runtime changed during the build")
        with (work / "instructions.csv").open("w", newline="") as data:
            writer = csv.writer(data, lineterminator="\n")
            writer.writerow(["id", "vset", "vector_instructions_excluding_vset",
                             "translated_vset", "translated_vector_excluding_vset"])
            for row in rows:
                if row["id"] in coverage:
                    writer.writerow([row["id"], *coverage[row["id"]]])
        actual = sum(count > 0 for _, count, _, _ in coverage.values())
        reached = sum(count > 0 for _, _, _, count in coverage.values())
        print(f"cpu-v1 X100 objects with vector instructions: {actual}/{len(rows)}")
        print(f"cpu-v1 X100 translated vector kernels at VLEN 256: {reached}/{len(rows)}")
        # These frozen manually vectorized cases lower to real RVV bodies
        # on the pinned toolchain. Other widths may legitimately scalarize.
        required = {"68", "72", "89", "143"}
        missing = required - {key for key, values in coverage.items() if values[3]}
        if missing:
            raise ValueError("missing translated RVV bodies: " + ", ".join(sorted(missing)))
        (board / "x100.txt").write_bytes(b"RVV 1.0 Zvl256b\n")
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
    elif len(sys.argv) == 3 and sys.argv[1] == "--x100" and Path(sys.argv[2]).is_absolute():
        sys.exit(build(Path(sys.argv[2]), rows, x100=True))
    elif len(sys.argv) == 3 and sys.argv[1] == "--scalar" and Path(sys.argv[2]).is_absolute():
        sys.exit(build(Path(sys.argv[2]), rows, scalar_only=True))
    else:
        sys.exit("usage: run.py --check | [--x100 | --scalar] NEW_ABSOLUTE_OUTPUT")
