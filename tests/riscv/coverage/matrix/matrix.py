#!/usr/bin/env python3
"""Build the installed AOT matrix, verify all records, and preserve failures."""
import csv
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import sys


SRC = Path(__file__).resolve().parent
ROOT = SRC.parents[3]
HOST = ROOT / "build/host-install"
CXX = os.getenv("CXX", "g++")
RVCC = os.getenv("RISCV_CXX", "riscv64-linux-gnu-g++")
QEMU = os.getenv("QEMU_RISCV64", "qemu-riscv64")
DIGEST = "10ff5eff8c2cc1ecdf2ffe0c97b757b361ba732ca996f86f23a6cc99a6fd19d3"
PROBE = "pt_i16_15"
RUNS = (("host", 0), ("rv64", 0), ("rv64", 128), ("x100", 256), ("x100", 512))
STRICT_FAMILIES = {"ieee", "reduce", "linear", "local"}
UNORDERED = re.compile(r"\bvfw?red(?:u)?sum\.vs\b")


class Profile:
    """Keep the unpatched scalar installation independent of all X100 objects."""
    def __init__(self, scalar_only=False):
        self.scalar_only = scalar_only
        self.deps = ROOT / "build" / ("riscv" if scalar_only else "rvv-x100") / "prefix"
        self.dump = os.getenv("LLVM_OBJDUMP", "llvm-objdump-13" if scalar_only else "llvm-objdump-14")
        self.groups = (("host",), ("rv64",) if scalar_only else ("rv64", "x100"))
        self.runs = (("host", 0), ("rv64", 0)) if scalar_only else RUNS


def require(ok, why):
    if not ok:
        raise ValueError(why)


def check_reductions(asm):
    # Both the current name and the older vfredsum spelling are unordered.
    # Ordered horizontal sums and separate vmul/vadd instructions are valid.
    bad = UNORDERED.search(asm)
    if bad:
        raise ValueError(f"unordered floating-point reduction {bad[0]}")


def self_test():
    from unittest import TestCase
    test = TestCase()
    for op in ("vfredusum", "vfredsum", "vfwredusum", "vfwredsum"):
        test.assertRaises(ValueError, check_reductions, f"   104: {op}.vs v8, v9, v10")
    check_reductions(" 104: vfredosum.vs v1,v2,v3\n 108: vfwredosum.vs v4,v5,v6")
    check_reductions(" 104: vfmul.vv v8,v9,v10\n 108: vfadd.vv v1,v2,v3")
    _, rows = manifest()
    test.assertEqual(sum(row["family"] in STRICT_FAMILIES for row in rows), 20)
    scalar = Profile(scalar_only=True)
    test.assertEqual(scalar.groups, (("host",), ("rv64",)))
    test.assertEqual(scalar.runs, (("host", 0), ("rv64", 0)))
    test.assertEqual(scalar.deps, ROOT / "build/riscv/prefix")
    test.assertEqual(Profile().runs, RUNS)
    test.assertEqual(cpu(0, scalar_only=True), "rv64")
    test.assertEqual(cpu(0), "rv64,v=false")
    symbols = "0001 W halide_malloc\n0002 T mx_rv64_foo\n"
    check_scalar_link(symbols, ["foo"])
    for bad in ("", symbols * 2, symbols.replace("foo", "bar"),
                symbols + "0003 T mx_x100_foo_argv\n", symbols.replace("halide_malloc", "other")):
        test.assertRaises(ValueError, check_scalar_link, bad, ["foo"])
    header = ["Tiramisu " + "a" * 40, "matrix-v1 VLEN=256"]
    block = ["BEGIN rv64 foo", "CASE rv64 foo PASS", "PASS matrix-v1 rv64 1/1"]
    full = header + block + [s.replace("rv64", "x100") for s in block]
    portable = header + ["matrix-v1 profile=scalar"] + block
    one = [{"id": "foo"}]
    for solo, good, other in ((True, portable, full), (False, full, portable)):
        parse_board(iter(good), one, "a" * 40, solo)
        for bad in (good[:-1], good + ["extra"], header + block, other):
            test.assertRaises(ValueError, parse_board, iter(bad), one, "a" * 40, solo)
        test.assertRaises(ValueError, parse_board, iter(good), one, "b" * 40, solo)
    base = "   0:  addi a0, a0, 1\n"
    check_rv_instructions(base, "rv64")
    check_rv_instructions("Disassembly of section .text.halide_error:\n" + base, "rv64")
    for op in ("<unknown>", ".word", ".2byte", ".insn", "0x0000", "vle32.v"):
        test.assertRaises(ValueError, check_rv_instructions, base + "   4:  " + op, "rv64")
    for op in ("csrr a0, vlenb", "csrrs a0, 0xc22, zero", "csrr a1, 3106",
               "csrw vstart, t1", "csrsi 0x00a, 1", "csrrwi a2, vcsr, 0"):
        test.assertRaises(ValueError, check_rv_instructions, base + "   4:  " + op, "rv64")
    check_rv_instructions(base + "   4: csrwi fflags, 8\n   8: csrr a0, cycle", "rv64")
    for bad in ("", "'+v' is not a recognized feature\n" + base, base + "   4:  .byte 0"):
        test.assertRaises(ValueError, check_rv_instructions, bad, "x100")
    print("PASS: scalar-only targets, runtime and kernel identity")
    print("PASS: matrix-v1 strict families and unordered reduction rejection")


def manifest():
    raw = (SRC / "cases.csv").read_bytes().replace(b"\r\n", b"\n")
    require(hashlib.sha256(raw).hexdigest() == DIGEST, "matrix-v1 manifest changed")
    rows = list(csv.DictReader(io.StringIO(raw.decode("ascii"))))
    require(len(rows) == len({r["id"] for r in rows}) == 104, "wrong denominator")
    return raw, rows


def descriptors(rows):
    return "".join('    {"%(id)s", "%(family)s", "%(operation)s", "%(dtype)s", '
                   '%(m)s, %(n)s, %(k)s, %(seed)s},\n' % row for row in rows)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def output(*cmd):
    return subprocess.check_output(cmd, cwd=ROOT, text=True, stderr=subprocess.STDOUT)


def record(path, header, rows):
    with path.open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(header.split())
        writer.writerows(rows)


def logged(path, cmd, *, cwd, env=None, timeout=300):
    path.with_suffix(".cmd").write_text(shlex.join([str(arg) for arg in cmd]) + "\n")
    with path.open("wb") as log:
        try:
            rc = subprocess.run(cmd, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                timeout=timeout, check=False).returncode
        except subprocess.TimeoutExpired:
            rc = 124
            log.write(f"\nTIMEOUT after {timeout} seconds\n".encode())
        except OSError as error:
            rc = 127
            log.write(f"\nLAUNCH FAILED {error}\n".encode())
    path.with_suffix(".exit").write_text(f"{rc}\n")
    if rc < 0:
        try:
            reason = signal.Signals(-rc).name
        except ValueError:
            reason = f"signal {-rc}"
        path.with_suffix(".signal.txt").write_text(reason + "\n")
        print(f"{path.name} terminated by {reason}", file=sys.stderr, flush=True)
    return rc


def compile_file(path, cmd, cwd):
    rc = logged(path, cmd, cwd=cwd)
    if rc:
        print(path.read_text(errors="replace")[-4000:], file=sys.stderr)
        raise ValueError(f"{path.name} failed with exit {rc}")


def check_elf(path, target):
    host = target == "host"
    executable = path.suffix != ".o"
    elf = output("readelf" if host else "riscv64-linux-gnu-readelf", "-hA", path)
    path.with_suffix(".elf").write_text(elf)
    machine = "Advanced Micro Devices X86-64" if host else "RISC-V"
    require(re.search("Class: +ELF64", elf) and re.search("Machine: +" + machine, elf),
            f"wrong architecture for {path}")
    if not host:
        require("double-float ABI" in elf, f"wrong ABI for {path}")
        require(re.search("Tag_RISCV_arch: .*rv64i", elf), f"missing target attributes for {path}")
        if target == "rv64":
            require(not re.search(r"_v[0-9]|_zve|_zvl", elf), f"unexpected V attributes in {path}")
        elif not executable:
            require(re.search("Tag_RISCV_arch: .*_v1p0_.*zvl256b", elf), f"wrong V target for {path}")
        if executable:
            require("INTERP" not in output("riscv64-linux-gnu-readelf", "-l", path),
                    "expected a static RISC-V link")


def check_rv_instructions(asm, target):
    # Never certify a scalar image because the disassembler skipped the
    # very instructions that we are checking for.
    require(not re.search(r"not a recognized feature|\b(?:warning|error):|<unknown>", asm, re.I),
            "unsupported disassembly or unknown instruction")
    ops = re.findall(r"^[ \t]*[0-9a-f]+:[ \t]+(\S+)", asm, flags=re.M)
    require(ops and all(re.fullmatch(r"[a-z][a-z0-9_.]*", op) for op in ops),
            "empty or undecoded instruction stream")
    if target == "rv64":
        require(not any(op.startswith("v") for op in ops), "unexpected vector instruction")
        # Apply this to AOT objects only. A separate baseline caller may
        # legally query vlenb *after* checking availability and permissions.
        vector_csrs = {"vstart", "vxsat", "vxrm", "vcsr", "vl", "vtype", "vlenb"}
        for op, args in re.findall(r"^[ \t]*[0-9a-f]+:\s+(csr\w+)[ \t]+(.+)$", asm, re.M):
            index = 1 if op.startswith("csrr") else 0
            fields = args.split("#")[0].split(",")
            require(len(fields) > index, "missing CSR operand")
            csr = fields[index].strip().lower()
            if re.fullmatch(r"(?:0x[0-9a-f]+|[0-9]+)", csr):
                number = int(csr, 16 if csr.startswith("0x") else 10)
                require(number not in (8, 9, 10, 15, 0xc20, 0xc21, 0xc22), "unexpected vector CSR")
            require(csr not in vector_csrs, "unexpected vector CSR")
    else:
        check_reductions(asm)


def audit(path, row, target, runtime, profile):
    host = target in ("host", "native")
    check_elf(path, "host" if host else target)
    nm = "nm" if host else "riscv64-linux-gnu-nm"
    symbols = output(nm, "-g", "--defined-only", path)
    require(bool(re.search(r" halide_malloc$", symbols, re.M)) == runtime, "unexpected runtime")
    # LLVM 13 does not recognize +v. A vector opcode on that toolchain
    # must fail the undecoded-instruction check below.
    attrs = "+m,+a,+f,+d,+c" + ("" if profile.scalar_only else ",+v")
    flags = [] if host else ["--mattr=" + attrs]
    asm = output(profile.dump, "-d", "--no-show-raw-insn", *flags, path)
    path.with_suffix(".asm").write_text(asm)
    require(f"<{path.stem}>:" in asm, "missing kernel function")
    if host:
        features = set(re.findall(rb"x86-64-linux[-_a-zA-Z0-9]*\x00", path.read_bytes()))
        require(len(features) == 1, "missing or ambiguous host target metadata")
        name = features.pop()[:-1].decode()
        path.with_suffix(".target.txt").write_text(name + "\n")
        if target == "host":
            expected = "x86-64-linux" + ("" if runtime else "-no_runtime")
            if row["family"] in STRICT_FAMILIES:
                expected += "-strict_float"
            require(name == expected, f"unexpected host ISA {name}")
            require(not re.search(r":\s+v[a-z]|\b[yz]mm[0-9]", asm), "AVX on baseline host")
    else:
        check_rv_instructions(asm, target)
    if target == "x100" and row["family"] == "point":
        bits = int(row["dtype"][1:])
        if int(row["n"]) >= 256 // bits:
            require(re.search(r"vseti?vli", asm) and f"vse{bits}.v" in asm, "missing vector store")


def generate(out, row, target, profile):
    ident = row["id"]
    name = f"mx_{'host' if target == 'native' else target}_{ident}"
    work = out / target
    obj = work / (name + ".o")
    ir = work / (name + ".ir")
    runtime = target != "x100" and ident == "pt_i8_1"
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = os.pathsep.join(str(p) for p in
        [HOST / "lib", profile.deps / "lib", env.get("LD_LIBRARY_PATH")] if p)
    status, detail = "BUILT", ""
    try:
        rc = logged(ir, [out / "generator", target, ident], cwd=work, env=env, timeout=90)
        if rc:
            raise ValueError(f"generator exit {rc}, see {ir.name}\n{ir.read_text(errors='replace')[-500:]}")
        require(ir.stat().st_size and (work / (name + ".o.h")).stat().st_size, "missing IR/header")
        audit(obj, row, target, runtime, profile)
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        detail = str(error)
        status = "UNBUILT"
        print(f"matrix-v1 {target}/{ident}: {detail}", file=sys.stderr, flush=True)
    return target, ident, status, obj, detail


def linked_header(targets, built):
    lines = []
    for target in targets:
        entries = []
        for (mode, _), obj in built.items():
            if mode != target:
                continue
            if obj is None:
                entries.append("    {nullptr, nullptr},")
            else:
                lines.append(f'#include "{target}/{obj.name}.h"')
                entries.append("    {" + obj.stem + "_argv, " + obj.stem + "_metadata},")
        lines.extend([f"constexpr matrix::Kernel {target}_table[] = {{", *entries, "};"])
    return "\n".join(lines) + "\n"


def check_scalar_link(symbols, ids):
    names = [line.split()[-1] for line in symbols.splitlines() if line.strip()]
    require(names.count("halide_malloc") == 1, "expected one RV64GC runtime")
    require(not any(name.startswith("mx_x100_") for name in names), "unexpected X100 symbol")
    for ident in ids:
        require(names.count("mx_rv64_" + ident) == 1, f"missing or duplicate kernel {ident}")


def link(out, targets, built, profile):
    host = targets == ("host",)
    dest = out / "check-host" if host else out / "board/matrix"
    work = out / targets[0]
    (work / "kernels.inc").write_text(linked_header(targets, built))
    objects = [obj for (mode, _), obj in built.items() if obj and mode in targets]
    cmd = [CXX, "-march=x86-64"] if host else [RVCC, "-march=rv64gc", "-mabi=lp64d", "-static"]
    if targets == ("rv64",):
        cmd.append("-DMATRIX_SCALAR_ONLY")
    cmd.extend(["-std=c++17", "-O2", "-ffp-contract=off", "-I", HOST / "include",
                "-I", profile.deps / "include", "-I", out, "-I", work, "-c", SRC / "runner.cpp",
                "-o", work / "runner.o"])
    compile_file(work / "caller.log", cmd, out)
    cmd = [CXX] if host else [RVCC, "-march=rv64gc", "-mabi=lp64d", "-static"]
    cmd.extend([work / "runner.o", *objects, "-pthread", "-ldl", "-lm", "-o", dest])
    compile_file(work / "link.log", cmd, out)
    check_elf(dest, targets[-1])
    if targets == ("rv64",):
        symbols = output("riscv64-linux-gnu-nm", "-g", "--defined-only", dest)
        (work / "linked-symbols.txt").write_text(symbols)
        check_scalar_link(symbols, [key for (t, key), path in built.items() if t == "rv64" and path])
    return dest


def parse(lines, target, rows):
    """Accept each entry exactly once, in frozen order, and verify the total."""
    states = {}
    for r in rows:
        key = r["id"]
        require(next(lines, "") == f"BEGIN {target} {key}", f"missing or misordered {target}/{key}")
        result = next(lines, "")
        require(result in [f"CASE {target} {key} {state}" for state in ("PASS", "FAIL", "UNBUILT")],
                f"missing or malformed {target}/{key} status")
        states[key] = result.split()[-1]
    passed = list(states.values()).count("PASS")
    verdict = "PASS" if passed == len(rows) else "FAIL"
    require(next(lines, "") == f"{verdict} matrix-v1 {target} {passed}/{len(rows)}", "bad total")
    return states


def parse_board(lines, rows, commit, scalar_only):
    identity = next(lines, "")
    require(re.fullmatch(r"Tiramisu [a-f0-9]{40}", identity), "missing source identity")
    if commit is not None:
        require(identity == f"Tiramisu {commit}", "board commit mismatch")
    require(next(lines, "") == "matrix-v1 VLEN=256", "wrong X100 VLEN")
    if scalar_only:
        require(next(lines, "") == "matrix-v1 profile=scalar", "wrong matrix link profile")
    targets = ("rv64",) if scalar_only else ("rv64", "x100")
    for target in targets:
        require(set(parse(lines, target, rows).values()) == {"PASS"}, f"{target} failure")
    require(next(lines, None) is None, "trailing records")
    return targets


def verify_board(path, rows, commit=None, scalar_only=False):
    targets = parse_board(iter(path.read_text().splitlines()), rows, commit, scalar_only)
    print("Verified matrix-v1 board log, " +
          " and ".join(f"{t} {len(rows)}/{len(rows)}" for t in targets))


def cpu(bits, scalar_only=False):
    if not bits:
        # QEMU 6.2 lacks the "v" property. Require VLEN=0 in the caller log.
        return "rv64" if scalar_only else "rv64,v=false"
    model = f"rv64,v=true,vext_spec=v1.0,vlen={bits},elen=64"
    if bits == 512:
        model += ",rvv_ta_all_1s=on,rvv_ma_all_1s=on"
    return model


def reject_short(out, binary, scalar_only):
    for bits in ((0,) if scalar_only else (0, 128)):
        path = out / f"qemu-reject-{bits}.log"
        rc = logged(path, [QEMU, "-cpu", cpu(bits, scalar_only), binary, "x100"], cwd=out)
        require(rc == 77 and path.read_text() == f"matrix-v1 VLEN={bits}\n", "unsafe X100 dispatch")


def fault_instruction(binary, log, dump):
    """Keep the raw signal result even when the fault is outside the linked image."""
    match = re.search(r"^FAULT rip=([0-9a-f]+) base=([0-9a-f]+)$",
                      log.read_text(errors="replace"), re.M)
    if not match:
        return
    pc, base = (int(value, 16) for value in match.groups())
    if re.search(r"Type: +DYN", binary.with_suffix(".elf").read_text()):
        pc -= base
    if pc >= 0:
        logged(log.with_suffix(".fault.asm"),
               [dump, "-d", f"--start-address={pc}", f"--stop-address={pc + 16}", binary],
               cwd=binary.parent)


def unsupported_native(target, asm, cpu, flags):
    """Require both OS-visible features on all CPUs and enabled processor state."""
    needs = {
        "no_runtime": "", "sse41": "sse4_1", "avx": "avx", "avx2": "avx2 bmi1 bmi2",
        "f16c": "f16c", "fma": "fma", "avx512": "avx512f avx512cd",
        "avx512_skylake": "avx512bw avx512vl avx512dq",
        "avx512_cannonlake": "avx512ifma avx512vbmi",
        "avx512_sapphirerapids": "avx512_fp16 avx512_bf16 avx512_vnni avx512_vbmi2 "
                                 "avx512_bitalg avx512_vpopcntdq avx_vnni",
    }
    requested, missing = set(), set()
    for name in target.split("-")[3:]:
        if name not in needs:
            missing.add("unrecognized-" + name)
        else:
            requested.update(needs[name].split())
    # VMOVW between an XMM register and a GPR needs AVX512_FP16 even for
    # an integer-only kernel. Check the actual object as well as its tag.
    if re.search(r"\bvmovw\b", asm):
        requested.add("avx512_fp16")
    if "avx512_fp16" in requested and not cpu["cpuid_7"][3] & (1 << 23):
        missing.add("CPUID.7.0:EDX[23]")
    if any(x.startswith("avx512") for x in requested):
        requested.update(("avx", "avx512f"))
        if not cpu["cpuid_7"][1] & (1 << 16) or cpu["xcr0"][0] & 0xe6 != 0xe6:
            missing.add("AVX512-state")
    if "avx" in requested:
        if not cpu["cpuid_1"][2] & (1 << 28) or cpu["xcr0"][0] & 6 != 6:
            missing.add("AVX-state")
    return sorted(missing | (requested - flags))


def native_probe(out, binary, built, rows, profile):
    """Supplementary reproduction only. Never substitute it for a frozen case."""
    work = out / "native"
    work.mkdir()
    report_path = work / "status.txt"
    report_path.write_text("FAILED incomplete native probe\n")
    log = work / "cpu.log"
    compile_file(log, [binary, "cpu"], out)
    cpu = {key: [int(v, 16) for v in values] for key, *values in
           (line.split() for line in log.read_text().splitlines())}
    require({key: len(values) for key, values in cpu.items()} ==
            {"cpuid_1": 4, "cpuid_7": 4, "xcr0": 1}, "invalid CPU probe output")
    cpuinfo = Path("/proc/cpuinfo").read_text()
    flags = [set(v.split()) for v in re.findall(r"^flags\s*:\s*(.*)$", cpuinfo, re.M)]
    common = set.intersection(*flags) if flags else set()
    models = sorted(set(re.findall(r"^model name\s*:\s*(.*)$", cpuinfo, re.M)))
    (work / "cpu.txt").write_text("\n".join(models) + "\nflags " + " ".join(sorted(common)) + "\n")
    row = next(row for row in rows if row["id"] == PROBE)
    _, _, state, obj, detail = generate(out, row, "native", profile)
    require(state == "BUILT", f"native probe generation failed {detail}")
    target = obj.with_suffix(".target.txt").read_text().strip()
    asm = obj.with_suffix(".asm").read_text()
    (work / "opcodes.asm").write_text(output(profile.dump, "-d", obj))
    missing = unsupported_native(target, asm, cpu, common)
    info = f"{target} SHA256 {digest(obj)} VMOVW={int('vmovw' in asm)}"
    if missing:
        status = f"NOT_RUN unsupported ISA {' '.join(missing)}"
    else:
        exe = work / "check-native"
        report_path.write_text(f"FAILED native probe\n{info}\n")
        objects = [obj if key == PROBE else path for (t, key), path in built.items()
                   if t == "host" and path]
        compile_file(work / "link.log", [CXX, out / "host/runner.o", *objects,
                     "-pthread", "-ldl", "-lm", "-o", exe], out)
        check_elf(exe, "host")
        log = work / "probe.log"
        rc = logged(log, [exe, "host", PROBE], cwd=out)
        if rc < 0:
            fault_instruction(exe, log, profile.dump)
        require(rc == 0 and log.read_text() == f"BEGIN host {PROBE}\nCASE host {PROBE} PASS\n",
                f"native probe failed with exit {rc}")
        status = "PASS"
    report_path.write_text(f"{status}\n{info}\n")
    print(f"Supplementary native {PROBE} {status}\n{info}", flush=True)


def execute(out, binary, target, bits, rows, profile):
    tag = "host" if target == "host" else f"qemu-{target}-{bits}"
    log = out / (tag + ".log")
    cmd = [] if target == "host" else [QEMU, "-cpu", cpu(bits, profile.scalar_only)]
    trace = out / "schedule_vector.trace"
    if bits == 256:
        # Restrict QEMU's translation trace to this linked vector symbol.
        nm = output("riscv64-linux-gnu-nm", "-S", "--defined-only", binary)
        match = re.search(r"^([0-9a-f]+) ([0-9a-f]+) T mx_x100_schedule_vector$", nm, re.M)
        if match:
            cmd.extend(["-d", "in_asm", "-dfilter", f"0x{match[1]}+0x{match[2]}", "-D", trace])
    rc = logged(log, [*cmd, binary, target], cwd=out)
    lines = log.read_text(errors="replace").splitlines()
    results = {}
    try:
        # Only diagnostics from failed samples are allowed outside records.
        stream = iter(line for line in lines if not rc or not line.startswith(("FAIL " + target + " ", "index=")))
        if target != "host":
            require(next(stream, "") == f"matrix-v1 VLEN={bits}", "VLEN mismatch")
        results = parse(stream, target, rows)
        require(next(stream, None) is None, "unexpected extra records")
        require(rc == 0 and set(results.values()) == {"PASS"}, f"exit {rc}")
        if bits == 256:
            asm = trace.read_text()
            require(re.search(r"vseti?vli", asm) and "vle32.v" in asm and "vse32.v" in asm,
                    "missing linked RVV loop in translation trace")
    except (ValueError, OSError) as error:
        print(f"{tag} failed: {error}\n" + "\n".join(lines[-16:]), file=sys.stderr)
        # If a process crashed, retain the last entered id and all completed
        # rows. Never convert the prefix of a broken log into a passing run.
        if not results:
            for line in lines:
                if line.startswith(f"BEGIN {target} "):
                    results[line.split()[-1]] = "FAIL"
                elif line.startswith(f"CASE {target} "):
                    fields = line.split()
                    if len(fields) == 4 and fields[3] in ("PASS", "FAIL", "UNBUILT"):
                        results[fields[2]] = fields[3]
        if target == "host" and rc < 0:
            fault_instruction(binary, log, profile.dump)
            # Preserve the original failed run. Only try never-entered ids
            # in isolated processes, so a second fault cannot hide the rest.
            work = out / "host/remaining"
            work.mkdir()
            for row in rows:
                key = row["id"]
                if key in results:
                    continue
                result = work / (key + ".log")
                status = logged(result, [binary, "host", key], cwd=out)
                if status < 0:
                    fault_instruction(binary, result, profile.dump)
                lines = result.read_text(errors="replace")
                if lines == f"BEGIN host {key}\nCASE host {key} UNBUILT\n":
                    results[key] = "UNBUILT"
                elif status == 0 and lines == f"BEGIN host {key}\nCASE host {key} PASS\n":
                    results[key] = "PASS"
                else:
                    results[key] = "FAIL"
        return results, False
    print(f"{tag} {lines[-1]}", flush=True)
    return results, True


def report(out, rows, objects, results, verified, profile):
    record(out / "objects.csv", "target id state object sha256 detail",
           ((t, i, state, obj.name, digest(obj) if obj.exists() else "", reason)
            for t, i, state, obj, reason in objects))
    summaries, records = [], []
    for target, bits in profile.runs:
        states = results.get((target, bits), {})
        built = {key for t, key, state, _, _ in objects if target == t and state == "BUILT"}
        values = []
        for row in rows:
            key = row["id"]
            value = states.get(key, "NOT_RUN" if key in built else "UNBUILT")
            records.append((target, bits, key, value))
            values.append(value)
        passed, failed = values.count("PASS"), values.count("FAIL")
        summaries.append((target, bits, len(rows), len(built), passed + failed, passed, failed,
                          len(rows) - passed - failed, int(verified.get((target, bits), False))))
    record(out / "results.csv", "target vlen id status", records)
    record(out / "summary.csv", "target vlen frozen built executed passed failed not_run verified", summaries)


def build(out, scalar_only=False):
    raw, rows = manifest()
    self_test()
    profile = Profile(scalar_only)
    deps = profile.deps
    jobs = int(os.getenv("JOBS", "2"))
    require(jobs > 0, "JOBS must be positive")
    board = out / "board"
    board.mkdir()
    for group in profile.groups:
        for target in group:
            (out / target).mkdir()
    (out / "cases.csv").write_bytes(raw)
    (out / "rows.inc").write_text(descriptors(rows))
    rev = output("git", "rev-parse", "HEAD").strip()
    require(re.fullmatch("[0-9a-f]{40}", rev), "invalid source revision")
    subprocess.run(["git", "diff", "--quiet", "--ignore-submodules=untracked", "HEAD", "--"],
                   cwd=ROOT, check=True)
    info = [f"Tiramisu {rev}", f"matrix-v1 {DIGEST}", "Halide " + output("git", "rev-parse",
            "HEAD:3rdParty/Halide").strip(), "ISL " + output("git", "rev-parse", "HEAD:3rdParty/isl").strip()]
    info.extend(output(tool, "--version").splitlines()[0] for tool in (CXX, RVCC, QEMU, profile.dump))
    if scalar_only:
        info.append("Unpatched scalar LLVM " + output("llvm-config-13", "--version").strip())
    (out / "build-info.txt").write_text("\n".join(info) + "\n")
    objects, results, verified, built = [], {}, {}, {}
    report(out, rows, objects, results, verified, profile)
    print(f"matrix-v1 frozen {len(rows)} cases per target, SHA256 {DIGEST}", flush=True)
    compile_file(out / "oracle-compile.log",
                 [CXX, "-std=c++17", "-march=x86-64", "-O2", "-ffp-contract=off",
                  "-I", deps / "include", "-I", out, SRC / "oracle-test.cpp",
                  "-o", out / "oracle-test"], out)
    compile_file(out / "oracle.log", [out / "oracle-test"], out)
    compile_file(out / "compile.log",
                 [CXX, "-std=c++17", "-O2", "-I", HOST / "include", "-I", deps / "include",
                  "-I", out, SRC / "generator.cpp", "-L", HOST / "lib", "-L", deps / "lib",
                  "-Wl,-rpath-link," + str(deps / "lib"), "-ltiramisu", "-lHalide", "-lisl",
                  "-pthread", "-ldl", "-o", out / "generator"], out)
    success = True
    for targets in profile.groups:
        work = [(out, row, t, profile) for t in targets for row in rows]
        print(f"Generating {len(work)} objects for {', '.join(targets)}", flush=True)
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            for result in pool.map(lambda args: generate(*args), work):
                objects.append(result)
                t, ident, state, obj, _ = result
                built[t, ident] = obj if state == "BUILT" else None
        report(out, rows, objects, results, verified, profile)
        try:
            binary = link(out, targets, built, profile)
            if "rv64" in targets:
                reject_short(out, binary, scalar_only)
            for t, bits in profile.runs:
                if t in targets:
                    results[t, bits], verified[t, bits] = execute(out, binary, t, bits, rows, profile)
                    success &= verified[t, bits]
                    report(out, rows, objects, results, verified, profile)
            if "host" in targets and not scalar_only:
                native_probe(out, binary, built, rows, profile)
        except (ValueError, OSError, subprocess.CalledProcessError) as error:
            print(f"matrix-v1 {targets}: {error}", file=sys.stderr)
            success = False
        report(out, rows, objects, results, verified, profile)
    print((out / "summary.csv").read_text(), end="")
    if not success or len(verified) != len(profile.runs):
        return 1
    require(output("git", "rev-parse", "HEAD").strip() == rev, "source changed during build")
    for name in ("cases.csv", "build-info.txt"):
        shutil.copyfile(out / name, board / name)
    shutil.copyfile(SRC / "run.sh", board / "run.sh")
    (board / "run.sh").chmod(0o700)
    files = ("matrix", "run.sh", "cases.csv", "build-info.txt")
    (board / "SHA256SUMS").write_text("".join(f"{digest(board / f)}  {f}\n" for f in files))
    print("matrix-v1 board manifest SHA256", digest(board / "SHA256SUMS"))
    return 0


if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        self_test()
    elif len(sys.argv) in (3, 4) and sys.argv[1] in ("--board-log", "--scalar-board-log"):
        verify_board(Path(sys.argv[2]), manifest()[1], sys.argv[3] if len(sys.argv) == 4 else None,
                     scalar_only=sys.argv[1] == "--scalar-board-log")
    elif len(sys.argv) == 3 and sys.argv[1] == "--scalar" and Path(sys.argv[2]).is_absolute():
        sys.exit(build(Path(sys.argv[2]), scalar_only=True))
    elif len(sys.argv) == 2 and Path(sys.argv[1]).is_absolute():
        sys.exit(build(Path(sys.argv[1])))
    else:
        sys.exit("Usage: matrix.py [--scalar] ABSOLUTE_OUTPUT_DIRECTORY | "
                 "--[scalar-]board-log PATH [COMMIT] | --self-test")
