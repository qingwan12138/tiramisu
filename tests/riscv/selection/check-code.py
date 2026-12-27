#!/usr/bin/env python3
"""Audit select-v1 RV64 objects and per-symbol QEMU in_asm translations."""
import argparse
from bisect import bisect_right
from collections import Counter
import csv
from hashlib import sha256
from pathlib import Path
import re
import struct
from typing import NamedTuple

SHAPES = {
    "square": (64, 64, 64), "wide": (96, 128, 96), "tail": (36, 67, 52),
    "rect": (48, 80, 40), "odd": (37, 71, 53), "shortcol": (5, 7, 11),
    "aligned": (32, 96, 48), "mixed": (60, 112, 37), "prime": (43, 73, 29),
    "narrow": (11, 17, 13), "tiny": (7, 9, 3),
}
VARIANTS = ("scalar", "plain", "tiled", "unrolled", "r4g2", "r4g4", "r6g2", "automatic")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


class Instruction(NamedTuple):
    pc: int
    op: str
    args: str


def text_section(data, symbol):
    # The input is the relocatable kernel, independent of the linked image.
    require(data[:6] == b"\x7fELF\x02\x01" and struct.unpack_from("<HH", data, 16) == (1, 243)
            and struct.unpack_from("<I", data, 48)[0] & 6 == 4, f"{symbol}: expected RV64 LP64D object")
    offset = struct.unpack_from("<Q", data, 40)[0]
    stride, count, strings = struct.unpack_from("<HHH", data, 58)
    require(stride == 64 and strings < count and offset + count*stride <= len(data), "bad section table")

    def section(index):
        return struct.unpack_from("<IIQQQQIIQQ", data, offset + stride*index)

    def content(header):
        start, size = header[4:6]
        require(start + size <= len(data), "truncated section")
        return data[start:start + size]

    names = content(section(strings))
    target = (".text." + symbol).encode() + b"\0"
    matches = [s for s in map(section, range(count)) if names.startswith(target, s[0])]
    require(len(matches) == 1 and matches[0][2] & 4, f"{symbol}: missing or duplicate executable section")
    return content(matches[0])


def parse_asm(text, symbol):
    require(text.count(f"<{symbol}>:") == 1, f"{symbol}: wrong object disassembly")
    code = []
    for line in text.splitlines():
        match = re.match(r"\s*([0-9a-fA-F]+):\s+(\S+)\s*(.*)", line)
        if match:
            pc, op, operands = match.groups()
            require(re.fullmatch("[a-z][a-z0-9_.]*", op), f"{symbol}: unknown instruction {op}")
            code.append(Instruction(int(pc, 16), op, operands))
    require(code and code[0].pc == 0 and all(b.pc - a.pc in (2, 4) for a, b in zip(code, code[1:])),
            f"{symbol}: empty, overlapping or incomplete disassembly")
    return code


def translations(symbols, log, names):
    ranges = []
    for line in symbols.read_text(encoding="ascii").splitlines():
        fields = line.split()
        if len(fields) == 4 and fields[2] == "T" and fields[3] in names:
            start, size = int(fields[0], 16), int(fields[1], 16)
            require(start and size, f"empty linked range for {fields[3]}")
            ranges.append((start, start + size, fields[3]))
    ranges.sort()
    require(len(ranges) == len(names) and {r[2] for r in ranges} == names,
            "missing or duplicate linked symbols")
    require(all(a[1] <= b[0] for a, b in zip(ranges, ranges[1:])), "overlapping symbols")
    starts = [r[0] for r in ranges]
    result = {name: (start, stop - start, []) for start, stop, name in ranges}
    # Ignore the unrelated runtime addresses outside the requested symbols.
    with log.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            match = re.match(r"\s*0x([0-9a-fA-F]+):", line)
            if match:
                address = int(match[1], 16)
                i = bisect_right(starts, address) - 1
                if i >= 0 and address < ranges[i][1]:
                    result[ranges[i][2]][2].append(line)
    return result


def parse_trace(lines, base, raw):
    unique = {}
    for line in lines:
        match = re.match(r"\s*0x([0-9a-fA-F]+):\s+([0-9a-fA-F]{4}(?:[0-9a-fA-F]{4})?)\s+"
                         r"([a-z][a-z0-9_.]*)\s*(.*)", line)
        require(match, f"unrecognized QEMU instruction {line.strip()}")
        address, word, op, args = match.groups()
        offset = int(address, 16) - base
        ins = Instruction(offset, op, args)
        require(0 <= offset <= len(raw) - len(word)//2 and offset % 2 == 0, f"bad offset at {address}")
        require(unique.setdefault(offset, ins) == ins, f"inconsistent QEMU translations at {address}")
        # AUIPC/JALR immediate fields can be relocated by the linker. Check
        # every reached arithmetic, load, store and branch against the object.
        if op not in ("auipc", "jalr"):
            require(int.from_bytes(raw[offset:offset+len(word)//2], "little") == int(word, 16),
                    f"object/linked instruction mismatch at {address}")
    require(0 in unique, f"no translated entry at {base:#x}")
    return sorted(unique.values())


METRICS = ("instructions", "vector", "vloads", "vstores", "vfma", "vmul", "vadd", "sfma", "smul", "sadd",
           "vset", "vtype_changes", "whole_loads", "whole_stores", "stack_vmem", "stack_scalar",
           "vlenb_reads", "unordered_reductions", "ordered_reductions")
FP_MUL = re.compile(r"v?f(mul|macc|madd)\.")
BRANCH = re.compile(r"(?:c\.)?(?:b(?:eq|ne|lt|gt|ge|le)[uz]*|j)$")


def metrics(code):
    counts = Counter()
    stack = {"sp"}
    previous_type = None
    for _, op, args in code:
        counts["instructions"] += 1
        fields = [x.strip() for x in args.split(",")]
        if op.startswith("v"):
            counts["vector"] += 1
        if op in ("vsetvl", "vsetvli", "vsetivli"):
            counts["vset"] += 1
            vtype = tuple(fields[2:]) if op != "vsetvl" else None
            if previous_type and vtype and previous_type != vtype:
                counts["vtype_changes"] += 1
            previous_type = vtype
            if "e32" in fields:
                counts["e32"] += 1
        if op.startswith("csrr") and re.search(r"\b(?:vlenb|0xc22|3106)\b", args):
            counts["vlenb_reads"] += 1
        if op.startswith(("vfredusum.", "vfwredusum.", "vfredsum.", "vfwredsum.")):
            counts["unordered_reductions"] += 1
        if op.startswith(("vfredosum.", "vfwredosum.")):
            counts["ordered_reductions"] += 1
        for key, prefix in (("vfma", ("vfmacc.", "vfmadd.")), ("vmul", "vfmul."), ("vadd", "vfadd."),
                            ("sfma", "fmadd.s"), ("smul", "fmul.s"), ("sadd", "fadd.s")):
            if op.startswith(prefix):
                counts[key] += 1
        memory = re.search(r"\((\w+)\)", args)
        vmem = memory and op.startswith(("vl", "vs"))
        if vmem:
            whole = re.fullmatch(r"v[ls][1248]r(?:e(?:8|16|32|64))?\.v", op)
            access = "loads" if op.startswith("vl") else "stores"
            counts[("whole_" if whole else "v") + access] += 1
            if op in ("vle32.v", "vse32.v"):
                counts[op] += 1
        if memory and memory[1] in stack:
            counts["stack_vmem" if vmem else "stack_scalar"] += 1

        # Local address provenance only. Drop aliases at a control transfer.
        if BRANCH.fullmatch(op) or op in ("jal", "jalr", "jr", "ret"):
            stack = {"sp"}
        elif (re.fullmatch(r"(?:[ats]\d+|ra|fp)", fields[0]) and
              op not in ("sb", "sh", "sw", "sd")):
            derived = op in ("add", "addi", "sub", "mv") and any(x in stack for x in fields[1:])
            stack.discard(fields[0])
            if derived:
                stack.add(fields[0])
    return counts


def loops(code):
    intervals = []
    indices = {ins.pc: i for i, ins in enumerate(code)}
    for end, ins in enumerate(code):
        if not BRANCH.fullmatch(ins.op):
            continue
        target = re.search(r"\b0x([0-9a-fA-F]+)", ins.args)
        if target and int(target[1], 16) < ins.pc:
            start = int(target[1], 16)
            require(start in indices, f"missing backward target {start:#x}")
            if any(FP_MUL.match(x.op) for x in code[indices[start]:end+1]):
                intervals.append((start, ins.pc))
    return [(a, b, "enclosing" if any(a <= x and y <= b and y-x < b-a for x, y in intervals)
             else "inner") for a, b in intervals]


def check_path(symbol, counts):
    _, shape, version = symbol.split("_")
    scalar_math = counts["sfma"] or (counts["smul"] and counts["sadd"])
    vector_math = counts["vfma"] or (counts["vmul"] and counts["vadd"])
    if version == "scalar":
        require(scalar_math and not counts["vector"] and not counts["vlenb_reads"],
                f"{symbol}: missing scalar FP32 or unexpected V")
    elif shape == "shortcol":
        require(scalar_math or vector_math, f"{symbol}: short-column arithmetic missing")
    else:
        require(counts["e32"] and counts["vle32.v"] and counts["vse32.v"] and vector_math,
                f"{symbol}: missing e32 configuration, FP32 load, update or store")


def inspect(path, linked, dimensions=None):
    symbol = path.stem
    _, shape, variant = symbol.split("_")
    obj = path.read_bytes()
    raw = text_section(obj, symbol)
    if linked is None:
        # The legacy archive keeps the individual traces of its verification
        # executable. Its separately linked board binary has different PCs.
        lines = path.with_suffix(".trace").read_text(encoding="ascii").splitlines()
        entry = re.match(r"\s*0x([0-9a-fA-F]+):", lines[0]) if lines else None
        require(entry, f"{symbol}: missing legacy translation")
        start, size = int(entry[1], 16), len(raw)
    else:
        start, size, lines = linked
    require(len(raw) == size, f"{symbol}: linked size differs from object, check relaxation")
    ir_bytes = path.with_suffix(".ir").stat().st_size
    require(ir_bytes, f"{symbol}: empty IR")
    elf = path.with_suffix(".elf").read_text(encoding="ascii")
    arch = re.search(r'Tag_RISCV_arch:\s*"([^"]+)"', elf)
    require("ELF64" in elf and "RISC-V" in elf and "double-float ABI" in elf and arch,
            f"{symbol}: bad ELF attributes")
    if variant == "scalar":
        require(not re.search(r"_v[0-9]|_zve|_zvl", arch[1]), f"{symbol}: vector attribute on scalar")
    else:
        require("_v1p0_" in arch[1] and "_zvl256b" in arch[1], f"{symbol}: missing V or Zvl256b")

    code = parse_asm(path.with_suffix(".asm").read_text(encoding="ascii"), symbol)
    offsets = {i.pc for i in code}
    require(size - code[-1].pc in (2, 4), f"{symbol}: incomplete .text disassembly")
    reached = parse_trace(lines, start, raw)
    require(all(i.pc in offsets for i in reached), f"{symbol}: code and translation addresses differ")
    for stream in (code, reached):
        check_path(symbol, metrics(stream))

    m, n, k = SHAPES[shape] if dimensions is None else dimensions
    prefix = dict(symbol=symbol, shape=shape, variant=variant, m=m, n=n,
                  k=k, object_bytes=len(obj), text_bytes=len(raw), ir_bytes=ir_bytes,
                  object_sha256=sha256(obj).hexdigest(), linked_address=hex(start))
    for low, high, scope in [(0, code[-1].pc, "symbol")] + loops(code):
        row = dict(prefix, scope=scope, begin=hex(low), end=hex(high))
        for label, stream in (("", code), ("trace_", reached)):
            counts = metrics(i for i in stream if low <= i.pc <= high)
            row.update({label + key: counts[key] for key in METRICS})
        yield row


DECISION = ("choice", "reason", "version", "lanes", "rows", "groups")
PLAN_FIELDS = ("split", *DECISION, "generation_ns", "peak_kib")


def check_decision(ir, plan):
    records = [line for line in ir.splitlines() if line.startswith("DECISION ")]
    expected = []
    if plan["request"] in VARIANTS[4:]:
        expected.append("DECISION " + " ".join(plan[key] for key in DECISION))
    require(records == expected, "generator decision and plans.csv differ")


def plan_fields(info, plan):
    if plan is None:
        return dict.fromkeys(PLAN_FIELDS, "")
    for key in ("shape", "m", "n", "k", "object_sha256", "text_bytes", "object_bytes"):
        require(plan.get(key) == str(info[key]), f"plans.csv {key} mismatch")
    require(all(plan.get(key) for key in PLAN_FIELDS), "missing plan metadata")
    request = info["variant"]
    require(plan.get("request") == request, "plan request mismatch")
    allowed = (request,) if request in VARIANTS[:4] else ("plain", *VARIANTS[4:7])
    require(plan["choice"] in allowed, "unexpected schedule choice")
    if request in VARIANTS[4:7]:
        require(plan["choice"] == ("plain" if info["n"] < 8 else request), "explicit tile changed")
    for key in ("lanes", "rows", "groups"):
        require(re.fullmatch("[0-9]+", plan[key]), f"bad {key}")
    for key in ("generation_ns", "peak_kib"):
        require(re.fullmatch("[1-9][0-9]*", plan[key]), f"bad {key}")
    index = list(SHAPES).index(info["shape"])
    split = "development" if index < 3 else "regression" if index < 6 else "heldout"
    require(plan["split"] == split, "incorrect dataset split")
    return {key: plan[key] for key in PLAN_FIELDS}


def load_plans(path, expected):
    with path.open(encoding="ascii", newline="") as source:
        reader = csv.DictReader(source, strict=True)
        fields = {"shape", "m", "n", "k", "request", "text_bytes", "object_bytes", "object_sha256",
                  *PLAN_FIELDS}
        header = reader.fieldnames or []
        require(set(header) == fields and len(header) == len(fields), "unexpected plans.csv header")
        rows = list(reader)
        require(all(None not in row and None not in row.values() for row in rows), "bad plans.csv row length")
    entries = {f"block_{r.get('shape')}_{r.get('request')}": r for r in rows}
    require(len(rows) == len(entries) and set(entries) == expected, "unexpected or duplicate plan rows")
    return entries, sha256(path.read_bytes()).hexdigest()


def audit(symbols, log, objects, historical):
    variants = VARIANTS[1:-1] if historical else VARIANTS
    shapes = list(SHAPES)[:6] if historical else list(SHAPES)
    expected = {f"block_{shape}_{variant}" for shape in shapes for variant in variants}
    files = {obj.stem: obj for obj in objects if obj.suffix == ".o"}
    require(set(files) == expected and len(files) == len(objects),
            f"expected {len(expected)} unique objects, missing {sorted(expected - set(files))}, "
            f"unexpected {sorted(set(files) - expected)}")
    linked = {} if historical else translations(symbols, log, expected)
    plans, digest = {}, ""
    if not historical and Path("plans.csv").is_file():
        plans, digest = load_plans(Path("plans.csv"), expected)
    schema = "legacy-block-code-v1" if historical else "selection-code-v1"
    rows = []
    failures = []
    for symbol in sorted(files):
        try:
            detail = list(inspect(files[symbol], linked.get(symbol)))
            plan = plan_fields(detail[0], plans.get(symbol))
            if plans:
                check_decision(files[symbol].with_suffix(".ir").read_text(encoding="utf-8"), plans[symbol])
        except (ValueError, struct.error) as exc:
            raise ValueError(f"{symbol}: {exc}") from exc
        if not historical:
            files[symbol].with_suffix(".trace").write_text("".join(linked[symbol][2]), encoding="ascii")
        rows.extend({"schema": schema, **row, "plans_sha256": digest, **plan} for row in detail)
        total = detail[0]
        if total["unordered_reductions"] or total["trace_unordered_reductions"]:
            failures.append(f"{symbol} static={total['unordered_reductions']} "
                            f"translated={total['trace_unordered_reductions']}")
    # Preserve the counters even on a strict-order violation for diagnosis.
    with Path("code.csv").open("w", encoding="ascii", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for message in failures:
        print(f"Unordered FP reduction in {message}")
    require(historical or not failures, f"{len(failures)} kernels violate strict reduction order")
    print(f"PASS: {schema} checked {len(expected)} functions and {len(rows)-len(expected)} loop ranges, "
          f"{len(failures)} functions with unordered reductions")


def self_test():
    from unittest import TestCase
    test = TestCase()
    assembly = """0000000000000000 <block_wide_plain>:
 0: vsetivli zero, 8, e32, m1, ta, mu
 4: addi a2, a2, 4
 8: vle32.v v2, (a0)
 c: vfmul.vf v3, fa1, v2
10: vfadd.vv v1, v1, v3
14: bne a2, a3, 0x8 <block_wide_plain+0x8>
18: addi a1, sp, 24
1c: vs1r.v v1, (a1)
20: vl1re8.v v1, (a1)
24: vse32.v v1, (a4)
28: vsetvli zero, zero, e64, m2, ta, mu
2c: bnez a0, 0x4 <block_wide_plain+0x4>
30: ret
"""
    code = parse_asm(assembly, "block_wide_plain")
    test.assertEqual(loops(code), [(8, 20, "inner"), (4, 44, "enclosing")])
    m = metrics(code)
    test.assertEqual([m[x] for x in ("instructions", "vloads", "vstores", "vmul", "vadd", "vfma",
                                     "vset", "vtype_changes", "whole_loads", "whole_stores", "stack_vmem")],
                     [13, 1, 1, 1, 1, 0, 2, 1, 1, 1, 2])
    check_path("block_wide_plain", m)
    test.assertRaises(ValueError, check_path, "block_wide_scalar", m)
    test.assertRaises(ValueError, check_path, "block_wide_plain", metrics(code[:4]))
    test.assertRaises(ValueError, parse_asm, assembly, "block_wide_tiled")
    for name in ("vfredusum.vs", "vfwredusum.vs", "vfredsum.vs"):
        bad = metrics(code + [Instruction(52, name, "v1, v2, v3")])
        test.assertEqual(bad["unordered_reductions"], 1)
    short = metrics([Instruction(0, "fmadd.s", "fa1, fa2, fa3, fa4")])
    check_path("block_shortcol_plain", short)
    check_path("block_wide_scalar", short)
    test.assertRaises(ValueError, check_path, "block_wide_plain", short)
    trace = ["0x00010000: c5047057 vsetivli zero,8,e32,m1,ta,mu\n"] * 2
    raw = bytes.fromhex("577004c5")
    test.assertEqual(len(parse_trace(trace, 0x10000, raw)), 1)
    test.assertRaises(ValueError, parse_trace, trace, 0x10000, bytes(4))
    test.assertRaises(ValueError, parse_trace, [], 0x10000, raw)
    test.assertRaises(ValueError, parse_trace, trace, 0x0ffff, raw)
    info = dict(shape="wide", variant="automatic", m=96, n=128, k=96, text_bytes=123,
                object_bytes=456, object_sha256="a"*64)
    plan = dict(shape="wide", request="automatic", m="96", n="128", k="96", text_bytes="123",
                object_bytes="456", object_sha256="a"*64, choice="r4g2", reason="selected",
                split="development", version="v1", lanes="8", rows="4", groups="2",
                generation_ns="12345", peak_kib="900")
    test.assertEqual(plan_fields(info, plan)["choice"], "r4g2")
    decision = "DECISION r4g2 selected v1 8 4 2\n"
    check_decision(decision, plan)
    test.assertRaises(ValueError, check_decision, "", plan)
    test.assertRaises(ValueError, check_decision, decision * 2, plan)
    for key in ("choice", "reason", "version", "lanes", "rows", "groups"):
        test.assertRaises(ValueError, check_decision, decision, {**plan, key: "changed"})
    for key, value in (("object_sha256", "b"*64), ("request", "r4g2"), ("text_bytes", "1"),
                       ("generation_ns", "-1"), ("peak_kib", "0"), ("k", "97"), ("choice", "automatic")):
        test.assertRaises(ValueError, plan_fields, info, {**plan, key: value})
    print("PASS: select-v1 symbol, translation, reduction, spill and loop checks")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--legacy-36", action="store_true", help="inspect a complete historical block-v1 kit")
    parser.add_argument("inputs", type=Path, nargs="*", help="symbols.txt translated.log block_*.o")
    args = parser.parse_args()
    if args.self_test:
        if args.legacy_36 or args.inputs:
            parser.error("use --self-test alone")
        self_test()
        return
    if len(args.inputs) < 3:
        parser.error("supply symbols.txt translated.log block_*.o")
    try:
        if args.legacy_36:
            audit(None, None, args.inputs, True)
        else:
            audit(args.inputs[0], args.inputs[1], args.inputs[2:], False)
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
