"""Inspect named kernels, separately from runtime and argument wrappers."""
from pathlib import Path
import re
import sys


def require(ok, message):
    if not ok:
        raise ValueError(message)


def arithmetic(text, name):
    # A vectorized zero-fill can produce vset* + vse* without an arithmetic
    # reduction. StrictFloat also requires two rounding steps per multiply-add.
    for pattern in (r"\bvfmul\.v[fv]\b", r"\bvfadd\.v[fv]\b"):
        require(re.search(pattern, text), f"{name}: missing vector arithmetic {pattern}")
    require(not re.search(r"\b(?:v?f(?:n?m(?:add|sub|acc|sac))|vfw?red\w+)\.", text),
            f"{name}: contracted or horizontal floating-point reduction")


def audit(target, row):
    ident, outputs, depth, bits, second = row.split()
    outputs, depth, bits = int(outputs), int(depth), int(bits)
    name = f"oo_{target}_{ident}"
    base = Path(target) / name
    ir = base.with_suffix(".ir").read_text().split("Generated Halide Low Level IR:")[-1]
    widths = []
    lanes = 256 // bits
    if target == "x100":
        # A single loop covers all complete groups of the same width.
        shapes = [(outputs, depth)] + ([(depth, outputs)] if int(second) else [])
        for length, steps in shapes:
            if steps > 1:
                if length >= lanes:
                    widths.append(lanes)
                if length % lanes >= lanes // 2:
                    widths.append(lanes // 2)
    actual = re.findall(r"\bvectorized\s*\([^,]+,\s*0,\s*(\d+)(?:\s*-\s*0)?\s*\)", ir)
    require([int(w) for w in actual] == widths and ir.count("vectorized (") == len(widths),
            f"{name}: expected vector widths {widths}, got {actual}")
    if target == "host":
        return
    asm = base.with_suffix(".asm").read_text()
    require("<unknown>" not in asm, f"{name}: undecoded instructions")
    require(f"<{name}>:" in asm, f"{name}: missing symbol")
    if target == "rv64":
        require(not re.search(r"^\s*[a-f0-9]+:\s+v[a-z]", asm, re.M), f"{name}: scalar contains V")
    elif widths:
        parts = asm.split(f"Disassembly of section .text.{name}:")
        require(len(parts) == 2, f"{name}: missing unique text section")
        text = parts[1].split("Disassembly of section ")[0]
        arithmetic(text, name)
        require(re.search(r"\bvseti?vli\b", text) and f"vse{bits}.v" in text,
                f"{name}: missing vector configuration or output store")


if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        valid = "vfmul.vf v3,v8,ft0\nvfadd.vv v3,v3,v4"
        arithmetic(valid, "valid")
        for example in ("vmv.v.i v1,0\nvse32.v v1,(a0)", valid + "\nvfredusum.vs v1,v2,v3",
                        valid + "\nvfmacc.vv v1,v2,v3", valid + "\nfmadd.s ft0,ft1,ft2,ft3"):
            try:
                arithmetic(example, "expected failure")
            except ValueError:
                continue
            raise SystemExit("unexpected vector audit success")
    elif len(sys.argv) == 3 and sys.argv[1] == "--trace":
        arithmetic(Path(sys.argv[2]).read_text(), "linked QEMU execution")
    elif len(sys.argv) == 1:
        rows = Path("cases.txt").read_text().splitlines()
        require(len(rows) == len({r.split()[0] for r in rows}) == 16, "case count")
        for arch in ("host", "rv64", "x100"):
            for item in rows:
                audit(arch, item)
        print("PASS: ordered output IR widths, scalar isolation and RVV arithmetic")
    else:
        raise SystemExit("usage: audit.py [--self-test | --trace LOG]")
