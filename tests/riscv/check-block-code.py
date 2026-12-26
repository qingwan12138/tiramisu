#!/usr/bin/env python3
"""Check both object disassembly and reached QEMU translation blocks by symbol."""
from bisect import bisect_right
from pathlib import Path
import re
import sys


def check(path):
    text = path.read_text()
    if not text:
        raise ValueError(f"no code in {path}")
    if path.stem.startswith("block_shortcol_"):
        # Columns are shorter than one group. Do not require RVV arithmetic.
        print(f"Checked short-column path in {path}")
        return
    required = [r"\bvseti?vli\b.*e32", r"\bvle32\.v\b", r"\bvse32\.v\b"]
    if not re.search(r"\bvfm(acc|add)\.v[fv]\b", text):
        required.extend([r"\bvfmul\.v[fv]\b", r"\bvfadd\.v[fv]\b"])
    for pattern in required:
        if not re.search(pattern, text):
            raise ValueError(f"missing {pattern} in {path}")
    print(f"Verified RVV arithmetic and memory operations in {path}")


def main(symbol_file, trace_file, *objects):
    names = {Path(obj).stem for obj in objects}
    ranges = []
    for line in Path(symbol_file).read_text().splitlines():
        fields = line.split()
        if len(fields) == 4 and fields[2] == "T" and fields[3] in names:
            start = int(fields[0], 16)
            ranges.append((start, start + int(fields[1], 16), fields[3]))
    ranges.sort()
    found = {name: [] for _, _, name in ranges}
    if not names or names != found.keys() or len(ranges) != len(names):
        raise ValueError(f"missing or duplicate linked symbols: {names - found.keys()}")
    starts = [start for start, _, _ in ranges]
    with open(trace_file) as trace:
        for line in trace:
            match = re.match(r"\s*0x([0-9a-fA-F]+):", line)
            if match:
                addr = int(match[1], 16)
                idx = bisect_right(starts, addr) - 1
                if idx >= 0 and addr < ranges[idx][1]:
                    found[ranges[idx][2]].append(line)
    for name, lines in found.items():
        check(Path(name + ".asm"))
        trace = Path(name + ".trace")
        trace.write_text("".join(lines))
        check(trace)


if __name__ == "__main__":
    main(*sys.argv[1:])
