"""Verify entry to the linked scalar and vector variants on actual QEMU paths."""
from pathlib import Path
import re

symbols = {}
for line in Path("symbols.txt").read_text().splitlines():
    fields = line.split()
    if len(fields) == 4 and fields[2] == "T" and re.fullmatch(
            r"dynamic_(?:(?:product|scaled|distance)_(?:scalar|r4g2|r4g4|r6g2)|product_r3g2loop)", fields[3]):
        symbols[fields[-1]] = int(fields[0], 16)
if len(symbols) != 13 or len(set(symbols.values())) != 13:
    raise ValueError("expected thirteen distinct linked functions")
for bits in (0, 128, 256, 512):
    executed = set()
    with Path(f"{bits}.trace").open() as log:
        for line in log:
            match = re.match(r"\s*0x([\da-f]+):\s+[\da-f]+\s+(\S+)", line)
            if not match:
                continue
            pc, opcode = int(match[1], 16), match[2]
            if bits < 256 and opcode.startswith("v"):
                raise ValueError(f"unexpected {opcode} at VLEN={bits}")
            if bits == 0 and ("vlenb" in line or "0xc22" in line):
                raise ValueError("read vlenb on a device without V")
            executed.add(pc)
    seen = {name for name, pc in symbols.items() if pc in executed}
    expected = {name for name in symbols if bits >= 256 or name.endswith("_scalar")}
    if expected != seen:
        raise ValueError(f"VLEN={bits} mismatched execution {expected ^ seen}")
    print(f"PASS: dispatch VLEN={bits} {len(seen)} distinct AOT entries")
