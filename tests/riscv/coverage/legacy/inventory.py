"""Freeze the numbered tests at the start of the RV64 portability campaign."""
import csv
import hashlib
import io
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
TESTS = HERE.parents[2]
BASE = "ce9bda60129c6f3de7189f99dec52468eb7633b8"


def clean(source):
    # The historical inputs have no raw strings or URL literals in expressions.
    return re.sub(r"//[^\n]*|/\*.*?\*/", "", source, flags=re.S)


def inputs(number):
    return [TESTS / f"{stem}_{number}.{ext}" for stem, ext in
            (("test", "cpp"), ("wrapper_test", "cpp"), ("wrapper_test", "h"))]


def frozen():
    rows = []
    registered = {s.split("[")[0]: s for s in
                  (TESTS / "test_list.txt").read_text().splitlines()}
    sources = sorted((int(p.stem[5:]), p.stem[5:]) for p in TESTS.glob("test_*.cpp")
                     if p.stem[5:].isdigit())
    if [i for i, _ in sources] != list(range(1, 200)) or len(registered) != 162:
        raise RuntimeError("Update the inventory explicitly after reviewing new sources")
    for _, key in sources:
        names = inputs(key)
        data = [p.read_text(encoding="utf8") for p in names]
        gen, wrapper, header = map(clean, data)
        identity = hashlib.sha256("\0".join(data).encode()).hexdigest()
        tag = registered.get(key, "")
        category = "portable"
        excluded = ""
        restore = ""
        if not tag:
            category = "unregistered"
            excluded = "outside baseline CTest list"
            restore = "restore upstream generator and wrapper then register in test_list"
        elif "[" in tag:
            category = "external"
            excluded = tag[tag.index("["):]
            restore = "enable matching external runtime and test target separately"
        ops = re.findall(r"(?:\.|->|::)(\w+)\s*\(", gen)
        schedule = ",".join(sorted(set(ops) - {
            "string", "init", "var", "expr", "computation", "get_buffer", "get",
            "gen_time_space_domain", "gen_isl_ast", "gen_halide_stmt", "set_arguments",
            "set_default_tiramisu_options", "get_implicit_function", "dump_halide_stmt"}))
        types = ",".join(sorted(set(re.findall(r"Buffer\s*<\s*(\w+)", wrapper))))
        note = re.search(r'#define\s+TEST_NAME_STR\s+"([^"]+)"', header)
        symbol = re.search(r"\bint\s+(\w+)\s*\(\s*halide_buffer_t", header)
        semantic = note[1] if note else symbol[1] if symbol else f"test_{key}"
        comparisons = len(re.findall(r"\bcompare_buffers\s*\(", wrapper))
        calls = len(re.findall(r"^\s*\w+\s*\([^;]*?\.raw_buffer\(\)[^;]*\);",
                               wrapper, flags=re.M))
        if category == "portable":
            if not calls or (not comparisons and key not in {"183", "184", "191", "196"}):
                raise RuntimeError(f"review wrapper {key}")
            if key in {"183", "184", "191"}:
                oracle = "generator assertions + AOT status"
            elif key == "196":
                oracle = "AOT status + added interior/untouched border"
            else:
                oracle = "original wrapper equality + AOT status"
        else:
            oracle = "-"
        rows.append(dict(id=key, source="+".join(p.name for p in names),
                         category=category, semantic=semantic, dtype=types,
                         schedule=schedule, oracle=oracle, comparisons=comparisons,
                         calls=calls, seed="libc default 1" if "rand(" in wrapper else "fixed",
                         targets="host,rv64gc" if not excluded else "-",
                         exclusion=excluded, restore=restore, sha256=identity))
    if sum(r["category"] == "portable" for r in rows) != 149:
        raise RuntimeError("The frozen denominator changed")
    out = io.StringIO()
    writer = csv.DictWriter(out, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue(), rows


def checked():
    text, rows = frozen()
    if (HERE / "cpu-v1.csv").read_text(encoding="utf8") != text:
        raise ValueError("Sources or applicability changed. Review and version the inventory.")
    return [r for r in rows if r["category"] == "portable"]


if __name__ == "__main__":
    if sys.argv[1:] == ["--freeze"]:
        with (HERE / "cpu-v1.csv").open("x", encoding="utf8", newline="") as f:
            f.write(frozen()[0])
    print(f"cpu-v1 {len(checked())}/199 eligible, base {BASE}")
