"""Generate independent checked candidates and the static dispatch table."""
import csv
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
VARIANTS = "scalar plain tiled unrolled r4g2 r4g4 r6g2 automatic".split()


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def run(name, shape, mode, *, candidates=()):
    argv = [str(Path(sys.argv[1]).resolve()), name, *(shape[k] for k in "mnk"), mode, "--checked"]
    if mode == "search":
        require(candidates, "empty search")
        argv.extend(candidates)
    path = Path(name)
    ir = path.with_suffix(".ir")
    with ir.open("w") as out, path.with_suffix(".log").open("w") as err:
        before = time.monotonic_ns()
        pid = os.posix_spawn(argv[0], argv, os.environ, file_actions=[
            (os.POSIX_SPAWN_DUP2, out.fileno(), 1), (os.POSIX_SPAWN_DUP2, err.fileno(), 2)])
        _, status, usage = os.wait4(pid, 0)
        elapsed = time.monotonic_ns() - before
    status = os.waitstatus_to_exitcode(status)
    path.with_suffix(".exit").write_text(f"{status}\n")
    if status:
        print(ir.read_text()[-1800:], path.with_suffix(".log").read_text()[-1800:])
        raise RuntimeError(f"discard candidate {name}, exit {status}")

    obj = name + ".o"
    require(Path(obj + ".h").stat().st_size > 0, "missing generated header")
    elf = subprocess.check_output(["riscv64-linux-gnu-readelf", "-hA", obj], text=True)
    path.with_suffix(".elf").write_text(elf)
    for part in ("ELF64", "RISC-V", "double-float ABI"):
        require(part in elf, f"incorrect target for {name}")
    require(bool(re.search(r"Tag_RISCV_arch: .*_v1p0_.*zvl256b", elf)) == (mode != "scalar"),
            f"unexpected V target for {name}")
    if mode == "scalar":
        require(not re.search(r"_v[0-9]|_zve|_zvl", elf), "scalar has V")
    nm = subprocess.check_output(["riscv64-linux-gnu-nm", "-g", "-S", "--defined-only", obj],
                                 text=True)
    require(" halide_malloc" not in nm and " halide_do_par_for" not in nm, "duplicated runtime")
    size = int(re.search(r"\w+ ([0-9a-f]+) T " + name + "$", nm, re.M)[1], 16)
    with path.with_suffix(".asm").open("w") as asm:
        subprocess.run(["llvm-objdump-14", "-d", "--mattr=+m,+a,+f,+d,+c,+v", "--no-show-raw-insn",
                        "--section=.text." + name, obj], check=True, stdout=asm)
    choice, reason, version, lanes, rows, groups = mode, "control", "-", 0, 0, 0
    if mode not in VARIANTS[:4]:
        matches = re.findall(r"^DECISION ([\w-]+) ([\w-]+) ([\w-]+) (\d+) (\d+) (\d+)$",
                             ir.read_text(), re.M)
        require(len(matches) == 1, f"missing plan for {name}")
        choice, reason, version, lanes, rows, groups = matches[0]
        allowed = candidates if mode == "search" else VARIANTS[4:7] if mode == "automatic" else (mode,)
        require(choice in {"plain", *allowed} and lanes == "8", "bad plan")
        if mode not in ("automatic", "search"):
            require(choice == (mode if int(shape["n"]) >= 8 else "plain"), "explicit plan mismatch")
    return [choice, reason, version, lanes, rows, groups, size,
            Path(obj).stat().st_size, elapsed, usage.ru_maxrss, hashlib.sha256(Path(obj).read_bytes()).hexdigest()]


def main():
    source = (HERE / "shapes.csv").read_bytes().replace(b"\r\n", b"\n")
    require(hashlib.sha256(source).hexdigest() ==
            "6911deb6fc3833155801b6a7dc3aa77e413a6018bbd69144a698dff84ad92a68", "changed shapes")
    shapes = list(csv.DictReader(source.decode().splitlines()))
    entries = []
    plans = Path("plans.csv")
    with plans.open("x", newline="") as f, Path("selection.inc").open("x") as inc:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow("shape,m,n,k,split,request,choice,reason,version,lanes,rows,groups,"
                        "text_bytes,object_bytes,generation_ns,peak_kib,object_sha256".split(","))
        for item in shapes:
            symbols = []
            for mode in VARIANTS:
                symbol = f'block_{item["shape"]}_{mode}'
                print("Generating", symbol, flush=True)
                row = run(symbol, item, mode)
                writer.writerow([*item.values(), mode, *row])
                f.flush()
                symbols.append(symbol)
                inc.write(f'extern "C" int {symbol}(halide_buffer_t *, halide_buffer_t *, halide_buffer_t *);\n')
            entries.append('{"%s",%s,%s,%s,"%s",{%s}}' %
                           (item["shape"], item["m"], item["n"], item["k"], row[0], ",".join(symbols)))
        inc.write('constexpr int variants = 8;\n')
        inc.write('struct Shape { const char *name; int m, n, k; const char *choice; Kernel fn[variants]; };\n')
        inc.write('constexpr const char *names[] = {"' + '","'.join(VARIANTS) + '"};\n')
        inc.write("constexpr Shape shapes[] = {\n" + ",\n".join(entries) + "\n};\n")
        digest = hashlib.sha256(plans.read_bytes()).hexdigest()
        inc.write('constexpr const char *plans_digest = "' + digest + '";\n')
        print("select-v1 plans SHA256", digest)


if __name__ == "__main__":
    main()
