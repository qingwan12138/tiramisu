"""Exercise both low- and high-level retargeting, guards and ISA auditing."""
from pathlib import Path
import sys
from unittest import TestCase, main

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run


class Retarget(TestCase):
    def test_frozen(self):
        rows = run.checked()
        self.assertEqual(len(rows), 149)
        for row in rows:
            with self.subTest(case=row["id"]):
                base, driver = run.adapt(row)
                code, guarded = run.adapt(row, x100=True)
                self.assertIn("Halide::Target::RISCV", base)
                self.assertNotIn("rvv_bits()", driver)
                self.assertEqual(code.count("tiramisu::spacemit_x100_target()"), 1)
                self.assertEqual(code.count("Halide::Target::NoRuntime"), 1)
                self.assertEqual(guarded.count("rvv_bits()"), 1)
                self.assertLess(guarded.index("return 77;"), guarded.index("checked_aot("))
                self.assertEqual(guarded.count("checked_aot("), row["calls"])

    def test_elf(self):
        scalar = ("Class: ELF64\nMachine: RISC-V\nFlags: double-float ABI\n"
                  'Tag_RISCV_arch: "rv64i2p0_m2p0"')
        x100 = scalar[:-1] + '_v1p0_zve64d1p0_zvl256b1p0"'
        run.check_elf(scalar)
        run.check_elf(x100, x100=True)
        self.assertRaises(ValueError, run.check_elf, x100)
        for malformed in [scalar, x100.replace("v1p0", "v0p7"),
                          x100.replace("256", "128"), x100.replace("double", "single")]:
            self.assertRaises(ValueError, run.check_elf, malformed, x100=True)

    def test_assembly(self):
        header = "0000 <value>:\n   0:\tli\ta0,0\n   2:\tret\n"
        control = "   4:\tvsetivli\tzero,8,e32,m1,ta,ma\n"
        body = "   8:\tvle32.v\tv8,(a5)\n   c:\tvadd.vv\tv9,v8,v8\n"
        self.assertEqual(run.vector_counts(header), (0, 0))
        self.assertEqual(run.vector_counts(header + control), (1, 0))
        self.assertEqual(run.vector_counts(header + control + body), (1, 2))
        self.assertRaises(ValueError, run.vector_counts, "")
        self.assertRaises(ValueError, run.vector_counts, header + "   4:\t.insn\t4,0x02050407\n")
        self.assertRaises(ValueError, run.vector_counts, header + "   4:\t<unknown>\n")

    def test_paths(self):
        definitions = "0 T f\n0 T f_par_for_x\n0 T f_argv\n0 T f_metadata\n0 r data\n"
        symbols = "0100 0006 T f\n0200 0010 T f_par_for_x\n0120 0004 T runtime\n"
        entry = "0x00000100: b101 addi sp,sp,-16\n"
        setup = "0x00000200: c4887057 vsetivli zero,8,e32,m1,ta,mu\n"
        load = "0x00000204: 02068407 vle32.v v8,(a3)\n"
        foreign = "0x00000120: 02068407 vle32.v v8,(a3)\n"
        text, counts = run.kernel_path(definitions, symbols, entry + foreign + (setup + load) * 2)
        self.assertEqual(counts, (1, 1))
        self.assertEqual(text, entry + setup + load)
        self.assertEqual(run.kernel_path(definitions, symbols, entry + foreign), (entry, (0, 0)))
        for invalid in (foreign, setup + load, entry + load, entry + setup + load + load.replace("vle", "vse"),
                        entry + setup + load.replace("vle32.v", ".byte")):
            self.assertRaises(ValueError, run.kernel_path, definitions, symbols, invalid)
        for bad in ("", symbols * 2, symbols.replace("0200", "0104"), symbols.replace("0010", "0000")):
            self.assertRaises(ValueError, run.kernel_path, definitions, bad, entry)
        self.assertRaises(ValueError, run.kernel_path, definitions.replace("_argv", "_x"), symbols, entry)


if __name__ == "__main__":
    main()
