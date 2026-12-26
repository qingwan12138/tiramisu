# Instruction evidence for the static selection experiment

Use the exact verification executable that generated the QEMU log. The board
executable is a separate link and may assign different addresses to every
function. With Python 3.9 or newer, run from the directory containing the
88 kernels and their matching .asm, .elf and .ir files.

~~~bash
python3 -I check-code.py --self-test
riscv64-linux-gnu-nm -S --defined-only "$VERIFY" > symbols.txt
qemu-riscv64 -cpu rv64,v=true,vext_spec=v1.0,vlen=256,elen=64 \
    -d in_asm -D translated.log "$VERIFY"
python3 -I check-code.py symbols.txt translated.log block_*.o
~~~

Use a new output directory for each build. Generate each object's .elf
record using riscv64-linux-gnu-readelf -hA. Generate just its named code
section with llvm-objdump-14 -d --mattr=+m,+a,+f,+d,+c,+v
--no-show-raw-insn --section=.text.SYMBOL. Keep the object, IR, symbol
table and log with the resulting SYMBOL.trace files and code.csv.

The checker requires all eleven shapes from shapes.csv and all eight
variants. It checks RV64 little-endian relocatable ELF, LP64D, target
attributes, a unique non-overlapping linked range for each function and a
translated function entry. For these pinned builds the kernel section
size must match its linked symbol. The checker compares translated
instruction words at symbol-relative offsets to the object's bytes except
for relocated AUIPC and JALR instructions. Changes to instruction layout
during linking require a new linked disassembly and a corresponding audit
before reuse. A mismatch fails the current check.

Both the object and the QEMU records must contain the expected arithmetic.
Scalar code must use scalar FP32 arithmetic and contain no V mnemonics or
vlenb read. The X100 variants require e32 configuration, vector loads,
stores and either vector FMA or separate multiply and add. For shortcol
only arithmetic is required. An unchanged schedule may still use V.
The select-v1 kernels have only one reduction axis, K. The checker rejects
any unordered floating-point horizontal sum in the new experiment,
including widening forms and legacy instruction aliases. It preserves the
counts in code.csv for diagnosis. A zero count alone cannot prove
operation order. Also check the IR, cancellation cases, differential
results and numerical bounds.

## Reading selection-code-v1

Each CSV row identifies the object digest, symbol, shape, variant, linked
base address and file sizes. object_bytes includes metadata and relocation
records. text_bytes is the individual kernel's executable section. ir_bytes
includes any generator output captured with the IR.

When plans.csv is present in the working directory, the selection audit
checks its complete column and key sets, request, split, dimensions,
allowed choices, positive generation time and memory usage, object SHA-256,
and object and symbol sizes. For each explicit tile and automatic request,
the six decision fields must match the generator's DECISION line in the
corresponding .ir file. Control variants omit that line. It includes the manifest
digest, selected schedule, reason, planner version, lanes, tile parameters,
generation time in nanoseconds and peak KiB on every matching row. These
generation costs apply once per object. Standalone audits without the
manifest leave those fields empty.

| Field | Interpretation |
| --- | --- |
| scope | symbol covers one complete function. inner is an arithmetic backward branch with no smaller arithmetic loop inside. enclosing contains at least one smaller such interval. |
| begin, end | Inclusive hexadecimal instruction offsets from the symbol start. The loop end is the branch itself. |
| instructions, vector | Total instructions and instructions whose mnemonic starts with v. |
| vloads, vstores | Vector memory operations excluding whole-register transfers. Stores can include temporary or output data. |
| vfma, vmul, vadd | Vector floating-point fused multiply-add, multiply and add counts. |
| sfma, smul, sadd | Corresponding scalar FP32 counts. |
| vset, vtype_changes | Configuration instructions and changes in consecutive known SEW, LMUL and policy fields in address order. A VL-only change contributes to vset. |
| whole_loads, whole_stores | Whole-register vector transfers including register-group forms. |
| stack_vmem, stack_scalar | Vector and other memory operands based on sp or a locally derived alias. |
| vlenb_reads | CSR reads often used to size a variable vector stack frame. |
| unordered_reductions, ordered_reductions | Floating-point horizontal sum instructions, including widening forms. |

Unprefixed counters are static. The trace_ counters cover distinct QEMU
translation addresses within the same interval. Repeated translations of
the same instruction count once. Translation establishes which code QEMU
encountered during the functional run. Execution counts, cycle costs,
branch frequencies and actual hardware measurements require separate
evidence.

Inspect inner rows first when comparing accumulator reuse and stores in
a reduction. A branch qualifies if the inclusive range to its backward
target contains a scalar or vector floating-point multiply or FMA. This
heuristic also finds tails and column loops. Fully unrolled arithmetic can
appear only in a symbol or enclosing row. Ranges overlap, so use just the
symbol rows for whole-function totals. Check the loop identity against the
IR before inferring which axis it implements.

Stack provenance tracks local add, addi, sub and mv address formation from
sp, then drops aliases at control transfers and resets at range boundaries.
Stack accesses include saved registers. Whole-register transfers can be
intentional, and aliases computed outside a loop may be missed. Correlate
the stack and transfer counts with vlenb reads and the disassembly before
calling an access a spill. Likewise, the vtype metric follows address
order and cannot account for dynamic control flow or the loop backedge.

## Historical audit

For a separately verified original block-v1 archive, enter its extracted
directory and run

~~~bash
python3 -I /path/to/check-code.py --legacy-36 block_*.o
~~~

This read-only inspection of the old objects uses the bundled per-symbol
verification traces and writes legacy-block-code-v1 rows to a new code.csv.
The first recorded address anchors the historical symbol. The archive
omits the verification executable's complete symbol table. This mode
reports unordered sums without imposing the newer StrictFloat gate.
The historical schema cannot qualify a select-v1 build.
