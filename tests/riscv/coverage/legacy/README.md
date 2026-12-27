# CPU portability inventory v1

The denominator is frozen before target execution at
`ce9bda60129c6f3de7189f99dec52468eb7633b8`. All 149 untagged entries in
`tests/test_list.txt` are required, even if the host fails. Each source triple
is hashed as UTF-8 with LF newlines and a NUL separator. The other 50 numbered
cases and their restoration conditions are listed individually in `cpu-v1.csv`.
Five MPI and eight GPU tests require other backends. 37 are outside baseline
CTest registration. `test_global.cpp` tests host compiler internals only,
`halideTest.cpp` directly calls Halide. Neither supplies a numbered CPU application
and wrapper. Review new test registrations explicitly and version the inventory.

The [LLVM 13 scalar workflow](../../README.md#extended-scalar-coverage)
uses the same frozen sources and oracles without the X100 patch. It
builds a separate set of host and RV64GC programs.

Run `python3 -I -B tests/riscv/coverage/legacy/run.py --check` for the manifest
and source adaptation check. After a clean X100 build run
`bash tests/riscv/extensions.sh legacy`. A host pass compiles the original
sources with the installed compiler, C++17, assertions and one Halide thread.
Then a fresh generator process per test emits a scalar RV64 Linux object.
Only the requested target changes. No compiler headers or shared compiler
library are needed on the board. The adapter uses Runtime::Buffer, removes
debug names, retains the original computations, seeds and comparison loops,
checks returned status and supplies exact extent and element comparisons.
It preserves both transposed input calls in 85. In 183 and 184 the generator
asserts that the schedule is illegal. The adapted drivers initialize the
input to 2 before their smoke call. These two cases check assertions and AOT
status only. All other 147 cases have numerical checks on the adapted path.

## Additional checks

The frozen comparison counts describe the original drivers. The derived
expected.txt contains 149 records, 150 AOT calls and 162 comparisons.
The --check command also prints its LF-normalized SHA-256. For the 22
cases below, run the original host driver first, then link its unchanged
host object to a copy of the stronger driver. Check successful output,
then test one missing write per affected buffer. Each of these 30 negative
runs restores a saved element **after** the real AOT call and must fail
with a comparison mismatch. The host test sources and logs stay in the
evidence directory. The board drivers contain no injection option.

| Case | Derivation from the numbered generator and original wrapper |
| --- | --- |
| 21 | The external function returns byte zero of the first buffer, initialized to 9. S1 writes 9 throughout the second buffer. Check both. |
| 22 | S0 and S1 are 1. S2 adds three ones. S3 doubles S2 and adds two ones. S4 adds one. Check all five outputs against 1, 1, 3, 8 and 9. |
| 23, 24 | S1 reads the fixed element S0(0, 1). S2 doubles S0, S3 adds another S0 and S4 adds one. All active dimensions equal 10. The outputs are 1, 1, 2, 3 and 4. |
| 53 | S2 computes 5 + 5 − 5. S3 computes 5 − 5 + 5 using a fixed S0 access. Verify the two independent outputs. |
| 55 | UInt8 interpolation between 0 and 1 with weight 5/255 rounds to 0. Preserve that reference and replace the original all-zero destination with a distinct marker. |
| 56, 58, 59 | Initialize the write-only destination before the clamped blur or the scheduled 15 × 2 / 5 calculation. Use the existing independent result. |
| 76, 77, 78, 79, 84 | Initialize fully written outputs of the typed variable, inlining and predecessor cases. The original checks for 5, 10, the index formula, the square and 11 remain in place. |
| 85 | Each matrix product starts at zero in its generator. Initialize O1 and O2 independently after computing the corresponding scalar reference. |
| 142, 143, 153, 154 | The generators write complete outputs derived from the input through their elementwise or projected block expressions. Keep the original destination values except where they coincide with the corresponding reference. |
| 155 | C_init resets each cell before the inner product. Keep the original random inputs and reference. Distinguish any preexisting output equal to the result. |
| 191 | The final schedule passes the generator's legality assertions. Use the original two phases and shared storage, initially all 2. For each interior point in row-major order sum the four neighbors and the current row's column 3. Then add 5 across the interior. Each store converts to UInt8. Check the untouched border too. |
| 196 | A factor of three is tagged on a nine-row loop. Verify every point from row 1 and column 3 onward equals 7, with the remaining border still 13. The injected omission is on row 8. |

For pure integer outputs the preparation helper picks a marker different
from the reference at each position. It reads prior values only for
initialized buffers. In-place updates and intentionally unwritten regions
retain their original data.

The runner checks both ELF files and runs the cross-linked tests with V
disabled in QEMU. Every phase has a log. A missing comparison, status error,
timeout, wrong ABI or incomplete suite fails the job. After verifying the
release and its manifest, run `bash legacy/run.sh` in the extracted board
directory on RV64GC Linux. The program requires Bash, grep and timeout.
The package never records or uploads hardware results.

## X100 retargeting

`bash tests/riscv/extensions.sh legacy legacy-x100` adds a third target to
the frozen set without modifying the v1 inventory. Each X100 generator
retains the source computation and schedule, including partial tiles and
explicit integer vector widths. Both the high-level generator and the
low-level object emitter receive a typed X100 target with NoRuntime. A
single separately generated RV64GC object supplies the Halide runtime.
The standalone driver is compiled for RV64GC without LTO.

For every executable, check LP64D, RVV 1.0, Zvl256b, the runtime definition,
and scalar startup and main. With V off or VLEN 128, require exit 77 before
the first call. At VLEN 256 and 512 require every AOT call and comparison.
`instructions.csv` separates static vector instruction counts from the
distinct PCs translated by QEMU at VLEN 256. Each count separates vector
setup from other instructions. Match the generated symbols and parallel
closures to the linked program, excluding the runtime and metadata. The
entry must be translated at 256 and none of these ranges may be translated
with V off or at 128. Check that cases 68, 72, 89 and 143 reach RVV bodies.
Other cases can legally scalarize. This is translation coverage on a fixed
input, without execution frequencies or a hardware speed estimate.

After verifying the application kit and its manifest, run
`taskset -c "$CPU" bash legacy-x100/run.sh` on an eligible X100. The board
runner requires exactly one VLEN 256 observation per process and the same
149 cases, 150 successful calls and 162 comparisons as the scalar suite.
