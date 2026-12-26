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

Run `python3 -I -B tests/riscv/coverage/legacy/run.py --check` for the manifest
and source adaptation check. After a clean X100 build run
`bash tests/riscv/extensions.sh legacy`. A host pass compiles the original
sources with the installed compiler, C++17, assertions and one Halide thread.
Then a fresh generator process per test emits a scalar RV64 Linux object.
Only the requested target changes. No compiler headers or shared compiler
library are needed on the board. The adapter uses Runtime::Buffer, removes
debug names, retains the original computations, seeds and comparison loops,
checks returned status and supplies exact extent and element comparisons.
It preserves both transposed input calls in 85. In 183/184 inputs are filled
before the adapted smoke call. These two and 191 have compiler legality
assertions, with no numeric reference. 196 gains an interior / untouched
border check on the adapted path. The same check also runs on its original
host object after executing the unmodified driver. That generator directly
tags a nine-row loop with an unroll factor of three. Using the factor as
the extent would silently drop six rows. Keep the full loop if the requested
factor cannot be proven to match its extent.

The runner checks both ELF files and runs the cross-linked tests with V
disabled in QEMU. Every phase has a log. A missing comparison, status error,
timeout, wrong ABI or incomplete suite fails the job. After verifying the
release and its manifest, run `bash legacy/run.sh` in the extracted board
directory on RV64GC Linux. The program requires Bash, grep and timeout.
The package never records or uploads hardware results.
