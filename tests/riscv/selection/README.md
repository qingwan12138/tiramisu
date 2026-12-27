# Opt-in static selection experiment v1

Freeze this directory and the installed planner before timing. The three
development and three regression shapes are historical. The other five
shapes in `shapes.csv` are held out from tuning. Promote any shape used to
fix a defect to regression and replace it before making holdout claims.

All variants request StrictFloat and run the same ordered FP32 product
and Halide C ABI. Check cancellation at both ends of the K loop. The
scalar control uses RV64GC. The other seven use the X100 target. Compare
the original i,k,j schedule, 4x4 tiled and tile-unrolled versions, three
explicit requests (4x2, 4x4, 6x2 groups) and a separately generated
automatic choice. The static score in `register_plan.h` is the only
selector. It does not read the test name, held-out time, or an offline
cache. Unchanged requests execute the plain schedule on the requested
target. A rejected or failed build is never timed. The driver checks guards,
read-only inputs, exact dyadic inputs and a forward error bound for
fractional inputs twice before timing.

Use a pinned X100 VLEN 256 CPU and HL_NUM_THREADS=1. After verifying the kit,
run `taskset -c "$cpu" ./select_compare` then six separate processes with
`--measure`. Preserve each CSV, stderr, exit status and surrounding load.
Each invocation warms each variant three times, runs 24 balanced Latin
square rounds and measures 16 calls per batch. Report one speed ratio
per round from matching batches, then median and MAD inside each process.
Aggregate the process medians with equal weights. Choose a *single* fastest
old schedule per shape from plain, tiled and unrolled by median time over
the first three processes. Freeze it before analyzing the second three.
Keep every sample. Compare with the plain schedule separately. Report all
degradations, including short requests that fall back.

Default enablement requires full correctness, a speedup over both references
in every independent run, and a gain exceeding twice both the median
within-process ratio MAD and the between-process MAD in each half. Require
this on every shape including the holdout set. Otherwise keep the original
default. This is a conservative engineering threshold, not a confidence
interval. Results in this harness do not combine with block-v1 or the
handwritten intrinsic experiment. No hardware results are stored in git.

Run the installed example with `bash tests/riscv/extensions.sh selection`
after the X100 and block builds. In the verified board package, run the
binary from the selection directory, keep logs separate, and use the matching
reporter on the workstation. Freeze the old choice before collecting runs 4–6.

~~~bash
python3 -I report-select.py --commit "$sha" --cpu "$cpu" --freeze fixed.json 1.csv 2.csv 3.csv
python3 -I report-select.py --commit "$sha" --cpu "$cpu" --frozen fixed.json {1..6}.csv > report.csv
python3 -I report-select.py --commit "$sha" --cpu "$cpu" --by-process --frozen fixed.json {1..6}.csv > processes.csv
~~~

The reporter reads the matching plans.csv next to the script by default.
Use --plans to name a separate verified copy. It checks all 88 requests,
policy versions, tile dimensions, choices, build metrics and object digests.
Each raw file must contain exactly 2,112 batches in the expected order.
Keep the CPU, kernel and governor fixed and known for both phases. Repeated
run IDs and repeated full timing series are rejected across both phases.
Supply files in chronological order from a single boot. Each new
monotonic start must be at least the previous start plus the sum of
that process's disjoint batch durations.
Keep fixed.json unchanged. It records the three initial file digests,
environment, plan digest and fastest old schedule per shape.

The default CSV uses first and retest in the phase column. The optional
--by-process report uses the run ID there and reports each process's
median and within-process MAD. Its between-process MAD is zero by
construction. A per-process passes flag is only a diagnostic. The
two-phase timing decision appears on stderr of the default report.
Latency change is 100 times the reciprocal paired speedup minus 100.
Positive values indicate a regression. For the worst process apply the
same formula to worst_process, the smallest process median speedup.

The CSV alone cannot establish hardware provenance, the order of the
experiments or successful correctness checks. Verify the package digest,
the zero exit status and the matching stderr from every process. Require
all 88 named checks and the final marker with the expected plan digest.
Retain the host and board environment records separately. A timing
threshold alone cannot authorize a default change.

The CI evidence archive includes `plans.csv` (object/text bytes, generation
time in nanoseconds and generator peak RSS in KiB per object), the plan
diagnostics, assembly and loop counts in `code.csv`. Generation times include
process start and IR output. They are build observations, never kernel timings.
