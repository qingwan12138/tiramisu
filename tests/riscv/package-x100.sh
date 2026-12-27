#!/usr/bin/env bash
# Package only kernels that have already passed rvv.sh in this build.
set -euo pipefail
export LC_ALL=C HL_NUM_THREADS=1
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
prefix=$(realpath "$1")
out=$(realpath "$2")
archive="$prefix/../x100-rvv1p0-vlen256.tar.gz"
{
    echo "Tiramisu $(git rev-parse HEAD)"
    echo "Halide $(git rev-parse HEAD:3rdParty/Halide)"
    echo "Halide patch $(git rev-parse HEAD:utils/rvv/halide14-x100.patch)"
    echo "ISL tree $(git rev-parse HEAD:3rdParty/isl)"
    echo "LLVM $(llvm-config-14 --version)"
    riscv64-linux-gnu-g++ --version
    qemu-riscv64 --version
    riscv64-linux-gnu-readelf -hA "$out/check_rvv" "$out/x100_compare" "$out/types/check_rvv_types" \
        "$out/stencil/check_stencil" "$out/edges/check_edges"
} > "$out/build-info.txt"
cp tests/riscv/{rvv_runner.cpp,rvv_sizes.h,x100_compare.cpp,x100_cases.h,run-x100.sh,X100.md} \
    tests/riscv/{report-x100.py,HANDOFF.zh-CN.md,rvv_types.cpp,rvv_edges.cpp,x100_example.cpp} \
    include/tiramisu/riscv_runtime.h LICENSE "$out/"
cp "$out/types/"{check_rvv_types,types-256.log,types-512.log} "$out/"
cp "$out/edges/"{check_edges,edges-256.log,edges-512.log} "$out/"
cp "$prefix"/include/{HalideRuntime.h,HalideBuffer.h} "$out/"
cp "$prefix/share/doc/Halide/LICENSE.txt" "$out/Halide-LICENSE.txt"
cd "$out"
chmod +x run-x100.sh
files=(check_rvv run-x100.sh build-info.txt rvv_runner.cpp rvv_sizes.h riscv_runtime.h HalideBuffer.h HalideRuntime.h
       LICENSE Halide-LICENSE.txt X100.md 256.log 512.log x100_compare x100_cases.h x100_compare.cpp
       compare-{0,128,256,512}.log report-x100.py HANDOFF.zh-CN.md
       check_rvv_types rvv_types.cpp types-256.log types-512.log
       check_edges rvv_edges.cpp edges-256.log edges-512.log)
objects=()
for kernel in rvv_add_i32 rvv_gemm_f32 rvv_2mm_f64; do
    files+=("$kernel".{o,o.h,asm,elf,trace})
    objects+=("$kernel.o")
done
widths=()
for kernel in rvv_add_i8 rvv_add_u16 rvv_add_i64; do
    cp "types/$kernel".{o,o.h,asm,elf,trace} .
    files+=("$kernel".{o,o.h,asm,elf,trace})
    widths+=("$kernel.o")
done
edges=()
for kernel in rvv_add_i32_{1,7,8,9,16,17} rvv_restored_tag rvv_fused_ok rvv_context_ok; do
    cp "edges/$kernel".{o,o.h} .
    files+=("$kernel".{o,o.h})
    edges+=("$kernel.o")
done
pairs=()
for kernel in gemm_{,wide_,tail_}{plain,tiled,unrolled}_{scalar,rvv}; do
    files+=("$kernel".{o,o.h,asm,elf})
    pairs+=("$kernel.o")
done
# The minimal dispatch example depends on just the two square GEMM objects.
riscv64-linux-gnu-g++ -std=c++17 -O2 -march=rv64gc -mabi=lp64d -static -I. \
    x100_example.cpp gemm_plain_scalar.o gemm_plain_rvv.o -pthread -ldl -lm -o x100_example
files+=(x100_example x100_example.cpp)
stencil=(check_stencil stencil.o stencil.o.h stencil.asm stencil.elf
         stencil_generator.cpp stencil_size.h stencil_check.cpp)
for file in "${stencil[@]}"; do cp "stencil/$file" .; done
files+=("${stencil[@]}")
sha256sum "${files[@]}" > SHA256SUMS
tar -czf "$archive" "${files[@]}" SHA256SUMS

# Verify the exact tarball and relink without any host build directories.
cd "$(mktemp -d)"
tar -xzf "$archive"
sha256sum -c SHA256SUMS
test -x run-x100.sh
test -x check_rvv
cpu=rv64,v=true,vext_spec=v1.0,vlen=256,elen=64
qemu-riscv64 -cpu "$cpu" ./check_rvv
riscv64-linux-gnu-g++ -std=c++17 -O2 -march=rv64gc -mabi=lp64d -static -I. \
    rvv_runner.cpp "${objects[@]}" -pthread -ldl -lm -o relinked
qemu-riscv64 -cpu "$cpu" ./relinked
qemu-riscv64 -cpu "$cpu" ./check_stencil
riscv64-linux-gnu-g++ -std=c++17 -O2 -march=rv64gc -mabi=lp64d -static -I. \
    stencil_check.cpp stencil.o -pthread -ldl -lm -o relinked_stencil
qemu-riscv64 -cpu "$cpu" ./relinked_stencil
rc=0
qemu-riscv64 -cpu rv64,v=false ./relinked_stencil || rc=$?
[[ $rc == 77 ]]
qemu-riscv64 -cpu "$cpu" ./check_rvv_types
riscv64-linux-gnu-g++ -std=c++17 -O2 -march=rv64gc -mabi=lp64d -static -I. \
    rvv_types.cpp "${widths[@]}" -pthread -ldl -lm -o relinked_types
qemu-riscv64 -cpu "$cpu" ./relinked_types
riscv64-linux-gnu-g++ -std=c++17 -O2 -march=rv64gc -mabi=lp64d -static -I. \
    rvv_edges.cpp "${edges[@]}" -pthread -ldl -lm -o relinked_edges
for program in check_edges relinked_edges; do
    for bits in 256 512; do
        qemu-riscv64 -cpu "rv64,v=true,vext_spec=v1.0,vlen=$bits,elen=64" "./$program" |
            grep -Fx 'PASS: 6 RVV lengths guarded at both ends'
    done
    for unsupported in rv64,v=false rv64,v=true,vext_spec=v1.0,vlen=128,elen=64; do
        rc=0
        qemu-riscv64 -cpu "$unsupported" "./$program" || rc=$?
        if [[ $rc != 77 ]]; then
            echo "Expected $program to skip on $unsupported, got exit $rc" >&2
            exit 1
        fi
    done
done
qemu-riscv64 -cpu "$cpu" ./x100_compare
riscv64-linux-gnu-g++ -std=c++17 -O2 -march=rv64gc -mabi=lp64d -static -I. \
    x100_compare.cpp "${pairs[@]}" -pthread -ldl -lm -o relinked_compare
qemu-riscv64 -cpu "$cpu" ./relinked_compare
qemu-riscv64 -cpu rv64,v=false ./relinked_compare
for bits in 0 128 256 512; do
    cpu=rv64,v=false
    if (( bits )); then cpu="rv64,v=true,vext_spec=v1.0,vlen=$bits,elen=64"; fi
    selected=scalar
    if (( bits >= 256 )); then selected=rvv; fi
    qemu-riscv64 -cpu "$cpu" ./x100_example | grep -Fx "PASS: application selected $selected"
done
sha256sum "$archive"
