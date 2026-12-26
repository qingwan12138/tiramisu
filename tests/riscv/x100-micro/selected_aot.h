#pragma once
// Compile this dispatcher for RV64GC / LP64D.
// Call on a pinned, verified X100 thread. Do not cache across thread or ISA changes.
// The buffer layout is A[K,M], B[N,K], C[N,M] in Halide dimension order.
#include "riscv_runtime.h"
#include "gemm_plain_scalar.o.h"
#include "gemm_plain_rvv.o.h"
#include "gemm_wide_plain_scalar.o.h"
#include "gemm_wide_plain_rvv.o.h"
#include "gemm_tail_unrolled_scalar.o.h"
#include "gemm_tail_plain_rvv.o.h"

namespace x100_local {
using Kernel = decltype(&gemm_plain_scalar);
struct Plan { Kernel scalar, rvv; };

inline Plan plan(int m, int n, int k) {
    if (m == 64 && n == 64 && k == 64) return {gemm_plain_scalar, gemm_plain_rvv};
    if (m == 96 && n == 128 && k == 96) return {gemm_wide_plain_scalar, gemm_wide_plain_rvv};
    if (m == 36 && n == 67 && k == 52) return {gemm_tail_unrolled_scalar, gemm_tail_plain_rvv};
    return {nullptr, nullptr};
}

// Returns null for an unknown shape. The caller handles the general case.
inline Kernel select(int m, int n, int k) {
    const auto p = plan(m, n, k);
    if (!p.scalar) return nullptr;
    return tiramisu::runtime::select_x100_kernel(p.scalar, p.rvv);
}
}  // namespace x100_local
