// Hand-written X100 RVV scheduling experiment, not Tiramisu-generated code.
// GCC 15, C++17, -O3 -march=rv64gcv_zvl256b -mabi=lp64d.
// Requires usable VLEN >= 256 and disjoint, contiguous row-major FP32 buffers.
#include <riscv_vector.h>

namespace {

// Each m1 vector holds eight FP32 columns, or the final three at N=67.
// RVV vector types are sizeless, so each accumulator has its own name.
template<int Rows, int Groups, int VL, int N, int K>
inline __attribute__((always_inline))
void tile(const float* __restrict__ a, const float* __restrict__ b,
          float* __restrict__ c) {
    static_assert(Rows == 4 || Rows == 6);
    static_assert(Groups == 1 || Groups == 2 || Groups == 4);
    static_assert(VL > 0 && VL <= 8 && (Groups == 1 || VL == 8));
    const auto zero = __riscv_vfmv_v_f_f32m1(0.0f, VL);
    auto c00 = zero, c01 = zero, c02 = zero, c03 = zero;
    auto c10 = zero, c11 = zero, c12 = zero, c13 = zero;
    auto c20 = zero, c21 = zero, c22 = zero, c23 = zero;
    auto c30 = zero, c31 = zero, c32 = zero, c33 = zero;
    auto c40 = zero, c41 = zero, c42 = zero, c43 = zero;
    auto c50 = zero, c51 = zero, c52 = zero, c53 = zero;

    // Every output follows the original K order. Share each B load across rows.
    for (int k = 0; k < K; ++k) {
        const float* bk = b + k * N;
        const auto b0 = __riscv_vle32_v_f32m1(bk, VL);
        vfloat32m1_t b1, b2, b3;
        if constexpr (Groups >= 2) b1 = __riscv_vle32_v_f32m1(bk + 8, VL);
        if constexpr (Groups == 4) {
            b2 = __riscv_vle32_v_f32m1(bk + 16, VL);
            b3 = __riscv_vle32_v_f32m1(bk + 24, VL);
        }

#define UPDATE_ROW(R) do {                                                     \
    const float x = a[(R) * K + k];                                          \
    c##R##0 = __riscv_vfmacc_vf_f32m1(c##R##0, x, b0, VL);                   \
    if constexpr (Groups >= 2)                                                \
        c##R##1 = __riscv_vfmacc_vf_f32m1(c##R##1, x, b1, VL);               \
    if constexpr (Groups == 4) {                                              \
        c##R##2 = __riscv_vfmacc_vf_f32m1(c##R##2, x, b2, VL);               \
        c##R##3 = __riscv_vfmacc_vf_f32m1(c##R##3, x, b3, VL);               \
    }                                                                         \
} while (false)
        UPDATE_ROW(0);
        UPDATE_ROW(1);
        UPDATE_ROW(2);
        UPDATE_ROW(3);
        if constexpr (Rows == 6) {
            UPDATE_ROW(4);
            UPDATE_ROW(5);
        }
#undef UPDATE_ROW
    }

#define STORE_ROW(R) do {                                                      \
    float* dst = c + (R) * N;                                                \
    __riscv_vse32_v_f32m1(dst, c##R##0, VL);                                 \
    if constexpr (Groups >= 2) __riscv_vse32_v_f32m1(dst + 8, c##R##1, VL);   \
    if constexpr (Groups == 4) {                                              \
        __riscv_vse32_v_f32m1(dst + 16, c##R##2, VL);                         \
        __riscv_vse32_v_f32m1(dst + 24, c##R##3, VL);                         \
    }                                                                         \
} while (false)
    STORE_ROW(0);
    STORE_ROW(1);
    STORE_ROW(2);
    STORE_ROW(3);
    if constexpr (Rows == 6) {
        STORE_ROW(4);
        STORE_ROW(5);
    }
#undef STORE_ROW
}

template<int Rows, int Width, int N, int K>
inline __attribute__((always_inline))
void row_block(const float* a, const float* b, float* c) {
    static_assert(Width == 16 || Width == 32);
    constexpr int tail = N % Width;
    static_assert(tail < 8, "Fixed shapes have at most one partial group");
    for (int j = 0; j < N - tail; j += Width)
        tile<Rows, Width / 8, 8, N, K>(a, b + j, c + j);
    if constexpr (tail != 0)
        tile<Rows, 1, tail, N, K>(a, b + (N - tail), c + (N - tail));
}

template<int Rows, int Width, int M, int N, int K>
__attribute__((noinline))
void gemm(const float* __restrict__ a, const float* __restrict__ b,
          float* __restrict__ c) {
    constexpr int full = M - M % Rows;
    static_assert(M == full || M - full == 4);
    for (int i = 0; i < full; i += Rows)
        row_block<Rows, Width, N, K>(a + i * K, b, c + i * N);
    // 64 rows with 6-row tiles leaves a final 4-row block.
    if constexpr (full < M)
        row_block<M - full, Width, N, K>(a + full * K, b, c + full * N);
}

template<int M, int N, int K>
void dispatch(int variant, const float* a, const float* b, float* c) {
    switch (variant) {
        case 0: return gemm<4, 16, M, N, K>(a, b, c);
        case 1: return gemm<4, 32, M, N, K>(a, b, c);
        case 2: return gemm<6, 16, M, N, K>(a, b, c);
        default: __builtin_trap();
    }
}

} // namespace

extern "C" void micro(int variant, int shape, const float* a, const float* b,
                      float* c) {
    switch (shape) {
        case 0: return dispatch<64, 64, 64>(variant, a, b, c);
        case 1: return dispatch<96, 128, 96>(variant, a, b, c);
        case 2: return dispatch<36, 67, 52>(variant, a, b, c);
        default: __builtin_trap();
    }
}
