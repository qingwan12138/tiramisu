// Reserve virtual address ranges only. Each operand touches a few pages.
#include <HalideRuntime.h>
#include <tiramisu/riscv_runtime.h>
#include <sys/mman.h>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <cstdio>
#if defined(__riscv)
#include <sys/auxv.h>
#include "large_copy_rv64.o.h"
#include "large_folded_rv64.o.h"
#include "large_symbolic_rv64.o.h"
#include "large_past_rv64.o.h"
#include "large_quotient_rv64.o.h"
#include "large_muldiv_rv64.o.h"
#include "large_remainder_rv64.o.h"
#include "large_negativeq_rv64.o.h"
#if defined(TEST_RVV)
#include "large_copy_x100.o.h"
#include "large_folded_x100.o.h"
#include "large_symbolic_x100.o.h"
#include "large_past_x100.o.h"
#include "large_quotient_x100.o.h"
#include "large_muldiv_x100.o.h"
#include "large_remainder_x100.o.h"
#include "large_negativeq_x100.o.h"
#endif
#else
#include "large_copy_host.o.h"
#include "large_folded_host.o.h"
#include "large_symbolic_host.o.h"
#include "large_past_host.o.h"
#include "large_quotient_host.o.h"
#include "large_muldiv_host.o.h"
#include "large_remainder_host.o.h"
#include "large_negativeq_host.o.h"
#endif

constexpr int side = 65536;
constexpr size_t pivot = size_t{1} << 31;
constexpr size_t space = pivot + size_t{side} * (side + 4);

struct view {
    uint8_t *start;
    halide_dimension_t dims[2] = {{0, side, 1, 0}, {0, side, side, 0}};
    halide_buffer_t buffer{};
    view() {
        start = static_cast<uint8_t *>(mmap(nullptr, space, PROT_READ | PROT_WRITE,
                                              MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0));
        if (start == MAP_FAILED) return;
        buffer.host = start + pivot;
        buffer.dimensions = 2;
        buffer.dim = dims;
        buffer.type = halide_type_of<uint8_t>();
    }
    ~view() {
        if (start != MAP_FAILED) munmap(start, space);
    }
    view(const view &) = delete;
    view &operator=(const view &) = delete;
};

using access_fn = int (*)(halide_buffer_t *, halide_buffer_t *, halide_buffer_t *);

bool affine(halide_buffer_t src, halide_buffer_t dst, access_fn fn,
            int32_t base, int32_t extent, int64_t (*reference)(int64_t)) {
    int32_t args[2] = {base, extent};
    halide_dimension_t pd{0,2,1,0}, sd{0,extent,1,0}, dd{0,32,1,0};
    halide_buffer_t param{};
    param.host = reinterpret_cast<uint8_t *>(args);
    param.type = halide_type_of<int32_t>();
    param.dimensions = src.dimensions = dst.dimensions = 1;
    param.dim = &pd;
    src.dim = &sd;
    dst.dim = &dd;
    for (int repeat : {0,1}) {
        args[0] = base + repeat;
        for (int i = 0; i < 32; ++i) {
            const int64_t index = reference(int64_t(args[0]) + i);
            if (index < 0 || index >= extent) return false;
            src.host[index] = uint8_t(index % 239 + repeat + 1);
            dst.host[i] = 250;
        }
        dst.host[32] = 251;
        if (fn(&param, &src, &dst) || dst.host[32] != 251) return false;
        for (int i = 0; i < 32; ++i) {
            const int64_t index = reference(int64_t(args[0]) + i);
            const int expected = int(index % 239 + repeat + 1);
            if (dst.host[i] != expected) {
                std::fprintf(stderr, "t=%d index=%lld expected=%d actual=%u\n",
                             args[0]+i, (long long)index, expected, unsigned(dst.host[i]));
                return false;
            }
        }
    }
    return true;
}

int main(int argc, char **argv) {
    static_assert(sizeof(void *) == 8, "Requires a 64-bit address space");
    if (argc != 1) {
        if (argc != 2 || std::strcmp(argv[1], "--expect-no-v")) return 2;
#if defined(__riscv) && !defined(TEST_RVV)
        // Check the ISA exposed by QEMU, even if the thread cannot use V.
        const unsigned long hwcap = ::getauxval(AT_HWCAP);
        if (!(hwcap & (1ul << ('I' - 'A')))) return 1;
        if (hwcap & (1ul << ('V' - 'A'))) return 77;
#else
        return 2;
#endif
    }
#if defined(__riscv)
#if defined(TEST_RVV)
    if (tiramisu::runtime::rvv_bits() < 256) return 77;
    auto run = large_copy_x100;
    auto folded = large_folded_x100;
    auto symbolic = large_symbolic_x100;
    auto past = large_past_x100;
    access_fn maps[] = {large_quotient_x100, large_muldiv_x100, large_remainder_x100, large_negativeq_x100};
#else
    auto run = large_copy_rv64;
    auto folded = large_folded_rv64;
    auto symbolic = large_symbolic_rv64;
    auto past = large_past_rv64;
    access_fn maps[] = {large_quotient_rv64, large_muldiv_rv64, large_remainder_rv64, large_negativeq_rv64};
#endif
#else
    auto run = large_copy_host;
    auto folded = large_folded_host;
    auto symbolic = large_symbolic_host;
    auto past = large_past_host;
    access_fn maps[] = {large_quotient_host, large_muldiv_host, large_remainder_host, large_negativeq_host};
#endif
    view a, b;
    if (!a.buffer.host || !b.buffer.host) { std::perror("mmap"); return 2; }
    int32_t width = side;
    halide_dimension_t dim{0, 1, 1, 0};
    halide_buffer_t param{};
    param.host = reinterpret_cast<uint8_t *>(&width);
    param.type = halide_type_of<int32_t>();
    param.dimensions = 1;
    param.dim = &dim;
    for (int mode : {0, 1, 2, 3}) for (int repeat : {0, 1}) {
        width = mode == 2 ? side - repeat : side;
        for (auto *view : {&a, &b}) {
            view->dims[0].extent = view->dims[1].stride = width;
            view->dims[1].extent = mode == 3 ? side + 4 : side;
        }
        const size_t src_row = size_t(mode == 3 ? side + 1 : side / 2 + 1) * width;
        const size_t dst_row = src_row + width;
        for (int i = 0; i < 33; ++i) {
            a.buffer.host[src_row+i] = 5 + 3*i + repeat;
            a.start[src_row-pivot+i] = 190;
            b.buffer.host[dst_row+i] = 233;
            b.start[dst_row-pivot+i] = 117;
        }
        const int code = mode == 2 ? symbolic(&param, &a.buffer, &b.buffer)
                                 : (mode == 3 ? past : mode ? folded : run)(&a.buffer, &b.buffer);
        if (code != 0) return 3;
        for (int i = 0; i < 33; ++i) {
            const int expected = i == 32 ? 233 : 5 + 3*i + repeat;
            if (b.buffer.host[dst_row+i] != expected || b.start[dst_row-pivot+i] != 117) {
                std::fprintf(stderr, "wide index mismatch mode=%d lane=%d expected=%d actual=%u prefix=%u\n",
                             mode, i, expected, unsigned(b.buffer.host[dst_row+i]),
                             unsigned(b.start[dst_row-pivot+i]));
                return 4;
            }
        }
    }
    std::puts("PASS: 64-bit dense offsets, literal, folded and symbolic, untouched prefix and end");
    if (!affine(a.buffer, b.buffer, maps[0], 33554432, 16777344, [](int64_t t) { return t/2; }) ||
        !affine(a.buffer, b.buffer, maps[1], 100000, 65536, [](int64_t t) { return (30011*t)/65537; }) ||
        !affine(a.buffer, b.buffer, maps[2], 100000, 65537, [](int64_t t) { return (30011*t)%65537; }) ||
        !affine(a.buffer, b.buffer, maps[3], -700000, 65536,
                [](int64_t t) { return 100003 + t/7 - (t%7 < 0); }))
        return 5;
    std::puts("PASS: exact affine quotient, product, remainder, negative floor and 4 GiB alias");
}
