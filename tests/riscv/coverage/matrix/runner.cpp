// No compiler or Halide host library is linked into this caller.
#include <tiramisu/riscv_runtime.h>
#include <type_traits>
#include "guard.h"
#include "spec.h"
#include "order.h"
#include "kernels.inc"

#if defined(__x86_64__) && !defined(__riscv)
#include <cpuid.h>
#include <signal.h>
#include <ucontext.h>

namespace {
// Probe from the baseline caller, before invoking any native AOT function,
// including its metadata entry point. XGETBV needs OSXSAVE in CPUID.1:ECX.
int host_capabilities() {
    unsigned a, b, c, d;
    for (const auto leaf : {1U, 7U}) {
        if (!__get_cpuid_count(leaf, 0, &a, &b, &c, &d)) a = b = c = d = 0;
        std::printf("cpuid_%u %08x %08x %08x %08x\n", leaf, a, b, c, d);
        if (leaf == 1) {
            unsigned lo = 0, hi = 0;
            if (c & (1U << 27)) asm volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
            std::printf("xcr0 %08x%08x\n", hi, lo);
        }
    }
    return 0;
}

// Only async-signal-safe operations are allowed here. Report the faulting
// instruction and image base, then deliver the original fatal signal.
extern "C" char __executable_start;
void host_fault(int signal, siginfo_t *, void *context) {
    auto *uc = static_cast<ucontext_t *>(context);
    char msg[] = "FAULT rip=0000000000000000 base=0000000000000000\n";
    auto hex = [](char *p, uintptr_t value) {
        for (int i = 15; i >= 0; --i, value >>= 4) p[i] = "0123456789abcdef"[value & 15];
    };
    hex(msg + 10, static_cast<uintptr_t>(uc->uc_mcontext.gregs[REG_RIP]));
    hex(msg + 32, reinterpret_cast<uintptr_t>(&__executable_start));
    const auto result = write(STDERR_FILENO, msg, sizeof(msg) - 1);
    (void)result;
    raise(signal);
}

bool watch_host() {
    struct sigaction action{};
    action.sa_sigaction = host_fault;
    action.sa_flags = SA_SIGINFO | SA_RESETHAND;
    sigemptyset(&action.sa_mask);
    for (const int sig : {SIGILL, SIGBUS, SIGSEGV, SIGFPE})
        if (sigaction(sig, &action, nullptr)) return false;
    return true;
}
}  // namespace
#endif

namespace matrix {

template<typename T, typename U>
void point(const Spec &s, Kernel fn, bool end) {
    Buffer<T> a({s.n}, end), b({s.n}, end), sum({s.n}, end), product({s.n}, end),
              chosen({s.n}, end), madd({s.n}, end);
    Buffer<U> converted({s.n}, end);
    for (int i = 0; i < s.n; ++i) {
        const int j = i + int(end);
        if constexpr (std::is_integral_v<T>) {
            // Pair max with zero and lowest with one. Even the signed 8-bit
            // product plus addend remains in range, including after promotion.
            if (j % 7 == 0) {
                a[i] = std::numeric_limits<T>::max();
                b[i] = 0;
            } else if (j % 7 == 1) {
                a[i] = std::numeric_limits<T>::lowest();
                b[i] = 1;
            } else {
                a[i] = (s.seed + 5 * j) % 11 - (std::is_signed_v<T> ? 5 : 0);
                b[i] = (s.seed + 7 * j) % 11 - (std::is_signed_v<T> ? 5 : 0);
            }
        } else {
            a[i] = ((s.seed + j * 13) % 31 - 15) * T(0.125);
            b[i] = ((s.seed + j * 11) % 29 - 14) * T(0.25);
            if (j % 7 == 0) {
                // These endpoints also fit an FP64 -> FP32 cast.
                a[i] = std::numeric_limits<float>::max();
                b[i] = 0;
            }
        }
    }
    a.protect();
    b.protect();
    for (int pass = 0; pass < 2; ++pass) {
        for (auto *v : {&sum, &product, &chosen, &madd}) v->poison(pass);
        converted.poison(pass);
        call(fn, {&a, &b, &sum, &product, &chosen, &madd, &converted});
        for (int i = 0; i < s.n; ++i) {
            const T x = a[i], y = b[i];
            const auto at = " at " + std::to_string(i);
            check(sum[i] == x + y, "add" + at);
            check(product[i] == x * y, "multiply" + at);
            check(chosen[i] == (x < y ? x : y), "select" + at);
            check(madd[i] == x * y + y, "multiply-add" + at);
            check(converted[i] == static_cast<U>(x), "cast" + at);
        }
    }
}

template<typename T>
void ieee(const Spec &s, Kernel fn, bool end) {
    using Limits = std::numeric_limits<T>;
    static_assert(Limits::is_iec559 && Limits::has_denorm == std::denorm_present);
    Buffer<T> a({s.m, s.n}, end), b({s.m, s.n}, end), copy({s.m, s.n}, end),
              product({s.m, s.n}, end), sum({s.m}, end);
    a.fill(0);
    for (int i = 0; i < b.size; ++i) b[i] = (i + int(end)) % 2 ? T(-1) : T(1);
    a[0] = Limits::quiet_NaN();
    a[1] = Limits::max();
    a[2] = Limits::lowest();
    a[s.n] = Limits::infinity();
    a[2 * s.n] = -Limits::infinity();
    for (int j = 0; j < s.n; ++j) {
        a[3 * s.n + j] = -T(0);
        a[4 * s.n + j] = Limits::denorm_min();
    }
    // In round-to-nearest mode sequential accumulation must return 1.
    // A reassociation that cancels the large pair first returns 2.
    a[5 * s.n] = std::ldexp(T(1), Limits::digits);
    a[5 * s.n + 1] = 1;
    a[5 * s.n + 2] = -a[5 * s.n];
    a[5 * s.n + 3] = 1;
    a.protect();
    b.protect();
    auto same = [](T x, T y) {
        if (std::isnan(y)) return std::isnan(x);
        return x == y && (y != 0 || std::signbit(x) == std::signbit(y));
    };
    for (int pass = 0; pass < 2; ++pass) {
        // NaN is a legitimate result here. Neither marker is an IEEE case result.
        for (auto *v : {&copy, &product, &sum}) v->fill(pass ? T(29) : T(-23));
        call(fn, {&a, &b, &copy, &product, &sum});
        for (int i = 0; i < s.m; ++i) {
            T expected = 0;
            for (int j = 0; j < s.n; ++j) {
                const int index = i * s.n + j;
                check(!std::memcmp(&a[index], &copy[index], sizeof(T)), "IEEE copy changed bits");
                check(same(product[index], a[index] * b[index]), "IEEE multiplication");
                expected += a[index];
            }
            check(same(sum[i], expected), "IEEE reduction row " + std::to_string(i));
        }
        check(sum[4] == T(s.n) * Limits::denorm_min() && sum[4] != 0, "subnormal lost");
        check(sum[5] == T(1), "K order changed");
    }
}

void mapping(const Spec &s, Kernel fn, bool end) {
    const bool transpose = s.op == "transpose";
    int src_h = s.m, src_w = s.n, dst_h = s.m, dst_w = s.n;
    if (s.op == "slice") {
        src_h += 2;
        src_w += 4;
    } else if (s.op == "stride") {
        src_w *= 2;
        dst_w *= 3;
    } else if (s.op == "padding") {
        src_w += 3;
        dst_w += 5;
    } else if (transpose) {
        std::swap(dst_h, dst_w);
    }
    Buffer<int32_t> src({src_h, src_w}, end), dst({dst_h, dst_w}, end);
    for (int i = 0; i < src.size; ++i) src[i] = i * 23 - s.seed + int(end) * 101;
    src.protect();
    // Padding and stride are explicit affine indices in physical storage.
    // Check that the caller rejects incompatible dynamic descriptors before
    // it can pass one to a fixed-stride object.
    if (s.op == "stride" || s.op == "padding") {
        const int d = s.op == "stride" ? 0 : 1;
        ++src.buf.dim[d].stride;
        check(!dense(src.buf), "accepted incompatible runtime stride");
        --src.buf.dim[d].stride;
    }
    for (int pass = 0; pass < 2; ++pass) {
        const int sentinel = -999901 + pass;
        dst.fill(sentinel);
        std::vector<int> expected(dst.size, sentinel);
        for (int i = 0; i < s.m; ++i) {
            for (int j = 0; j < s.n; ++j) {
                if (s.op == "predicate" && j == s.n - 1) continue;
                int from = i * src_w + j, to = i * dst_w + j;
                if (transpose) to = j * dst_w + i;
                if (s.op == "slice") from += src_w + 3;
                if (s.op == "stride") {
                    from += j + 1;
                    to += 2 * j + 1;
                }
                const int offset = s.op == "multiple" && j >= 8 ? -7 : 5;
                expected[to] = s.family == "schedule" ? src[from] * 3 + offset : src[from];
            }
        }
        call(fn, {&src, &dst});
        for (int i = 0; i < dst.size; ++i)
            check(dst[i] == expected[i], "layout or sentinel mismatch at " + std::to_string(i));
    }
}

void reduce(const Spec &s, Kernel fn, bool end, bool fractional, int seed) {
    const bool column = s.op == "column", dot = s.op == "dot", seeded = s.op == "seeded";
    const int rows = column ? s.n : s.m, depth = column ? s.m : s.n;
    Buffer<double> a({s.m, s.n}, end), b({s.m, s.n}, end), out({rows}, end);
    sample(a, seed, fractional);
    sample(b, seed + 1, fractional);
    sample(out, seed + 2, fractional);
    a.protect();
    b.protect();
    std::vector<Ref> ref(rows);
    for (int i = 0; i < rows; ++i) ref[i] = out[i];
    for (int pass = 0; pass < 2; ++pass) {
        if (!seeded) out.poison(pass);
        if (dot) call(fn, {&a, &b, &out});
        else call(fn, {&a, &out});
        for (int i = 0; i < rows; ++i) {
            Ref result = seeded ? ref[i] * 0.5L : Ref();
            for (int k = 0; k < depth; ++k) {
                const int offset = column ? k * s.n + i : i * s.n + k;
                const double x = a[offset];
                if (s.op == "minimum") {
                    if (!k || x < result.value) result = x;
                } else if (s.op == "maximum") {
                    if (!k || x > result.value) result = x;
                } else result = result + (dot ? Ref(x) * b[offset] : Ref(x));
            }
            ref[i] = result;
        }
        compare(out, ref, fractional);
    }
}

void matvec(const Spec &s, Kernel fn, bool end, bool fractional, int seed) {
    Buffer<float> a({s.m, s.n}, end), p({s.n}, end), r({s.m}, end), q({s.m}, end), z({s.n}, end);
    sample(a, seed, fractional);
    sample(p, seed + 1, fractional);
    sample(r, seed + 2, fractional);
    a.protect();
    p.protect();
    r.protect();
    std::vector<Ref> first(s.m), second(s.n);
    for (int i = 0; i < s.m; ++i) {
        for (int j = 0; j < s.n; ++j) first[i] = first[i] + Ref(a[i * s.n + j]) * p[j];
        for (int j = 0; j < s.n; ++j)
            second[j] = second[j] + (s.op == "atax" ? first[i] : Ref(r[i])) * a[i * s.n + j];
    }
    for (int pass = 0; pass < 2; ++pass) {
        q.poison(pass);
        z.poison(pass);
        if (s.op == "gemv") call(fn, {&a, &p, &q});
        else if (s.op == "atax") call(fn, {&a, &p, &z});
        else call(fn, {&a, &p, &r, &q, &z});
        if (s.op != "atax") compare(q, first, fractional);
        if (s.op != "gemv") compare(z, second, fractional);
    }
}

void gemm(const Spec &s, Kernel fn, bool end, bool fractional, int seed) {
    Buffer<float> a({s.m, s.k}, end), b({s.k, s.n}, end), out({s.m, s.n}, end);
    sample(a, seed, fractional);
    sample(b, seed + 1, fractional);
    sample(out, seed + 2, fractional);
    a.protect();
    b.protect();
    std::vector<Ref> ref(out.size);
    for (int i = 0; i < out.size; ++i) ref[i] = out[i];
    for (int pass = 0; pass < 2; ++pass) {
        call(fn, {&a, &b, &out});
        for (int i = 0; i < s.m; ++i) {
            for (int j = 0; j < s.n; ++j) {
                auto &v = ref[i * s.n + j];
                v = v * 0.5L;
                for (int k = 0; k < s.k; ++k)
                    v = v + Ref(a[i * s.k + k]) * b[k * s.n + j] * 1.5L;
            }
        }
        compare(out, ref, fractional);
    }
}

void chain(const Spec &s, Kernel fn, bool end, bool fractional, int seed) {
    const bool three = s.op == "three_mm";
    constexpr int l = 11, h = 13;
    Buffer<double> a({s.m, s.k}, end), b({s.k, l}, end), c({l, three ? h : s.n}, end),
                   d({h, s.n}, end), out({s.m, s.n}, end);
    sample(a, seed, fractional);
    sample(b, seed + 1, fractional);
    sample(c, seed + 2, fractional);
    sample(d, seed + 3, fractional);
    for (auto *v : {&a, &b, &c, &d}) v->protect();
    std::vector<Ref> ref(out.size);
    for (int i = 0; i < s.m; ++i) {
        for (int j = 0; j < s.n; ++j) {
            auto &v = ref[i * s.n + j];
            for (int t = 0; t < l; ++t) {
                Ref left, right;
                for (int k = 0; k < s.k; ++k) left = left + Ref(a[i * s.k + k]) * b[k * l + t];
                if (three) {
                    for (int k = 0; k < h; ++k) right = right + Ref(c[t * h + k]) * d[k * s.n + j];
                } else right = c[t * s.n + j];
                v = v + left * right;
            }
        }
    }
    for (int pass = 0; pass < 2; ++pass) {
        out.poison(pass);
        if (three) call(fn, {&a, &b, &c, &d, &out});
        else call(fn, {&a, &b, &c, &out});
        compare(out, ref, fractional);
    }
}

void stencil(const Spec &s, Kernel fn, bool end, bool fractional, int seed) {
    const int steps = s.op == "jacobi" ? 2 : 1;
    int h = s.m + 2 * steps, w = s.n + 2 * steps;
    Buffer<float> a({h, w}, end), out({s.m, s.n}, end);
    sample(a, seed, fractional);
    a.protect();
    std::vector<Ref> source(a.size);
    for (int i = 0; i < a.size; ++i) source[i] = a[i];
    for (int step = 0; step < steps; ++step) {
        std::vector<Ref> next;
        for (int i = 1; i < h - 1; ++i) {
            for (int j = 1; j < w - 1; ++j) {
                const int p = i * w + j;
                const auto neighbours = source[p - w] + source[p + w] + source[p - 1] + source[p + 1];
                next.push_back(source[p] * 0.5L + neighbours * 0.125L);
            }
        }
        source.swap(next);
        w -= 2;
        h -= 2;
    }
    for (int pass = 0; pass < 2; ++pass) {
        out.poison(pass);
        call(fn, {&a, &out});
        compare(out, source, fractional);
    }
}

void convolution(const Spec &s, Kernel fn, bool end, bool fractional, int seed) {
    const int step = s.op == "conv2d" ? 2 : 1;
    const int h = (s.m - 1) * step + 3, w = (s.n - 1) * step + 3;
    Buffer<float> a({h, w, s.k}, end), b({3, 3, s.k}, end), out({s.m, s.n, s.k}, end);
    sample(a, seed, fractional);
    sample(b, seed + 1, fractional);
    a.protect();
    b.protect();
    std::vector<Ref> ref(out.size);
    for (int i = 0; i < s.m; ++i)
        for (int j = 0; j < s.n; ++j)
            for (int c = 0; c < s.k; ++c) {
                auto &v = ref[(i * s.n + j) * s.k + c];
                for (int t = 0; t < 9; ++t) {
                    const int pixel = (i * step + t / 3) * w + j * step + t % 3;
                    v = v + Ref(a[pixel * s.k + c]) * b[t * s.k + c];
                }
            }
    for (int pass = 0; pass < 2; ++pass) {
        out.poison(pass);
        call(fn, {&a, &b, &out});
        compare(out, ref, fractional);
    }
}

void run(const Spec &s, Kernel fn, bool end) {
    if (s.family == "point") {
        if (s.type == "i8") return point<int8_t, int16_t>(s, fn, end);
        if (s.type == "u8") return point<uint8_t, uint16_t>(s, fn, end);
        if (s.type == "i16") return point<int16_t, int32_t>(s, fn, end);
        if (s.type == "u16") return point<uint16_t, uint32_t>(s, fn, end);
        if (s.type == "i32") return point<int32_t, int64_t>(s, fn, end);
        if (s.type == "u32") return point<uint32_t, uint64_t>(s, fn, end);
        if (s.type == "i64") return point<int64_t, double>(s, fn, end);
        if (s.type == "u64") return point<uint64_t, double>(s, fn, end);
        if (s.type == "f32") return point<float, double>(s, fn, end);
        if (s.type == "f64") return point<double, float>(s, fn, end);
    }
    if (s.family == "ieee") {
        if (s.type == "f32") return ieee<float>(s, fn, end);
        return ieee<double>(s, fn, end);
    }
    if (s.family == "layout" || s.family == "schedule") return mapping(s, fn, end);
    for (bool fraction : {false, true}) {
        const int seed = s.seed + int(end) * 7 + int(fraction) * 19;
        if (s.family == "reduce") reduce(s, fn, end, fraction, seed);
        else if (s.op == "gemm") gemm(s, fn, end, fraction, seed);
        else if (s.op == "two_mm" || s.op == "three_mm") chain(s, fn, end, fraction, seed);
        else if (s.family == "linear") matvec(s, fn, end, fraction, seed);
        else if (s.op == "five_point" || s.op == "jacobi") stencil(s, fn, end, fraction, seed);
        else if (s.op == "conv2d" || s.op == "depthwise") convolution(s, fn, end, fraction, seed);
        else throw std::runtime_error("unsupported operation");
    }
    order::run(s, fn, end);
}

int suite(const char *name, const Kernel (&table)[count_cases], std::string_view selected) {
    int passed = 0;
    for (int i = 0; i < count_cases; ++i) {
        const auto &s = cases[i];
        const auto fn = table[i];
        if (!selected.empty() && selected != s.id) continue;
        std::printf("BEGIN %s %s\n", name, s.id);
        if (!fn.invoke || !fn.metadata) {
            std::printf("CASE %s %s UNBUILT\n", name, s.id);
            continue;
        }
        bool end = false;
        try {
            const auto *md = fn.metadata();
            const std::string target = md->target;
            check("mx_" + std::string(name) + "_" + s.id == md->name, "unexpected symbol");
            check(target.rfind(std::string_view(name) == "host" ? "x86-64-linux" : "riscv-64-linux", 0) == 0,
                  "unexpected target " + target);
            check((target.find("-rvv") != std::string::npos) == (std::string_view(name) == "x100"),
                  "unexpected vector feature");
            check((target.find("-no_runtime") != std::string::npos) == (i != 0 || std::string_view(name) == "x100"),
                  "unexpected runtime feature");
            check((target.find("-strict_float") != std::string::npos) == s.strict_float(),
                  "unexpected floating point mode");
            run(s, fn, false);
            end = true;
            run(s, fn, true);
            std::printf("CASE %s %s PASS\n", name, s.id);
            ++passed;
        } catch (const std::exception &e) {
            std::fprintf(stderr, "FAIL %s %s guard=%s seed=%d %s\n", name, s.id,
                         end ? "end" : "start", s.seed, e.what());
            std::printf("CASE %s %s FAIL\n", name, s.id);
        }
    }
    if (!selected.empty()) return passed == 1 ? 0 : 1;
    const bool success = passed == count_cases;
    std::printf("%s matrix-v1 %s %d/%d\n", success ? "PASS" : "FAIL", name, passed, count_cases);
    return success ? 0 : 1;
}
}  // namespace matrix

int main(int argc, char **argv) {
    if (argc < 2 || argc > 3) return 2;
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const std::string_view mode = argv[1], selected = argc == 3 ? argv[2] : "";
    if (argc == 3 && selected.empty()) return 2;
#ifdef __riscv
    static_assert(__riscv_xlen == 64);
    if (mode != "rv64" && mode != "x100" && mode != "board") return 2;
    if (mode == "board" && argc != 2) return 2;
    // Run in an RV64GC caller before invoking any metadata or RVV function.
    const unsigned bits = tiramisu::runtime::rvv_bits();
    std::printf("matrix-v1 VLEN=%u\n", bits);
    if (mode == "rv64") return matrix::suite("rv64", rv64_table, selected);
#ifdef MATRIX_SCALAR_ONLY
    // No vector table in this link, including on vector-capable hardware.
    if (mode != "board" || bits != 256) return 77;
    std::puts("matrix-v1 profile=scalar");
    return matrix::suite("rv64", rv64_table, selected);
#else
    if (bits < 256 || (mode == "board" && bits != 256)) return 77;
    const int scalar = mode == "board" ? matrix::suite("rv64", rv64_table, selected) : 0;
    if (mode == "board" && tiramisu::runtime::rvv_bits() != 256) return 77;
    const int vector = matrix::suite("x100", x100_table, selected);
    return scalar || vector;
#endif
#else
    if (mode == "cpu" && argc == 2) return host_capabilities();
    if (!watch_host()) return 1;
    if (mode != "host") return 2;
    return matrix::suite("host", host_table, selected);
#endif
}
