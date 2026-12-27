#include <tiramisu/riscv_runtime.h>
#include "guard.h"
#include "spec.h"
#include "kernels.inc"

namespace {
using namespace matrix;

template<class T>
T term(int i, int count, bool end) {
    const int k = i - (end ? count - 4 : 0);
    const T h = std::ldexp(T(1), std::numeric_limits<T>::digits + 1);
    if (k == 0) return h;
    if (k == 2) return -h;
    return k == 1 || k == 3 ? T(1) : T(0);
}

template<class T>
void run(const Case &s, Kernel fn, bool end, int probe) {
    const bool atax = s.operation == "atax", seeded = s.operation == "seeded";
    const int m = s.outputs, n = std::max(s.depth, 1);
    Buffer<T> a({m, n}, end), p({n}, end), r({m}, end), q({m}, end), z({n}, end);
    const bool fractional = probe == 1;
    if (probe < 2) {
        sample(a, 613 + end, fractional);
        sample(p, 727 + end, fractional);
        sample(r, 829 + end, fractional);
        sample(q, 941 + end, fractional);
    } else {
        a.fill(1);
        for (int i = 0; i < m; ++i) {
            r[i] = term<T>(i, m, end);
            if (probe == 3) a[i * n] = r[i];
        }
        for (int j = 0; j < n; ++j)
            p[j] = probe == 3 ? T(j == 0) : term<T>(j, n, end);
    }
    a.protect();
    p.protect();
    r.protect();

    for (int pass = 0; pass < 2; ++pass) {
        if (!seeded) q.poison(pass);
        else if (probe >= 2) q.fill(0);
        z.poison(pass);
        std::vector<Ref> row(m), col(n);
        if (probe < 2) {
            for (int i = 0; i < m; ++i) {
                if (seeded) row[i] = Ref(q[i]) * 0.5L;
                for (int k = 0; k < s.depth; ++k) {
                    const Ref x(a[i * n + k]), d = x + Ref(-p[k]);
                    row[i] = row[i] + (s.operation == "distance" ? d * d : x * p[k]);
                }
                if (s.second())
                    for (int j = 0; j < n; ++j)
                        col[j] = col[j] + (atax ? row[i] : Ref(r[i])) * a[i * n + j];
            }
        }
        if (atax) call(fn, {&a, &p, &z});
        else if (s.second()) call(fn, {&a, &p, &r, &q, &z});
        else call(fn, {&a, &p, &q});
        if (probe < 2) {
            if (!atax) compare(q, row, fractional);
            if (s.second()) compare(z, col, fractional);
        } else {
            if (!atax)
                for (int i = 0; i < m; ++i) check(q[i] == T(1), "first K order");
            if (s.second()) {
                for (int j = 0; j < n; ++j) {
                    const T h = term<T>(0, 4, false);
                    const T expected = probe == 3 ? (j == 0 ? T(2) * h * h : T(1)) :
                                       atax ? T(m) : T(1);
                    check(z[j] == expected, "second K order");
                }
            }
        }
    }
}

template<int N>
void suite(const char *mode, const Kernel (&table)[N]) {
    static_assert(N == count_cases);
    for (int index = 0; index < N; ++index) {
        const auto &s = cases[index];
        const auto fn = table[index];
        const auto *md = fn.metadata();
        const auto name = "oo_" + std::string(mode) + "_" + std::string(s.id);
        const std::string target(md->target);
        check(name == md->name && target.find("-strict_float") != std::string::npos, "kernel ABI");
        check((target.find("-rvv") != std::string::npos) == (std::string_view(mode) == "x100"),
              "wrong ISA");
        std::printf("CASE %s\n", name.c_str());
        const int probes = s.operation == "atax" ? 4 :
                           (s.depth >= 4 && s.operation != "distance" ? 3 : 2);
        for (bool end : {false, true})
            for (int probe = 0; probe < probes; ++probe)
                if (s.fp64) run<double>(s, fn, end, probe);
                else run<float>(s, fn, end, probe);
    }
    std::printf("PASS ordered-output %s %d/%d\n", mode, N, N);
}
}  // namespace

int main(int argc, char **argv) try {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
#ifdef __riscv
    const std::string_view mode = argc == 1 ? "both" : argv[1];
    if (argc > 2 || (mode != "both" && mode != "rv64" && mode != "x100")) return 2;
    if (mode != "x100") suite("rv64", rv64_table);
    if (mode != "rv64") {
        const auto bits = tiramisu::runtime::rvv_bits();
        if (bits < 256) return 77;
        std::printf("ordered-output VLEN=%u\n", bits);
        suite("x100", x100_table);
    }
#else
    if (argc != 1) return 2;
    (void)argv;
    suite("host", host_table);
#endif
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
