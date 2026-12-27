#pragma once

#include "guard.h"
#include "spec.h"

// Actual AOT calls with order-sensitive data. The finite-error tests use
// independent high-precision references. These probes require exact results.
namespace matrix::order {

// H has spacing 4. Thus H + 1 and 1.5 H + 1.5 lose the small term, even for
// scaled GEMM. Adding the large pair first would instead preserve both ones.
template<typename T>
T term(int i, int length, bool end) {
    check(length >= 4, "short cancellation axis");
    const int k = i - (end ? length - 4 : 0);
    const T h = std::ldexp(T(1), std::numeric_limits<T>::digits + 1);
    if (k == 0) return h;
    if (k == 2) return -h;
    return (k == 1 || k == 3) ? T(1) : T(0);
}

template<typename T>
void expect(Buffer<T> &out, T value) {
    for (int i = 0; i < out.size; ++i)
        if (out[i] != value) throw std::runtime_error("cancellation mismatch at " + std::to_string(i));
}

inline void reduction(const Spec &s, Kernel fn, bool end) {
    const bool column = s.op == "column";
    Buffer<double> a({s.m, s.n}, end), b({s.m, s.n}, end), out({column ? s.n : s.m}, end);
    for (int i = 0; i < s.m; ++i) for (int j = 0; j < s.n; ++j)
        a[i*s.n+j] = column ? term<double>(i, s.m, end) : term<double>(j, s.n, end);
    b.fill(1);
    a.protect();
    b.protect();
    for (int pass = 0; pass < 2; ++pass) {
        if (s.op == "seeded") out.fill(0);
        else out.poison(pass);
        if (s.op == "dot") call(fn, {&a, &b, &out});
        else call(fn, {&a, &out});
        expect(out, 1.0);
    }
}

inline void gemm(const Spec &s, Kernel fn, bool end) {
    Buffer<float> a({s.m, s.k}, end), b({s.k, s.n}, end), out({s.m, s.n}, end);
    for (int i = 0; i < a.size; ++i) a[i] = term<float>(i % s.k, s.k, end);
    b.fill(1);
    a.protect();
    b.protect();
    for (int pass = 0; pass < 2; ++pass) {
        out.fill(0);
        call(fn, {&a, &b, &out});
        expect(out, 1.5f);
    }
}

inline void matvec(const Spec &s, Kernel fn, bool end) {
    // Normally A is all ones. In the second ATAX probe, p selects the
    // cancellation column, making A*p the input to the final reduction.
    for (int phase = 0; phase < (s.op == "atax" ? 2 : 1); ++phase) {
        Buffer<float> a({s.m, s.n}, end), p({s.n}, end), r({s.m}, end),
                      q({s.m}, end), z({s.n}, end);
        a.fill(1);
        for (int i = 0; i < s.m; ++i) {
            r[i] = term<float>(i, s.m, end);
            if (phase) a[i*s.n] = r[i];
        }
        for (int j = 0; j < s.n; ++j) p[j] = phase ? float(j == 0) : term<float>(j, s.n, end);
        a.protect();
        p.protect();
        r.protect();
        for (int pass = 0; pass < 2; ++pass) {
            q.poison(pass);
            z.poison(pass);
            if (s.op == "atax") {
                call(fn, {&a, &p, &z});
                if (!phase) expect(z, float(s.m));
                else {
                    const auto h = term<float>(0, 4, false);
                    check(z[0] == 2*h*h, "ATAX squared column");
                    for (int j = 1; j < s.n; ++j) check(z[j] == 1, "ATAX final sum");
                }
            } else {
                if (s.op == "gemv") call(fn, {&a, &p, &q});
                else {
                    call(fn, {&a, &p, &r, &q, &z});
                    expect(z, 1.0f);
                }
                expect(q, 1.0f);
            }
        }
    }
}

inline void chain(const Spec &s, Kernel fn, bool end) {
    // Probe AB, the final product and (for 3mm) CD separately. A neutral
    // product uses one nonzero entry per left row and an all-ones RHS.
    const bool three = s.op == "three_mm";
    constexpr int l = 11, h = 13;
    for (int phase = 0; phase < (three ? 3 : 2); ++phase) {
        Buffer<double> a({s.m, s.k}, end), b({s.k, l}, end),
                       c({l, three ? h : s.n}, end), d({h, s.n}, end), out({s.m, s.n}, end);
        for (int i = 0; i < a.size; ++i)
            a[i] = phase == 0 ? term<double>(i % s.k, s.k, end) : double(i % s.k == 0);
        b.fill(1);
        d.fill(1);
        for (int i = 0; i < l; ++i) {
            const double final_rhs = phase == 1 ? term<double>(i, l, end) : 1;
            if (three) {
                for (int k = 0; k < h; ++k)
                    c[i*h+k] = phase == 2 ? term<double>(k, h, end) : (k == 0 ? final_rhs : 0);
            } else {
                for (int j = 0; j < s.n; ++j) c[i*s.n+j] = final_rhs;
            }
        }
        for (auto *v : {&a, &b, &c, &d}) v->protect();
        for (int pass = 0; pass < 2; ++pass) {
            out.poison(pass);
            if (three) call(fn, {&a, &b, &c, &d, &out});
            else call(fn, {&a, &b, &c, &out});
            expect(out, phase == 1 ? 1.0 : double(l));
        }
    }
}

inline void convolution(const Spec &s, Kernel fn, bool end) {
    const int step = s.op == "conv2d" ? 2 : 1;
    Buffer<float> a({(s.m-1)*step+3, (s.n-1)*step+3, s.k}, end),
                  b({3, 3, s.k}, end), out({s.m, s.n, s.k}, end);
    a.fill(1);
    for (int i = 0; i < b.size; ++i) b[i] = term<float>(i / s.k, 9, end);
    a.protect();
    b.protect();
    for (int pass = 0; pass < 2; ++pass) {
        out.poison(pass);
        call(fn, {&a, &b, &out});
        expect(out, 1.0f);
    }
}

inline void stencil(const Spec &s, Kernel fn, bool end) {
    const int steps = s.op == "jacobi" ? 2 : 1;
    int h = s.m + 2*steps, w = s.n + 2*steps;
    Buffer<float> a({h, w}, end), out({s.m, s.n}, end);
    a.fill(0);
    const int center = (h / 2)*w + w / 2;
    int k = 0;
    for (int offset : {-w, w, -1, 1}) a[center + offset] = term<float>(k++, 4, false);
    a.protect();
    std::vector<float> src(a.data(), a.data() + a.size);
    // The separate caller is compiled with FP contraction off. Reference
    // every intermediate at the operation's precision and declared order.
    for (int step = 0; step < steps; ++step) {
        std::vector<float> next;
        for (int i = 1; i < h-1; ++i) for (int j = 1; j < w-1; ++j) {
            const int p = i*w + j;
            float neighbours = src[p-w] + src[p+w];
            neighbours += src[p-1];
            neighbours += src[p+1];
            next.push_back(src[p]*0.5f + neighbours*0.125f);
        }
        src.swap(next);
        h -= 2;
        w -= 2;
    }
    for (int pass = 0; pass < 2; ++pass) {
        out.poison(pass);
        call(fn, {&a, &out});
        check(std::equal(src.begin(), src.end(), out.data()), "stencil operation order");
    }
}

inline void run(const Spec &s, Kernel fn, bool end) {
    if (s.op == "minimum" || s.op == "maximum") return;
    if (s.family == "reduce") reduction(s, fn, end);
    else if (s.op == "gemm") gemm(s, fn, end);
    else if (s.op == "two_mm" || s.op == "three_mm") chain(s, fn, end);
    else if (s.family == "linear") matvec(s, fn, end);
    else if (s.op == "five_point" || s.op == "jacobi") stencil(s, fn, end);
    else if (s.op == "conv2d" || s.op == "depthwise") convolution(s, fn, end);
    else throw std::runtime_error("missing order-sensitive probe");
}
}  // namespace matrix::order
