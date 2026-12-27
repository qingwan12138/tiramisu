// Reject the previous finite second-pass poison and reordered sums.
#include "order.h"

namespace {
using namespace matrix;

template<typename T>
void test() {
    for (bool end : {false, true}) {
        Buffer<T> out({1}, end);
        for (int pass = 0; pass < 2; ++pass) {
            out.poison(pass);
            check(std::isnan(out[0]), "unwritten finite output could pass a near-zero comparison");
        }
        const T a = order::term<T>(0, 4, end), b = order::term<T>(1, 4, end);
        const T c = order::term<T>(2, 4, end), d = order::term<T>(3, 4, end);
        check(((a + b) + c) + d == 1 && (a + c) + (b + d) == 2, "insensitive cancellation pattern");
        out[0] = (a + c) + (b + d);
        bool rejected = false;
        try {
            order::expect(out, T(1));
        } catch (const std::runtime_error &) {
            rejected = true;
        }
        check(rejected, "accepted reordered sum");
        out[0] = 1;
        order::expect(out, T(1));
    }
}
}  // namespace

int main() {
    test<float>();
    test<double>();
    std::puts("PASS: finite output sentinels and cancellation sensitivity");
}
