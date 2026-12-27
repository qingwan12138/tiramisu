#pragma once

#include <HalideRuntime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <type_traits>
#include <unistd.h>
#include <vector>

namespace matrix {
inline void check(bool ok, const std::string &why) {
    if (!ok) throw std::runtime_error(why);
}

// Logical shapes below use Tiramisu's outer-to-inner order. Halide dimension
// zero is contiguous. Place *each* allocation first at the start, then at
// the end of its accessible pages. Protect even small scalar argument arrays.
class Memory {
    std::vector<halide_dimension_t> shape;
    unsigned char *mapping = nullptr;
    unsigned char *origin = nullptr;
    size_t allocation, page, span, payload;
    static constexpr unsigned char guard = 0xa5;

public:
    halide_buffer_t buf{};
    int size = 1;
    bool readonly = false;

    Memory(halide_type_t type, std::initializer_list<int> dims, bool end) {
        for (auto p = dims.end(); p != dims.begin();) {
            const int n = *--p;
            check(n > 0 && n <= std::numeric_limits<int>::max() / size, "invalid physical extent");
            shape.emplace_back(0, n, size);
            size *= n;
        }
        const long pagesize = sysconf(_SC_PAGESIZE);
        check(pagesize > 0, "cannot query page size");
        page = pagesize;
        payload = size_t(size) * type.bytes();
        span = (payload + page - 1) / page * page;
        allocation = span + 2 * page;
        mapping = static_cast<unsigned char *>(mmap(nullptr, allocation, PROT_NONE,
                                                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
        check(mapping != MAP_FAILED, "mmap failed");
        auto *begin = mapping + page;
        if (mprotect(begin, span, PROT_READ | PROT_WRITE)) {
            munmap(mapping, allocation);
            throw std::runtime_error("mprotect failed");
        }
        std::memset(begin, guard, span);
        origin = begin + (end ? span - payload : 0);
        buf.host = origin;
        buf.type = type;
        buf.dimensions = static_cast<int>(shape.size());
        buf.dim = shape.data();
    }
    Memory(const Memory &) = delete;
    Memory &operator=(const Memory &) = delete;
    ~Memory() { munmap(mapping, allocation); }

    void protect() {
        check(!mprotect(mapping + page, span, PROT_READ), "cannot make input read-only");
        readonly = true;
    }

    void verify() const {
        check(buf.host == origin && buf.dim == shape.data() &&
              buf.dimensions == static_cast<int>(shape.size()), "corrupt buffer descriptor");
        const auto *begin = mapping + page;
        const auto intact = [](const unsigned char *p, const unsigned char *q) {
            return std::all_of(p, q, [](unsigned char v) { return v == guard; });
        };
        check(intact(begin, buf.host) && intact(buf.host + payload, begin + span), "modified red zone");
    }
};

template<typename T>
struct Buffer : Memory {
    Buffer(std::initializer_list<int> dims, bool end) : Memory(halide_type_of<T>(), dims, end) {}
    T *data() { return reinterpret_cast<T *>(buf.host); }
    T &operator[](int index) {
        if (index < 0 || index >= size) throw std::out_of_range("invalid reference index");
        return data()[index];
    }
    void fill(T v) { std::fill_n(data(), size, v); }
    void poison(int call) {
        // A repeated low-magnitude byte pattern can fit an interval around zero.
        if constexpr (std::is_floating_point_v<T>) fill(std::numeric_limits<T>::quiet_NaN());
        else std::memset(data(), call ? 0x96 : 0x69, size_t(size) * sizeof(T));
    }
};

struct Kernel {
    int (*invoke)(void **);
    const halide_filter_metadata_t *(*metadata)();
};

inline bool dense(const halide_buffer_t &buf) {
    int stride = 1;
    for (int d = 0; d < buf.dimensions; ++d) {
        const auto &axis = buf.dim[d];
        if (axis.min != 0 || axis.stride != stride || axis.extent <= 0 ||
            axis.extent > std::numeric_limits<int>::max() / stride) return false;
        stride *= axis.extent;
    }
    return true;
}

inline void call(Kernel kernel, std::initializer_list<Memory *> args) {
    const auto *md = kernel.metadata();
    check(md->num_arguments == static_cast<int>(args.size()), "wrong ABI argument count");
    std::vector<void *> raw;
    for (auto *arg : args) {
        const auto &desc = md->arguments[raw.size()];
        const auto &buf = arg->buf;
        check(desc.dimensions == buf.dimensions && desc.type == buf.type, "wrong rank or element type");
        check(desc.kind == (arg->readonly ? halide_argument_kind_input_buffer : halide_argument_kind_output_buffer),
              "input/output mismatch");
        check(dense(buf), "static AOT requires dense physical storage with zero minima");
        raw.push_back(&arg->buf);
    }
    const int rc = kernel.invoke(raw.data());
    check(rc == 0, "kernel returned " + std::to_string(rc));
    for (auto *arg : args) arg->verify();
}

// For finite polynomial expressions propagate a high-precision reference,
// the absolute sum of monomials, and an upper bound on the rounding count
// along one monomial. Multiplication combines errors in both inputs.
struct Ref {
    long double value, mass;
    int depth;
    Ref(long double x = 0) : value(x), mass(std::abs(x)), depth(0) {}
    Ref(long double x, long double a, int d) : value(x), mass(a), depth(d) {}
    friend Ref operator+(Ref x, Ref y) {
        return {x.value + y.value, x.mass + y.mass, 1 + std::max(x.depth, y.depth)};
    }
    friend Ref operator*(Ref x, Ref y) {
        return {x.value * y.value, x.mass * y.mass, 1 + x.depth + y.depth};
    }
};

template<typename T>
void compare(Buffer<T> &out, const std::vector<Ref> &expected, bool fractional) {
    static_assert(std::numeric_limits<long double>::digits > std::numeric_limits<T>::digits);
    check(static_cast<int>(expected.size()) == out.size, "incomplete reference coverage");
    for (int i = 0; i < out.size; ++i) {
        auto ref = expected[i];
        // Epsilon includes headroom for the much smaller reference error.
        // The integer / dyadic data path is always exact.
        const long double nu = fractional ? ref.depth * std::numeric_limits<T>::epsilon() : 0;
        const long double tolerance = nu / (1 - nu) * ref.mass;
        if (!std::isfinite(out[i]) || std::abs(out[i] - ref.value) > tolerance) {
            std::fprintf(stderr, "index=%d got=%.17g expected=%.20Lg tolerance=%.4Lg depth=%d\n",
                         i, static_cast<double>(out[i]), ref.value, tolerance, ref.depth);
            throw std::runtime_error("numerical mismatch");
        }
    }
}

template<typename T>
void sample(Buffer<T> &b, int seed, bool fractional) {
    // Keep exact tests small enough that chained products are representable.
    for (int i = 0; i < b.size; ++i) {
        const unsigned x = (unsigned(i) + 1) * 2654435761U + unsigned(seed) * 2246822519U;
        const int numerator = static_cast<int>((x ^ (x >> 16)) % 17U) - 8;
        b[i] = static_cast<T>(numerator) / (fractional ? 11 : 4);
    }
}
}  // namespace matrix
