// Separate process. Only this scalar audit changes Halide's global thread count.
#include <HalideBuffer.h>
#include "parallel_audit.o.h"
#include <cstdio>

int main() {
    Halide::Runtime::Buffer<int32_t> src(71, 37), dst(71, 37);
    for (int count : {1, 2, 1}) {
        if (halide_set_num_threads(count) < 0) return 1;
        dst.fill(-1);
        for (int i = 0; i < 37; ++i)
            for (int j = 0; j < 71; ++j) src(j, i) = i * 71 + j + count;
        if (parallel_audit(src.raw_buffer(), dst.raw_buffer())) return 1;
        for (int i = 0; i < 37; ++i)
            for (int j = 0; j < 71; ++j)
                if (dst(j, i) != 2 * src(j, i)) return 1;
    }
    halide_shutdown_thread_pool();
    std::puts("PASS: RV64GC parallelize(row), Halide thread requests 1/2/1");
}
