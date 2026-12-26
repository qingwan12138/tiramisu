#ifndef TIRAMISU_RISCV_RUNTIME_H
#define TIRAMISU_RISCV_RUNTIME_H

#include <type_traits>

#if defined(__linux__) && defined(__riscv) && __riscv_xlen == 64
#include <cerrno>
#include <sys/auxv.h>
#include <sys/prctl.h>
#endif

namespace tiramisu {
namespace runtime {

// Compile the dispatcher for RV64GC. Return the calling thread's usable VLEN
// in bits, or zero if unavailable. Never enable V or cache per-thread policy.
inline unsigned rvv_bits() {
#if defined(__linux__) && defined(__riscv) && __riscv_xlen == 64
    const int saved_errno = errno;
    constexpr unsigned long isa_v = 1UL << ('V' - 'A');
    if ((::getauxval(AT_HWCAP) & isa_v) == 0) {
        errno = saved_errno;
        return 0;
    }

    // Linux UAPI values allow older sysroot headers to query newer kernels.
    // Only the current state matters, not the policy for the next execve.
#ifdef PR_RISCV_V_GET_CONTROL
    constexpr int get_control = PR_RISCV_V_GET_CONTROL;
    constexpr int current_mask = PR_RISCV_V_VSTATE_CTRL_CUR_MASK;
    constexpr int enabled = PR_RISCV_V_VSTATE_CTRL_ON;
#else
    constexpr int get_control = 70, current_mask = 3, enabled = 2;
#endif
    const int control = ::prctl(get_control, 0UL, 0UL, 0UL, 0UL);
    // On kernels or emulators without this query, rely on the V bit above.
    // Reject other errors and any current state except an explicit ON.
    const bool allowed = control < 0 ? errno == EINVAL : (control & current_mask) == enabled;
    errno = saved_errno;
    if (!allowed) {
        return 0;
    }

    unsigned long vlenb;
    __asm__ volatile("csrr %0, 0xc22" : "=r"(vlenb));
    return static_cast<unsigned>(vlenb * 8);
#else
    return 0;
#endif
}

// Select between two non-null function pointers with the same ABI, buffer
// layouts and semantics. Compile the dispatcher, scalar kernel and
// Halide runtime for RV64GC/LP64D. The RVV kernel may use RVV 1.0 and Zvl256b.
// This checks the calling thread's capabilities on every selection, without
// identifying the CPU model. Call the result on that thread while it stays
// on compatible CPUs. Pin it first on heterogeneous systems.
// Other hosts select scalar, which must be native to that host. An x86
// process cannot run either of the packaged RISC-V objects.
template<typename Kernel>
inline Kernel select_x100_kernel(Kernel scalar, Kernel rvv) {
    static_assert(std::is_function<typename std::remove_pointer<Kernel>::type>::value,
                  "Pass two function pointers of the same type");
    return rvv_bits() >= 256 ? rvv : scalar;
}

}  // namespace runtime
}  // namespace tiramisu

#endif  // TIRAMISU_RISCV_RUNTIME_H
