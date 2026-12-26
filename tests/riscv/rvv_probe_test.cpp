// Link this fixture for RV64GC. QEMU has V disabled for the negative path,
// so an accidental vlenb read before checking the policy will fault.
#include <tiramisu/riscv_runtime.h>
#include <cerrno>
#include <cstdio>
#include <cstdlib>

namespace {
constexpr unsigned long v = 1UL << ('V' - 'A');
unsigned long hwcap;
int state, failure;
bool queried;

void check(unsigned long caps, int control, int error, unsigned expected) {
    hwcap = caps;
    state = control;
    failure = error;
    queried = false;
    errno = EDOM;
    const auto actual = tiramisu::runtime::rvv_bits();
    if (actual != expected || errno != EDOM || queried != ((caps & v) != 0)) {
        std::fprintf(stderr, "Unexpected V probe: caps=%lu state=%d error=%d expected=%u actual=%u\n",
                     caps, control, error, expected, actual);
        std::exit(1);
    }
}
}  // namespace

extern "C" unsigned long __wrap_getauxval(unsigned long key) {
    return key == AT_HWCAP ? hwcap : 0;
}

extern "C" int __wrap_prctl(int op, ...) {
    if (op != 70) std::abort();  // Linux PR_RISCV_V_GET_CONTROL
    queried = true;
    errno = failure;
    return state;
}

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    const unsigned bits = std::atoi(argv[1]);
    check(0, 2, 0, 0);           // no HWCAP V
    check(v, 1, 0, 0);           // thread opted out
    check(v, 1 | (2 << 2), 0, 0); // enabled only for the next exec
    check(v, 0, 0, 0);           // no affirmative current state
    check(v, -1, EPERM, 0);
    check(v, -1, EACCES, 0);
    if (bits) {
        check(v, 2, 0, bits);
        check(v, 2 | (1 << 2), 0, bits);
        check(v, -1, EINVAL, bits);  // older kernel without the query
    }
    std::printf("PASS: Linux V policy checks at VLEN=%u\n", bits);
}
