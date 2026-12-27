// Compile against public headers without linking or executing a generator.
#include <tiramisu/tiramisu.h>
#include <type_traits>
#include <utility>

namespace {
using Args = const std::vector<tiramisu::buffer *> &;
using Function = tiramisu::function;
using Target = Halide::Target;
using Arch = tiramisu::hardware_architecture_t;
using Literal = decltype(("riscv-64-linux"));

struct Global {
    template<class... Flags>
    auto operator()(Flags &&...flags) const
        -> decltype(tiramisu::codegen(std::declval<Args>(), "f.o", std::forward<Flags>(flags)...));
};

struct Member {
    template<class... Flags>
    auto operator()(Flags &&...flags) const
        -> decltype(std::declval<Function &>().codegen(std::declval<Args>(), "f.o", std::forward<Flags>(flags)...));
};

struct Object {
    template<class... Flags>
    auto operator()(Flags &&...flags) const
        -> decltype(std::declval<const Function &>().gen_halide_obj("f.o", std::forward<Flags>(flags)...));
};

template<class Codegen>
constexpr bool check_codegen() {
    static_assert(std::is_invocable_v<Codegen>);
    static_assert(std::is_invocable_v<Codegen, bool>);
    static_assert(std::is_invocable_v<Codegen, bool, bool>);
    static_assert(std::is_invocable_v<Codegen, int>);
    static_assert(std::is_invocable_v<Codegen, Arch>);
    static_assert(std::is_invocable_v<Codegen, Arch, bool>);
    static_assert(std::is_invocable_v<Codegen, Target>);
    static_assert(std::is_invocable_v<Codegen, const Target &, bool>);

    static_assert(!std::is_invocable_v<Codegen, Literal>);
    static_assert(!std::is_invocable_v<Codegen, const char *, bool>);
    static_assert(!std::is_invocable_v<Codegen, char *>);
    static_assert(!std::is_invocable_v<Codegen, bool, Literal>);
    static_assert(!std::is_invocable_v<Codegen, Arch, const char *>);
    static_assert(!std::is_invocable_v<Codegen, Target, const char *>);
    static_assert(!std::is_invocable_v<Codegen, Literal, Literal>);
    static_assert(!std::is_invocable_v<Codegen, const wchar_t *>);
    static_assert(!std::is_invocable_v<Codegen, const char16_t *>);
    static_assert(!std::is_invocable_v<Codegen, const char32_t *>);
    static_assert(!std::is_invocable_v<Codegen, const Target *>);
    static_assert(!std::is_invocable_v<Codegen, Target::Arch>);
    static_assert(!std::is_invocable_v<Codegen, Target::OS>);
    static_assert(!std::is_invocable_v<Codegen, Target::Feature>);
    static_assert(!std::is_invocable_v<Codegen, bool, Target *>);
    static_assert(!std::is_invocable_v<Codegen, Target, Target::Feature>);
    return true;
}

static_assert(check_codegen<Global>());
static_assert(check_codegen<Member>());
static_assert(std::is_invocable_v<Object>);
static_assert(std::is_invocable_v<Object, bool>);
static_assert(std::is_invocable_v<Object, int>);
static_assert(std::is_invocable_v<Object, Arch>);
static_assert(std::is_invocable_v<Object, Arch, bool>);
static_assert(std::is_invocable_v<Object, Target>);
static_assert(std::is_invocable_v<Object, const Target &, bool>);
static_assert(std::is_invocable_v<Object, Target::OS, Target::Arch, int>);
static_assert(std::is_invocable_v<Object, Target::OS, Target::Arch, int, Arch>);
static_assert(std::is_invocable_v<Object, Target::OS, Target::Arch, int, bool>);
static_assert(std::is_invocable_v<Object, Target::OS, Target::Arch, int, Arch, bool>);

static_assert(!std::is_invocable_v<Object, Literal>);
static_assert(!std::is_invocable_v<Object, Target *>);
static_assert(!std::is_invocable_v<Object, Target::Arch>);
static_assert(!std::is_invocable_v<Object, Target, Literal>);
static_assert(!std::is_invocable_v<Object, Target, Target::Feature>);
static_assert(!std::is_invocable_v<Object, Target::OS, Target::Arch, int, Target::Feature>);
static_assert(!std::is_invocable_v<Object, Target::OS, Target::Arch, int, Arch, Target::Feature>);
static_assert(!std::is_invocable_v<Object, Arch, const char *>);
static_assert(!std::is_invocable_v<Object, Target::OS, Target::Arch, int, char *>);
static_assert(!std::is_invocable_v<Object, Target::OS, Target::Arch, int, Arch, Literal>);
}  // namespace
