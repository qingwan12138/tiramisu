// Header for the copied legacy *wrappers* only. Never used by generators.
#pragma once
#include <HalideBuffer.h>

namespace Halide {
template<typename T>
using Buffer = Runtime::Buffer<T>;
}
