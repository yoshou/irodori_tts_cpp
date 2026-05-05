#pragma once

#include "tensor.hpp"

#include <cstdint>
#include <vector>

namespace irodori {

Tensor torch_rocm_randn(std::vector<size_t> shape, uint64_t seed, uint64_t philox_offset = 0);

} // namespace irodori
