#include "tensor.hpp"

namespace irodori {

Tensor zeros(DType dtype, std::vector<size_t> shape) {
  Tensor t;
  t.dtype = dtype;
  t.shape = std::move(shape);
  t.bytes.assign(t.byte_size(), 0);
  return t;
}

Tensor float_tensor(std::vector<size_t> shape) { return zeros(DType::Float32, std::move(shape)); }
Tensor int64_tensor(std::vector<size_t> shape) { return zeros(DType::Int64, std::move(shape)); }
Tensor bool_tensor(std::vector<size_t> shape) { return zeros(DType::Bool, std::move(shape)); }

} // namespace irodori
