#pragma once

#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace irodori {

enum class DType { Float32, Int64, Bool };

inline size_t dtype_size(DType dtype) {
  switch (dtype) {
  case DType::Float32: return 4;
  case DType::Int64: return 8;
  case DType::Bool: return 1;
  }
  throw std::runtime_error("unknown dtype");
}

struct Tensor {
  DType dtype = DType::Float32;
  std::vector<size_t> shape;
  std::vector<uint8_t> bytes;

  size_t elements() const {
    if (shape.empty()) return 1;
    return std::accumulate(shape.begin(), shape.end(), size_t{1}, std::multiplies<size_t>());
  }
  size_t byte_size() const { return elements() * dtype_size(dtype); }

  template <class T> T *data_as() { return reinterpret_cast<T *>(bytes.data()); }
  template <class T> T const *data_as() const { return reinterpret_cast<T const *>(bytes.data()); }
};

template <class T>
Tensor make_tensor(DType dtype, std::vector<size_t> shape) {
  Tensor t;
  t.dtype = dtype;
  t.shape = std::move(shape);
  t.bytes.resize(t.byte_size());
  return t;
}

Tensor zeros(DType dtype, std::vector<size_t> shape);
Tensor float_tensor(std::vector<size_t> shape);
Tensor int64_tensor(std::vector<size_t> shape);
Tensor bool_tensor(std::vector<size_t> shape);

} // namespace irodori
