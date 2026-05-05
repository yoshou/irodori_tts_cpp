#include "torch_rocm_rng.hpp"

#include <hip/hip_runtime.h>
#include <hiprand/hiprand_kernel.h>

#include <algorithm>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>

namespace irodori {

namespace {

constexpr int kBlockSize = 256;
constexpr int kUnrollFactor = 4;

void check_hip(hipError_t status, char const *what) {
  if (status != hipSuccess) {
    throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(status));
  }
}

uint64_t element_count(std::vector<size_t> const &shape) {
  if (shape.empty()) return 1;
  return std::accumulate(shape.begin(), shape.end(), uint64_t{1},
                         [](uint64_t a, size_t b) { return a * static_cast<uint64_t>(b); });
}

dim3 torch_distribution_grid(uint64_t numel) {
  hipDeviceProp_t props{};
  int device = 0;
  check_hip(hipGetDevice(&device), "hipGetDevice");
  check_hip(hipGetDeviceProperties(&props, device), "hipGetDeviceProperties");
  uint32_t blocks_per_sm = static_cast<uint32_t>(props.maxThreadsPerMultiProcessor / kBlockSize);
  blocks_per_sm = std::max<uint32_t>(blocks_per_sm, 1);
  uint32_t requested = static_cast<uint32_t>((numel + kBlockSize - 1) / kBlockSize);
  uint32_t limit = static_cast<uint32_t>(props.multiProcessorCount) * blocks_per_sm;
  return dim3(std::min(requested, limit));
}

__global__ __launch_bounds__(kBlockSize, 4)
void torch_randn_kernel(float *out, int64_t numel, unsigned long long seed, unsigned long long offset) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  hiprandStatePhilox4_32_10_t state;
  hiprand_init(seed, idx, offset, &state);

  int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  int64_t rounded_size = ((numel - 1) / (stride * kUnrollFactor) + 1) * stride * kUnrollFactor;
  for (int64_t linear_index = idx; linear_index < rounded_size; linear_index += stride * kUnrollFactor) {
    float4 rand = hiprand_normal4(&state);
#pragma unroll
    for (int ii = 0; ii < kUnrollFactor; ++ii) {
      int64_t li = linear_index + stride * ii;
      if (li < numel) out[li] = (&rand.x)[ii];
    }
    __syncthreads();
  }
}

} // namespace

Tensor torch_rocm_randn(std::vector<size_t> shape, uint64_t seed, uint64_t philox_offset) {
  uint64_t numel = element_count(shape);
  Tensor out = float_tensor(std::move(shape));
  if (numel == 0) return out;
  if (numel > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
    throw std::runtime_error("torch_rocm_randn tensor is too large");
  }

  float *device = nullptr;
  check_hip(hipMalloc(reinterpret_cast<void **>(&device), numel * sizeof(float)), "hipMalloc");
  try {
    dim3 block(kBlockSize);
    dim3 grid = torch_distribution_grid(numel);
    torch_randn_kernel<<<grid, block>>>(device, static_cast<int64_t>(numel),
                                        static_cast<unsigned long long>(seed),
                                        static_cast<unsigned long long>(philox_offset));
    check_hip(hipGetLastError(), "torch_randn_kernel launch");
    check_hip(hipDeviceSynchronize(), "torch_randn_kernel sync");
    check_hip(hipMemcpy(out.bytes.data(), device, numel * sizeof(float), hipMemcpyDeviceToHost), "hipMemcpy");
  } catch (...) {
    (void)hipFree(device);
    throw;
  }
  check_hip(hipFree(device), "hipFree");
  return out;
}

} // namespace irodori
