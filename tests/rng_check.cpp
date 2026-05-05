#include "torch_rocm_rng.hpp"

#include <cmath>
#include <cstdint>
#include <iostream>

int main() {
  constexpr uint64_t seed = 1875603965ULL;
  float expected[] = {
      -1.60033679f, 0.382603407f, 0.502618849f, -0.277159274f,
      -1.57988882f, 0.184575647f, 0.788271725f, -2.27619934f,
      1.25733125f, -0.59663868f, 0.90779978f, 1.0539223f,
      -0.435413331f, 0.51621604f, 0.92352879f, -2.20794034f,
  };
  irodori::Tensor t = irodori::torch_rocm_randn({1, 50, 32}, seed);
  float const *x = t.data_as<float>();
  float max_abs = 0.0f;
  for (int i = 0; i < 16; ++i) {
    float diff = std::abs(x[i] - expected[i]);
    max_abs = std::max(max_abs, diff);
    std::cout << i << " actual=" << x[i] << " expected=" << expected[i] << " diff=" << diff << "\n";
  }
  std::cout << "max_abs_first16=" << max_abs << "\n";
  return max_abs <= 1.0e-6f ? 0 : 1;
}
