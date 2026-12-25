#pragma once

#include <cstdint>

namespace dsgb10::sampling {

// Keep the original mapping on every bin except the top one. There, the
// float32 addition rounds to 2^24 and would make -log(-log(u)) infinite.
#if defined(__CUDACC__)
__host__ __device__ __forceinline__
#else
inline
#endif
float uniform_open01(uint64_t hash) {
  const float u = (static_cast<float>(hash >> 40) + 0.5f) * (1.0f / 16777216.0f);
  return u < 1.0f ? u : 0x1.fffffep-1f;
}

}  // namespace dsgb10::sampling
