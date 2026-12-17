#pragma once

#include "gecko/core.hpp"
#include "gecko/gguf.hpp"
#include "gecko/hardware.hpp"

#include <cstdint>
#include <string>

namespace gecko {

enum class ExecutionPolicy {
  Auto = 0,
  CpuOnly = 1,
  GpuOnly = 2,
  Hybrid = 3,
};

struct LoadOptions {
  ExecutionPolicy policy = ExecutionPolicy::Auto;
  std::string device = "auto";  // "auto", "cpu", "metal", "cuda", "vulkan"
  int32_t context_length = 4096;
  int32_t threads = 0;
  int32_t gpu_layers = -1;      // -1 = auto
  bool use_simd = true;
};

struct MemoryEstimate {
  uint64_t model_file_bytes = 0;
  uint64_t kv_cache_bytes = 0;
  uint64_t runtime_overhead_bytes = 0;
  uint64_t total_estimated_bytes = 0;
  uint64_t available_system_bytes = 0;
  bool fits_in_memory = true;
  int32_t recommended_gpu_layers = 0;
  DeviceType selected_device = DeviceType::CPU;
};

class InferenceScheduler {
public:
  [[nodiscard]] static MemoryEstimate estimate_memory(const GgufModelInfo& info,
                                                      const LoadOptions& opts,
                                                      const HardwareInventory& hw);

  [[nodiscard]] static Status validate_budget(const MemoryEstimate& est);
};

}  // namespace gecko
