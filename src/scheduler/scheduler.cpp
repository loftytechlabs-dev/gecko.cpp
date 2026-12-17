#include "gecko/scheduler.hpp"

#include <algorithm>
#include <cctype>

namespace gecko {

MemoryEstimate InferenceScheduler::estimate_memory(const GgufModelInfo& info,
                                                   const LoadOptions& opts,
                                                   const HardwareInventory& hw) {
  MemoryEstimate est;
  est.model_file_bytes = info.file_size_bytes;

  const uint64_t ctx = static_cast<uint64_t>(
      opts.context_length > 0 ? opts.context_length : (info.context_length > 0 ? info.context_length : 4096));
  const uint64_t layers = info.block_count > 0 ? info.block_count : 1;
  const uint64_t kv_heads = info.head_count_kv > 0 ? info.head_count_kv : std::max<uint32_t>(1, info.head_count);
  const uint64_t head_dim = (info.head_count > 0 && info.embedding_length > 0)
                                ? (info.embedding_length / info.head_count)
                                : 64;

  // F32 K & V tensors per layer: 2 * ctx * kv_heads * head_dim * sizeof(float)
  est.kv_cache_bytes = 2ull * layers * ctx * kv_heads * head_dim * sizeof(float);
  est.runtime_overhead_bytes = 32ull * 1024ull * 1024ull;
  est.total_estimated_bytes = est.model_file_bytes + est.kv_cache_bytes + est.runtime_overhead_bytes;
  est.available_system_bytes = hw.cpu.total_ram_bytes;

  std::string dev = opts.device;
  std::transform(dev.begin(), dev.end(), dev.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });

  if (opts.policy == ExecutionPolicy::CpuOnly || dev == "cpu") {
    est.selected_device = DeviceType::CPU;
    est.recommended_gpu_layers = 0;
  } else {
    DeviceType target = DeviceType::CPU;
    uint64_t gpu_mem = 0;
    if (dev == "auto") {
      target = hw.recommended_backend;
    } else if (dev == "metal") {
      target = DeviceType::Metal;
    } else if (dev == "cuda") {
      target = DeviceType::CUDA;
    } else if (dev == "vulkan") {
      target = DeviceType::Vulkan;
    }

    bool target_avail = false;
    for (const auto& d : hw.devices) {
      if (d.device_type == target && d.available) {
        target_avail = true;
        gpu_mem = d.memory_bytes;
      }
    }
    if (target_avail && target != DeviceType::CPU) {
      est.selected_device = target;
      if (opts.gpu_layers >= 0) {
        est.recommended_gpu_layers = std::min<int32_t>(opts.gpu_layers, static_cast<int32_t>(layers));
      } else if (gpu_mem >= est.model_file_bytes + est.kv_cache_bytes) {
        est.recommended_gpu_layers = static_cast<int32_t>(layers);
      } else if (gpu_mem > 0 && est.model_file_bytes > 0) {
        double ratio = static_cast<double>(gpu_mem) / static_cast<double>(est.model_file_bytes);
        est.recommended_gpu_layers = static_cast<int32_t>(std::clamp(ratio * layers, 1.0, static_cast<double>(layers)));
      }
    } else {
      est.selected_device = DeviceType::CPU;
      est.recommended_gpu_layers = 0;
    }
  }

  // Note: file weights are mmap-paged cleanly, so working set can tolerate RAM >= (kv + overhead + ~25% weights),
  // while strict budget checks warn/fail only if total RAM is grossly smaller than KV + runtime overhead or full model.
  if (est.available_system_bytes > 0) {
    est.fits_in_memory = (est.kv_cache_bytes + est.runtime_overhead_bytes < est.available_system_bytes) &&
                         (est.total_estimated_bytes <= est.available_system_bytes * 2);
  }
  return est;
}

Status InferenceScheduler::validate_budget(const MemoryEstimate& est) {
  if (!est.fits_in_memory) {
    return Status::Error(ErrorCode::OutOfMemory,
                         "Estimated memory (" + std::to_string(est.total_estimated_bytes / (1024 * 1024)) +
                             " MB) exceeds safe host budget (" +
                             std::to_string(est.available_system_bytes / (1024 * 1024)) + " MB)");
  }
  return Status::Ok();
}

}  // namespace gecko
