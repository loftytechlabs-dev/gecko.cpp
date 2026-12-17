#pragma once

#include "gecko/core.hpp"
#include "gecko/memory.hpp"

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>

namespace gecko {

struct RuntimeTelemetry {
  double prompt_eval_tok_per_sec = 0.0;
  double eval_tok_per_sec = 0.0;
  double ttft_ms = 0.0;
  double total_latency_ms = 0.0;
  double model_load_ms = 0.0;
  uint64_t generated_tokens = 0;
  uint64_t prompt_tokens = 0;
  int64_t context_used = 0;
  int64_t context_total = 0;
  uint64_t model_memory_bytes = 0;
  uint64_t kv_cache_bytes = 0;
  uint64_t process_rss_bytes = 0;
  uint64_t gpu_memory_bytes = 0;
  bool gpu_available = false;
  bool has_gpu_utilization = false;
  double gpu_utilization_pct = 0.0;  // Only populated when OS/driver exposes real measurement
  std::string device_backend = "cpu";
  uint32_t active_sessions = 0;
  uint32_t queue_length = 0;
  uint64_t gpu_ops = 0;
  uint64_t cpu_fallback_ops = 0;
  uint64_t gpu_cached_weight_bytes = 0;
  uint64_t gpu_kernel_dispatches = 0;
  double gpu_compute_ms = 0.0;
};

class TelemetryCollector {
public:
  void reset();
  void set_device_info(std::string backend, bool gpu_avail, uint64_t gpu_mem);
  void set_model_loaded(double load_ms, uint64_t model_bytes, int64_t ctx_total);
  void set_sessions(uint32_t active, uint32_t queued, uint64_t kv_bytes, int64_t ctx_used);
  void record_generation(uint64_t prompt_toks, uint64_t gen_toks, double prefill_ms,
                         double decode_ms, double ttft_ms);
  void set_backend_ops(uint64_t gpu_ops, uint64_t cpu_fallback_ops,
                       uint64_t gpu_cached_bytes, uint64_t gpu_dispatches,
                       double gpu_compute_ms);
  [[nodiscard]] RuntimeTelemetry snapshot() const;

private:
  mutable std::mutex mutex_;
  RuntimeTelemetry data_;
};

}  // namespace gecko
