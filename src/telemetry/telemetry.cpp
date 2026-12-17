#include "gecko/telemetry.hpp"

#include <cstring>

namespace gecko {

void TelemetryCollector::reset() {
  std::lock_guard<std::mutex> lock(mutex_);
  data_ = RuntimeTelemetry{};
}

void TelemetryCollector::set_device_info(std::string backend, bool gpu_avail, uint64_t gpu_mem) {
  std::lock_guard<std::mutex> lock(mutex_);
  data_.device_backend = std::move(backend);
  data_.gpu_available = gpu_avail;
  data_.gpu_memory_bytes = gpu_mem;
  data_.has_gpu_utilization = false;  // Set only if OS exposes real live telemetry
}

void TelemetryCollector::set_model_loaded(double load_ms, uint64_t model_bytes, int64_t ctx_total) {
  std::lock_guard<std::mutex> lock(mutex_);
  data_.model_load_ms = load_ms;
  data_.model_memory_bytes = model_bytes;
  data_.context_total = ctx_total;
}

void TelemetryCollector::set_sessions(uint32_t active, uint32_t queued, uint64_t kv_bytes, int64_t ctx_used) {
  std::lock_guard<std::mutex> lock(mutex_);
  data_.active_sessions = active;
  data_.queue_length = queued;
  data_.kv_cache_bytes = kv_bytes;
  data_.context_used = ctx_used;
}

void TelemetryCollector::record_generation(uint64_t prompt_toks, uint64_t gen_toks, double prefill_ms,
                                            double decode_ms, double ttft_ms) {
  std::lock_guard<std::mutex> lock(mutex_);
  data_.prompt_tokens = prompt_toks;
  data_.generated_tokens = gen_toks;
  data_.ttft_ms = ttft_ms;
  data_.total_latency_ms = prefill_ms + decode_ms;
  data_.prompt_eval_tok_per_sec = prefill_ms > 0.0 ? (static_cast<double>(prompt_toks) * 1000.0 / prefill_ms) : 0.0;
  data_.eval_tok_per_sec = decode_ms > 0.0 ? (static_cast<double>(gen_toks) * 1000.0 / decode_ms) : 0.0;
}

void TelemetryCollector::set_backend_ops(uint64_t gpu_ops, uint64_t cpu_fallback_ops,
                                         uint64_t gpu_cached_bytes, uint64_t gpu_dispatches,
                                         double gpu_compute_ms) {
  std::lock_guard<std::mutex> lock(mutex_);
  data_.gpu_ops = gpu_ops;
  data_.cpu_fallback_ops = cpu_fallback_ops;
  data_.gpu_cached_weight_bytes = gpu_cached_bytes;
  data_.gpu_kernel_dispatches = gpu_dispatches;
  data_.gpu_compute_ms = gpu_compute_ms;
}

RuntimeTelemetry TelemetryCollector::snapshot() const {
  std::lock_guard<std::mutex> lock(mutex_);
  RuntimeTelemetry copy = data_;
  copy.process_rss_bytes = current_process_rss_bytes();
  return copy;
}

}  // namespace gecko
