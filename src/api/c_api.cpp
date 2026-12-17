#include "gecko/gecko.h"
#include "gecko/generation.hpp"
#include "gecko/hardware.hpp"

#include <algorithm>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>

namespace {

std::mutex g_c_api_mutex;
std::shared_ptr<gecko::GenerationEngine> g_engine;
thread_local std::string g_last_error;

void set_err(const std::string& msg) {
  g_last_error = msg;
}

void copy_str(char* dst, size_t cap, const std::string& src) {
  if (!dst || cap == 0) return;
  size_t n = std::min(cap - 1, src.size());
  if (n > 0) std::memcpy(dst, src.data(), n);
  dst[n] = '\0';
}

gecko_status_code_t map_status(const gecko::Status& st) {
  if (st.ok()) return GECKO_OK;
  set_err(st.message);
  switch (st.code) {
    case gecko::ErrorCode::Ok: return GECKO_OK;
    case gecko::ErrorCode::InvalidArgument: return GECKO_ERR_INVALID_ARG;
    case gecko::ErrorCode::OutOfRange: return GECKO_ERR_OUT_OF_RANGE;
    case gecko::ErrorCode::OutOfMemory: return GECKO_ERR_OOM;
    case gecko::ErrorCode::IoError: return GECKO_ERR_IO;
    case gecko::ErrorCode::CorruptedModel: return GECKO_ERR_CORRUPTED;
    case gecko::ErrorCode::UnsupportedFormat:
    case gecko::ErrorCode::UnsupportedArchitecture: return GECKO_ERR_UNSUPPORTED;
    case gecko::ErrorCode::BackendUnavailable: return GECKO_ERR_BACKEND_UNAVAILABLE;
    case gecko::ErrorCode::Cancelled: return GECKO_ERR_CANCELLED;
    default: return GECKO_ERR_INTERNAL;
  }
}

gecko::SamplingParams to_cpp_sampling(const gecko_sampling_options_t* s) {
  gecko::SamplingParams p;
  if (!s) return p;
  p.temperature = s->temperature;
  p.top_k = s->top_k > 0 ? s->top_k : 40;
  p.top_p = s->top_p > 0.0f ? s->top_p : 0.95f;
  p.min_p = s->min_p >= 0.0f ? s->min_p : 0.05f;
  p.repeat_penalty = s->repeat_penalty > 0.0f ? s->repeat_penalty : 1.0f;
  p.seed = s->seed ? s->seed : 42;
  p.max_tokens = s->max_tokens > 0 ? s->max_tokens : 256;
  return p;
}

std::shared_ptr<gecko::GenerationEngine> acquire_engine() {
  std::lock_guard<std::mutex> lock(g_c_api_mutex);
  return g_engine;
}

}  // namespace

extern "C" {

gecko_status_code_t gecko_init(void) {
  std::lock_guard<std::mutex> lock(g_c_api_mutex);
  if (!g_engine) {
    g_engine = std::make_shared<gecko::GenerationEngine>();
  }
  g_last_error.clear();
  return GECKO_OK;
}

const char* gecko_last_error(void) {
  return g_last_error.c_str();
}

gecko_status_code_t gecko_detect_hardware(gecko_hardware_report_t* out_report) {
  if (!out_report) {
    set_err("out_report is null");
    return GECKO_ERR_INVALID_ARG;
  }
  std::memset(out_report, 0, sizeof(*out_report));
  auto inv = gecko::BackendRegistry::instance().detect_hardware();
  copy_str(out_report->cpu_arch, sizeof(out_report->cpu_arch), inv.cpu.arch);
  copy_str(out_report->cpu_brand, sizeof(out_report->cpu_brand), inv.cpu.brand);
  out_report->logical_cores = inv.cpu.logical_cores;
  out_report->total_ram_bytes = inv.cpu.total_ram_bytes;
  out_report->cpu_avx2 = inv.cpu.avx2 ? 1 : 0;
  out_report->cpu_neon = inv.cpu.neon ? 1 : 0;

  for (const auto& d : inv.devices) {
    if (d.device_type == gecko::DeviceType::Metal) {
      out_report->metal_available = d.available ? 1 : 0;
      copy_str(out_report->metal_name, sizeof(out_report->metal_name), d.name);
      out_report->metal_memory_bytes = d.memory_bytes;
    } else if (d.device_type == gecko::DeviceType::CUDA) {
      out_report->cuda_available = d.available ? 1 : 0;
    } else if (d.device_type == gecko::DeviceType::Vulkan) {
      out_report->vulkan_available = d.available ? 1 : 0;
    }
  }
  copy_str(out_report->recommended_backend, sizeof(out_report->recommended_backend),
           gecko::device_type_name(inv.recommended_backend));
  return GECKO_OK;
}

gecko_status_code_t gecko_load_model(const char* gguf_path, const gecko_load_options_t* opts) {
  if (!gguf_path) {
    set_err("gguf_path is null");
    return GECKO_ERR_INVALID_ARG;
  }
  std::shared_ptr<gecko::GenerationEngine> eng;
  {
    std::lock_guard<std::mutex> lock(g_c_api_mutex);
    if (!g_engine) g_engine = std::make_shared<gecko::GenerationEngine>();
    eng = g_engine;
  }
  gecko::LoadOptions lo;
  if (opts) {
    if (opts->device) lo.device = opts->device;
    lo.context_length = opts->context_length;
    lo.threads = opts->threads;
    lo.gpu_layers = opts->gpu_layers;
    lo.use_simd = (opts->use_simd != 0);
  }
  return map_status(eng->load_model(gguf_path, lo));
}

gecko_status_code_t gecko_unload_model(void) {
  auto eng = acquire_engine();
  if (eng) eng->unload_model();
  return GECKO_OK;
}

gecko_status_code_t gecko_create_session(const char* requested_id, char* out_session_id, size_t out_cap) {
  if (!out_session_id || out_cap == 0) {
    set_err("out_session_id buffer is invalid");
    return GECKO_ERR_INVALID_ARG;
  }
  auto eng = acquire_engine();
  if (!eng) {
    set_err("gecko_init() not called");
    return GECKO_ERR_INVALID_ARG;
  }
  auto res = eng->create_session(requested_id ? requested_id : "");
  if (!res) return map_status(res.status());
  copy_str(out_session_id, out_cap, res.value());
  return GECKO_OK;
}

gecko_status_code_t gecko_generate(const char* session_id,
                                 const char* prompt,
                                 const gecko_sampling_options_t* sampling,
                                 char* out_text,
                                 size_t out_cap,
                                 size_t* out_written) {
  if (!session_id || !prompt || !out_text || out_cap == 0) {
    set_err("Invalid arguments to gecko_generate");
    return GECKO_ERR_INVALID_ARG;
  }
  auto eng = acquire_engine();
  if (!eng) {
    set_err("gecko not initialized");
    return GECKO_ERR_INVALID_ARG;
  }
  auto res = eng->generate(session_id, prompt, to_cpp_sampling(sampling), nullptr);
  if (!res) return map_status(res.status());
  copy_str(out_text, out_cap, res.value().text);
  if (out_written) *out_written = std::min(out_cap - 1, res.value().text.size());
  return GECKO_OK;
}

gecko_status_code_t gecko_generate_stream(const char* session_id,
                                        const char* prompt,
                                        const gecko_sampling_options_t* sampling,
                                        gecko_stream_callback_t cb,
                                        void* user_data) {
  if (!session_id || !prompt) {
    set_err("Invalid arguments to gecko_generate_stream");
    return GECKO_ERR_INVALID_ARG;
  }
  auto eng = acquire_engine();
  if (!eng) {
    set_err("gecko not initialized");
    return GECKO_ERR_INVALID_ARG;
  }
  auto res = eng->generate(session_id, prompt, to_cpp_sampling(sampling),
                           [cb, user_data](int32_t tid, const std::string& piece) -> bool {
                             if (!cb) return true;
                             return cb(tid, piece.c_str(), user_data) != 0;
                           });
  if (!res) return map_status(res.status());
  return GECKO_OK;
}

gecko_status_code_t gecko_cancel_generation(const char* session_id) {
  auto eng = acquire_engine();
  if (eng) eng->cancel_generation(session_id ? session_id : "");
  return GECKO_OK;
}

gecko_status_code_t gecko_get_model_info(gecko_model_info_t* out_info) {
  if (!out_info) return GECKO_ERR_INVALID_ARG;
  std::memset(out_info, 0, sizeof(*out_info));
  auto eng = acquire_engine();
  if (!eng || !eng->is_model_loaded()) return GECKO_OK;
  auto cfg = eng->model_config();
  auto gi = eng->gguf_info();
  if (cfg && gi) {
    copy_str(out_info->name, sizeof(out_info->name), cfg->model_name);
    copy_str(out_info->architecture, sizeof(out_info->architecture), cfg->architecture);
    copy_str(out_info->quantization, sizeof(out_info->quantization), gi->quantization_label);
    out_info->total_params = gi->total_params;
    out_info->file_size_bytes = gi->file_size_bytes;
    out_info->context_length = static_cast<uint32_t>(cfg->context_length);
    out_info->vocab_size = static_cast<uint32_t>(cfg->vocab_size);
    out_info->hidden_size = static_cast<uint32_t>(cfg->hidden_size);
    out_info->num_layers = static_cast<uint32_t>(cfg->num_hidden_layers);
    out_info->num_heads = static_cast<uint32_t>(cfg->num_attention_heads);
    out_info->num_kv_heads = static_cast<uint32_t>(cfg->num_key_value_heads);
    out_info->loaded = 1;
  }
  return GECKO_OK;
}

gecko_status_code_t gecko_get_metrics(gecko_metrics_t* out_metrics) {
  if (!out_metrics) return GECKO_ERR_INVALID_ARG;
  std::memset(out_metrics, 0, sizeof(*out_metrics));
  auto eng = acquire_engine();
  if (!eng) return GECKO_OK;
  auto m = eng->metrics();
  out_metrics->prompt_eval_tok_per_sec = m.prompt_eval_tok_per_sec;
  out_metrics->eval_tok_per_sec = m.eval_tok_per_sec;
  out_metrics->ttft_ms = m.ttft_ms;
  out_metrics->total_latency_ms = m.total_latency_ms;
  out_metrics->model_load_ms = m.model_load_ms;
  out_metrics->generated_tokens = m.generated_tokens;
  out_metrics->prompt_tokens = m.prompt_tokens;
  out_metrics->context_used = m.context_used;
  out_metrics->context_total = m.context_total;
  out_metrics->model_memory_bytes = m.model_memory_bytes;
  out_metrics->kv_cache_bytes = m.kv_cache_bytes;
  out_metrics->process_rss_bytes = m.process_rss_bytes;
  out_metrics->gpu_memory_bytes = m.gpu_memory_bytes;
  out_metrics->gpu_available = m.gpu_available ? 1 : 0;
  out_metrics->has_gpu_utilization = m.has_gpu_utilization ? 1 : 0;
  out_metrics->gpu_utilization_pct = m.gpu_utilization_pct;
  copy_str(out_metrics->device_backend, sizeof(out_metrics->device_backend), m.device_backend);
  out_metrics->active_sessions = m.active_sessions;
  out_metrics->queue_length = m.queue_length;
  out_metrics->gpu_ops = m.gpu_ops;
  out_metrics->cpu_fallback_ops = m.cpu_fallback_ops;
  out_metrics->gpu_cached_weight_bytes = m.gpu_cached_weight_bytes;
  out_metrics->gpu_kernel_dispatches = m.gpu_kernel_dispatches;
  out_metrics->gpu_compute_ms = m.gpu_compute_ms;
  return GECKO_OK;
}

gecko_status_code_t gecko_destroy_session(const char* session_id) {
  if (!session_id) return GECKO_ERR_INVALID_ARG;
  auto eng = acquire_engine();
  if (!eng) return GECKO_ERR_INVALID_ARG;
  return map_status(eng->destroy_session(session_id));
}

void gecko_shutdown(void) {
  std::shared_ptr<gecko::GenerationEngine> old;
  {
    std::lock_guard<std::mutex> lock(g_c_api_mutex);
    old = std::move(g_engine);
  }
  if (old) old->unload_model();
}

}  // extern "C"
