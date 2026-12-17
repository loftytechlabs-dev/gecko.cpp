#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#  ifdef GECKO_BUILD_SHARED
#    define GECKO_API __declspec(dllexport)
#  else
#    define GECKO_API
#  endif
#else
#  define GECKO_API __attribute__((visibility("default")))
#endif

typedef enum gecko_status_code {
  GECKO_OK = 0,
  GECKO_ERR_INVALID_ARG = 1,
  GECKO_ERR_OUT_OF_RANGE = 2,
  GECKO_ERR_OOM = 3,
  GECKO_ERR_IO = 4,
  GECKO_ERR_CORRUPTED = 5,
  GECKO_ERR_UNSUPPORTED = 6,
  GECKO_ERR_BACKEND_UNAVAILABLE = 7,
  GECKO_ERR_CANCELLED = 8,
  GECKO_ERR_INTERNAL = 9
} gecko_status_code_t;

typedef struct gecko_hardware_report {
  char cpu_arch[32];
  char cpu_brand[128];
  uint32_t logical_cores;
  uint64_t total_ram_bytes;
  int32_t cpu_avx2;
  int32_t cpu_neon;
  int32_t metal_available;
  char metal_name[128];
  uint64_t metal_memory_bytes;
  int32_t cuda_available;
  int32_t vulkan_available;
  char recommended_backend[32];
} gecko_hardware_report_t;

typedef struct gecko_load_options {
  const char* device;        /* "auto", "cpu", "metal", "cuda", "vulkan" */
  int32_t context_length;    /* 0 = use model default */
  int32_t threads;           /* 0 = auto */
  int32_t gpu_layers;        /* -1 = auto, 0 = cpu only */
  int32_t use_simd;          /* 1 = enable SIMD/AVX2/NEON, 0 = scalar */
} gecko_load_options_t;

typedef struct gecko_sampling_options {
  float temperature;         /* 0.0 = greedy */
  int32_t top_k;
  float top_p;
  float min_p;
  float repeat_penalty;
  uint64_t seed;
  int32_t max_tokens;
} gecko_sampling_options_t;

typedef struct gecko_model_info {
  char name[128];
  char architecture[64];
  char quantization[32];
  uint64_t total_params;
  uint64_t file_size_bytes;
  uint32_t context_length;
  uint32_t vocab_size;
  uint32_t hidden_size;
  uint32_t num_layers;
  uint32_t num_heads;
  uint32_t num_kv_heads;
  int32_t loaded;
} gecko_model_info_t;

typedef struct gecko_metrics {
  double prompt_eval_tok_per_sec;
  double eval_tok_per_sec;
  double ttft_ms;
  double total_latency_ms;
  double model_load_ms;
  uint64_t generated_tokens;
  uint64_t prompt_tokens;
  int64_t context_used;
  int64_t context_total;
  uint64_t model_memory_bytes;
  uint64_t kv_cache_bytes;
  uint64_t process_rss_bytes;
  uint64_t gpu_memory_bytes;
  int32_t gpu_available;
  int32_t has_gpu_utilization;
  double gpu_utilization_pct;
  char device_backend[32];
  uint32_t active_sessions;
  uint32_t queue_length;
  uint64_t gpu_ops;
  uint64_t cpu_fallback_ops;
  uint64_t gpu_cached_weight_bytes;
  uint64_t gpu_kernel_dispatches;
  double gpu_compute_ms;
} gecko_metrics_t;

typedef int (*gecko_stream_callback_t)(int32_t token_id, const char* text_piece, void* user_data);

GECKO_API gecko_status_code_t gecko_init(void);
GECKO_API const char* gecko_last_error(void);
GECKO_API gecko_status_code_t gecko_detect_hardware(gecko_hardware_report_t* out_report);
GECKO_API gecko_status_code_t gecko_load_model(const char* gguf_path, const gecko_load_options_t* opts);
GECKO_API gecko_status_code_t gecko_unload_model(void);
GECKO_API gecko_status_code_t gecko_create_session(const char* requested_id, char* out_session_id, size_t out_cap);
GECKO_API gecko_status_code_t gecko_generate(const char* session_id,
                                          const char* prompt,
                                          const gecko_sampling_options_t* sampling,
                                          char* out_text,
                                          size_t out_cap,
                                          size_t* out_written);
GECKO_API gecko_status_code_t gecko_generate_stream(const char* session_id,
                                                 const char* prompt,
                                                 const gecko_sampling_options_t* sampling,
                                                 gecko_stream_callback_t cb,
                                                 void* user_data);
GECKO_API gecko_status_code_t gecko_cancel_generation(const char* session_id);
GECKO_API gecko_status_code_t gecko_get_model_info(gecko_model_info_t* out_info);
GECKO_API gecko_status_code_t gecko_get_metrics(gecko_metrics_t* out_metrics);
GECKO_API gecko_status_code_t gecko_destroy_session(const char* session_id);
GECKO_API void gecko_shutdown(void);

#ifdef __cplusplus
}
#endif
