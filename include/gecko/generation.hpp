#pragma once

#include "gecko/core.hpp"
#include "gecko/hardware.hpp"
#include "gecko/kv_cache.hpp"
#include "gecko/sampling.hpp"
#include "gecko/scheduler.hpp"
#include "gecko/telemetry.hpp"
#include "gecko/transformer.hpp"

#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace gecko {

struct GenerationStats {
  uint64_t prompt_tokens = 0;
  uint64_t generated_tokens = 0;
  double ttft_ms = 0.0;
  double prefill_ms = 0.0;
  double decode_ms = 0.0;
  double total_ms = 0.0;
  double prompt_tps = 0.0;
  double eval_tps = 0.0;
  std::string finish_reason = "stop";  // "stop", "length", "cancelled"
};

struct GenerationOutput {
  std::string text;
  std::vector<int32_t> token_ids;
  GenerationStats stats;
};

using TokenStreamCallback = std::function<bool(int32_t token_id, const std::string& piece)>;

class GenerationEngine {
public:
  GenerationEngine() = default;

  Status load_model(const std::string& gguf_path, const LoadOptions& opts = {});
  void unload_model();
  [[nodiscard]] bool is_model_loaded() const;

  [[nodiscard]] Expected<std::string> create_session(const std::string& custom_id = "");
  Status destroy_session(const std::string& session_id);
  Status clear_session(const std::string& session_id);

  [[nodiscard]] Expected<GenerationOutput> generate(const std::string& session_id,
                                                    const std::string& prompt,
                                                    const SamplingParams& params = {},
                                                    TokenStreamCallback stream_cb = nullptr);

  [[nodiscard]] Expected<GenerationOutput> chat(const std::string& session_id,
                                                const std::vector<ChatMessage>& messages,
                                                const SamplingParams& params = {},
                                                TokenStreamCallback stream_cb = nullptr);

  void cancel_generation(const std::string& session_id = "");

  [[nodiscard]] std::optional<ModelConfig> model_config() const;
  [[nodiscard]] std::optional<GgufModelInfo> gguf_info() const;
  [[nodiscard]] RuntimeTelemetry metrics() const;
  [[nodiscard]] const Tokenizer* tokenizer() const;

private:
  struct SessionState {
    KVCache cache;
    std::mutex session_mutex;
    std::atomic<bool> cancelled{false};
    explicit SessionState(KVCache c) : cache(std::move(c)) {}
  };

  mutable std::mutex engine_mutex_;
  std::shared_ptr<TransformerModel> model_;
  LoadOptions load_opts_;
  int32_t effective_ctx_len_ = 4096;
  std::unordered_map<std::string, std::shared_ptr<SessionState>> sessions_;
  TelemetryCollector telemetry_;
  uint64_t next_session_seq_ = 1;
};

}  // namespace gecko
