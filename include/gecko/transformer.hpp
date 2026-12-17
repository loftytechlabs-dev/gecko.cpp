#pragma once

#include "gecko/core.hpp"
#include "gecko/gguf.hpp"
#include "gecko/kv_cache.hpp"
#include "gecko/tensor.hpp"
#include "gecko/tokenizer.hpp"

#include <atomic>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace gecko {

struct ModelConfig {
  std::string architecture;
  std::string model_name;
  int64_t vocab_size = 0;
  int64_t context_length = 4096;
  int64_t hidden_size = 0;
  int64_t intermediate_size = 0;
  int64_t num_hidden_layers = 0;
  int64_t num_attention_heads = 0;
  int64_t num_key_value_heads = 0;
  int64_t head_dim = 0;
  float rms_norm_eps = 1e-6f;
  float rope_theta = 10000.0f;
  ops::RopeStyle rope_style = ops::RopeStyle::NeoX;
  bool tie_word_embeddings = false;
  bool attention_qkv_bias = false;
};

struct LayerWeights {
  Tensor attn_norm;
  Tensor wq, wk, wv, wo;
  Tensor bq, bk, bv, bo;  // Optional biases (used by Qwen2 / Qwen2.5-Coder)
  Tensor ffn_norm;
  Tensor ffn_gate, ffn_up, ffn_down;
};

struct TransformerWeights {
  ModelConfig config;
  Tensor token_embd;
  Tensor output_norm;
  Tensor output_proj;  // Points to output.weight or tied token_embd.weight
  std::vector<LayerWeights> layers;
};

class IArchitectureAdapter {
public:
  virtual ~IArchitectureAdapter() = default;
  [[nodiscard]] virtual std::string name() const = 0;
  [[nodiscard]] virtual bool supports(const std::string& arch) const = 0;
  [[nodiscard]] virtual Expected<ModelConfig> parse_config(const GgufFile& gguf) const = 0;
  [[nodiscard]] virtual Expected<TransformerWeights> load_weights(const GgufFile& gguf,
                                                                  const ModelConfig& cfg) const = 0;
};

class ArchitectureRegistry {
public:
  static ArchitectureRegistry& instance();
  void register_adapter(std::shared_ptr<IArchitectureAdapter> adapter);
  [[nodiscard]] std::shared_ptr<IArchitectureAdapter> find(const std::string& arch) const;
  [[nodiscard]] std::vector<std::string> supported_architectures() const;

private:
  ArchitectureRegistry();
  std::vector<std::shared_ptr<IArchitectureAdapter>> adapters_;
};

// Complete native transformer forward pass + loaded model bundle.
class TransformerModel {
public:
  static Expected<std::shared_ptr<TransformerModel>> load_from_gguf(const std::string& path);

  [[nodiscard]] const ModelConfig& config() const noexcept { return weights_.config; }
  [[nodiscard]] const TransformerWeights& weights() const noexcept { return weights_; }
  [[nodiscard]] const Tokenizer& tokenizer() const noexcept { return tokenizer_; }
  [[nodiscard]] const GgufModelInfo& gguf_info() const noexcept { return gguf_->info(); }

  // Runs prefill or decode forward pass for `token_ids` starting at `start_pos`.
  // Populates `kv_cache` and returns F32 logits for the LAST token [vocab_size].
  [[nodiscard]] Expected<Tensor> forward(const std::vector<int32_t>& token_ids,
                                         int64_t start_pos,
                                         KVCache& kv_cache,
                                         int num_threads = 0,
                                         bool use_simd = true) const;

  // Optional pluggable MatMul accelerator hook (used by Metal/CUDA backends cleanly).
  using MatMulHook = std::function<Expected<Tensor>(const Tensor& x_f32, const Tensor& w, const Tensor* bias)>;
  void set_gpu_matmul_hook(MatMulHook hook, int gpu_layers = 0) {
    gpu_matmul_ = std::move(hook);
    gpu_layers_ = gpu_layers;
  }
  [[nodiscard]] int gpu_layers_offloaded() const noexcept { return gpu_layers_; }
  [[nodiscard]] uint64_t gpu_ops_executed() const noexcept { return gpu_ops_.load(); }
  [[nodiscard]] uint64_t cpu_fallback_ops_executed() const noexcept { return cpu_fallback_ops_.load(); }
  void reset_op_counters() const noexcept {
    gpu_ops_.store(0);
    cpu_fallback_ops_.store(0);
  }

private:
  TransformerModel() = default;
  std::shared_ptr<GgufFile> gguf_;
  TransformerWeights weights_;
  Tokenizer tokenizer_;
  MatMulHook gpu_matmul_;
  int gpu_layers_ = 0;
  mutable std::atomic<uint64_t> gpu_ops_{0};
  mutable std::atomic<uint64_t> cpu_fallback_ops_{0};
};

}  // namespace gecko
