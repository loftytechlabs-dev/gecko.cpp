#include "gecko/transformer.hpp"

#include <string>

namespace gecko {

namespace {

Expected<Tensor> load_required_f32_norm(const GgufFile& gguf, const std::string& name) {
  auto t_res = gguf.get_tensor(name);
  if (!t_res) return t_res;
  if (t_res.value().dtype() == DType::F32) return t_res;
  return t_res.value().clone_f32();
}

std::optional<Tensor> load_optional_f32_bias(const GgufFile& gguf, const std::string& name) {
  if (!gguf.find_tensor(name)) return std::nullopt;
  auto t_res = gguf.get_tensor(name);
  if (!t_res) return std::nullopt;
  if (t_res.value().dtype() == DType::F32) return t_res.value();
  auto f = t_res.value().clone_f32();
  return f ? std::optional<Tensor>(std::move(f).value()) : std::nullopt;
}

}  // namespace

// Standard decoder-only transformer adapter supporting Qwen2 / Qwen2.5-Coder and Llama/Mistral/SmolLM GGUFs.
class Qwen2LlamaAdapter final : public IArchitectureAdapter {
public:
  [[nodiscard]] std::string name() const override { return "qwen2/llama"; }

  [[nodiscard]] bool supports(const std::string& arch) const override {
    return arch == "qwen2" || arch == "llama" || arch == "mistral" || arch == "smollm";
  }

  [[nodiscard]] Expected<ModelConfig> parse_config(const GgufFile& gguf) const override {
    const auto& info = gguf.info();
    if (!supports(info.architecture)) {
      return Status::Error(ErrorCode::UnsupportedArchitecture,
                           "Unsupported architecture: " + info.architecture);
    }

    ModelConfig cfg;
    cfg.architecture = info.architecture;
    cfg.model_name = info.name.empty() ? info.architecture : info.name;
    cfg.vocab_size = static_cast<int64_t>(info.vocab_size);
    cfg.context_length = info.context_length > 0 ? static_cast<int64_t>(info.context_length) : 4096;
    cfg.hidden_size = static_cast<int64_t>(info.embedding_length);
    cfg.intermediate_size = static_cast<int64_t>(info.feed_forward_length);
    cfg.num_hidden_layers = static_cast<int64_t>(info.block_count);
    cfg.num_attention_heads = static_cast<int64_t>(info.head_count);
    cfg.num_key_value_heads = info.head_count_kv > 0
                                  ? static_cast<int64_t>(info.head_count_kv)
                                  : cfg.num_attention_heads;
    cfg.rms_norm_eps = info.rms_norm_eps > 0.0f ? info.rms_norm_eps : 1e-6f;
    cfg.rope_theta = info.rope_freq_base > 0.0f ? info.rope_freq_base : 10000.0f;

    // Infer exact head_dim (some Qwen/Gemma variants have explicit key_length != hidden/heads)
    if (auto kl = gguf.meta_int(info.architecture + ".attention.key_length")) {
      cfg.head_dim = *kl;
    } else if (cfg.num_attention_heads > 0) {
      cfg.head_dim = cfg.hidden_size / cfg.num_attention_heads;
    }

    if (cfg.hidden_size <= 0 || cfg.num_hidden_layers <= 0 || cfg.num_attention_heads <= 0 ||
        cfg.head_dim <= 0 || cfg.vocab_size <= 0) {
      return Status::Error(ErrorCode::CorruptedModel,
                           "Incomplete architectural hyperparameters in GGUF for " + cfg.architecture);
    }

    // Standard GGUF convention: `llama`/`mistral` permute Q/K weights to Interleaved pairs,
    // while `qwen2` uses NeoX split halves.
    cfg.rope_style = (info.architecture == "llama" || info.architecture == "mistral")
                         ? ops::RopeStyle::Interleaved
                         : ops::RopeStyle::NeoX;
    cfg.attention_qkv_bias = (gguf.find_tensor("blk.0.attn_q.bias") != nullptr);
    cfg.tie_word_embeddings = (gguf.find_tensor("output.weight") == nullptr);
    return cfg;
  }

  [[nodiscard]] Expected<TransformerWeights> load_weights(const GgufFile& gguf,
                                                          const ModelConfig& cfg) const override {
    TransformerWeights w;
    w.config = cfg;

    auto emb = gguf.get_tensor("token_embd.weight");
    if (!emb) return emb.status();
    w.token_embd = std::move(emb).value();

    auto onorm = load_required_f32_norm(gguf, "output_norm.weight");
    if (!onorm) return onorm.status();
    w.output_norm = std::move(onorm).value();

    if (gguf.find_tensor("output.weight")) {
      auto out_w = gguf.get_tensor("output.weight");
      if (!out_w) return out_w.status();
      w.output_proj = std::move(out_w).value();
    } else {
      w.output_proj = w.token_embd;  // Weight tying (used in Qwen2.5-Coder 0.5B/1.5B/3B)
    }

    w.layers.resize(static_cast<size_t>(cfg.num_hidden_layers));
    for (int64_t l = 0; l < cfg.num_hidden_layers; ++l) {
      const std::string p = "blk." + std::to_string(l) + ".";
      LayerWeights& lw = w.layers[static_cast<size_t>(l)];

      auto an = load_required_f32_norm(gguf, p + "attn_norm.weight");
      if (!an) return an.status();
      lw.attn_norm = std::move(an).value();

      auto wq = gguf.get_tensor(p + "attn_q.weight");
      auto wk = gguf.get_tensor(p + "attn_k.weight");
      auto wv = gguf.get_tensor(p + "attn_v.weight");
      auto wo = gguf.get_tensor(p + "attn_output.weight");
      if (!wq || !wk || !wv || !wo) {
        return Status::Error(ErrorCode::CorruptedModel, "Missing attention projection weights at layer " + std::to_string(l));
      }
      lw.wq = std::move(wq).value();
      lw.wk = std::move(wk).value();
      lw.wv = std::move(wv).value();
      lw.wo = std::move(wo).value();

      if (auto bq = load_optional_f32_bias(gguf, p + "attn_q.bias")) lw.bq = std::move(*bq);
      if (auto bk = load_optional_f32_bias(gguf, p + "attn_k.bias")) lw.bk = std::move(*bk);
      if (auto bv = load_optional_f32_bias(gguf, p + "attn_v.bias")) lw.bv = std::move(*bv);
      if (auto bo = load_optional_f32_bias(gguf, p + "attn_output.bias")) lw.bo = std::move(*bo);

      auto fn = load_required_f32_norm(gguf, p + "ffn_norm.weight");
      if (!fn) return fn.status();
      lw.ffn_norm = std::move(fn).value();

      auto gate = gguf.get_tensor(p + "ffn_gate.weight");
      auto up = gguf.get_tensor(p + "ffn_up.weight");
      auto down = gguf.get_tensor(p + "ffn_down.weight");
      if (!gate || !up || !down) {
        return Status::Error(ErrorCode::CorruptedModel, "Missing FFN weights at layer " + std::to_string(l));
      }
      lw.ffn_gate = std::move(gate).value();
      lw.ffn_up = std::move(up).value();
      lw.ffn_down = std::move(down).value();
    }

    return w;
  }
};

std::shared_ptr<IArchitectureAdapter> make_qwen2_llama_adapter() {
  return std::make_shared<Qwen2LlamaAdapter>();
}

}  // namespace gecko
