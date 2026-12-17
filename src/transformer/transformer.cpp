#include "gecko/transformer.hpp"

#include "gecko/quantization.hpp"

#include <cmath>
#include <numeric>
#include <vector>

namespace gecko {

Expected<std::shared_ptr<TransformerModel>> TransformerModel::load_from_gguf(const std::string& path) {
  auto gguf_res = GgufFile::open(path);
  if (!gguf_res) return gguf_res.status();
  auto gguf = std::move(gguf_res).value();

  auto adapter = ArchitectureRegistry::instance().find(gguf->info().architecture);
  if (!adapter) {
    return Status::Error(ErrorCode::UnsupportedArchitecture,
                         "Unsupported model architecture '" + gguf->info().architecture +
                             "'. Supported: qwen2, llama, mistral, smollm");
  }

  auto cfg_res = adapter->parse_config(*gguf);
  if (!cfg_res) return cfg_res.status();

  auto weights_res = adapter->load_weights(*gguf, cfg_res.value());
  if (!weights_res) return weights_res.status();

  auto tok_res = Tokenizer::from_gguf(*gguf);
  if (!tok_res) return tok_res.status();

  auto model = std::shared_ptr<TransformerModel>(new TransformerModel());
  model->gguf_ = std::move(gguf);
  model->weights_ = std::move(weights_res).value();
  model->tokenizer_ = std::move(tok_res).value();
  return model;
}

Expected<Tensor> TransformerModel::forward(const std::vector<int32_t>& token_ids,
                                           int64_t start_pos,
                                           KVCache& kv_cache,
                                           int num_threads,
                                           bool use_simd) const {
  if (token_ids.empty()) {
    return Status::Error(ErrorCode::InvalidArgument, "TransformerModel::forward requires >=1 token");
  }
  const auto& cfg = weights_.config;
  const int64_t seq_len = static_cast<int64_t>(token_ids.size());
  if (start_pos < 0 || start_pos + seq_len > kv_cache.max_seq_len()) {
    return Status::Error(ErrorCode::OutOfRange, "Forward pass exceeds KV cache max_seq_len");
  }

  // Build hidden state [seq_len, hidden_size] via direct row decoding from token_embd
  auto hidden_res = Tensor::zeros({seq_len, cfg.hidden_size}, DType::F32);
  if (!hidden_res) return hidden_res;
  Tensor hidden = std::move(hidden_res).value();
  float* ph = hidden.data_as<float>();
  for (int64_t t = 0; t < seq_len; ++t) {
    Status st = quant::lookup_embedding_row(weights_.token_embd, token_ids[static_cast<size_t>(t)],
                                            ph + t * cfg.hidden_size);
    if (!st.ok()) return st;
  }

  std::vector<int32_t> positions(static_cast<size_t>(seq_len));
  std::iota(positions.begin(), positions.end(), static_cast<int32_t>(start_pos));
  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
  const int64_t kv_len = start_pos + seq_len;

  auto project = [&](const Tensor& x, const Tensor& w, const Tensor* bias,
                     int64_t layer_idx) -> Expected<Tensor> {
    if (gpu_matmul_ && layer_idx < gpu_layers_ && x.dtype() == DType::F32) {
      auto gr = gpu_matmul_(x, w, bias);
      if (gr) {
        gpu_ops_.fetch_add(1, std::memory_order_relaxed);
        return gr;
      }
      cpu_fallback_ops_.fetch_add(1, std::memory_order_relaxed);
    } else {
      cpu_fallback_ops_.fetch_add(1, std::memory_order_relaxed);
    }
    return quant::quantized_matmul(x, w, bias, num_threads, use_simd);
  };

  for (int64_t l = 0; l < cfg.num_hidden_layers; ++l) {
    const LayerWeights& lw = weights_.layers[static_cast<size_t>(l)];

    // 1. Attention RMSNorm
    auto x_norm = ops::rms_norm(hidden, lw.attn_norm, cfg.rms_norm_eps);
    if (!x_norm) return x_norm.status();

    // 2. Q, K, V projections (+ optional Qwen2 biases)
    auto q_proj = project(x_norm.value(), lw.wq, lw.bq.valid() ? &lw.bq : nullptr, l);
    auto k_proj = project(x_norm.value(), lw.wk, lw.bk.valid() ? &lw.bk : nullptr, l);
    auto v_proj = project(x_norm.value(), lw.wv, lw.bv.valid() ? &lw.bv : nullptr, l);
    if (!q_proj || !k_proj || !v_proj) {
      return !q_proj ? q_proj.status() : (!k_proj ? k_proj.status() : v_proj.status());
    }

    auto q_heads = q_proj.value().reshape({seq_len, cfg.num_attention_heads, cfg.head_dim});
    auto k_heads = k_proj.value().reshape({seq_len, cfg.num_key_value_heads, cfg.head_dim});
    auto v_heads = v_proj.value().reshape({seq_len, cfg.num_key_value_heads, cfg.head_dim});
    if (!q_heads || !k_heads || !v_heads) return Status::Error(ErrorCode::ShapeMismatch, "QKV head reshape failed");

    // 3. Apply Rotary Positional Embeddings
    auto q_rope = ops::apply_rope(q_heads.value(), positions, cfg.head_dim, cfg.rope_theta, cfg.rope_style);
    auto k_rope = ops::apply_rope(k_heads.value(), positions, cfg.head_dim, cfg.rope_theta, cfg.rope_style);
    if (!q_rope || !k_rope) return !q_rope ? q_rope.status() : k_rope.status();

    // 4. Append K/V to layer cache
    Status kst = kv_cache.append(l, start_pos, k_rope.value(), v_heads.value());
    if (!kst.ok()) return kst;

    // 5. Causal GQA attention
    auto attn_ctx = attention::gqa_causal_attention(q_rope.value(), kv_cache, l, start_pos, kv_len,
                                                    cfg.num_attention_heads, cfg.num_key_value_heads,
                                                    cfg.head_dim, attn_scale);
    if (!attn_ctx) return attn_ctx.status();

    // 6. Output projection & residual
    auto attn_out = project(attn_ctx.value(), lw.wo, lw.bo.valid() ? &lw.bo : nullptr, l);
    if (!attn_out) return attn_out.status();
    auto h_after_attn = ops::add(hidden, attn_out.value());
    if (!h_after_attn) return h_after_attn.status();
    hidden = std::move(h_after_attn).value();

    // 7. FFN RMSNorm + SwiGLU MLP + residual
    auto f_norm = ops::rms_norm(hidden, lw.ffn_norm, cfg.rms_norm_eps);
    if (!f_norm) return f_norm.status();
    auto gate = project(f_norm.value(), lw.ffn_gate, nullptr, l);
    auto up = project(f_norm.value(), lw.ffn_up, nullptr, l);
    if (!gate || !up) return !gate ? gate.status() : up.status();
    auto act = ops::swiglu(gate.value(), up.value());
    if (!act) return act.status();
    auto down = project(act.value(), lw.ffn_down, nullptr, l);
    if (!down) return down.status();
    auto h_after_ffn = ops::add(hidden, down.value());
    if (!h_after_ffn) return h_after_ffn.status();
    hidden = std::move(h_after_ffn).value();
  }

  kv_cache.commit_tokens(kv_len);

  // Extract last token hidden state [1, hidden_size] -> final RMSNorm -> logits [vocab_size]
  auto last_tok = hidden.slice(0, seq_len - 1, seq_len);
  if (!last_tok) return last_tok.status();
  auto normed_last = ops::rms_norm(last_tok.value(), weights_.output_norm, cfg.rms_norm_eps);
  if (!normed_last) return normed_last.status();
  auto logits_2d = project(normed_last.value(), weights_.output_proj, nullptr, 0);
  if (!logits_2d) return logits_2d.status();
  return logits_2d.value().reshape({cfg.vocab_size});
}

}  // namespace gecko
