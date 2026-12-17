#pragma once

#include "gecko/core.hpp"
#include "gecko/tensor.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace gecko {

class KVCache {
public:
  static Expected<KVCache> create(std::string session_id,
                                  int64_t num_layers,
                                  int64_t num_kv_heads,
                                  int64_t head_dim,
                                  int64_t max_seq_len,
                                  DType storage_dtype = DType::F32);

  [[nodiscard]] const std::string& session_id() const noexcept { return session_id_; }
  [[nodiscard]] int64_t num_layers() const noexcept { return num_layers_; }
  [[nodiscard]] int64_t num_kv_heads() const noexcept { return num_kv_heads_; }
  [[nodiscard]] int64_t head_dim() const noexcept { return head_dim_; }
  [[nodiscard]] int64_t max_seq_len() const noexcept { return max_seq_len_; }
  [[nodiscard]] int64_t current_len() const noexcept { return seq_len_; }
  [[nodiscard]] size_t memory_bytes() const noexcept;

  // Appends k_new/v_new shaped [tokens, num_kv_heads, head_dim] for a specific layer at seq_pos.
  Status append(int64_t layer, int64_t seq_pos, const Tensor& k_new, const Tensor& v_new);
  void commit_tokens(int64_t new_total_seq_len) noexcept { seq_len_ = new_total_seq_len; }
  void clear() noexcept { seq_len_ = 0; }
  Status truncate(int64_t new_len) noexcept;

  // Computes contiguous slices [kv_len, num_kv_heads, head_dim] in F32 for attention.
  [[nodiscard]] const float* key_data_f32(int64_t layer) const noexcept;
  [[nodiscard]] const float* value_data_f32(int64_t layer) const noexcept;
  [[nodiscard]] size_t layer_stride_floats() const noexcept {
    return static_cast<size_t>(num_kv_heads_ * head_dim_);
  }

  // Prompt prefix matching helper (returns number of leading tokens shared with cached prompt).
  [[nodiscard]] int64_t prefix_match_len(const std::vector<int32_t>& prompt_tokens) const noexcept;
  void record_prompt_tokens(const std::vector<int32_t>& tokens) { cached_tokens_ = tokens; }
  [[nodiscard]] const std::vector<int32_t>& cached_tokens() const noexcept { return cached_tokens_; }

private:
  KVCache() = default;
  std::string session_id_;
  int64_t num_layers_ = 0;
  int64_t num_kv_heads_ = 0;
  int64_t head_dim_ = 0;
  int64_t max_seq_len_ = 0;
  int64_t seq_len_ = 0;
  DType dtype_ = DType::F32;

  // Per layer: contiguous [max_seq_len, num_kv_heads, head_dim] in F32 (or F16 converted cleanly).
  std::vector<std::vector<float>> keys_;
  std::vector<std::vector<float>> values_;
  std::vector<int32_t> cached_tokens_;
};

// Grouped-query / multi-head causal self-attention across CPU or hardware backend.
namespace attention {

Expected<Tensor> gqa_causal_attention(const Tensor& q,      // [q_len, n_heads, head_dim]
                                      const KVCache& cache,
                                      int64_t layer_idx,
                                      int64_t q_start_pos,
                                      int64_t kv_len,
                                      int64_t n_heads,
                                      int64_t n_kv_heads,
                                      int64_t head_dim,
                                      float scale);

}  // namespace attention

}  // namespace gecko
