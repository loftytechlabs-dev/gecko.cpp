#include "gecko/kv_cache.hpp"

#include <algorithm>
#include <cstring>

namespace gecko {

Expected<KVCache> KVCache::create(std::string session_id,
                                  int64_t num_layers,
                                  int64_t num_kv_heads,
                                  int64_t head_dim,
                                  int64_t max_seq_len,
                                  DType storage_dtype) {
  if (session_id.empty() || num_layers <= 0 || num_kv_heads <= 0 || head_dim <= 0 ||
      max_seq_len <= 0) {
    return Status::Error(ErrorCode::InvalidArgument, "Invalid KVCache dimensions or session_id");
  }
  KVCache cache;
  cache.session_id_ = std::move(session_id);
  cache.num_layers_ = num_layers;
  cache.num_kv_heads_ = num_kv_heads;
  cache.head_dim_ = head_dim;
  cache.max_seq_len_ = max_seq_len;
  cache.dtype_ = storage_dtype;

  const size_t per_layer_floats = static_cast<size_t>(max_seq_len * num_kv_heads * head_dim);
  cache.keys_.assign(static_cast<size_t>(num_layers), std::vector<float>(per_layer_floats, 0.0f));
  cache.values_.assign(static_cast<size_t>(num_layers), std::vector<float>(per_layer_floats, 0.0f));
  return cache;
}

size_t KVCache::memory_bytes() const noexcept {
  size_t total = 0;
  for (const auto& k : keys_) total += k.capacity() * sizeof(float);
  for (const auto& v : values_) total += v.capacity() * sizeof(float);
  return total;
}

Status KVCache::append(int64_t layer, int64_t seq_pos, const Tensor& k_new, const Tensor& v_new) {
  if (layer < 0 || layer >= num_layers_) {
    return Status::Error(ErrorCode::OutOfRange, "KVCache layer out of range");
  }
  if (!k_new.valid() || !v_new.valid() || k_new.dtype() != DType::F32 || v_new.dtype() != DType::F32) {
    return Status::Error(ErrorCode::TypeMismatch, "KVCache::append requires F32 tensors");
  }
  if (k_new.ndim() != 3 || v_new.ndim() != 3 || k_new.shape() != v_new.shape()) {
    return Status::Error(ErrorCode::ShapeMismatch, "KVCache::append requires [tokens, kv_heads, head_dim]");
  }
  const int64_t tokens = k_new.dim(0);
  if (k_new.dim(1) != num_kv_heads_ || k_new.dim(2) != head_dim_) {
    return Status::Error(ErrorCode::ShapeMismatch, "KVCache head dimensions mismatch");
  }
  if (seq_pos < 0 || seq_pos + tokens > max_seq_len_) {
    return Status::Error(ErrorCode::OutOfRange,
                         "KVCache context overflow: seq_pos=" + std::to_string(seq_pos) +
                             " + tokens=" + std::to_string(tokens) +
                             " > max_seq_len=" + std::to_string(max_seq_len_));
  }

  Tensor kc = k_new.is_contiguous() ? k_new : k_new.contiguous().value();
  Tensor vc = v_new.is_contiguous() ? v_new : v_new.contiguous().value();

  const size_t step = static_cast<size_t>(num_kv_heads_ * head_dim_);
  const size_t copy_floats = static_cast<size_t>(tokens) * step;
  const size_t dst_off = static_cast<size_t>(seq_pos) * step;

  std::memcpy(keys_[static_cast<size_t>(layer)].data() + dst_off, kc.data_as<float>(),
              copy_floats * sizeof(float));
  std::memcpy(values_[static_cast<size_t>(layer)].data() + dst_off, vc.data_as<float>(),
              copy_floats * sizeof(float));
  return Status::Ok();
}

Status KVCache::truncate(int64_t new_len) noexcept {
  if (new_len < 0 || new_len > seq_len_) {
    return Status::Error(ErrorCode::OutOfRange, "Invalid KVCache truncate length");
  }
  seq_len_ = new_len;
  if (static_cast<size_t>(new_len) < cached_tokens_.size()) {
    cached_tokens_.resize(static_cast<size_t>(new_len));
  }
  return Status::Ok();
}

const float* KVCache::key_data_f32(int64_t layer) const noexcept {
  return keys_[static_cast<size_t>(layer)].data();
}

const float* KVCache::value_data_f32(int64_t layer) const noexcept {
  return values_[static_cast<size_t>(layer)].data();
}

int64_t KVCache::prefix_match_len(const std::vector<int32_t>& prompt_tokens) const noexcept {
  const size_t limit = std::min({prompt_tokens.size(), cached_tokens_.size(), static_cast<size_t>(seq_len_)});
  size_t matched = 0;
  while (matched < limit && prompt_tokens[matched] == cached_tokens_[matched]) {
    ++matched;
  }
  // Never reuse 100% of prompt tokens without leaving at least 1 token to evaluate for fresh logits
  if (matched == prompt_tokens.size() && matched > 0) {
    matched -= 1;
  }
  return static_cast<int64_t>(matched);
}

}  // namespace gecko
