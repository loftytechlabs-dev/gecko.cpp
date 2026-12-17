#include "gecko/kv_cache.hpp"

#include <cmath>
#include <limits>
#include <vector>

namespace gecko::attention {

Expected<Tensor> gqa_causal_attention(const Tensor& q,
                                      const KVCache& cache,
                                      int64_t layer_idx,
                                      int64_t q_start_pos,
                                      int64_t kv_len,
                                      int64_t n_heads,
                                      int64_t n_kv_heads,
                                      int64_t head_dim,
                                      float scale) {
  if (!q.valid() || q.dtype() != DType::F32 || q.ndim() != 3) {
    return Status::Error(ErrorCode::ShapeMismatch, "Attention q must be F32 [q_len, n_heads, head_dim]");
  }
  if (n_kv_heads <= 0 || (n_heads % n_kv_heads) != 0) {
    return Status::Error(ErrorCode::ShapeMismatch, "n_heads must be divisible by n_kv_heads");
  }
  const int64_t q_len = q.dim(0);
  if (q.dim(1) != n_heads || q.dim(2) != head_dim) {
    return Status::Error(ErrorCode::ShapeMismatch, "Attention q head dims mismatch");
  }
  if (kv_len <= 0 || kv_len > cache.max_seq_len()) {
    return Status::Error(ErrorCode::OutOfRange, "Invalid kv_len for attention");
  }

  Tensor qc = q.is_contiguous() ? q : q.contiguous().value();
  auto out_res = Tensor::zeros({q_len, n_heads * head_dim}, DType::F32);
  if (!out_res) return out_res;
  Tensor out = std::move(out_res).value();

  const float* pq = qc.data_as<float>();
  const float* pk = cache.key_data_f32(layer_idx);
  const float* pv = cache.value_data_f32(layer_idx);
  float* po = out.data_as<float>();

  const int64_t group_size = n_heads / n_kv_heads;
  const int64_t kv_stride = n_kv_heads * head_dim;
  std::vector<float> scores(static_cast<size_t>(kv_len), 0.0f);
  std::vector<float> probs(static_cast<size_t>(kv_len), 0.0f);

  for (int64_t qi = 0; qi < q_len; ++qi) {
    const int64_t abs_pos = q_start_pos + qi;
    const int64_t valid_kv = std::min(kv_len, abs_pos + 1);

    for (int64_t h = 0; h < n_heads; ++h) {
      const int64_t kvh = h / group_size;
      const float* q_vec = pq + (qi * n_heads + h) * head_dim;

      // Compute scaled dot-products over causal history [0..valid_kv)
      float max_score = -std::numeric_limits<float>::infinity();
      for (int64_t ki = 0; ki < valid_kv; ++ki) {
        const float* k_vec = pk + ki * kv_stride + kvh * head_dim;
        double dot = 0.0;
        for (int64_t d = 0; d < head_dim; ++d) {
          dot += static_cast<double>(q_vec[d]) * static_cast<double>(k_vec[d]);
        }
        float s = static_cast<float>(dot) * scale;
        scores[static_cast<size_t>(ki)] = s;
        if (s > max_score) max_score = s;
      }

      double sum_exp = 0.0;
      for (int64_t ki = 0; ki < valid_kv; ++ki) {
        float e = std::exp(scores[static_cast<size_t>(ki)] - max_score);
        probs[static_cast<size_t>(ki)] = e;
        sum_exp += static_cast<double>(e);
      }
      const float inv_sum = sum_exp > 0.0 ? static_cast<float>(1.0 / sum_exp) : 0.0f;

      float* o_vec = po + qi * (n_heads * head_dim) + h * head_dim;
      for (int64_t d = 0; d < head_dim; ++d) o_vec[d] = 0.0f;

      for (int64_t ki = 0; ki < valid_kv; ++ki) {
        const float w = probs[static_cast<size_t>(ki)] * inv_sum;
        const float* v_vec = pv + ki * kv_stride + kvh * head_dim;
        for (int64_t d = 0; d < head_dim; ++d) {
          o_vec[d] += w * v_vec[d];
        }
      }
    }
  }

  return out;
}

}  // namespace gecko::attention
