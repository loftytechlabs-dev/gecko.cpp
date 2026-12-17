#include "gecko/sampling.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <unordered_map>

namespace gecko {

Sampler::Sampler(SamplingParams params) : params_(std::move(params)), rng_(params_.seed) {}

Expected<SampleResult> Sampler::sample(const Tensor& logits,
                                       const std::vector<int32_t>& recent_tokens) {
  if (!logits.valid() || logits.dtype() != DType::F32 || logits.numel() <= 0) {
    return Status::Error(ErrorCode::InvalidArgument, "Sampler requires valid non-empty F32 logits");
  }
  Tensor lc = logits.is_contiguous() ? logits : logits.contiguous().value();
  const int64_t vocab = lc.numel();
  std::vector<float> work(static_cast<size_t>(vocab));
  std::copy(lc.data_as<float>(), lc.data_as<float>() + vocab, work.begin());

  // Apply repetition, frequency, and presence penalties across recent window
  if (params_.repeat_penalty != 1.0f || params_.frequency_penalty != 0.0f ||
      params_.presence_penalty != 0.0f) {
    std::unordered_map<int32_t, int32_t> counts;
    const size_t start = recent_tokens.size() > static_cast<size_t>(params_.repeat_last_n)
                             ? recent_tokens.size() - static_cast<size_t>(params_.repeat_last_n)
                             : 0;
    for (size_t i = start; i < recent_tokens.size(); ++i) {
      int32_t tid = recent_tokens[i];
      if (tid >= 0 && tid < vocab) counts[tid]++;
    }
    for (const auto& [tid, cnt] : counts) {
      float& val = work[static_cast<size_t>(tid)];
      if (params_.repeat_penalty != 1.0f) {
        val = (val <= 0.0f) ? (val * params_.repeat_penalty) : (val / params_.repeat_penalty);
      }
      val -= static_cast<float>(cnt) * params_.frequency_penalty + params_.presence_penalty;
    }
  }

  // Softmax helper over arbitrary subset or full work buffer
  if (params_.temperature <= 0.0f) {
    int32_t best_id = 0;
    float best_logit = work[0];
    for (int64_t i = 1; i < vocab; ++i) {
      if (work[static_cast<size_t>(i)] > best_logit) {
        best_logit = work[static_cast<size_t>(i)];
        best_id = static_cast<int32_t>(i);
      }
    }
    double sum_exp = 0.0;
    for (int64_t i = 0; i < vocab; ++i) {
      sum_exp += std::exp(static_cast<double>(work[static_cast<size_t>(i)] - best_logit));
    }
    float prob = sum_exp > 0.0 ? static_cast<float>(1.0 / sum_exp) : 1.0f;
    return SampleResult{best_id, prob, std::log(std::max(prob, 1e-12f))};
  }

  const float inv_temp = 1.0f / std::max(params_.temperature, 1e-5f);
  struct Cand {
    int32_t id;
    float prob;
  };
  std::vector<Cand> cands;
  cands.reserve(static_cast<size_t>(vocab));
  for (int64_t i = 0; i < vocab; ++i) {
    cands.push_back({static_cast<int32_t>(i), work[static_cast<size_t>(i)] * inv_temp});
  }

  // Top-k truncation before softmax normalization
  if (params_.top_k > 0 && static_cast<size_t>(params_.top_k) < cands.size()) {
    std::partial_sort(cands.begin(), cands.begin() + params_.top_k, cands.end(),
                      [](const Cand& a, const Cand& b) { return a.prob > b.prob; });
    cands.resize(static_cast<size_t>(params_.top_k));
  } else {
    std::sort(cands.begin(), cands.end(),
              [](const Cand& a, const Cand& b) { return a.prob > b.prob; });
  }

  const float max_l = cands.front().prob;
  double sum = 0.0;
  for (auto& c : cands) {
    c.prob = std::exp(c.prob - max_l);
    sum += static_cast<double>(c.prob);
  }
  const float inv_sum = sum > 0.0 ? static_cast<float>(1.0 / sum) : 1.0f;
  for (auto& c : cands) c.prob *= inv_sum;

  // Min-p filtering relative to highest probability token
  if (params_.min_p > 0.0f && params_.min_p < 1.0f && !cands.empty()) {
    const float thresh = cands.front().prob * params_.min_p;
    size_t keep = 1;
    while (keep < cands.size() && cands[keep].prob >= thresh) ++keep;
    cands.resize(keep);
  }

  // Top-p (nucleus) filtering
  if (params_.top_p > 0.0f && params_.top_p < 1.0f && cands.size() > 1) {
    float cum = 0.0f;
    size_t keep = 0;
    for (size_t i = 0; i < cands.size(); ++i) {
      cum += cands[i].prob;
      keep = i + 1;
      if (cum >= params_.top_p) break;
    }
    cands.resize(keep);
  }

  // Renormalize filtered distribution and draw from PRNG
  double total_p = 0.0;
  for (const auto& c : cands) total_p += static_cast<double>(c.prob);
  std::uniform_real_distribution<double> dist(0.0, total_p > 0.0 ? total_p : 1.0);
  double r = dist(rng_);
  double acc = 0.0;
  Cand chosen = cands.front();
  for (const auto& c : cands) {
    acc += static_cast<double>(c.prob);
    if (acc >= r) {
      chosen = c;
      break;
    }
  }
  float norm_p = total_p > 0.0 ? static_cast<float>(chosen.prob / total_p) : 1.0f;
  return SampleResult{chosen.id, norm_p, std::log(std::max(norm_p, 1e-12f))};
}

bool check_stop_sequences(std::string& generated_text,
                          const std::vector<std::string>& stop_sequences) {
  for (const auto& stop : stop_sequences) {
    if (stop.empty()) continue;
    size_t pos = generated_text.rfind(stop);
    if (pos != std::string::npos && pos + stop.size() == generated_text.size()) {
      generated_text.erase(pos);
      return true;
    }
  }
  return false;
}

}  // namespace gecko
