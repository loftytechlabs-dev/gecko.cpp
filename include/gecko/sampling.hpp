#pragma once

#include "gecko/core.hpp"
#include "gecko/tensor.hpp"

#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace gecko {

struct SamplingParams {
  float temperature = 0.0f;  // 0.0 = deterministic greedy decoding
  int32_t top_k = 40;
  float top_p = 0.95f;
  float min_p = 0.05f;
  float repeat_penalty = 1.0f;
  int32_t repeat_last_n = 64;
  float frequency_penalty = 0.0f;
  float presence_penalty = 0.0f;
  uint64_t seed = 42;
  int32_t max_tokens = 256;
  std::vector<std::string> stop_sequences;
  std::vector<int32_t> stop_token_ids;
};

struct SampleResult {
  int32_t token_id = 0;
  float probability = 1.0f;
  float logprob = 0.0f;
};

class Sampler {
public:
  explicit Sampler(SamplingParams params = {});

  void reset_seed(uint64_t seed) { rng_.seed(seed); }

  // Samples next token from raw logits [vocab_size] with penalty history applied.
  [[nodiscard]] Expected<SampleResult> sample(const Tensor& logits,
                                              const std::vector<int32_t>& recent_tokens);

  [[nodiscard]] const SamplingParams& params() const noexcept { return params_; }

private:
  SamplingParams params_;
  std::mt19937_64 rng_;
};

// Checks if generated text ends with any configured stop sequence; returns trimmed text if matched.
[[nodiscard]] bool check_stop_sequences(std::string& generated_text,
                                        const std::vector<std::string>& stop_sequences);

}  // namespace gecko
