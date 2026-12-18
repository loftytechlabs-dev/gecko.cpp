#include "gecko/core.hpp"
#include "gecko/gguf.hpp"
#include "gecko/kv_cache.hpp"
#include "gecko/quantization.hpp"
#include "gecko/sampling.hpp"
#include "gecko/transformer.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

void w32(std::vector<uint8_t>& b, uint32_t v) {
  uint8_t x[4];
  std::memcpy(x, &v, 4);
  b.insert(b.end(), x, x + 4);
}
void w64(std::vector<uint8_t>& b, uint64_t v) {
  uint8_t x[8];
  std::memcpy(x, &v, 8);
  b.insert(b.end(), x, x + 8);
}
void wf32(std::vector<uint8_t>& b, float v) {
  uint8_t x[4];
  std::memcpy(x, &v, 4);
  b.insert(b.end(), x, x + 4);
}
void wstr(std::vector<uint8_t>& b, const std::string& s) {
  w64(b, s.size());
  b.insert(b.end(), s.begin(), s.end());
}
void kv_str(std::vector<uint8_t>& b, const std::string& k, const std::string& v) {
  wstr(b, k);
  w32(b, 8);
  wstr(b, v);
}
void kv_u32(std::vector<uint8_t>& b, const std::string& k, uint32_t v) {
  wstr(b, k);
  w32(b, 4);
  w32(b, v);
}
void kv_f32(std::vector<uint8_t>& b, const std::string& k, float v) {
  wstr(b, k);
  w32(b, 6);
  wf32(b, v);
}
void kv_sarr(std::vector<uint8_t>& b, const std::string& k, const std::vector<std::string>& arr) {
  wstr(b, k);
  w32(b, 9);
  w32(b, 8);
  w64(b, arr.size());
  for (const auto& s : arr) wstr(b, s);
}

struct TensorEntry {
  std::string name;
  std::vector<uint64_t> gguf_dims;  // inner -> outer
  uint32_t dtype_id;
  std::vector<uint8_t> bytes;
  uint64_t rel_off = 0;
};

TensorEntry make_f32(const std::string& name, std::vector<uint64_t> dims, float seed) {
  uint64_t n = 1;
  for (auto d : dims) n *= d;
  std::vector<uint8_t> bytes(n * 4);
  for (uint64_t i = 0; i < n; ++i) {
    float v = 0.08f * std::sin(seed + static_cast<float>(i) * 0.37f);
    std::memcpy(bytes.data() + i * 4, &v, 4);
  }
  return {name, std::move(dims), 0, std::move(bytes), 0};
}

TensorEntry make_ones(const std::string& name, uint64_t n) {
  std::vector<uint8_t> bytes(n * 4);
  for (uint64_t i = 0; i < n; ++i) {
    float v = 1.0f;
    std::memcpy(bytes.data() + i * 4, &v, 4);
  }
  return {name, {n}, 0, std::move(bytes), 0};
}

TensorEntry make_q8_0(const std::string& name, uint64_t inner_k, uint64_t outer_n, float seed) {
  std::vector<float> fp(inner_k * outer_n);
  for (size_t i = 0; i < fp.size(); ++i) {
    fp[i] = 0.09f * std::cos(seed + static_cast<float>(i) * 0.21f);
  }
  size_t row_bytes = gecko::tensor_nbytes(gecko::DType::Q8_0, static_cast<int64_t>(inner_k));
  std::vector<uint8_t> bytes(outer_n * row_bytes);
  for (uint64_t r = 0; r < outer_n; ++r) {
    auto st = gecko::quant::quantize_row_q8_0(fp.data() + r * inner_k, bytes.data() + r * row_bytes,
                                             static_cast<int64_t>(inner_k));
    assert(st.ok());
  }
  return {name, {inner_k, outer_n}, 8, std::move(bytes), 0};
}

void write_tiny_qwen2_gguf(const std::string& path, const std::string& arch = "qwen2") {
  // Tiny 2-layer GQA Qwen2 config: hidden=32, ffn=64, heads=4, kv_heads=2, head_dim=8, vocab=32
  std::vector<TensorEntry> ts;
  ts.push_back(make_q8_0("token_embd.weight", 32, 32, 1.0f));
  ts.push_back(make_ones("output_norm.weight", 32));
  // Omit output.weight to verify tied embeddings fallback cleanly!
  for (int l = 0; l < 2; ++l) {
    std::string p = "blk." + std::to_string(l) + ".";
    float s = 2.0f + static_cast<float>(l) * 10.0f;
    ts.push_back(make_ones(p + "attn_norm.weight", 32));
    ts.push_back(make_q8_0(p + "attn_q.weight", 32, 32, s + 0.1f));
    ts.push_back(make_q8_0(p + "attn_k.weight", 32, 16, s + 0.2f));
    ts.push_back(make_q8_0(p + "attn_v.weight", 32, 16, s + 0.3f));
    ts.push_back(make_f32(p + "attn_q.bias", {32}, s + 0.4f));
    ts.push_back(make_f32(p + "attn_k.bias", {16}, s + 0.5f));
    ts.push_back(make_f32(p + "attn_v.bias", {16}, s + 0.6f));
    ts.push_back(make_q8_0(p + "attn_output.weight", 32, 32, s + 0.7f));
    ts.push_back(make_ones(p + "ffn_norm.weight", 32));
    ts.push_back(make_q8_0(p + "ffn_gate.weight", 32, 64, s + 0.8f));
    ts.push_back(make_q8_0(p + "ffn_up.weight", 32, 64, s + 0.9f));
    ts.push_back(make_q8_0(p + "ffn_down.weight", 64, 32, s + 1.0f));
  }

  uint64_t off = 0;
  for (auto& t : ts) {
    t.rel_off = off;
    uint64_t sz = t.bytes.size();
    uint64_t aligned = (sz + 31ull) & ~31ull;
    off += aligned;
  }

  std::vector<std::string> vocab;
  for (int i = 0; i < 32; ++i) vocab.push_back("tok_" + std::to_string(i));
  vocab[0] = "<|endoftext|>";
  vocab[1] = "<|im_start|>";
  vocab[2] = "<|im_end|>";

  std::vector<uint8_t> out;
  w32(out, 0x46554747u);
  w32(out, 3);
  w64(out, ts.size());
  w64(out, 11);

  kv_str(out, "general.architecture", arch);
  kv_str(out, "general.name", "Gecko-Tiny-Qwen2");
  kv_u32(out, arch + ".context_length", 128);
  kv_u32(out, arch + ".embedding_length", 32);
  kv_u32(out, arch + ".block_count", 2);
  kv_u32(out, arch + ".attention.head_count", 4);
  kv_u32(out, arch + ".attention.head_count_kv", 2);
  kv_u32(out, arch + ".feed_forward_length", 64);
  kv_f32(out, arch + ".rope.freq_base", 1000000.0f);
  kv_str(out, "tokenizer.ggml.model", "gpt2");
  kv_sarr(out, "tokenizer.ggml.tokens", vocab);

  for (const auto& t : ts) {
    wstr(out, t.name);
    w32(out, static_cast<uint32_t>(t.gguf_dims.size()));
    for (auto d : t.gguf_dims) w64(out, d);
    w32(out, t.dtype_id);
    w64(out, t.rel_off);
  }
  while (out.size() % 32 != 0) out.push_back(0);
  for (const auto& t : ts) {
    out.insert(out.end(), t.bytes.begin(), t.bytes.end());
    while (out.size() % 32 != 0) out.push_back(0);
  }

  std::ofstream ofs(path, std::ios::binary);
  ofs.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
}

}  // namespace

int main() {
  using namespace gecko;

  const std::string model_path = (std::filesystem::temp_directory_path() / "gecko_m3_qwen2.gguf").string();
  write_tiny_qwen2_gguf(model_path, "qwen2");

  // 1. Load tiny quantized Qwen2 model
  auto model_res = TransformerModel::load_from_gguf(model_path);
  assert(model_res.ok());
  auto model = model_res.value();
  assert(model->config().hidden_size == 32);
  assert(model->config().num_key_value_heads == 2);
  assert(model->config().attention_qkv_bias == true);
  assert(model->config().tie_word_embeddings == true);

  // 2. Verify KV cache equivalence: 1-shot 5-token prefill vs 3-token prefill + 2 incremental decode steps
  auto cache_full = KVCache::create("sess_full", 2, 2, 8, 64).value();
  auto logits_full = model->forward({1, 5, 9, 12, 7}, 0, cache_full).value().to_f32_vector().value();

  auto cache_inc = KVCache::create("sess_inc", 2, 2, 8, 64).value();
  assert(model->forward({1, 5, 9}, 0, cache_inc).ok());
  assert(cache_inc.current_len() == 3);
  assert(model->forward({12}, 3, cache_inc).ok());
  assert(cache_inc.current_len() == 4);
  auto logits_inc = model->forward({7}, 4, cache_inc).value().to_f32_vector().value();

  assert(logits_full.size() == 32 && logits_inc.size() == 32);
  float max_diff = 0.0f;
  for (size_t i = 0; i < logits_full.size(); ++i) {
    max_diff = std::max(max_diff, std::fabs(logits_full[i] - logits_inc[i]));
  }
  std::cout << "[M3-4] KV-cache incremental vs full prefill max_diff = " << max_diff << "\n";
  assert(max_diff < 1e-4f);

  // 3. KV cache overflow protection & prefix reuse check
  cache_inc.record_prompt_tokens({1, 5, 9, 12, 7});
  assert(cache_inc.prefix_match_len({1, 5, 9, 20}) == 3);
  assert(!model->forward({1, 2}, 63, cache_inc).ok());  // overflow rejected cleanly

  // 4. Sampling tests (greedy determinism + seeded top-p + stop sequence)
  auto l_tensor = Tensor::from_f32({8}, {0.1f, 0.2f, 5.0f, 1.0f, 0.5f, 0.3f, 0.4f, 0.0f}).value();
  Sampler greedy(SamplingParams{.temperature = 0.0f});
  assert(greedy.sample(l_tensor, {}).value().token_id == 2);

  Sampler samp_a(SamplingParams{.temperature = 0.8f, .top_k = 4, .top_p = 0.9f, .seed = 1234});
  Sampler samp_b(SamplingParams{.temperature = 0.8f, .top_k = 4, .top_p = 0.9f, .seed = 1234});
  assert(samp_a.sample(l_tensor, {}).value().token_id == samp_b.sample(l_tensor, {}).value().token_id);

  std::string gen = "SELECT * FROM users;\n<|end|>";
  assert(check_stop_sequences(gen, {"<|end|>"}));
  assert(gen == "SELECT * FROM users;\n");

  // 5. Unsupported architecture rejection
  const std::string bad_arch_path = (std::filesystem::temp_directory_path() / "gecko_m3_unsupported.gguf").string();
  write_tiny_qwen2_gguf(bad_arch_path, "unknown_mamba_v9");
  auto unsupported = TransformerModel::load_from_gguf(bad_arch_path);
  assert(!unsupported.ok());
  assert(unsupported.status().code == ErrorCode::UnsupportedArchitecture);

  std::remove(model_path.c_str());
  std::remove(bad_arch_path.c_str());
  std::cout << "[M3-4] All Milestone 3 & 4 tests PASSED!\n";
  return 0;
}
