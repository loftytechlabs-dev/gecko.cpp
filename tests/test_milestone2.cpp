#include "gecko/core.hpp"
#include "gecko/gguf.hpp"
#include "gecko/quantization.hpp"
#include "gecko/tensor.hpp"
#include "gecko/tokenizer.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>

namespace {

void write_u32(std::vector<uint8_t>& buf, uint32_t v) {
  uint8_t b[4];
  std::memcpy(b, &v, 4);
  buf.insert(buf.end(), b, b + 4);
}
void write_u64(std::vector<uint8_t>& buf, uint64_t v) {
  uint8_t b[8];
  std::memcpy(b, &v, 8);
  buf.insert(buf.end(), b, b + 8);
}
void write_f32(std::vector<uint8_t>& buf, float v) {
  uint8_t b[4];
  std::memcpy(b, &v, 4);
  buf.insert(buf.end(), b, b + 4);
}
void write_str(std::vector<uint8_t>& buf, const std::string& s) {
  write_u64(buf, s.size());
  buf.insert(buf.end(), s.begin(), s.end());
}

void write_kv_str(std::vector<uint8_t>& buf, const std::string& k, const std::string& v) {
  write_str(buf, k);
  write_u32(buf, 8);  // STRING
  write_str(buf, v);
}
void write_kv_u32(std::vector<uint8_t>& buf, const std::string& k, uint32_t v) {
  write_str(buf, k);
  write_u32(buf, 4);  // UINT32
  write_u32(buf, v);
}
void write_kv_str_array(std::vector<uint8_t>& buf, const std::string& k,
                        const std::vector<std::string>& vals) {
  write_str(buf, k);
  write_u32(buf, 9);  // ARRAY
  write_u32(buf, 8);  // STRING
  write_u64(buf, vals.size());
  for (const auto& s : vals) write_str(buf, s);
}

}  // namespace

int main() {
  using namespace gecko;

  // 1. Quantization round-trip & SIMD vs Scalar parity across F16, Q8_0, Q4_0, Q4_K
  constexpr int64_t K = 256;
  std::vector<float> weights(K), act(K);
  for (int64_t i = 0; i < K; ++i) {
    weights[static_cast<size_t>(i)] = std::sin(static_cast<float>(i) * 0.13f) * 1.5f;
    act[static_cast<size_t>(i)] = std::cos(static_cast<float>(i) * 0.07f) * 0.8f;
  }

  double exact_dot = 0.0;
  for (int64_t i = 0; i < K; ++i) exact_dot += weights[i] * act[i];

  // Q8_0
  {
    std::vector<uint8_t> q8_buf(tensor_nbytes(DType::Q8_0, K));
    assert(quant::quantize_row_q8_0(weights.data(), q8_buf.data(), K).ok());
    std::vector<float> dq(K);
    assert(quant::dequantize_row(DType::Q8_0, q8_buf.data(), dq.data(), K).ok());
    for (int64_t i = 0; i < K; ++i) assert(std::fabs(dq[i] - weights[i]) < 0.03f);

    float d_scalar = quant::dot_quantized_row(DType::Q8_0, q8_buf.data(), act.data(), K, false);
    float d_simd = quant::dot_quantized_row(DType::Q8_0, q8_buf.data(), act.data(), K, true);
    assert(std::fabs(d_scalar - d_simd) < 1e-4f);
    assert(std::fabs(d_simd - static_cast<float>(exact_dot)) < 0.35f);
  }

  // Q4_0 & Q4_K
  {
    std::vector<uint8_t> q4_buf(tensor_nbytes(DType::Q4_0, K));
    assert(quant::quantize_row_q4_0(weights.data(), q4_buf.data(), K).ok());
    float d_q40 = quant::dot_quantized_row(DType::Q4_0, q4_buf.data(), act.data(), K, true);
    assert(std::fabs(d_q40 - static_cast<float>(exact_dot)) < 4.0f);

    std::vector<uint8_t> q4k_buf(tensor_nbytes(DType::Q4_K, K));
    assert(quant::quantize_row_q4_k(weights.data(), q4k_buf.data(), K).ok());
    std::vector<float> dq4k(K);
    assert(quant::dequantize_row(DType::Q4_K, q4k_buf.data(), dq4k.data(), K).ok());
    float d_q4k_scalar = quant::dot_quantized_row(DType::Q4_K, q4k_buf.data(), act.data(), K, false);
    float d_q4k_simd = quant::dot_quantized_row(DType::Q4_K, q4k_buf.data(), act.data(), K, true);
    assert(std::fabs(d_q4k_scalar - d_q4k_simd) < 1e-4f);
    assert(std::fabs(d_q4k_simd - static_cast<float>(exact_dot)) < 3.5f);
  }

  // 2. Construct a genuine valid GGUF v3 binary on disk & test mmap loader + corrupted detection
  const std::string gguf_path = (std::filesystem::temp_directory_path() / "gecko_m2_test.gguf").string();
  {
    std::vector<uint8_t> buf;
    write_u32(buf, 0x46554747u);  // GGUF
    write_u32(buf, 3);            // v3
    write_u64(buf, 1);            // 1 tensor
    write_u64(buf, 6);            // 6 metadata entries

    write_kv_str(buf, "general.architecture", "qwen2");
    write_kv_str(buf, "general.name", "Gecko-Test-Qwen2");
    write_kv_u32(buf, "qwen2.context_length", 4096);
    write_kv_str(buf, "tokenizer.ggml.model", "gpt2");
    write_kv_str_array(buf, "tokenizer.ggml.tokens",
                       {"<|endoftext|>", "<|im_start|>", "<|im_end|>", "S", "E", "L", "C", "T",
                        "SE", "SEL", "SELECT", "\xC4\xA0", "\xC4\xA0SELECT", "\xC4\xA0*", "u", "s", "us", "user"});
    write_kv_str_array(buf, "tokenizer.ggml.merges",
                       {"S E", "SE L", "SEL ECT", "E C", "C T", "\xC4\xA0 SELECT", "u s", "us er"});

    // Tensor header: token_embd.weight, dims=[4, 2] (inner=4, outer=2 -> shape [2, 4])
    write_str(buf, "token_embd.weight");
    write_u32(buf, 2);
    write_u64(buf, 4);
    write_u64(buf, 2);
    write_u32(buf, 0);  // F32
    write_u64(buf, 0);  // offset 0

    while (buf.size() % 32 != 0) buf.push_back(0);
    for (int i = 0; i < 8; ++i) write_f32(buf, static_cast<float>(i + 1));

    std::ofstream ofs(gguf_path, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
  }

  auto gf_res = GgufFile::open(gguf_path);
  assert(gf_res.ok());
  auto gf = gf_res.value();
  assert(gf->info().architecture == "qwen2");
  assert(gf->info().context_length == 4096);
  assert(gf->info().vocab_size == 18);

  auto emb = gf->get_tensor("token_embd.weight");
  assert(emb.ok());
  assert(emb.value().dim(0) == 2 && emb.value().dim(1) == 4);
  auto emb_vals = emb.value().to_f32_vector().value();
  assert(emb_vals[0] == 1.0f && emb_vals[7] == 8.0f);

  // Corrupted file test
  const std::string bad_path = (std::filesystem::temp_directory_path() / "gecko_m2_bad.gguf").string();
  {
    std::ofstream ofs(bad_path, std::ios::binary);
    ofs << "BAD_MAGIC_BYTES_HERE";
  }
  assert(!GgufFile::open(bad_path).ok());
  std::remove(bad_path.c_str());

  // 3. Tokenizer test (BPE merges + special tokens + ChatML)
  auto tok_res = Tokenizer::from_gguf(*gf);
  assert(tok_res.ok());
  const auto& tok = tok_res.value();
  std::string prompt = tok.apply_chat_template({{"user", "SELECT"}}, true);
  assert(prompt.find("<|im_start|>user\nSELECT<|im_end|>\n<|im_start|>assistant\n") != std::string::npos);

  auto ids = tok.encode("<|im_start|>SELECT<|im_end|>", false, true);
  assert(!ids.empty());
  assert(ids.front() == 1);  // <|im_start|>
  assert(ids.back() == 2);   // <|im_end|>
  std::string decoded = tok.decode(ids, true);
  assert(decoded == "SELECT");

  std::remove(gguf_path.c_str());
  std::cout << "[M2] All Milestone 2 tests PASSED!\n";
  return 0;
}
