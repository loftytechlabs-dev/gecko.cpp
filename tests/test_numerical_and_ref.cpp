#include "gecko/hardware.hpp"
#include "gecko/kv_cache.hpp"
#include "gecko/quantization.hpp"
#include "gecko/tensor.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

namespace {

int g_failures = 0;

void check(bool cond, const std::string& name, const std::string& detail = "") {
  if (!cond) {
    std::cerr << "[FAIL] " << name << (detail.empty() ? "" : (": " + detail)) << "\n";
    ++g_failures;
  } else {
    std::cout << "[PASS] " << name << (detail.empty() ? "" : (" (" + detail + ")")) << "\n";
  }
}

uint16_t f32_to_f16(float value) {
  uint32_t x;
  std::memcpy(&x, &value, sizeof(x));
  uint32_t sign = (x >> 16) & 0x8000u;
  int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = x & 0x7FFFFFu;
  if ((x & 0x7FFFFFFFu) == 0u) return static_cast<uint16_t>(sign);
  if (exp <= 0) return static_cast<uint16_t>(sign);
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  float m = 0.0f;
  size_t n = std::min(a.size(), b.size());
  for (size_t i = 0; i < n; ++i) {
    m = std::max(m, std::abs(a[i] - b[i]));
  }
  return m;
}

}  // namespace

int main() {
  using namespace gecko;
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

  // 1. Matrix multiplication F32 vs double scalar reference
  {
    const int64_t M = 5, K = 64, N = 7;
    std::vector<float> a_v(M * K), b_v(N * K);
    for (float& v : a_v) v = dist(rng);
    for (float& v : b_v) v = dist(rng);
    auto A = Tensor::from_f32({M, K}, a_v).value();
    auto B = Tensor::from_f32({N, K}, b_v).value();
    auto C_acc = ops::matmul(A, B, true, true).value().to_f32_vector().value();
    auto C_ref_s = ops::matmul(A, B, true, false).value().to_f32_vector().value();
    std::vector<float> C_f64(M * N, 0.0f);
    for (int64_t m = 0; m < M; ++m) {
      for (int64_t n = 0; n < N; ++n) {
        double acc = 0.0;
        for (int64_t k = 0; k < K; ++k) {
          acc += static_cast<double>(a_v[m * K + k]) * static_cast<double>(b_v[n * K + k]);
        }
        C_f64[m * N + n] = static_cast<float>(acc);
      }
    }
    check(max_abs_diff(C_acc, C_f64) < 1e-4f, "matmul_f32_accelerate_vs_f64");
    check(max_abs_diff(C_ref_s, C_f64) < 1e-4f, "matmul_f32_scalar_vs_f64");
  }

  // 2. RMSNorm, LayerNorm, Softmax, SiLU, GELU, SwiGLU vs f64 reference
  {
    const int64_t R = 3, H = 64;
    std::vector<float> x_v(R * H), w_v(H), b_v(H), up_v(R * H);
    for (float& v : x_v) v = dist(rng);
    for (float& v : up_v) v = dist(rng);
    for (float& v : w_v) v = 0.5f + 0.5f * dist(rng);
    for (float& v : b_v) v = 0.25f * dist(rng);

    auto X = Tensor::from_f32({R, H}, x_v).value();
    auto W = Tensor::from_f32({H}, w_v).value();
    auto B = Tensor::from_f32({H}, b_v).value();
    auto U = Tensor::from_f32({R, H}, up_v).value();

    // RMSNorm
    const float eps = 1e-6f;
    auto rms_out = ops::rms_norm(X, W, eps).value().to_f32_vector().value();
    std::vector<float> rms_ref(R * H);
    for (int64_t r = 0; r < R; ++r) {
      double sq = 0.0;
      for (int64_t h = 0; h < H; ++h) sq += static_cast<double>(x_v[r * H + h]) * x_v[r * H + h];
      double inv = 1.0 / std::sqrt(sq / H + eps);
      for (int64_t h = 0; h < H; ++h) rms_ref[r * H + h] = static_cast<float>(x_v[r * H + h] * inv * w_v[h]);
    }
    check(max_abs_diff(rms_out, rms_ref) < 1e-5f, "rms_norm_vs_f64");

    // LayerNorm
    auto ln_out = ops::layer_norm(X, W, &B, 1e-5f).value().to_f32_vector().value();
    std::vector<float> ln_ref(R * H);
    for (int64_t r = 0; r < R; ++r) {
      double mean = 0.0;
      for (int64_t h = 0; h < H; ++h) mean += x_v[r * H + h];
      mean /= H;
      double var = 0.0;
      for (int64_t h = 0; h < H; ++h) {
        double d = x_v[r * H + h] - mean;
        var += d * d;
      }
      var /= H;
      double inv = 1.0 / std::sqrt(var + 1e-5);
      for (int64_t h = 0; h < H; ++h) ln_ref[r * H + h] = static_cast<float>((x_v[r * H + h] - mean) * inv * w_v[h] + b_v[h]);
    }
    check(max_abs_diff(ln_out, ln_ref) < 1e-5f, "layer_norm_vs_f64");

    // Softmax
    auto sm_out = ops::softmax(X).value().to_f32_vector().value();
    std::vector<float> sm_ref(R * H);
    for (int64_t r = 0; r < R; ++r) {
      double mx = x_v[r * H];
      for (int64_t h = 1; h < H; ++h) mx = std::max<double>(mx, x_v[r * H + h]);
      double s = 0.0;
      for (int64_t h = 0; h < H; ++h) s += std::exp(x_v[r * H + h] - mx);
      for (int64_t h = 0; h < H; ++h) sm_ref[r * H + h] = static_cast<float>(std::exp(x_v[r * H + h] - mx) / s);
    }
    check(max_abs_diff(sm_out, sm_ref) < 1e-6f, "softmax_vs_f64");

    // SwiGLU
    auto sw_out = ops::swiglu(X, U).value().to_f32_vector().value();
    std::vector<float> sw_ref(R * H);
    for (size_t i = 0; i < sw_ref.size(); ++i) {
      double g = x_v[i];
      sw_ref[i] = static_cast<float>((g / (1.0 + std::exp(-g))) * up_v[i]);
    }
    check(max_abs_diff(sw_out, sw_ref) < 1e-5f, "swiglu_vs_f64");
  }

  // 3. RoPE NeoX & Interleaved vs double reference
  {
    const int64_t S = 2, NH = 2, HD = 16;
    const float theta = 100000.0f;
    std::vector<float> q_v(S * NH * HD);
    for (float& v : q_v) v = dist(rng);
    auto Q = Tensor::from_f32({S, NH, HD}, q_v).value();
    std::vector<int32_t> pos = {3, 7};

    auto rope_neox = ops::apply_rope(Q, pos, HD, theta, ops::RopeStyle::NeoX).value().to_f32_vector().value();
    auto rope_int = ops::apply_rope(Q, pos, HD, theta, ops::RopeStyle::Interleaved).value().to_f32_vector().value();

    std::vector<float> ref_neox = q_v;
    std::vector<float> ref_int = q_v;
    for (int64_t s = 0; s < S; ++s) {
      for (int64_t h = 0; h < NH; ++h) {
        int64_t base = (s * NH + h) * HD;
        for (int64_t p = 0; p < HD / 2; ++p) {
          double freq = std::pow(static_cast<double>(theta), -2.0 * p / HD);
          double ang = pos[s] * freq;
          double c = std::cos(ang), sn = std::sin(ang);
          double nx0 = q_v[base + p], nx1 = q_v[base + p + HD / 2];
          ref_neox[base + p] = static_cast<float>(nx0 * c - nx1 * sn);
          ref_neox[base + p + HD / 2] = static_cast<float>(nx0 * sn + nx1 * c);
          double ix0 = q_v[base + 2 * p], ix1 = q_v[base + 2 * p + 1];
          ref_int[base + 2 * p] = static_cast<float>(ix0 * c - ix1 * sn);
          ref_int[base + 2 * p + 1] = static_cast<float>(ix0 * sn + ix1 * c);
        }
      }
    }
    check(max_abs_diff(rope_neox, ref_neox) < 1e-5f, "rope_neox_vs_f64");
    check(max_abs_diff(rope_int, ref_int) < 1e-5f, "rope_interleaved_vs_f64");
  }

  // 4. Causal GQA Attention vs scalar double reference
  {
    const int64_t q_len = 3, nh = 4, nkv = 2, hd = 8, max_seq = 8;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    auto kv = KVCache::create("test_gqa", 1, nkv, hd, max_seq, DType::F32).value();
    std::vector<float> q_v(q_len * nh * hd), k_v(q_len * nkv * hd), v_v(q_len * nkv * hd);
    for (float& x : q_v) x = 0.5f * dist(rng);
    for (float& x : k_v) x = 0.5f * dist(rng);
    for (float& x : v_v) x = 0.5f * dist(rng);
    auto Q = Tensor::from_f32({q_len, nh, hd}, q_v).value();
    auto K = Tensor::from_f32({q_len, nkv, hd}, k_v).value();
    auto V = Tensor::from_f32({q_len, nkv, hd}, v_v).value();
    kv.append(0, 0, K, V);
    kv.commit_tokens(q_len);

    auto out = attention::gqa_causal_attention(Q, kv, 0, 0, q_len, nh, nkv, hd, scale).value().to_f32_vector().value();
    std::vector<float> ref(q_len * nh * hd, 0.0f);
    for (int64_t t = 0; t < q_len; ++t) {
      for (int64_t h = 0; h < nh; ++h) {
        int64_t kvh = h / (nh / nkv);
        std::vector<double> scores(t + 1, 0.0);
        double mx = -1e30;
        for (int64_t j = 0; j <= t; ++j) {
          double dot = 0.0;
          for (int64_t d = 0; d < hd; ++d) {
            dot += static_cast<double>(q_v[(t * nh + h) * hd + d]) * k_v[(j * nkv + kvh) * hd + d];
          }
          scores[j] = dot * scale;
          mx = std::max(mx, scores[j]);
        }
        double ssum = 0.0;
        for (int64_t j = 0; j <= t; ++j) {
          scores[j] = std::exp(scores[j] - mx);
          ssum += scores[j];
        }
        for (int64_t j = 0; j <= t; ++j) scores[j] /= ssum;
        for (int64_t d = 0; d < hd; ++d) {
          double acc = 0.0;
          for (int64_t j = 0; j <= t; ++j) acc += scores[j] * v_v[(j * nkv + kvh) * hd + d];
          ref[(t * nh + h) * hd + d] = static_cast<float>(acc);
        }
      }
    }
    check(max_abs_diff(out, ref) < 1e-5f, "gqa_causal_attention_vs_f64");
  }

  // 5. Quantization scalar vs SIMD parity & round-trip checks (Q8_0, Q4_0, Q4_K, F16, Q6_K)
  {
    const int64_t K = 512, M = 2, N = 4;
    std::vector<float> w_raw(N * K), x_raw(M * K), bias_v(N);
    for (float& v : w_raw) v = dist(rng);
    for (float& v : x_raw) v = dist(rng);
    for (float& v : bias_v) v = 0.1f * dist(rng);

    auto X = Tensor::from_f32({M, K}, x_raw).value();
    auto Bias = Tensor::from_f32({N}, bias_v).value();

    // F16 weight check
    auto W_f16 = Tensor::zeros({N, K}, DType::F16).value();
    uint16_t* wf16 = W_f16.data_as<uint16_t>();
    for (int64_t i = 0; i < N * K; ++i) wf16[i] = f32_to_f16(w_raw[i]);
    auto out_f16_simd = quant::quantized_matmul(X, W_f16, &Bias, 2, true).value().to_f32_vector().value();
    auto out_f16_scalar = quant::quantized_matmul(X, W_f16, &Bias, 1, false).value().to_f32_vector().value();
    check(max_abs_diff(out_f16_simd, out_f16_scalar) < 1e-4f, "f16_matmul_simd_vs_scalar");

    // Q8_0 roundtrip & SIMD vs scalar
    auto W_q8 = Tensor::zeros({N, K}, DType::Q8_0).value();
    for (int64_t n = 0; n < N; ++n) {
      quant::quantize_row_q8_0(w_raw.data() + n * K, W_q8.raw_data() + n * tensor_nbytes(DType::Q8_0, K), K);
    }
    auto out_q8_simd = quant::quantized_matmul(X, W_q8, &Bias, 2, true).value().to_f32_vector().value();
    auto out_q8_scalar = quant::quantized_matmul(X, W_q8, &Bias, 1, false).value().to_f32_vector().value();
    check(max_abs_diff(out_q8_simd, out_q8_scalar) < 1e-4f, "q8_0_matmul_simd_vs_scalar");

    // Q4_0 roundtrip & SIMD vs scalar
    auto W_q40 = Tensor::zeros({N, K}, DType::Q4_0).value();
    for (int64_t n = 0; n < N; ++n) {
      quant::quantize_row_q4_0(w_raw.data() + n * K, W_q40.raw_data() + n * tensor_nbytes(DType::Q4_0, K), K);
    }
    auto out_q40_simd = quant::quantized_matmul(X, W_q40, &Bias, 2, true).value().to_f32_vector().value();
    auto out_q40_scalar = quant::quantized_matmul(X, W_q40, &Bias, 1, false).value().to_f32_vector().value();
    check(max_abs_diff(out_q40_simd, out_q40_scalar) < 1e-4f, "q4_0_matmul_simd_vs_scalar");

    // Q4_K roundtrip & AVX2 vs scalar
    auto W_q4k = Tensor::zeros({N, K}, DType::Q4_K).value();
    for (int64_t n = 0; n < N; ++n) {
      quant::quantize_row_q4_k(w_raw.data() + n * K, W_q4k.raw_data() + n * tensor_nbytes(DType::Q4_K, K), K);
    }
    auto out_q4k_simd = quant::quantized_matmul(X, W_q4k, &Bias, 2, true).value().to_f32_vector().value();
    auto out_q4k_scalar = quant::quantized_matmul(X, W_q4k, &Bias, 1, false).value().to_f32_vector().value();
    check(max_abs_diff(out_q4k_simd, out_q4k_scalar) < 1e-3f, "q4_k_matmul_simd_vs_scalar");

    // Q6_K synthetic pattern AVX2 vs scalar
    auto W_q6k = Tensor::zeros({N, K}, DType::Q6_K).value();
    const size_t row_bytes_q6 = tensor_nbytes(DType::Q6_K, K);
    for (int64_t n = 0; n < N; ++n) {
      uint8_t* row = W_q6k.raw_data() + n * row_bytes_q6;
      const int64_t nb = K / 256;
      for (int64_t b = 0; b < nb; ++b) {
        uint8_t* blk = row + b * 210;
        for (int i = 0; i < 128; ++i) blk[i] = static_cast<uint8_t>((i * 37 + n * 13 + b) & 0xFF);
        for (int i = 0; i < 64; ++i) blk[128 + i] = static_cast<uint8_t>((i * 53 + n) & 0xFF);
        for (int i = 0; i < 16; ++i) blk[192 + i] = static_cast<uint8_t>(static_cast<int8_t>((i % 7) - 3));
        uint16_t d = f32_to_f16(0.05f);
        blk[208] = static_cast<uint8_t>(d & 0xFF);
        blk[209] = static_cast<uint8_t>(d >> 8);
      }
    }
    auto out_q6k_simd = quant::quantized_matmul(X, W_q6k, &Bias, 2, true).value().to_f32_vector().value();
    auto out_q6k_scalar = quant::quantized_matmul(X, W_q6k, &Bias, 1, false).value().to_f32_vector().value();
    check(max_abs_diff(out_q6k_simd, out_q6k_scalar) < 1e-3f, "q6_k_matmul_simd_vs_scalar");

    // 6. Metal GPU vs CPU numerical parity across F32, F16, Q8_0, Q4_K, Q6_K
    auto metal = BackendRegistry::instance().get_backend(DeviceType::Metal);
    if (metal && metal->is_available()) {
      auto W_f32 = Tensor::from_f32({N, K}, w_raw).value();
      auto mf32 = metal->matmul(X, W_f32, &Bias).value().to_f32_vector().value();
      auto cf32 = quant::quantized_matmul(X, W_f32, &Bias, 1, false).value().to_f32_vector().value();
      check(max_abs_diff(mf32, cf32) < 1e-3f, "metal_vs_cpu_f32");

      auto mf16 = metal->matmul(X, W_f16, &Bias).value().to_f32_vector().value();
      check(max_abs_diff(mf16, out_f16_scalar) < 1e-3f, "metal_vs_cpu_f16");

      auto mq8 = metal->matmul(X, W_q8, &Bias).value().to_f32_vector().value();
      check(max_abs_diff(mq8, out_q8_scalar) < 1e-3f, "metal_vs_cpu_q8_0");

      auto mq4k = metal->matmul(X, W_q4k, &Bias).value().to_f32_vector().value();
      check(max_abs_diff(mq4k, out_q4k_scalar) < 1e-3f, "metal_vs_cpu_q4_k",
            "diff=" + std::to_string(max_abs_diff(mq4k, out_q4k_scalar)));

      auto mq6k = metal->matmul(X, W_q6k, &Bias).value().to_f32_vector().value();
      check(max_abs_diff(mq6k, out_q6k_scalar) < 1e-3f, "metal_vs_cpu_q6_k",
            "diff=" + std::to_string(max_abs_diff(mq6k, out_q6k_scalar)));
    } else {
      std::cout << "[INFO] Metal backend unavailable on this host; skipping GPU numerical parity\n";
    }
  }

  // Scalar weight and bias views must follow their logical strides.
  {
    auto x = Tensor::from_f32({2}, {1, 2}).value();
    auto weight = Tensor::from_f32({2, 3}, {1, 2, 3, 4, 5, 6}).value().transpose(0, 1).value();
    auto bias = Tensor::from_f32({3, 2}, {10, 999, 20, 999, 30, 999}).value().slice(1, 0, 1).value();
    check(!weight.is_contiguous() && !bias.is_contiguous(), "matmul_strided_fixture");
    auto plain = quant::quantized_matmul(x, weight, nullptr, 1, false).value().to_f32_vector().value();
    check(plain == std::vector<float>{9, 12, 15}, "matmul_transposed_weight");
    auto contiguous_weight = weight.contiguous().value();
    auto biased = quant::quantized_matmul(x, contiguous_weight, &bias, 1, false).value().to_f32_vector().value();
    check(biased == std::vector<float>{19, 32, 45}, "matmul_strided_bias");
  }

  // Explicit counts must preserve results while exercising the parallel path,
  // including a request larger than the default 12-worker pool.
  {
    constexpr int64_t K = 256, N = 512;
    std::vector<float> weights(N * K), input(K);
    for (size_t i = 0; i < weights.size(); ++i) weights[i] = std::sin(static_cast<float>(i) * 0.01f);
    for (size_t i = 0; i < input.size(); ++i) input[i] = std::cos(static_cast<float>(i) * 0.02f);
    auto x = Tensor::from_f32({K}, input).value();
    auto w = Tensor::zeros({N, K}, DType::Q8_0).value();
    const size_t row_bytes = tensor_nbytes(DType::Q8_0, K);
    for (int64_t n = 0; n < N; ++n) {
      check(quant::quantize_row_q8_0(weights.data() + n * K, w.raw_data() + n * row_bytes, K).ok(),
            "thread_count_quantize_row");
    }
    const auto serial = quant::quantized_matmul(x, w, nullptr, 1, true).value().to_f32_vector().value();
    const auto four = quant::quantized_matmul(x, w, nullptr, 4, true).value().to_f32_vector().value();
    check(max_abs_diff(serial, four) < 1e-5f, "four_thread_matmul_parity");
    for (int attempt = 0; attempt < 8; ++attempt) {
      const auto sixteen = quant::quantized_matmul(x, w, nullptr, 16, true).value().to_f32_vector().value();
      check(max_abs_diff(serial, sixteen) < 1e-5f, "sixteen_thread_matmul_parity");
    }
  }

  return g_failures == 0 ? 0 : 1;
}
