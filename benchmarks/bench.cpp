#include "gecko/core.hpp"
#include "gecko/hardware.hpp"
#include "gecko/quantization.hpp"
#include "gecko/tensor.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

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

struct Stats {
  double min_ms = 0.0;
  double median_ms = 0.0;
  double p95_ms = 0.0;
  double max_ms = 0.0;
  double gflops = 0.0;
};

Stats compute_stats(std::vector<double> samples, double flops) {
  Stats s;
  if (samples.empty()) return s;
  std::sort(samples.begin(), samples.end());
  s.min_ms = samples.front();
  s.max_ms = samples.back();
  const size_t n = samples.size();
  s.median_ms = (n % 2 == 1) ? samples[n / 2] : 0.5 * (samples[n / 2 - 1] + samples[n / 2]);
  size_t p95_idx = static_cast<size_t>(std::ceil(0.95 * static_cast<double>(n))) - 1;
  s.p95_ms = samples[std::min(n - 1, p95_idx)];
  s.gflops = s.median_ms > 0.0 ? (flops / (s.median_ms * 1e6)) : 0.0;
  return s;
}

}  // namespace

int main(int argc, char** argv) {
  using namespace gecko;

  std::string out_json;
  std::string out_csv;
  int iters = 9;
  int warmup = 2;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--json" && i + 1 < argc) out_json = argv[++i];
    else if (a == "--csv" && i + 1 < argc) out_csv = argv[++i];
    else if (a == "--iters" && i + 1 < argc) iters = std::max(3, std::stoi(argv[++i]));
  }

  struct BenchRow {
    std::string name;
    std::string backend;
    int64_t M, N, K;
    std::string dtype;
    Stats st;
    uint64_t rss_bytes;
  };
  std::vector<BenchRow> rows;

  auto bench_shape = [&](const std::string& label, const std::string& bname, const std::string& dtype_name,
                         int64_t M, int64_t N, int64_t K, auto&& fn) {
    for (int w = 0; w < warmup; ++w) {
      auto r = fn();
      if (!r.ok()) return;
    }
    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(iters));
    for (int i = 0; i < iters; ++i) {
      double t0 = now_ms();
      auto r = fn();
      double dt = now_ms() - t0;
      if (!r.ok()) return;
      samples.push_back(dt);
    }
    double flops = 2.0 * static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K);
    rows.push_back({label, bname, M, N, K, dtype_name, compute_stats(std::move(samples), flops), current_process_rss_bytes()});
  };

  auto cpu = BackendRegistry::instance().get_backend(DeviceType::CPU);
  auto metal = BackendRegistry::instance().get_backend(DeviceType::Metal);

  for (int64_t M : {int64_t{1}, int64_t{32}}) {
    const int64_t K = 1536, N = 1536;
    std::vector<float> a_data(M * K, 0.25f), w_data(N * K, 0.125f);
    auto ta = Tensor::from_f32({M, K}, a_data).value();
    auto tw = Tensor::from_f32({N, K}, w_data).value();

    // F16
    auto w_f16 = Tensor::zeros({N, K}, DType::F16).value();
    uint16_t* wf16 = w_f16.data_as<uint16_t>();
    for (int64_t i = 0; i < N * K; ++i) wf16[i] = f32_to_f16(w_data[static_cast<size_t>(i)]);

    // Q8_0
    auto w_q8 = Tensor::zeros({N, K}, DType::Q8_0).value();
    size_t rb8 = tensor_nbytes(DType::Q8_0, K);
    for (int64_t r = 0; r < N; ++r) {
      (void)quant::quantize_row_q8_0(w_data.data() + r * K, w_q8.raw_data() + r * rb8, K);
    }

    // Q4_K
    auto w_q4k = Tensor::zeros({N, K}, DType::Q4_K).value();
    size_t rb4k = tensor_nbytes(DType::Q4_K, K);
    for (int64_t r = 0; r < N; ++r) {
      (void)quant::quantize_row_q4_k(w_data.data() + r * K, w_q4k.raw_data() + r * rb4k, K);
    }

    std::string tag = (M == 1 ? "decode_1x1536x1536" : "prefill_32x1536x1536");
    bench_shape("f32_" + tag, "cpu", "F32", M, N, K, [&]() { return cpu->matmul(ta, tw, nullptr); });
    bench_shape("q8_0_" + tag, "cpu_simd", "Q8_0", M, N, K, [&]() { return quant::quantized_matmul(ta, w_q8, nullptr, 0, true); });
    bench_shape("q4_k_" + tag, "cpu_simd", "Q4_K", M, N, K, [&]() { return quant::quantized_matmul(ta, w_q4k, nullptr, 0, true); });

    if (metal && metal->is_available()) {
      bench_shape("f32_" + tag, "metal", "F32", M, N, K, [&]() { return metal->matmul(ta, tw, nullptr); });
      bench_shape("f16_" + tag, "metal", "F16", M, N, K, [&]() { return metal->matmul(ta, w_f16, nullptr); });
      bench_shape("q8_0_" + tag, "metal", "Q8_0", M, N, K, [&]() { return metal->matmul(ta, w_q8, nullptr); });
      bench_shape("q4_k_" + tag, "metal", "Q4_K", M, N, K, [&]() { return metal->matmul(ta, w_q4k, nullptr); });
    }
  }

  std::ostringstream js, csv;
  js << "{\n  \"iters\": " << iters << ",\n  \"warmup\": " << warmup << ",\n  \"benchmarks\": [\n";
  csv << "name,backend,dtype,M,N,K,min_ms,median_ms,p95_ms,max_ms,gflops,rss_bytes\n";
  for (size_t i = 0; i < rows.size(); ++i) {
    if (i > 0) js << ",\n";
    const auto& r = rows[i];
    js << "    {\"name\":\"" << r.name << "\",\"backend\":\"" << r.backend
       << "\",\"dtype\":\"" << r.dtype << "\",\"M\":" << r.M << ",\"N\":" << r.N << ",\"K\":" << r.K
       << ",\"min_ms\":" << r.st.min_ms << ",\"median_ms\":" << r.st.median_ms
       << ",\"p95_ms\":" << r.st.p95_ms << ",\"max_ms\":" << r.st.max_ms
       << ",\"gflops\":" << r.st.gflops << ",\"rss_bytes\":" << r.rss_bytes << "}";
    csv << r.name << "," << r.backend << "," << r.dtype << "," << r.M << "," << r.N << "," << r.K
        << "," << r.st.min_ms << "," << r.st.median_ms << "," << r.st.p95_ms << "," << r.st.max_ms
        << "," << r.st.gflops << "," << r.rss_bytes << "\n";
  }
  js << "\n  ]\n}\n";

  std::cout << js.str();
  if (!out_json.empty()) {
    std::ofstream f(out_json);
    f << js.str();
  }
  if (!out_csv.empty()) {
    std::ofstream f(out_csv);
    f << csv.str();
  }
  return 0;
}
