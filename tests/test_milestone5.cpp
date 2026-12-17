#include "gecko/hardware.hpp"
#include "gecko/quantization.hpp"
#include "gecko/tensor.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

int main() {
  using namespace gecko;

  auto inv = BackendRegistry::instance().detect_hardware();
  std::cout << "[M5] Detected devices:\n";
  bool saw_cpu = false;
  for (const auto& d : inv.devices) {
    std::cout << "  - " << d.name << " (" << device_type_name(d.device_type)
              << ") available=" << (d.available ? "true" : "false");
    if (!d.capabilities.empty()) std::cout << " [" << d.capabilities << "]";
    if (!d.unavailable_reason.empty()) std::cout << " reason=\"" << d.unavailable_reason << "\"";
    std::cout << "\n";
    if (d.device_type == DeviceType::CPU) {
      assert(d.available);
      saw_cpu = true;
    }
    if (d.device_type == DeviceType::CUDA || d.device_type == DeviceType::Vulkan) {
      // On this macOS host without CUDA/Vulkan linked, they must honestly report false.
      assert(!d.available);
    }
  }
  assert(saw_cpu);

  auto cpu = BackendRegistry::instance().get_backend(DeviceType::CPU);
  auto metal = BackendRegistry::instance().get_backend(DeviceType::Metal);

  if (metal && metal->is_available()) {
    std::cout << "[M5] Running Metal GPU numerical parity tests against CPU reference...\n";
    constexpr int64_t M = 4, K = 64, N = 16;
    std::vector<float> a_vals(M * K), w_vals(N * K), b_vals(N);
    for (size_t i = 0; i < a_vals.size(); ++i) a_vals[i] = std::sin(static_cast<float>(i) * 0.11f);
    for (size_t i = 0; i < w_vals.size(); ++i) w_vals[i] = std::cos(static_cast<float>(i) * 0.07f);
    for (size_t i = 0; i < b_vals.size(); ++i) b_vals[i] = 0.05f * static_cast<float>(i);

    auto ta = Tensor::from_f32({M, K}, a_vals).value();
    auto tw = Tensor::from_f32({N, K}, w_vals).value();
    auto tb = Tensor::from_f32({N}, b_vals).value();

    // 1. F32 MatMul + bias parity
    auto cpu_mm = quant::quantized_matmul(ta, tw, &tb, 1, false).value().to_f32_vector().value();
    auto gpu_mm = metal->matmul(ta, tw, &tb).value().to_f32_vector().value();
    float max_mm_diff = 0.0f;
    for (size_t i = 0; i < cpu_mm.size(); ++i) {
      max_mm_diff = std::max(max_mm_diff, std::fabs(cpu_mm[i] - gpu_mm[i]));
    }
    std::cout << "  Metal F32 matmul max_abs_diff = " << max_mm_diff << "\n";
    assert(max_mm_diff < 1e-3f);

    // 2. Q8_0 Quantized Metal MatVec parity
    auto w_q8 = Tensor::zeros({N, K}, DType::Q8_0).value();
    size_t row_b = tensor_nbytes(DType::Q8_0, K);
    for (int64_t r = 0; r < N; ++r) {
      assert(quant::quantize_row_q8_0(w_vals.data() + r * K, w_q8.raw_data() + r * row_b, K).ok());
    }
    auto cpu_q8 = quant::quantized_matmul(ta, w_q8, &tb, 1, false).value().to_f32_vector().value();
    auto gpu_q8 = metal->matmul(ta, w_q8, &tb).value().to_f32_vector().value();
    float max_q8_diff = 0.0f;
    for (size_t i = 0; i < cpu_q8.size(); ++i) {
      max_q8_diff = std::max(max_q8_diff, std::fabs(cpu_q8[i] - gpu_q8[i]));
    }
    std::cout << "  Metal Q8_0 matvec max_abs_diff = " << max_q8_diff << "\n";
    assert(max_q8_diff < 5e-3f);

    // 3. RMSNorm & SwiGLU parity
    auto norm_w = Tensor::from_f32({K}, std::vector<float>(K, 1.25f)).value();
    auto cpu_rn = cpu->rms_norm(ta, norm_w, 1e-6f).value().to_f32_vector().value();
    auto gpu_rn = metal->rms_norm(ta, norm_w, 1e-6f).value().to_f32_vector().value();
    float max_rn_diff = 0.0f;
    for (size_t i = 0; i < cpu_rn.size(); ++i) {
      max_rn_diff = std::max(max_rn_diff, std::fabs(cpu_rn[i] - gpu_rn[i]));
    }
    std::cout << "  Metal RMSNorm max_abs_diff = " << max_rn_diff << "\n";
    assert(max_rn_diff < 1e-4f);

    auto gate = Tensor::from_f32({M, K}, a_vals).value();
    auto up = Tensor::from_f32({M, K}, std::vector<float>(M * K, 0.75f)).value();
    auto cpu_sg = cpu->swiglu(gate, up).value().to_f32_vector().value();
    auto gpu_sg = metal->swiglu(gate, up).value().to_f32_vector().value();
    float max_sg_diff = 0.0f;
    for (size_t i = 0; i < cpu_sg.size(); ++i) {
      max_sg_diff = std::max(max_sg_diff, std::fabs(cpu_sg[i] - gpu_sg[i]));
    }
    std::cout << "  Metal SwiGLU max_abs_diff = " << max_sg_diff << "\n";
    assert(max_sg_diff < 1e-5f);
  } else {
    std::cout << "[M5] Metal device unavailable on this host; GPU parity skipped honestly.\n";
  }

  std::cout << "[M5] All Milestone 5 tests PASSED!\n";
  return 0;
}
