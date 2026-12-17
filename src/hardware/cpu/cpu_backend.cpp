#include "gecko/hardware.hpp"
#include "gecko/quantization.hpp"

namespace gecko {

class CpuBackend final : public IBackend {
public:
  [[nodiscard]] DeviceType type() const noexcept override { return DeviceType::CPU; }
  [[nodiscard]] std::string name() const override { return "cpu"; }
  [[nodiscard]] bool is_available() const noexcept override { return true; }

  [[nodiscard]] HardwareDeviceInfo device_info() const override {
    auto f = detect_cpu_features();
    std::string caps = "arch=" + f.arch + ", cores=" + std::to_string(f.logical_cores);
    if (f.neon) caps += ", NEON";
    if (f.avx2) caps += ", AVX2";
    if (f.fma) caps += ", FMA";
    if (f.f16c) caps += ", F16C";
    if (f.avx512f) caps += ", AVX-512";
#if defined(__APPLE__) && defined(GECKO_HAS_ACCELERATE) && GECKO_HAS_ACCELERATE
    caps += ", Accelerate-BLAS";
#endif
    HardwareDeviceInfo d;
    d.device_type = DeviceType::CPU;
    d.id = "cpu:0";
    d.name = f.brand.empty() ? "Host CPU" : f.brand;
    d.available = true;
    d.unified_memory = true;
    d.memory_bytes = f.total_ram_bytes;
    d.capabilities = caps;
    return d;
  }

  Expected<Tensor> matmul(const Tensor& x_f32, const Tensor& weight,
                          const Tensor* bias_f32) override {
    if (weight.dtype() == DType::F32 && x_f32.ndim() == 2 && !bias_f32) {
      return ops::matmul(x_f32, weight, /*transpose_b=*/true, /*use_accelerate=*/true);
    }
    return quant::quantized_matmul(x_f32, weight, bias_f32, 0, true);
  }

  Expected<Tensor> rms_norm(const Tensor& x_f32, const Tensor& weight_f32, float eps) override {
    return ops::rms_norm(x_f32, weight_f32, eps);
  }

  Expected<Tensor> swiglu(const Tensor& gate_f32, const Tensor& up_f32) override {
    return ops::swiglu(gate_f32, up_f32);
  }
};

std::shared_ptr<IBackend> make_cpu_backend() {
  return std::make_shared<CpuBackend>();
}

}  // namespace gecko
