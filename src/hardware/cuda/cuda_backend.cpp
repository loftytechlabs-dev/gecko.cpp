#include "gecko/hardware.hpp"

namespace gecko {

class CudaBackend final : public IBackend {
public:
  [[nodiscard]] DeviceType type() const noexcept override { return DeviceType::CUDA; }
  [[nodiscard]] std::string name() const override { return "cuda"; }
  [[nodiscard]] bool is_available() const noexcept override { return false; }

  [[nodiscard]] HardwareDeviceInfo device_info() const override {
    HardwareDeviceInfo d;
    d.device_type = DeviceType::CUDA;
    d.id = "cuda:unavailable";
    d.name = "NVIDIA CUDA Backend";
    d.available = false;
    d.capabilities = "CUDA compute & cuBLAS execution path (progressive build target)";
#if defined(__APPLE__)
    d.unavailable_reason = "CUDA is not supported on macOS; requires NVIDIA CUDA Toolkit on Windows/Linux";
#else
    d.unavailable_reason = "Compiled without GECKO_ENABLE_CUDA / CUDA Toolkit runtime";
#endif
    return d;
  }

  Expected<Tensor> matmul(const Tensor&, const Tensor&, const Tensor*) override {
    return Status::Error(ErrorCode::BackendUnavailable, device_info().unavailable_reason);
  }
  Expected<Tensor> rms_norm(const Tensor&, const Tensor&, float) override {
    return Status::Error(ErrorCode::BackendUnavailable, device_info().unavailable_reason);
  }
  Expected<Tensor> swiglu(const Tensor&, const Tensor&) override {
    return Status::Error(ErrorCode::BackendUnavailable, device_info().unavailable_reason);
  }
};

std::shared_ptr<IBackend> make_cuda_backend() {
  return std::make_shared<CudaBackend>();
}

}  // namespace gecko
