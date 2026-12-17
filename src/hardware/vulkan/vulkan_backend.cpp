#include "gecko/hardware.hpp"

namespace gecko {

class VulkanBackend final : public IBackend {
public:
  [[nodiscard]] DeviceType type() const noexcept override { return DeviceType::Vulkan; }
  [[nodiscard]] std::string name() const override { return "vulkan"; }
  [[nodiscard]] bool is_available() const noexcept override { return false; }

  [[nodiscard]] HardwareDeviceInfo device_info() const override {
    HardwareDeviceInfo d;
    d.device_type = DeviceType::Vulkan;
    d.id = "vulkan:unavailable";
    d.name = "Vulkan Compute Backend";
    d.available = false;
    d.capabilities = "Cross-platform GPU compute backend (AMD/Intel/NVIDIA via Vulkan 1.2+)";
    d.unavailable_reason = "Vulkan SDK / ICD runtime not linked in current build configuration";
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

std::shared_ptr<IBackend> make_vulkan_backend() {
  return std::make_shared<VulkanBackend>();
}

}  // namespace gecko
