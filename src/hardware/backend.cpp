#include "gecko/hardware.hpp"

#include <algorithm>
#include <cctype>

namespace gecko {

std::shared_ptr<IBackend> make_cpu_backend();
std::shared_ptr<IBackend> make_cuda_backend();
std::shared_ptr<IBackend> make_vulkan_backend();

#if defined(__APPLE__) && defined(GECKO_HAS_METAL) && GECKO_HAS_METAL
std::shared_ptr<IBackend> make_metal_backend();
#endif

BackendRegistry::BackendRegistry() {
  cpu_ = make_cpu_backend();
  cuda_ = make_cuda_backend();
  vulkan_ = make_vulkan_backend();
#if defined(__APPLE__) && defined(GECKO_HAS_METAL) && GECKO_HAS_METAL
  metal_ = make_metal_backend();
#endif
}

BackendRegistry& BackendRegistry::instance() {
  static BackendRegistry reg;
  return reg;
}

HardwareInventory BackendRegistry::detect_hardware() const {
  HardwareInventory inv;
  inv.cpu = detect_cpu_features();
  if (cpu_) inv.devices.push_back(cpu_->device_info());
  if (metal_) inv.devices.push_back(metal_->device_info());
  else {
    HardwareDeviceInfo m;
    m.device_type = DeviceType::Metal;
    m.id = "metal:unavailable";
    m.name = "Apple Metal GPU";
    m.available = false;
    m.unavailable_reason = "Apple Metal backend is only available on macOS";
    inv.devices.push_back(std::move(m));
  }
  if (cuda_) inv.devices.push_back(cuda_->device_info());
  if (vulkan_) inv.devices.push_back(vulkan_->device_info());

  inv.recommended_backend = DeviceType::CPU;
  if (metal_ && metal_->is_available()) {
    inv.recommended_backend = DeviceType::Metal;
  } else if (cuda_ && cuda_->is_available()) {
    inv.recommended_backend = DeviceType::CUDA;
  }
  return inv;
}

std::shared_ptr<IBackend> BackendRegistry::get_backend(DeviceType type) const {
  switch (type) {
    case DeviceType::CPU: return cpu_;
    case DeviceType::Metal: return metal_;
    case DeviceType::CUDA: return cuda_;
    case DeviceType::Vulkan: return vulkan_;
  }
  return cpu_;
}

std::shared_ptr<IBackend> BackendRegistry::get_backend_by_name(const std::string& name) const {
  std::string low = name;
  std::transform(low.begin(), low.end(), low.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  if (low == "metal") return metal_;
  if (low == "cuda") return cuda_;
  if (low == "vulkan") return vulkan_;
  if (low == "cpu") return cpu_;
  if (low == "auto") return get_backend(detect_hardware().recommended_backend);
  return nullptr;
}

}  // namespace gecko
