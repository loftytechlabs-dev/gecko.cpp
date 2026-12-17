#pragma once

#include "gecko/core.hpp"
#include "gecko/memory.hpp"
#include "gecko/tensor.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace gecko {

struct HardwareDeviceInfo {
  DeviceType device_type = DeviceType::CPU;
  std::string id;
  std::string name;
  bool available = false;
  bool unified_memory = false;
  uint64_t memory_bytes = 0;
  std::string capabilities;
  std::string unavailable_reason;
};

struct HardwareInventory {
  CpuFeatures cpu;
  std::vector<HardwareDeviceInfo> devices;
  DeviceType recommended_backend = DeviceType::CPU;
};

struct BackendStats {
  uint64_t kernel_dispatches = 0;
  uint64_t cached_weight_bytes = 0;
  uint64_t host_to_device_bytes = 0;
  double total_compute_ms = 0.0;
};

class IBackend {
public:
  virtual ~IBackend() = default;
  [[nodiscard]] virtual DeviceType type() const noexcept = 0;
  [[nodiscard]] virtual std::string name() const = 0;
  [[nodiscard]] virtual bool is_available() const noexcept = 0;
  [[nodiscard]] virtual HardwareDeviceInfo device_info() const = 0;

  virtual void reset_caches() {}
  [[nodiscard]] virtual BackendStats stats() const { return {}; }

  [[nodiscard]] virtual Expected<Tensor> matmul(const Tensor& x_f32,
                                                const Tensor& weight,
                                                const Tensor* bias_f32 = nullptr) = 0;
  [[nodiscard]] virtual Expected<Tensor> rms_norm(const Tensor& x_f32,
                                                  const Tensor& weight_f32,
                                                  float eps) = 0;
  [[nodiscard]] virtual Expected<Tensor> swiglu(const Tensor& gate_f32,
                                                const Tensor& up_f32) = 0;
};

class BackendRegistry {
public:
  static BackendRegistry& instance();

  [[nodiscard]] HardwareInventory detect_hardware() const;
  [[nodiscard]] std::shared_ptr<IBackend> get_backend(DeviceType type) const;
  [[nodiscard]] std::shared_ptr<IBackend> get_backend_by_name(const std::string& name) const;

private:
  BackendRegistry();
  std::shared_ptr<IBackend> cpu_;
  std::shared_ptr<IBackend> metal_;
  std::shared_ptr<IBackend> cuda_;
  std::shared_ptr<IBackend> vulkan_;
};

}  // namespace gecko
