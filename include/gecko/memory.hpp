#pragma once

#include "gecko/core.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace gecko {

enum class DeviceType {
  CPU = 0,
  Metal = 1,
  CUDA = 2,
  Vulkan = 3,
};

[[nodiscard]] const char* device_type_name(DeviceType d) noexcept;

// Aligned raw CPU allocation (64-byte cache-line / AVX-512 alignment by default).
[[nodiscard]] void* aligned_malloc(size_t bytes, size_t alignment = 64);
void aligned_free(void* ptr) noexcept;

class Buffer {
public:
  using Deleter = std::function<void(void*)>;

  static Expected<std::shared_ptr<Buffer>> allocate_cpu(size_t bytes, size_t alignment = 64);
  static std::shared_ptr<Buffer> wrap_external(void* ptr, size_t bytes, DeviceType device,
                                               Deleter deleter = {});

  ~Buffer();
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;

  [[nodiscard]] void* data() noexcept { return data_; }
  [[nodiscard]] const void* data() const noexcept { return data_; }
  [[nodiscard]] size_t size_bytes() const noexcept { return size_bytes_; }
  [[nodiscard]] DeviceType device() const noexcept { return device_; }

private:
  Buffer(void* data, size_t bytes, DeviceType device, Deleter deleter)
      : data_(data), size_bytes_(bytes), device_(device), deleter_(std::move(deleter)) {}

  void* data_ = nullptr;
  size_t size_bytes_ = 0;
  DeviceType device_ = DeviceType::CPU;
  Deleter deleter_;
};

// Thread-safe reusable size-bucketed CPU scratch buffer pool to avoid allocation churn.
class MemoryPool {
public:
  explicit MemoryPool(size_t max_cached_bytes = 256ull * 1024ull * 1024ull);
  ~MemoryPool();

  [[nodiscard]] Expected<std::shared_ptr<Buffer>> acquire(size_t min_bytes, size_t alignment = 64);
  void release_unused();

  [[nodiscard]] size_t cached_bytes() const noexcept;
  [[nodiscard]] size_t allocations_count() const noexcept;
  [[nodiscard]] size_t pool_hits_count() const noexcept;

private:
  struct Bucket {
    std::vector<void*> ptrs;
  };
  mutable std::mutex mutex_;
  std::unordered_map<size_t, Bucket> free_buckets_;
  size_t max_cached_bytes_ = 0;
  size_t cached_bytes_ = 0;
  size_t allocations_ = 0;
  size_t pool_hits_ = 0;
};

// Cross-platform read-only memory-mapped file with explicit bounds checks.
class MappedFile {
public:
  static Expected<std::shared_ptr<MappedFile>> open(const std::string& path);

  ~MappedFile();
  MappedFile(const MappedFile&) = delete;
  MappedFile& operator=(const MappedFile&) = delete;

  [[nodiscard]] const uint8_t* data() const noexcept { return data_; }
  [[nodiscard]] size_t size_bytes() const noexcept { return size_bytes_; }
  [[nodiscard]] const std::string& path() const noexcept { return path_; }

  [[nodiscard]] bool in_bounds(size_t offset, size_t len) const noexcept {
    if (offset > size_bytes_) return false;
    return len <= (size_bytes_ - offset);
  }

private:
  MappedFile() = default;
  std::string path_;
  const uint8_t* data_ = nullptr;
  size_t size_bytes_ = 0;
#if defined(_WIN32)
  void* file_handle_ = nullptr;
  void* map_handle_ = nullptr;
#else
  int fd_ = -1;
#endif
};

}  // namespace gecko
