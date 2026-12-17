#include "gecko/memory.hpp"

#include <cstdlib>
#include <cstring>

#if defined(_WIN32)
#include <malloc.h>
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace gecko {

const char* device_type_name(DeviceType d) noexcept {
  switch (d) {
    case DeviceType::CPU: return "cpu";
    case DeviceType::Metal: return "metal";
    case DeviceType::CUDA: return "cuda";
    case DeviceType::Vulkan: return "vulkan";
  }
  return "unknown";
}

void* aligned_malloc(size_t bytes, size_t alignment) {
  if (bytes == 0) bytes = alignment;
  if (alignment < sizeof(void*)) alignment = sizeof(void*);
#if defined(_WIN32)
  return _aligned_malloc(bytes, alignment);
#else
  // posix_memalign avoids macOS/libc aligned_alloc size-multiple restriction cleanly.
  void* ptr = nullptr;
  if (posix_memalign(&ptr, alignment, bytes) != 0) {
    return nullptr;
  }
  return ptr;
#endif
}

void aligned_free(void* ptr) noexcept {
  if (!ptr) return;
#if defined(_WIN32)
  _aligned_free(ptr);
#else
  std::free(ptr);
#endif
}

Expected<std::shared_ptr<Buffer>> Buffer::allocate_cpu(size_t bytes, size_t alignment) {
  size_t alloc_size = bytes > 0 ? bytes : alignment;
  void* ptr = aligned_malloc(alloc_size, alignment);
  if (!ptr) {
    return Status::Error(ErrorCode::OutOfMemory,
                         "Failed to allocate " + std::to_string(alloc_size) + " aligned CPU bytes");
  }
  std::memset(ptr, 0, alloc_size);
  return std::shared_ptr<Buffer>(new Buffer(ptr, bytes, DeviceType::CPU, [](void* p) {
    aligned_free(p);
  }));
}

std::shared_ptr<Buffer> Buffer::wrap_external(void* ptr, size_t bytes, DeviceType device,
                                              Deleter deleter) {
  return std::shared_ptr<Buffer>(new Buffer(ptr, bytes, device, std::move(deleter)));
}

Buffer::~Buffer() {
  if (data_ && deleter_) {
    deleter_(data_);
  }
  data_ = nullptr;
}

namespace {
size_t round_up_pow2_or_bucket(size_t bytes) {
  if (bytes <= 4096) return 4096;
  size_t p = 4096;
  while (p < bytes && p < (1ull << 32)) {
    p <<= 1;
  }
  return p >= bytes ? p : bytes;
}
}  // namespace

MemoryPool::MemoryPool(size_t max_cached_bytes) : max_cached_bytes_(max_cached_bytes) {}

MemoryPool::~MemoryPool() {
  release_unused();
}

Expected<std::shared_ptr<Buffer>> MemoryPool::acquire(size_t min_bytes, size_t alignment) {
  const size_t bucket_size = round_up_pow2_or_bucket(min_bytes);
  void* ptr = nullptr;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = free_buckets_.find(bucket_size);
    if (it != free_buckets_.end() && !it->second.ptrs.empty()) {
      ptr = it->second.ptrs.back();
      it->second.ptrs.pop_back();
      cached_bytes_ -= bucket_size;
      ++pool_hits_;
    }
  }

  if (!ptr) {
    ptr = aligned_malloc(bucket_size, alignment);
    if (!ptr) {
      return Status::Error(ErrorCode::OutOfMemory, "MemoryPool failed aligned allocation");
    }
    std::lock_guard<std::mutex> lock(mutex_);
    ++allocations_;
  }

  std::memset(ptr, 0, min_bytes);
  return Buffer::wrap_external(ptr, min_bytes, DeviceType::CPU, [this, bucket_size](void* p) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (cached_bytes_ + bucket_size <= max_cached_bytes_) {
      free_buckets_[bucket_size].ptrs.push_back(p);
      cached_bytes_ += bucket_size;
    } else {
      aligned_free(p);
    }
  });
}

void MemoryPool::release_unused() {
  std::lock_guard<std::mutex> lock(mutex_);
  for (auto& [sz, bucket] : free_buckets_) {
    (void)sz;
    for (void* p : bucket.ptrs) {
      aligned_free(p);
    }
  }
  free_buckets_.clear();
  cached_bytes_ = 0;
}

size_t MemoryPool::cached_bytes() const noexcept {
  std::lock_guard<std::mutex> lock(mutex_);
  return cached_bytes_;
}

size_t MemoryPool::allocations_count() const noexcept {
  std::lock_guard<std::mutex> lock(mutex_);
  return allocations_;
}

size_t MemoryPool::pool_hits_count() const noexcept {
  std::lock_guard<std::mutex> lock(mutex_);
  return pool_hits_;
}

Expected<std::shared_ptr<MappedFile>> MappedFile::open(const std::string& path) {
  auto mf = std::shared_ptr<MappedFile>(new MappedFile());
  mf->path_ = path;

#if defined(_WIN32)
  HANDLE fh = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                          FILE_ATTRIBUTE_NORMAL, nullptr);
  if (fh == INVALID_HANDLE_VALUE) {
    return Status::Error(ErrorCode::IoError, "Failed to open file: " + path);
  }
  LARGE_INTEGER sz{};
  if (!GetFileSizeEx(fh, &sz) || sz.QuadPart <= 0) {
    CloseHandle(fh);
    return Status::Error(ErrorCode::CorruptedModel, "Invalid or empty mapped file: " + path);
  }
  HANDLE mh = CreateFileMappingA(fh, nullptr, PAGE_READONLY, 0, 0, nullptr);
  if (!mh) {
    CloseHandle(fh);
    return Status::Error(ErrorCode::IoError, "CreateFileMapping failed for: " + path);
  }
  const void* view = MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0);
  if (!view) {
    CloseHandle(mh);
    CloseHandle(fh);
    return Status::Error(ErrorCode::IoError, "MapViewOfFile failed for: " + path);
  }
  mf->file_handle_ = fh;
  mf->map_handle_ = mh;
  mf->data_ = static_cast<const uint8_t*>(view);
  mf->size_bytes_ = static_cast<size_t>(sz.QuadPart);
  return mf;
#else
  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    return Status::Error(ErrorCode::IoError, "Failed to open file: " + path);
  }
  struct stat st {};
  if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
    ::close(fd);
    return Status::Error(ErrorCode::CorruptedModel, "Invalid or empty mapped file: " + path);
  }
  size_t fsize = static_cast<size_t>(st.st_size);
  void* ptr = ::mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
  if (ptr == MAP_FAILED) {
    ::close(fd);
    return Status::Error(ErrorCode::IoError, "mmap failed for: " + path);
  }
  mf->fd_ = fd;
  mf->data_ = static_cast<const uint8_t*>(ptr);
  mf->size_bytes_ = fsize;
  return mf;
#endif
}

MappedFile::~MappedFile() {
#if defined(_WIN32)
  if (data_) UnmapViewOfFile(data_);
  if (map_handle_) CloseHandle(static_cast<HANDLE>(map_handle_));
  if (file_handle_) CloseHandle(static_cast<HANDLE>(file_handle_));
#else
  if (data_ && size_bytes_ > 0) {
    ::munmap(const_cast<uint8_t*>(data_), size_bytes_);
  }
  if (fd_ >= 0) {
    ::close(fd_);
  }
#endif
  data_ = nullptr;
  size_bytes_ = 0;
}

}  // namespace gecko
