#pragma once

#include "gecko/core.hpp"
#include "gecko/memory.hpp"
#include "gecko/tensor.hpp"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

namespace gecko {

enum class GgufValueType : uint32_t {
  UINT8 = 0,
  INT8 = 1,
  UINT16 = 2,
  INT16 = 3,
  UINT32 = 4,
  INT32 = 5,
  FLOAT32 = 6,
  BOOL = 7,
  STRING = 8,
  ARRAY = 9,
  UINT64 = 10,
  INT64 = 11,
  FLOAT64 = 12,
};

struct GgufMetadataValue {
  GgufValueType type = GgufValueType::UINT32;
  GgufValueType array_elem_type = GgufValueType::UINT32;

  std::variant<
      uint64_t,
      int64_t,
      double,
      bool,
      std::string,
      std::vector<std::string>,
      std::vector<int64_t>,
      std::vector<uint64_t>,
      std::vector<double>>
      data;

  [[nodiscard]] std::optional<std::string> as_string() const;
  [[nodiscard]] std::optional<int64_t> as_int() const;
  [[nodiscard]] std::optional<uint64_t> as_uint() const;
  [[nodiscard]] std::optional<double> as_double() const;
  [[nodiscard]] std::optional<bool> as_bool() const;
};

struct GgufTensorDesc {
  std::string name;
  std::vector<int64_t> shape;  // Stored in row-major C order (outermost -> innermost)
  DType dtype = DType::F32;
  uint64_t relative_offset = 0;
  size_t absolute_offset = 0;
  size_t nbytes = 0;
};

struct GgufModelInfo {
  uint32_t version = 0;
  uint32_t alignment = 32;
  uint64_t file_size_bytes = 0;
  uint64_t data_offset = 0;
  uint64_t tensor_count = 0;
  uint64_t total_params = 0;
  std::string architecture;
  std::string name;
  std::string license;
  std::string quantization_label;
  uint32_t context_length = 0;
  uint32_t embedding_length = 0;
  uint32_t block_count = 0;
  uint32_t head_count = 0;
  uint32_t head_count_kv = 0;
  uint32_t feed_forward_length = 0;
  uint32_t vocab_size = 0;
  float rope_freq_base = 10000.0f;
  float rms_norm_eps = 1e-6f;
  std::unordered_map<std::string, uint64_t> dtype_counts;
};

class GgufFile {
public:
  static Expected<std::shared_ptr<GgufFile>> open(const std::string& path);

  [[nodiscard]] const GgufModelInfo& info() const noexcept { return info_; }
  [[nodiscard]] const std::unordered_map<std::string, GgufMetadataValue>& metadata() const noexcept {
    return metadata_;
  }
  [[nodiscard]] const GgufMetadataValue* get_meta(const std::string& key) const;
  [[nodiscard]] std::optional<std::string> meta_string(const std::string& key) const;
  [[nodiscard]] std::optional<int64_t> meta_int(const std::string& key) const;
  [[nodiscard]] std::optional<double> meta_double(const std::string& key) const;

  [[nodiscard]] const std::vector<GgufTensorDesc>& tensors() const noexcept { return tensors_; }
  [[nodiscard]] const GgufTensorDesc* find_tensor(const std::string& name) const;
  [[nodiscard]] Expected<Tensor> get_tensor(const std::string& name) const;

private:
  GgufFile() = default;
  std::shared_ptr<MappedFile> mapped_;
  std::shared_ptr<Buffer> shared_buffer_;
  GgufModelInfo info_;
  std::unordered_map<std::string, GgufMetadataValue> metadata_;
  std::vector<GgufTensorDesc> tensors_;
  std::unordered_map<std::string, size_t> tensor_index_;
};

// SafeTensors reader (header inspection & mmap zero-copy views)
struct SafeTensorEntry {
  std::string name;
  DType dtype = DType::F32;
  std::vector<int64_t> shape;
  size_t absolute_offset = 0;
  size_t nbytes = 0;
};

class SafeTensorsFile {
public:
  static Expected<std::shared_ptr<SafeTensorsFile>> open(const std::string& path);
  [[nodiscard]] const std::vector<SafeTensorEntry>& entries() const noexcept { return entries_; }
  [[nodiscard]] Expected<Tensor> get_tensor(const std::string& name) const;

private:
  SafeTensorsFile() = default;
  std::shared_ptr<MappedFile> mapped_;
  std::shared_ptr<Buffer> shared_buffer_;
  std::vector<SafeTensorEntry> entries_;
  std::unordered_map<std::string, size_t> index_;
};

}  // namespace gecko
