#pragma once

#include "gecko/core.hpp"
#include "gecko/memory.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace gecko {

enum class DType : uint32_t {
  F32 = 0,
  F16 = 1,
  BF16 = 30,  // Matches GGUF type id for BF16
  I32 = 26,
  I8 = 24,
  Q4_0 = 2,
  Q4_1 = 3,
  Q5_0 = 6,
  Q5_1 = 7,
  Q8_0 = 8,
  Q2_K = 10,
  Q3_K = 11,
  Q4_K = 12,
  Q5_K = 13,
  Q6_K = 14,
};

struct DTypeInfo {
  DType dtype;
  const char* name;
  uint32_t block_elements;
  uint32_t block_bytes;
  bool is_quantized;
};

[[nodiscard]] DTypeInfo dtype_info(DType dt) noexcept;
[[nodiscard]] size_t tensor_nbytes(DType dt, int64_t numel);

class Tensor {
public:
  Tensor() = default;

  static Expected<Tensor> zeros(std::vector<int64_t> shape, DType dtype = DType::F32,
                                DeviceType device = DeviceType::CPU);
  static Expected<Tensor> from_f32(std::vector<int64_t> shape, const std::vector<float>& values);
  static Expected<Tensor> from_buffer(std::vector<int64_t> shape, DType dtype,
                                      std::shared_ptr<Buffer> buffer, size_t byte_offset = 0);

  [[nodiscard]] bool valid() const noexcept { return buffer_ != nullptr; }
  [[nodiscard]] DType dtype() const noexcept { return dtype_; }
  [[nodiscard]] DeviceType device() const noexcept { return buffer_ ? buffer_->device() : DeviceType::CPU; }
  [[nodiscard]] const std::vector<int64_t>& shape() const noexcept { return shape_; }
  [[nodiscard]] const std::vector<int64_t>& strides() const noexcept { return strides_; }
  [[nodiscard]] size_t ndim() const noexcept { return shape_.size(); }
  [[nodiscard]] int64_t dim(size_t axis) const noexcept { return shape_.at(axis); }
  [[nodiscard]] int64_t numel() const noexcept;
  [[nodiscard]] size_t nbytes() const noexcept;
  [[nodiscard]] size_t byte_offset() const noexcept { return byte_offset_; }

  [[nodiscard]] bool is_contiguous() const noexcept;
  [[nodiscard]] const std::shared_ptr<Buffer>& buffer() const noexcept { return buffer_; }

  [[nodiscard]] uint8_t* raw_data() noexcept {
    return buffer_ ? static_cast<uint8_t*>(buffer_->data()) + byte_offset_ : nullptr;
  }
  [[nodiscard]] const uint8_t* raw_data() const noexcept {
    return buffer_ ? static_cast<const uint8_t*>(buffer_->data()) + byte_offset_ : nullptr;
  }

  template <typename T>
  [[nodiscard]] T* data_as() noexcept {
    return reinterpret_cast<T*>(raw_data());
  }

  template <typename T>
  [[nodiscard]] const T* data_as() const noexcept {
    return reinterpret_cast<const T*>(raw_data());
  }

  // Zero-copy view transformations
  [[nodiscard]] Expected<Tensor> reshape(std::vector<int64_t> new_shape) const;
  [[nodiscard]] Expected<Tensor> transpose(size_t dim0, size_t dim1) const;
  [[nodiscard]] Expected<Tensor> slice(size_t dim, int64_t start, int64_t end) const;
  [[nodiscard]] Expected<Tensor> contiguous() const;
  [[nodiscard]] Expected<Tensor> clone_f32() const;
  [[nodiscard]] Expected<std::vector<float>> to_f32_vector() const;

  void set_name(std::string n) { name_ = std::move(n); }
  [[nodiscard]] const std::string& name() const noexcept { return name_; }

private:
  Tensor(std::vector<int64_t> shape, std::vector<int64_t> strides, DType dtype,
         std::shared_ptr<Buffer> buffer, size_t byte_offset)
      : shape_(std::move(shape)),
        strides_(std::move(strides)),
        dtype_(dtype),
        buffer_(std::move(buffer)),
        byte_offset_(byte_offset) {}

  std::vector<int64_t> shape_;
  std::vector<int64_t> strides_;
  DType dtype_ = DType::F32;
  std::shared_ptr<Buffer> buffer_;
  size_t byte_offset_ = 0;
  std::string name_;
};

// CPU reference mathematical operations (also used for numerical parity checks against GPU backends).
namespace ops {

enum class ActivationKind { SiLU = 0, GELU = 1 };
enum class RopeStyle { Interleaved = 0, NeoX = 1 };

[[nodiscard]] Expected<Tensor> add(const Tensor& a, const Tensor& b);
[[nodiscard]] Expected<Tensor> mul(const Tensor& a, const Tensor& b);
[[nodiscard]] Expected<Tensor> scale(const Tensor& a, float scalar);

[[nodiscard]] Expected<float> dot(const Tensor& a, const Tensor& b);
// Computes C = A @ B. If transpose_b is true, A:[M, K], B:[N, K] -> C:[M, N] (GGML/LLM weight layout).
[[nodiscard]] Expected<Tensor> matmul(const Tensor& a, const Tensor& b, bool transpose_b = false,
                                      bool use_accelerate = true);
[[nodiscard]] Expected<Tensor> batched_matmul(const Tensor& a, const Tensor& b, bool transpose_b = false);
[[nodiscard]] Expected<Tensor> matvec(const Tensor& mat, const Tensor& vec);

[[nodiscard]] Expected<Tensor> softmax(const Tensor& x);
[[nodiscard]] Expected<Tensor> rms_norm(const Tensor& x, const Tensor& weight, float eps = 1e-6f);
[[nodiscard]] Expected<Tensor> layer_norm(const Tensor& x, const Tensor& weight, const Tensor* bias,
                                          float eps = 1e-5f);
[[nodiscard]] Expected<Tensor> silu(const Tensor& x);
[[nodiscard]] Expected<Tensor> gelu(const Tensor& x);
[[nodiscard]] Expected<Tensor> swiglu(const Tensor& gate, const Tensor& up);

[[nodiscard]] Expected<Tensor> embedding_lookup(const Tensor& table, const std::vector<int32_t>& token_ids);
[[nodiscard]] Expected<Tensor> apply_rope(const Tensor& x, const std::vector<int32_t>& positions,
                                          int64_t head_dim, float theta_base = 10000.0f,
                                          RopeStyle style = RopeStyle::NeoX);

[[nodiscard]] Expected<float> reduce_sum(const Tensor& x);
[[nodiscard]] Expected<float> reduce_max(const Tensor& x);
[[nodiscard]] Expected<int64_t> argmax(const Tensor& x);

// Applies additive -inf causal mask in-place to [..., q_len, kv_len] attention scores.
[[nodiscard]] Status apply_causal_mask(Tensor& scores, int64_t start_pos = 0);

}  // namespace ops

}  // namespace gecko
