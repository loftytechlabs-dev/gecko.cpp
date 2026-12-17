#include "gecko/tensor.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <numeric>

namespace gecko {

DTypeInfo dtype_info(DType dt) noexcept {
  switch (dt) {
    case DType::F32: return {dt, "F32", 1, 4, false};
    case DType::F16: return {dt, "F16", 1, 2, false};
    case DType::BF16: return {dt, "BF16", 1, 2, false};
    case DType::I32: return {dt, "I32", 1, 4, false};
    case DType::I8: return {dt, "I8", 1, 1, false};
    case DType::Q4_0: return {dt, "Q4_0", 32, 18, true};
    case DType::Q4_1: return {dt, "Q4_1", 32, 20, true};
    case DType::Q5_0: return {dt, "Q5_0", 32, 22, true};
    case DType::Q5_1: return {dt, "Q5_1", 32, 24, true};
    case DType::Q8_0: return {dt, "Q8_0", 32, 34, true};
    case DType::Q2_K: return {dt, "Q2_K", 256, 84, true};
    case DType::Q3_K: return {dt, "Q3_K", 256, 110, true};
    case DType::Q4_K: return {dt, "Q4_K", 256, 144, true};
    case DType::Q5_K: return {dt, "Q5_K", 256, 176, true};
    case DType::Q6_K: return {dt, "Q6_K", 256, 210, true};
  }
  return {dt, "UNKNOWN", 1, 4, false};
}

size_t tensor_nbytes(DType dt, int64_t numel) {
  if (numel <= 0) return 0;
  const auto info = dtype_info(dt);
  const uint64_t u_numel = static_cast<uint64_t>(numel);
  const uint64_t blocks = (u_numel + info.block_elements - 1) / info.block_elements;
  return static_cast<size_t>(blocks * info.block_bytes);
}

namespace {
std::vector<int64_t> compute_contiguous_strides(const std::vector<int64_t>& shape) {
  std::vector<int64_t> strides(shape.size(), 1);
  for (size_t i = shape.size(); i > 1; --i) {
    strides[i - 2] = strides[i - 1] * std::max<int64_t>(1, shape[i - 1]);
  }
  return strides;
}

bool validate_shape(const std::vector<int64_t>& shape, int64_t& out_numel) {
  if (shape.empty()) return false;
  int64_t total = 1;
  for (int64_t d : shape) {
    if (d <= 0) return false;
    if (total > std::numeric_limits<int64_t>::max() / d) return false;
    total *= d;
  }
  out_numel = total;
  return true;
}
}  // namespace

Expected<Tensor> Tensor::zeros(std::vector<int64_t> shape, DType dtype, DeviceType device) {
  if (device != DeviceType::CPU) {
    return Status::Error(ErrorCode::BackendUnavailable,
                         "Direct Tensor::zeros only allocates CPU memory; use backend allocator for GPU");
  }
  int64_t total = 0;
  if (!validate_shape(shape, total)) {
    return Status::Error(ErrorCode::InvalidArgument, "Invalid tensor shape");
  }
  const auto info = dtype_info(dtype);
  if (info.is_quantized && (shape.back() % info.block_elements) != 0) {
    return Status::Error(ErrorCode::InvalidArgument,
                         "Quantized tensor last dimension must be divisible by block size");
  }
  size_t bytes = tensor_nbytes(dtype, total);
  auto buf_res = Buffer::allocate_cpu(bytes);
  if (!buf_res) return buf_res.status();
  auto strides = compute_contiguous_strides(shape);
  return Tensor(std::move(shape), std::move(strides), dtype, std::move(buf_res).value(), 0);
}

Expected<Tensor> Tensor::from_f32(std::vector<int64_t> shape, const std::vector<float>& values) {
  int64_t total = 0;
  if (!validate_shape(shape, total)) {
    return Status::Error(ErrorCode::InvalidArgument, "Invalid tensor shape");
  }
  if (static_cast<int64_t>(values.size()) != total) {
    return Status::Error(ErrorCode::ShapeMismatch,
                         "from_f32 value count (" + std::to_string(values.size()) +
                             ") does not match shape numel (" + std::to_string(total) + ")");
  }
  auto res = Tensor::zeros(std::move(shape), DType::F32, DeviceType::CPU);
  if (!res) return res;
  if (!values.empty()) {
    std::memcpy(res.value().raw_data(), values.data(), values.size() * sizeof(float));
  }
  return res;
}

Expected<Tensor> Tensor::from_buffer(std::vector<int64_t> shape, DType dtype,
                                     std::shared_ptr<Buffer> buffer, size_t byte_offset) {
  if (!buffer) {
    return Status::Error(ErrorCode::InvalidArgument, "Null buffer");
  }
  int64_t total = 0;
  if (!validate_shape(shape, total)) {
    return Status::Error(ErrorCode::InvalidArgument, "Invalid tensor shape");
  }
  size_t needed = tensor_nbytes(dtype, total);
  if (byte_offset > buffer->size_bytes() || needed > buffer->size_bytes() - byte_offset) {
    return Status::Error(ErrorCode::OutOfRange, "Tensor exceeds buffer bounds");
  }
  auto strides = compute_contiguous_strides(shape);
  return Tensor(std::move(shape), std::move(strides), dtype, std::move(buffer), byte_offset);
}

int64_t Tensor::numel() const noexcept {
  if (shape_.empty()) return 0;
  int64_t n = 1;
  for (int64_t d : shape_) n *= d;
  return n;
}

size_t Tensor::nbytes() const noexcept {
  return tensor_nbytes(dtype_, numel());
}

bool Tensor::is_contiguous() const noexcept {
  if (shape_.empty()) return true;
  auto expected = compute_contiguous_strides(shape_);
  for (size_t i = 0; i < shape_.size(); ++i) {
    if (shape_[i] > 1 && strides_[i] != expected[i]) return false;
  }
  return true;
}

Expected<Tensor> Tensor::reshape(std::vector<int64_t> new_shape) const {
  if (!valid()) return Status::Error(ErrorCode::InvalidArgument, "Empty tensor");
  int64_t target_numel = numel();
  int infer_idx = -1;
  int64_t known = 1;
  for (size_t i = 0; i < new_shape.size(); ++i) {
    if (new_shape[i] == -1) {
      if (infer_idx >= 0) {
        return Status::Error(ErrorCode::InvalidArgument, "Multiple -1 dims in reshape");
      }
      infer_idx = static_cast<int>(i);
    } else if (new_shape[i] <= 0) {
      return Status::Error(ErrorCode::InvalidArgument, "Invalid dim in reshape");
    } else {
      known *= new_shape[i];
    }
  }
  if (infer_idx >= 0) {
    if (target_numel % known != 0) {
      return Status::Error(ErrorCode::ShapeMismatch, "Cannot infer reshape dimension cleanly");
    }
    new_shape[static_cast<size_t>(infer_idx)] = target_numel / known;
  } else if (known != target_numel) {
    return Status::Error(ErrorCode::ShapeMismatch, "Reshape numel mismatch");
  }
  if (!is_contiguous()) {
    auto c = contiguous();
    if (!c) return c;
    return c.value().reshape(std::move(new_shape));
  }
  auto new_strides = compute_contiguous_strides(new_shape);
  Tensor out(std::move(new_shape), std::move(new_strides), dtype_, buffer_, byte_offset_);
  out.name_ = name_;
  return out;
}

Expected<Tensor> Tensor::transpose(size_t dim0, size_t dim1) const {
  if (!valid()) return Status::Error(ErrorCode::InvalidArgument, "Empty tensor");
  if (dim0 >= shape_.size() || dim1 >= shape_.size()) {
    return Status::Error(ErrorCode::OutOfRange, "Transpose axis out of range");
  }
  if (dtype_info(dtype_).is_quantized) {
    return Status::Error(ErrorCode::UnsupportedFormat, "Cannot zero-copy transpose quantized tensor");
  }
  auto new_shape = shape_;
  auto new_strides = strides_;
  std::swap(new_shape[dim0], new_shape[dim1]);
  std::swap(new_strides[dim0], new_strides[dim1]);
  Tensor out(std::move(new_shape), std::move(new_strides), dtype_, buffer_, byte_offset_);
  out.name_ = name_;
  return out;
}

Expected<Tensor> Tensor::slice(size_t dim, int64_t start, int64_t end) const {
  if (!valid()) return Status::Error(ErrorCode::InvalidArgument, "Empty tensor");
  if (dim >= shape_.size()) {
    return Status::Error(ErrorCode::OutOfRange, "Slice axis out of range");
  }
  if (start < 0) start += shape_[dim];
  if (end < 0) end += shape_[dim];
  if (start < 0 || end > shape_[dim] || start >= end) {
    return Status::Error(ErrorCode::OutOfRange, "Invalid slice range");
  }
  const auto info = dtype_info(dtype_);
  if (info.is_quantized && (dim != 0 || strides_[0] % info.block_elements != 0)) {
    return Status::Error(ErrorCode::UnsupportedFormat,
                         "Quantized tensor slicing is only supported cleanly along outer row axis");
  }
  size_t elem_offset = static_cast<size_t>(start * strides_[dim]);
  size_t add_bytes = tensor_nbytes(dtype_, static_cast<int64_t>(elem_offset));
  auto new_shape = shape_;
  new_shape[dim] = end - start;
  Tensor out(std::move(new_shape), strides_, dtype_, buffer_, byte_offset_ + add_bytes);
  out.name_ = name_;
  return out;
}

Expected<Tensor> Tensor::contiguous() const {
  if (!valid()) return Status::Error(ErrorCode::InvalidArgument, "Empty tensor");
  if (device() != DeviceType::CPU) {
    return Status::Error(ErrorCode::BackendUnavailable, "contiguous() only implemented for CPU tensors");
  }
  if (is_contiguous()) {
    return *this;
  }
  if (dtype_ != DType::F32 && dtype_ != DType::F16 && dtype_ != DType::BF16 &&
      dtype_ != DType::I32 && dtype_ != DType::I8) {
    return Status::Error(ErrorCode::UnsupportedFormat,
                         "Non-contiguous copy unsupported for quantized dtype");
  }
  auto out_res = Tensor::zeros(shape_, dtype_, DeviceType::CPU);
  if (!out_res) return out_res;
  Tensor out = std::move(out_res).value();
  const size_t elem_bytes = dtype_info(dtype_).block_bytes;
  const int64_t total = numel();
  const size_t rank = shape_.size();
  std::vector<int64_t> idx(rank, 0);
  const uint8_t* src = raw_data();
  uint8_t* dst = out.raw_data();

  for (int64_t linear = 0; linear < total; ++linear) {
    int64_t src_elem = 0;
    for (size_t d = 0; d < rank; ++d) {
      src_elem += idx[d] * strides_[d];
    }
    std::memcpy(dst + static_cast<size_t>(linear) * elem_bytes,
                src + static_cast<size_t>(src_elem) * elem_bytes, elem_bytes);
    for (size_t d = rank; d > 0; --d) {
      idx[d - 1]++;
      if (idx[d - 1] < shape_[d - 1]) break;
      idx[d - 1] = 0;
    }
  }
  return out;
}

Expected<std::vector<float>> Tensor::to_f32_vector() const {
  if (!valid()) return Status::Error(ErrorCode::InvalidArgument, "Empty tensor");
  if (device() != DeviceType::CPU) {
    return Status::Error(ErrorCode::BackendUnavailable, "Cannot directly read GPU tensor as CPU vector");
  }
  Tensor c = is_contiguous() ? *this : ([&]() -> Tensor {
    auto r = contiguous();
    return r ? r.value() : Tensor{};
  })();
  if (!c.valid()) {
    return Status::Error(ErrorCode::InternalError, "Failed to materialize contiguous tensor");
  }
  const int64_t n = c.numel();
  std::vector<float> out(static_cast<size_t>(n), 0.0f);
  if (c.dtype() == DType::F32) {
    std::memcpy(out.data(), c.raw_data(), static_cast<size_t>(n) * sizeof(float));
    return out;
  }
  if (c.dtype() == DType::F16) {
    const uint16_t* p = c.data_as<uint16_t>();
    for (int64_t i = 0; i < n; ++i) out[static_cast<size_t>(i)] = fp16_to_fp32_scalar(p[i]);
    return out;
  }
  if (c.dtype() == DType::BF16) {
    const uint16_t* p = c.data_as<uint16_t>();
    for (int64_t i = 0; i < n; ++i) out[static_cast<size_t>(i)] = bf16_to_fp32_scalar(p[i]);
    return out;
  }
  if (c.dtype() == DType::I32) {
    const int32_t* p = c.data_as<int32_t>();
    for (int64_t i = 0; i < n; ++i) out[static_cast<size_t>(i)] = static_cast<float>(p[i]);
    return out;
  }
  if (c.dtype() == DType::I8) {
    const int8_t* p = c.data_as<int8_t>();
    for (int64_t i = 0; i < n; ++i) out[static_cast<size_t>(i)] = static_cast<float>(p[i]);
    return out;
  }
  return Status::Error(ErrorCode::UnsupportedFormat,
                       std::string("to_f32_vector requires dequantization for dtype ") +
                           dtype_info(c.dtype()).name);
}

Expected<Tensor> Tensor::clone_f32() const {
  auto vec = to_f32_vector();
  if (!vec) return vec.status();
  return Tensor::from_f32(shape_, vec.value());
}

}  // namespace gecko
