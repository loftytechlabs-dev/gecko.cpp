#pragma once

#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace gecko {

enum class ErrorCode {
  Ok = 0,
  InvalidArgument,
  OutOfRange,
  OutOfMemory,
  IoError,
  CorruptedModel,
  UnsupportedFormat,
  UnsupportedArchitecture,
  BackendUnavailable,
  ShapeMismatch,
  TypeMismatch,
  Cancelled,
  Timeout,
  SecurityViolation,
  NotFound,
  InternalError,
};

struct Status {
  ErrorCode code = ErrorCode::Ok;
  std::string message;

  [[nodiscard]] bool ok() const noexcept { return code == ErrorCode::Ok; }
  explicit operator bool() const noexcept { return ok(); }

  static Status Ok() { return {}; }
  static Status Error(ErrorCode c, std::string msg) {
    return Status{c, std::move(msg)};
  }
};

template <typename T>
class Expected {
public:
  Expected(T value) : status_(Status::Ok()), value_(std::move(value)) {}
  Expected(Status status) : status_(std::move(status)), value_(std::nullopt) {}

  [[nodiscard]] bool ok() const noexcept { return status_.ok() && value_.has_value(); }
  explicit operator bool() const noexcept { return ok(); }

  [[nodiscard]] const Status& status() const noexcept { return status_; }
  [[nodiscard]] const T& value() const& { return *value_; }
  [[nodiscard]] T& value() & { return *value_; }
  [[nodiscard]] T&& value() && { return std::move(*value_); }

private:
  Status status_;
  std::optional<T> value_;
};

enum class LogLevel {
  Debug = 0,
  Info = 1,
  Warn = 2,
  Error = 3,
};

void set_log_level(LogLevel level) noexcept;
LogLevel get_log_level() noexcept;
void log_msg(LogLevel level, const char* component, const std::string& message);

struct CpuFeatures {
  std::string arch;
  std::string brand;
  uint32_t logical_cores = 1;
  uint64_t total_ram_bytes = 0;
  bool neon = false;
  bool dotprod = false;
  bool avx2 = false;
  bool fma = false;
  bool f16c = false;
  bool avx512f = false;
};

[[nodiscard]] CpuFeatures detect_cpu_features();
[[nodiscard]] uint64_t current_process_rss_bytes();
[[nodiscard]] double now_ms();

inline uint16_t fp32_to_fp16_scalar(float value) noexcept;
inline float fp16_to_fp32_scalar(uint16_t bits) noexcept;
inline float bf16_to_fp32_scalar(uint16_t bits) noexcept;
inline uint16_t fp32_to_bf16_scalar(float value) noexcept;

// Inline IEEE-754 conversions for deterministic reference behavior across platforms.
inline uint16_t fp32_to_fp16_scalar(float value) noexcept {
  uint32_t x = 0;
  std::memcpy(&x, &value, sizeof(x));
  uint32_t sign = (x >> 16) & 0x8000u;
  uint32_t mantissa = x & 0x007FFFFFu;
  int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;

  if ((x & 0x7FFFFFFFu) == 0) {
    return static_cast<uint16_t>(sign);
  }
  if ((x & 0x7F800000u) == 0x7F800000u) {
    // NaN / Inf
    uint16_t nan_payload = mantissa ? static_cast<uint16_t>((mantissa >> 13) | 0x0200u) : 0;
    return static_cast<uint16_t>(sign | 0x7C00u | nan_payload);
  }
  if (exp <= 0) {
    if (exp < -10) return static_cast<uint16_t>(sign);
    mantissa = (mantissa | 0x00800000u) >> (1 - exp);
    if (mantissa & 0x00001000u) mantissa += 0x00002000u;
    return static_cast<uint16_t>(sign | (mantissa >> 13));
  }
  if (exp >= 31) {
    return static_cast<uint16_t>(sign | 0x7C00u);
  }
  if (mantissa & 0x00001000u) {
    mantissa += 0x00002000u;
    if (mantissa & 0x00800000u) {
      mantissa = 0;
      exp += 1;
      if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    }
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mantissa >> 13));
}

inline float fp16_to_fp32_scalar(uint16_t h) noexcept {
  uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x03FFu;
  uint32_t out = 0;
  if (exp == 0) {
    if (mant == 0) {
      out = sign;
    } else {
      exp = 1;
      while ((mant & 0x0400u) == 0) {
        mant <<= 1;
        exp -= 1;
      }
      mant &= 0x03FFu;
      out = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    out = sign | 0x7F800000u | (mant << 13);
  } else {
    out = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &out, sizeof(f));
  return f;
}

inline float bf16_to_fp32_scalar(uint16_t bits) noexcept {
  uint32_t out = static_cast<uint32_t>(bits) << 16;
  float f = 0.0f;
  std::memcpy(&f, &out, sizeof(f));
  return f;
}

inline uint16_t fp32_to_bf16_scalar(float value) noexcept {
  uint32_t x = 0;
  std::memcpy(&x, &value, sizeof(x));
  if ((x & 0x7FFFFFFFu) > 0x7F800000u) {
    return static_cast<uint16_t>((x >> 16) | 0x0040u);  // quiet NaN
  }
  uint32_t lsb = (x >> 16) & 1u;
  x += 0x7FFFu + lsb;
  return static_cast<uint16_t>(x >> 16);
}

}  // namespace gecko
