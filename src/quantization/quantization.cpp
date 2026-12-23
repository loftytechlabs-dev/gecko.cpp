#include "gecko/quantization.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <functional>
#include <mutex>
#include <queue>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#if defined(GECKO_COMPILE_AVX2) && GECKO_COMPILE_AVX2
#include <immintrin.h>
#endif
#elif defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif

namespace gecko::quant {

namespace {

constexpr int32_t QK_K = 256;

#pragma pack(push, 1)
struct BlockQ4_0 {
  uint16_t d;
  uint8_t qs[16];
};
struct BlockQ4_1 {
  uint16_t d;
  uint16_t m;
  uint8_t qs[16];
};
struct BlockQ5_0 {
  uint16_t d;
  uint8_t qh[4];
  uint8_t qs[16];
};
struct BlockQ5_1 {
  uint16_t d;
  uint16_t m;
  uint8_t qh[4];
  uint8_t qs[16];
};
struct BlockQ8_0 {
  uint16_t d;
  int8_t qs[32];
};
struct BlockQ4_K {
  uint16_t d;
  uint16_t dmin;
  uint8_t scales[12];
  uint8_t qs[QK_K / 2];
};
struct BlockQ5_K {
  uint16_t d;
  uint16_t dmin;
  uint8_t scales[12];
  uint8_t qh[QK_K / 8];
  uint8_t qs[QK_K / 2];
};
struct BlockQ6_K {
  uint8_t ql[QK_K / 2];
  uint8_t qh[QK_K / 4];
  int8_t scales[QK_K / 16];
  uint16_t d;
};
#pragma pack(pop)

// Persistent thread pool so quantized_matmul never incurs per-layer thread creation overhead.
class PersistentThreadPool {
public:
  PersistentThreadPool() {
    unsigned int hw = std::thread::hardware_concurrency();
    size_t n = hw > 1 ? std::min<size_t>(hw, 12) : 1;
    ensure_workers(n);
  }
  ~PersistentThreadPool() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stop_ = true;
    }
    cv_.notify_all();
    for (auto& t : workers_) {
      if (t.joinable()) t.join();
    }
  }

  size_t size() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return workers_.size();
  }

  void ensure_workers(size_t requested) {
    const size_t target = std::min<size_t>(requested, 256);
    std::lock_guard<std::mutex> lock(mutex_);
    while (workers_.size() < target) {
      workers_.emplace_back([this]() { worker_loop(); });
    }
  }

  void parallel_for(int64_t total, int chunks, const std::function<void(int64_t, int64_t)>& fn) {
    if (chunks <= 1 || total <= 1) {
      fn(0, total);
      return;
    }
    ensure_workers(static_cast<size_t>(chunks));
    int active = std::min<int>(chunks, static_cast<int>(size()));
    active = static_cast<int>(std::min<int64_t>(active, total));
    if (active <= 1) {
      fn(0, total);
      return;
    }
    int64_t step = (total + active - 1) / active;

    int remaining = active;
    std::mutex done_mtx;
    std::condition_variable done_cv;

    {
      std::lock_guard<std::mutex> lock(mutex_);
      for (int c = 0; c < active; ++c) {
        int64_t s = c * step;
        int64_t e = std::min(total, s + step);
        tasks_.push([&, s, e]() {
          if (s < e) fn(s, e);
          {
            std::lock_guard<std::mutex> dl(done_mtx);
            --remaining;
            if (remaining == 0) {
              done_cv.notify_one();
            }
          }
        });
      }
    }
    cv_.notify_all();

    std::unique_lock<std::mutex> dl(done_mtx);
    done_cv.wait(dl, [&]() { return remaining == 0; });
  }

private:
  void worker_loop() {
    while (true) {
      std::function<void()> job;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        cv_.wait(lock, [&]() { return stop_ || !tasks_.empty(); });
        if (stop_ && tasks_.empty()) return;
        job = std::move(tasks_.front());
        tasks_.pop();
      }
      job();
    }
  }

  std::vector<std::thread> workers_;
  std::queue<std::function<void()>> tasks_;
  mutable std::mutex mutex_;
  std::condition_variable cv_;
  bool stop_ = false;
};

PersistentThreadPool& get_pool() {
  static PersistentThreadPool pool;
  return pool;
}

inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) noexcept {
  if (j < 4) {
    d = q[j] & 63u;
    m = q[j + 4] & 63u;
  } else {
    d = (q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4);
    m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
  }
}

void dequant_q4_0_block(const BlockQ4_0& b, float* y) noexcept {
  const float d = fp16_to_fp32_scalar(b.d);
  for (int j = 0; j < 16; ++j) {
    const int x0 = static_cast<int>(b.qs[j] & 0x0Fu) - 8;
    const int x1 = static_cast<int>(b.qs[j] >> 4) - 8;
    y[j] = static_cast<float>(x0) * d;
    y[j + 16] = static_cast<float>(x1) * d;
  }
}

void dequant_q4_1_block(const BlockQ4_1& b, float* y) noexcept {
  const float d = fp16_to_fp32_scalar(b.d);
  const float m = fp16_to_fp32_scalar(b.m);
  for (int j = 0; j < 16; ++j) {
    const int x0 = static_cast<int>(b.qs[j] & 0x0Fu);
    const int x1 = static_cast<int>(b.qs[j] >> 4);
    y[j] = static_cast<float>(x0) * d + m;
    y[j + 16] = static_cast<float>(x1) * d + m;
  }
}

void dequant_q5_0_block(const BlockQ5_0& b, float* y) noexcept {
  const float d = fp16_to_fp32_scalar(b.d);
  uint32_t qh = 0;
  std::memcpy(&qh, b.qh, sizeof(qh));
  for (int j = 0; j < 16; ++j) {
    const uint8_t xh_0 = ((qh >> j) << 4) & 0x10u;
    const uint8_t xh_1 = ((qh >> (j + 12))) & 0x10u;
    const int32_t x0 = static_cast<int32_t>((b.qs[j] & 0x0Fu) | xh_0) - 16;
    const int32_t x1 = static_cast<int32_t>((b.qs[j] >> 4) | xh_1) - 16;
    y[j] = static_cast<float>(x0) * d;
    y[j + 16] = static_cast<float>(x1) * d;
  }
}

void dequant_q5_1_block(const BlockQ5_1& b, float* y) noexcept {
  const float d = fp16_to_fp32_scalar(b.d);
  const float m = fp16_to_fp32_scalar(b.m);
  uint32_t qh = 0;
  std::memcpy(&qh, b.qh, sizeof(qh));
  for (int j = 0; j < 16; ++j) {
    const uint8_t xh_0 = ((qh >> j) << 4) & 0x10u;
    const uint8_t xh_1 = ((qh >> (j + 12))) & 0x10u;
    const int32_t x0 = static_cast<int32_t>((b.qs[j] & 0x0Fu) | xh_0);
    const int32_t x1 = static_cast<int32_t>((b.qs[j] >> 4) | xh_1);
    y[j] = static_cast<float>(x0) * d + m;
    y[j + 16] = static_cast<float>(x1) * d + m;
  }
}

void dequant_q8_0_block(const BlockQ8_0& b, float* y) noexcept {
  const float d = fp16_to_fp32_scalar(b.d);
  for (int j = 0; j < 32; ++j) {
    y[j] = static_cast<float>(b.qs[j]) * d;
  }
}

void dequant_q4_k_block(const BlockQ4_K& b, float* y) noexcept {
  const float d = fp16_to_fp32_scalar(b.d);
  const float min = fp16_to_fp32_scalar(b.dmin);
  const uint8_t* q = b.qs;
  int is = 0;
  for (int j = 0; j < QK_K; j += 64) {
    uint8_t sc = 0, m = 0;
    get_scale_min_k4(is + 0, b.scales, sc, m);
    const float d1 = d * static_cast<float>(sc);
    const float m1 = min * static_cast<float>(m);
    get_scale_min_k4(is + 1, b.scales, sc, m);
    const float d2 = d * static_cast<float>(sc);
    const float m2 = min * static_cast<float>(m);
    for (int l = 0; l < 32; ++l) {
      y[j + l] = d1 * static_cast<float>(q[l] & 0x0Fu) - m1;
    }
    for (int l = 0; l < 32; ++l) {
      y[j + 32 + l] = d2 * static_cast<float>(q[l] >> 4) - m2;
    }
    q += 32;
    is += 2;
  }
}

void dequant_q5_k_block(const BlockQ5_K& b, float* y) noexcept {
  const float d = fp16_to_fp32_scalar(b.d);
  const float min = fp16_to_fp32_scalar(b.dmin);
  const uint8_t* ql = b.qs;
  const uint8_t* qh = b.qh;
  int is = 0;
  uint8_t u1 = 1;
  uint8_t u2 = 2;
  for (int j = 0; j < QK_K; j += 64) {
    uint8_t sc = 0, m = 0;
    get_scale_min_k4(is + 0, b.scales, sc, m);
    const float d1 = d * static_cast<float>(sc);
    const float m1 = min * static_cast<float>(m);
    get_scale_min_k4(is + 1, b.scales, sc, m);
    const float d2 = d * static_cast<float>(sc);
    const float m2 = min * static_cast<float>(m);
    for (int l = 0; l < 32; ++l) {
      y[j + l] = d1 * static_cast<float>((ql[l] & 0x0Fu) + ((qh[l] & u1) ? 16 : 0)) - m1;
      y[j + 32 + l] = d2 * static_cast<float>((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2;
    }
    ql += 32;
    is += 2;
    u1 <<= 2;
    u2 <<= 2;
  }
}

void dequant_q6_k_block(const BlockQ6_K& b, float* y) noexcept {
  const float d = fp16_to_fp32_scalar(b.d);
  const uint8_t* ql = b.ql;
  const uint8_t* qh = b.qh;
  const int8_t* sc = b.scales;
  for (int n = 0; n < QK_K; n += 128) {
    for (int l = 0; l < 32; ++l) {
      const int is = l / 16;
      const int8_t q1 = static_cast<int8_t>((ql[l + 0] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
      const int8_t q2 = static_cast<int8_t>((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
      const int8_t q3 = static_cast<int8_t>((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
      const int8_t q4 = static_cast<int8_t>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
      y[n + l + 0] = d * static_cast<float>(sc[is + 0]) * static_cast<float>(q1);
      y[n + l + 32] = d * static_cast<float>(sc[is + 2]) * static_cast<float>(q2);
      y[n + l + 64] = d * static_cast<float>(sc[is + 4]) * static_cast<float>(q3);
      y[n + l + 96] = d * static_cast<float>(sc[is + 6]) * static_cast<float>(q4);
    }
    ql += 64;
    qh += 32;
    sc += 8;
  }
}

bool host_has_avx2_fma() {
  static const CpuFeatures f = detect_cpu_features();
  return f.avx2 && f.fma;
}

#if (defined(__x86_64__) || defined(_M_X64)) && defined(GECKO_COMPILE_AVX2) && GECKO_COMPILE_AVX2
inline float hsum256_ps(__m256 v) noexcept {
  __m128 lo = _mm256_castps256_ps128(v);
  __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 sum = _mm_add_ps(lo, hi);
  sum = _mm_hadd_ps(sum, sum);
  sum = _mm_hadd_ps(sum, sum);
  return _mm_cvtss_f32(sum);
}

float dot_f32_avx2(const float* w, const float* x, int64_t k) noexcept {
  __m256 acc = _mm256_setzero_ps();
  int64_t i = 0;
  for (; i + 8 <= k; i += 8) {
    __m256 vw = _mm256_loadu_ps(w + i);
    __m256 vx = _mm256_loadu_ps(x + i);
    acc = _mm256_fmadd_ps(vw, vx, acc);
  }
  float sum = hsum256_ps(acc);
  for (; i < k; ++i) sum += w[i] * x[i];
  return sum;
}

float dot_f16_avx2(const uint16_t* w, const float* x, int64_t k) noexcept {
  __m256 acc = _mm256_setzero_ps();
  int64_t i = 0;
  for (; i + 8 <= k; i += 8) {
    __m128i h8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i));
    __m256 fw = _mm256_cvtph_ps(h8);
    __m256 vx = _mm256_loadu_ps(x + i);
    acc = _mm256_fmadd_ps(fw, vx, acc);
  }
  float sum = hsum256_ps(acc);
  for (; i < k; ++i) sum += fp16_to_fp32_scalar(w[i]) * x[i];
  return sum;
}

float dot_q8_0_avx2(const BlockQ8_0* blocks, const float* x, int64_t nb) noexcept {
  __m256 grand = _mm256_setzero_ps();
  for (int64_t b = 0; b < nb; ++b) {
    const float d = fp16_to_fp32_scalar(blocks[b].d);
    const int8_t* qs = blocks[b].qs;
    const float* xp = x + b * 32;
    __m256 acc = _mm256_setzero_ps();
    for (int off = 0; off < 32; off += 8) {
      __m128i q8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + off));
      __m256 fq = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8));
      __m256 vx = _mm256_loadu_ps(xp + off);
      acc = _mm256_fmadd_ps(fq, vx, acc);
    }
    grand = _mm256_fmadd_ps(acc, _mm256_set1_ps(d), grand);
  }
  return hsum256_ps(grand);
}

// Direct AVX2 Q4_K dot product (factorizes scale/min outside inner SIMD loop -> eliminates float unpack buffer).
float dot_q4_k_avx2(const BlockQ4_K* blocks, const float* x, int64_t nb) noexcept {
  const __m256i mask_lo = _mm256_set1_epi32(0x0F);
  double total = 0.0;
  for (int64_t b = 0; b < nb; ++b) {
    const BlockQ4_K& blk = blocks[b];
    const float d = fp16_to_fp32_scalar(blk.d);
    const float dmin = fp16_to_fp32_scalar(blk.dmin);
    const uint8_t* q = blk.qs;
    const float* xp = x + b * QK_K;
    int is = 0;
    float blk_sum = 0.0f;

    for (int j = 0; j < QK_K; j += 64) {
      uint8_t sc1 = 0, m1 = 0, sc2 = 0, m2 = 0;
      get_scale_min_k4(is + 0, blk.scales, sc1, m1);
      get_scale_min_k4(is + 1, blk.scales, sc2, m2);
      const float d1 = d * static_cast<float>(sc1);
      const float min1 = dmin * static_cast<float>(m1);
      const float d2 = d * static_cast<float>(sc2);
      const float min2 = dmin * static_cast<float>(m2);

      __m256 acc_q1 = _mm256_setzero_ps();
      __m256 acc_x1 = _mm256_setzero_ps();
      __m256 acc_q2 = _mm256_setzero_ps();
      __m256 acc_x2 = _mm256_setzero_ps();

      for (int l = 0; l < 32; l += 8) {
        __m128i bytes8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(q + l));
        __m256i b32 = _mm256_cvtepu8_epi32(bytes8);
        __m256 fq1 = _mm256_cvtepi32_ps(_mm256_and_si256(b32, mask_lo));
        __m256 fq2 = _mm256_cvtepi32_ps(_mm256_srli_epi32(b32, 4));
        __m256 vx1 = _mm256_loadu_ps(xp + j + l);
        __m256 vx2 = _mm256_loadu_ps(xp + j + 32 + l);
        acc_q1 = _mm256_fmadd_ps(fq1, vx1, acc_q1);
        acc_x1 = _mm256_add_ps(acc_x1, vx1);
        acc_q2 = _mm256_fmadd_ps(fq2, vx2, acc_q2);
        acc_x2 = _mm256_add_ps(acc_x2, vx2);
      }

      blk_sum += d1 * hsum256_ps(acc_q1) - min1 * hsum256_ps(acc_x1) +
                 d2 * hsum256_ps(acc_q2) - min2 * hsum256_ps(acc_x2);
      q += 32;
      is += 2;
    }
    total += static_cast<double>(blk_sum);
  }
  return static_cast<float>(total);
}

// Direct AVX2 Q6_K dot product
float dot_q6_k_avx2(const BlockQ6_K* blocks, const float* x, int64_t nb) noexcept {
  const __m256i mask4 = _mm256_set1_epi32(0x0F);
  const __m256i mask2 = _mm256_set1_epi32(0x03);
  const __m256i sub32 = _mm256_set1_epi32(32);
  double total = 0.0;

  for (int64_t b = 0; b < nb; ++b) {
    const BlockQ6_K& blk = blocks[b];
    const float d = fp16_to_fp32_scalar(blk.d);
    const uint8_t* ql = blk.ql;
    const uint8_t* qh = blk.qh;
    const int8_t* sc = blk.scales;
    const float* xp = x + b * QK_K;
    float blk_sum = 0.0f;

    for (int n = 0; n < QK_K; n += 128) {
      for (int is = 0; is < 2; ++is) {
        const int off = is * 16;
        __m128i ql0_16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql + off));
        __m128i ql1_16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql + 32 + off));
        __m128i qh_16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qh + off));

        const __m256 vs1 = _mm256_set1_ps(static_cast<float>(sc[is + 0]));
        const __m256 vs2 = _mm256_set1_ps(static_cast<float>(sc[is + 2]));
        const __m256 vs3 = _mm256_set1_ps(static_cast<float>(sc[is + 4]));
        const __m256 vs4 = _mm256_set1_ps(static_cast<float>(sc[is + 6]));

        __m256 acc = _mm256_setzero_ps();
        for (int half8 = 0; half8 < 2; ++half8) {
          __m256i vql0 = _mm256_cvtepu8_epi32(half8 == 0 ? ql0_16 : _mm_srli_si128(ql0_16, 8));
          __m256i vql1 = _mm256_cvtepu8_epi32(half8 == 0 ? ql1_16 : _mm_srli_si128(ql1_16, 8));
          __m256i vqh = _mm256_cvtepu8_epi32(half8 == 0 ? qh_16 : _mm_srli_si128(qh_16, 8));

          __m256i q1 = _mm256_sub_epi32(_mm256_or_si256(_mm256_and_si256(vql0, mask4), _mm256_slli_epi32(_mm256_and_si256(vqh, mask2), 4)), sub32);
          __m256i q2 = _mm256_sub_epi32(_mm256_or_si256(_mm256_and_si256(vql1, mask4), _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(vqh, 2), mask2), 4)), sub32);
          __m256i q3 = _mm256_sub_epi32(_mm256_or_si256(_mm256_srli_epi32(vql0, 4), _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(vqh, 4), mask2), 4)), sub32);
          __m256i q4 = _mm256_sub_epi32(_mm256_or_si256(_mm256_srli_epi32(vql1, 4), _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(vqh, 6), mask2), 4)), sub32);

          const int k8 = off + half8 * 8;
          acc = _mm256_fmadd_ps(_mm256_mul_ps(vs1, _mm256_cvtepi32_ps(q1)), _mm256_loadu_ps(xp + n + k8 + 0), acc);
          acc = _mm256_fmadd_ps(_mm256_mul_ps(vs2, _mm256_cvtepi32_ps(q2)), _mm256_loadu_ps(xp + n + k8 + 32), acc);
          acc = _mm256_fmadd_ps(_mm256_mul_ps(vs3, _mm256_cvtepi32_ps(q3)), _mm256_loadu_ps(xp + n + k8 + 64), acc);
          acc = _mm256_fmadd_ps(_mm256_mul_ps(vs4, _mm256_cvtepi32_ps(q4)), _mm256_loadu_ps(xp + n + k8 + 96), acc);
        }
        blk_sum += hsum256_ps(acc);
      }
      ql += 64;
      qh += 32;
      sc += 8;
    }
    total += static_cast<double>(d) * static_cast<double>(blk_sum);
  }
  return static_cast<float>(total);
}
#endif

}  // namespace

Status dequantize_row(DType dt, const void* src, float* dst, int64_t k) {
  if (!src || !dst || k <= 0) {
    return Status::Error(ErrorCode::InvalidArgument, "Invalid dequantize_row arguments");
  }
  const auto info = dtype_info(dt);
  if ((k % info.block_elements) != 0) {
    return Status::Error(ErrorCode::ShapeMismatch, "Length k not divisible by quantization block size");
  }

  switch (dt) {
    case DType::F32:
      std::memcpy(dst, src, static_cast<size_t>(k) * sizeof(float));
      return Status::Ok();
    case DType::F16: {
      const auto* p = static_cast<const uint16_t*>(src);
      for (int64_t i = 0; i < k; ++i) dst[i] = fp16_to_fp32_scalar(p[i]);
      return Status::Ok();
    }
    case DType::BF16: {
      const auto* p = static_cast<const uint16_t*>(src);
      for (int64_t i = 0; i < k; ++i) dst[i] = bf16_to_fp32_scalar(p[i]);
      return Status::Ok();
    }
    case DType::Q4_0: {
      const auto* b = static_cast<const BlockQ4_0*>(src);
      for (int64_t i = 0; i < k / 32; ++i) dequant_q4_0_block(b[i], dst + i * 32);
      return Status::Ok();
    }
    case DType::Q4_1: {
      const auto* b = static_cast<const BlockQ4_1*>(src);
      for (int64_t i = 0; i < k / 32; ++i) dequant_q4_1_block(b[i], dst + i * 32);
      return Status::Ok();
    }
    case DType::Q5_0: {
      const auto* b = static_cast<const BlockQ5_0*>(src);
      for (int64_t i = 0; i < k / 32; ++i) dequant_q5_0_block(b[i], dst + i * 32);
      return Status::Ok();
    }
    case DType::Q5_1: {
      const auto* b = static_cast<const BlockQ5_1*>(src);
      for (int64_t i = 0; i < k / 32; ++i) dequant_q5_1_block(b[i], dst + i * 32);
      return Status::Ok();
    }
    case DType::Q8_0: {
      const auto* b = static_cast<const BlockQ8_0*>(src);
      for (int64_t i = 0; i < k / 32; ++i) dequant_q8_0_block(b[i], dst + i * 32);
      return Status::Ok();
    }
    case DType::Q4_K: {
      const auto* b = static_cast<const BlockQ4_K*>(src);
      for (int64_t i = 0; i < k / QK_K; ++i) dequant_q4_k_block(b[i], dst + i * QK_K);
      return Status::Ok();
    }
    case DType::Q5_K: {
      const auto* b = static_cast<const BlockQ5_K*>(src);
      for (int64_t i = 0; i < k / QK_K; ++i) dequant_q5_k_block(b[i], dst + i * QK_K);
      return Status::Ok();
    }
    case DType::Q6_K: {
      const auto* b = static_cast<const BlockQ6_K*>(src);
      for (int64_t i = 0; i < k / QK_K; ++i) dequant_q6_k_block(b[i], dst + i * QK_K);
      return Status::Ok();
    }
    default:
      return Status::Error(ErrorCode::UnsupportedFormat,
                           std::string("Dequantization unsupported for dtype: ") + info.name);
  }
}

Expected<Tensor> dequantize_tensor(const Tensor& src) {
  if (!src.valid()) return Status::Error(ErrorCode::InvalidArgument, "Empty tensor");
  if (!src.is_contiguous()) return Status::Error(ErrorCode::InvalidArgument, "Requires contiguous tensor");
  const int64_t k = src.shape().back();
  const int64_t rows = src.numel() / k;
  const size_t row_bytes = tensor_nbytes(src.dtype(), k);
  auto out_res = Tensor::zeros(src.shape(), DType::F32);
  if (!out_res) return out_res;
  Tensor out = std::move(out_res).value();
  const uint8_t* raw = src.raw_data();
  float* dst = out.data_as<float>();
  for (int64_t r = 0; r < rows; ++r) {
    Status st = dequantize_row(src.dtype(), raw + static_cast<size_t>(r) * row_bytes, dst + r * k, k);
    if (!st.ok()) return st;
  }
  return out;
}

Status quantize_row_q8_0(const float* src, void* dst, int64_t k) {
  if (!src || !dst || k <= 0 || (k % 32) != 0) {
    return Status::Error(ErrorCode::InvalidArgument, "quantize_row_q8_0 requires k % 32 == 0");
  }
  auto* blocks = static_cast<BlockQ8_0*>(dst);
  const int64_t nb = k / 32;
  for (int64_t i = 0; i < nb; ++i) {
    const float* x = src + i * 32;
    float amax = 0.0f;
    for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[j]));
    const float d = amax / 127.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    blocks[i].d = fp32_to_fp16_scalar(d);
    for (int j = 0; j < 32; ++j) {
      int q = static_cast<int>(std::lround(x[j] * id));
      blocks[i].qs[j] = static_cast<int8_t>(std::clamp(q, -127, 127));
    }
  }
  return Status::Ok();
}

Status quantize_row_q4_0(const float* src, void* dst, int64_t k) {
  if (!src || !dst || k <= 0 || (k % 32) != 0) {
    return Status::Error(ErrorCode::InvalidArgument, "quantize_row_q4_0 requires k % 32 == 0");
  }
  auto* blocks = static_cast<BlockQ4_0*>(dst);
  const int64_t nb = k / 32;
  for (int64_t i = 0; i < nb; ++i) {
    const float* x = src + i * 32;
    float amax = 0.0f;
    float maxv = 0.0f;
    for (int j = 0; j < 32; ++j) {
      if (std::fabs(x[j]) > amax) {
        amax = std::fabs(x[j]);
        maxv = x[j];
      }
    }
    const float d = maxv / -8.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    blocks[i].d = fp32_to_fp16_scalar(d);
    for (int j = 0; j < 16; ++j) {
      const float x0 = x[j] * id;
      const float x1 = x[j + 16] * id;
      const uint8_t xi0 = static_cast<uint8_t>(std::clamp(static_cast<int>(x0 + 8.5f), 0, 15));
      const uint8_t xi1 = static_cast<uint8_t>(std::clamp(static_cast<int>(x1 + 8.5f), 0, 15));
      blocks[i].qs[j] = xi0 | (xi1 << 4);
    }
  }
  return Status::Ok();
}

Status quantize_row_q4_k(const float* src, void* dst, int64_t k) {
  if (!src || !dst || k <= 0 || (k % QK_K) != 0) {
    return Status::Error(ErrorCode::InvalidArgument, "quantize_row_q4_k requires k % 256 == 0");
  }
  auto* blocks = static_cast<BlockQ4_K*>(dst);
  const int64_t nb = k / QK_K;
  for (int64_t i = 0; i < nb; ++i) {
    const float* x = src + i * QK_K;
    float scales[8]{};
    float mins[8]{};
    float max_scale = 0.0f;
    float max_min = 0.0f;
    uint8_t L[QK_K]{};

    for (int j = 0; j < 8; ++j) {
      const float* sub = x + j * 32;
      float mn = sub[0], mx = sub[0];
      for (int l = 1; l < 32; ++l) {
        mn = std::min(mn, sub[l]);
        mx = std::max(mx, sub[l]);
      }
      mn = std::min(mn, 0.0f);
      const float span = mx - mn;
      const float sc = span > 0.0f ? (span / 15.0f) : 0.0f;
      const float inv = sc > 0.0f ? 1.0f / sc : 0.0f;
      scales[j] = sc;
      mins[j] = -mn;
      max_scale = std::max(max_scale, scales[j]);
      max_min = std::max(max_min, mins[j]);
      for (int l = 0; l < 32; ++l) {
        int q = static_cast<int>(std::lround((sub[l] - mn) * inv));
        L[j * 32 + l] = static_cast<uint8_t>(std::clamp(q, 0, 15));
      }
    }

    const float d = max_scale / 63.0f;
    const float dmin = max_min / 63.0f;
    blocks[i].d = fp32_to_fp16_scalar(d);
    blocks[i].dmin = fp32_to_fp16_scalar(dmin);
    const float inv_d = d > 0.0f ? 1.0f / d : 0.0f;
    const float inv_m = dmin > 0.0f ? 1.0f / dmin : 0.0f;

    uint8_t ls[8]{};
    uint8_t lm[8]{};
    for (int j = 0; j < 8; ++j) {
      ls[j] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(scales[j] * inv_d)), 0, 63));
      lm[j] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(mins[j] * inv_m)), 0, 63));
    }
    std::memset(blocks[i].scales, 0, 12);
    for (int j = 0; j < 4; ++j) {
      blocks[i].scales[j] = ls[j] & 63u;
      blocks[i].scales[j + 4] = lm[j] & 63u;
    }
    for (int j = 4; j < 8; ++j) {
      blocks[i].scales[j + 4] = (ls[j] & 0x0Fu) | ((lm[j] & 0x0Fu) << 4);
      blocks[i].scales[j - 4] |= static_cast<uint8_t>((ls[j] >> 4) << 6);
      blocks[i].scales[j] |= static_cast<uint8_t>((lm[j] >> 4) << 6);
    }

    for (int j = 0; j < QK_K; j += 64) {
      for (int l = 0; l < 32; ++l) {
        blocks[i].qs[j / 2 + l] = L[j + l] | (L[j + 32 + l] << 4);
      }
    }
  }
  return Status::Ok();
}

Status lookup_embedding_row(const Tensor& table, int32_t token_id, float* dst_f32) {
  if (!table.valid() || table.ndim() != 2 || !dst_f32) {
    return Status::Error(ErrorCode::InvalidArgument, "Invalid embedding lookup arguments");
  }
  const int64_t vocab = table.dim(0);
  const int64_t dim = table.dim(1);
  if (token_id < 0 || token_id >= vocab) {
    return Status::Error(ErrorCode::OutOfRange, "Token id out of vocabulary bounds");
  }
  const size_t row_bytes = tensor_nbytes(table.dtype(), dim);
  const uint8_t* row_ptr = table.raw_data() + static_cast<size_t>(token_id) * row_bytes;
  return dequantize_row(table.dtype(), row_ptr, dst_f32, dim);
}

float dot_quantized_row(DType dt, const void* w_row, const float* x_f32, int64_t k, bool use_simd) {
#if (defined(__x86_64__) || defined(_M_X64)) && defined(GECKO_COMPILE_AVX2) && GECKO_COMPILE_AVX2
  const bool simd = use_simd && host_has_avx2_fma();
#else
  (void)use_simd;
  const bool simd = false;
#endif

  if (dt == DType::F32) {
    const auto* w = static_cast<const float*>(w_row);
#if (defined(__x86_64__) || defined(_M_X64)) && defined(GECKO_COMPILE_AVX2) && GECKO_COMPILE_AVX2
    if (simd) return dot_f32_avx2(w, x_f32, k);
#endif
    double acc = 0.0;
    for (int64_t i = 0; i < k; ++i) acc += static_cast<double>(w[i]) * static_cast<double>(x_f32[i]);
    return static_cast<float>(acc);
  }

  if (dt == DType::F16) {
    const auto* w = static_cast<const uint16_t*>(w_row);
#if (defined(__x86_64__) || defined(_M_X64)) && defined(GECKO_COMPILE_AVX2) && GECKO_COMPILE_AVX2
    if (simd) return dot_f16_avx2(w, x_f32, k);
#endif
    double acc = 0.0;
    for (int64_t i = 0; i < k; ++i) {
      acc += static_cast<double>(fp16_to_fp32_scalar(w[i])) * static_cast<double>(x_f32[i]);
    }
    return static_cast<float>(acc);
  }

  if (dt == DType::BF16) {
    const auto* w = static_cast<const uint16_t*>(w_row);
    double acc = 0.0;
    for (int64_t i = 0; i < k; ++i) {
      acc += static_cast<double>(bf16_to_fp32_scalar(w[i])) * static_cast<double>(x_f32[i]);
    }
    return static_cast<float>(acc);
  }

  if (dt == DType::Q8_0) {
    const auto* blocks = static_cast<const BlockQ8_0*>(w_row);
    const int64_t nb = k / 32;
#if (defined(__x86_64__) || defined(_M_X64)) && defined(GECKO_COMPILE_AVX2) && GECKO_COMPILE_AVX2
    if (simd) return dot_q8_0_avx2(blocks, x_f32, nb);
#endif
    double total = 0.0;
    for (int64_t b = 0; b < nb; ++b) {
      const float d = fp16_to_fp32_scalar(blocks[b].d);
      double sub = 0.0;
      const float* xp = x_f32 + b * 32;
      for (int j = 0; j < 32; ++j) sub += static_cast<double>(blocks[b].qs[j]) * xp[j];
      total += static_cast<double>(d) * sub;
    }
    return static_cast<float>(total);
  }

#if (defined(__x86_64__) || defined(_M_X64)) && defined(GECKO_COMPILE_AVX2) && GECKO_COMPILE_AVX2
  if (simd && dt == DType::Q4_K) {
    return dot_q4_k_avx2(static_cast<const BlockQ4_K*>(w_row), x_f32, k / QK_K);
  }
  if (simd && dt == DType::Q6_K) {
    return dot_q6_k_avx2(static_cast<const BlockQ6_K*>(w_row), x_f32, k / QK_K);
  }
#endif

  alignas(64) float tmp[QK_K];
  const auto info = dtype_info(dt);
  const int64_t bs = info.block_elements;
  const size_t bb = info.block_bytes;
  const uint8_t* ptr = static_cast<const uint8_t*>(w_row);
  const int64_t nb = k / bs;
  double total = 0.0;

  for (int64_t b = 0; b < nb; ++b) {
    if (!dequantize_row(dt, ptr + static_cast<size_t>(b) * bb, tmp, bs).ok()) {
      return 0.0f;
    }
    const float* xp = x_f32 + b * bs;
#if (defined(__x86_64__) || defined(_M_X64)) && defined(GECKO_COMPILE_AVX2) && GECKO_COMPILE_AVX2
    if (simd) {
      total += static_cast<double>(dot_f32_avx2(tmp, xp, bs));
      continue;
    }
#endif
    double sub = 0.0;
    for (int64_t j = 0; j < bs; ++j) sub += static_cast<double>(tmp[j]) * xp[j];
    total += sub;
  }
  return static_cast<float>(total);
}

Expected<Tensor> quantized_matmul(const Tensor& x_f32, const Tensor& weight,
                                  const Tensor* bias_f32, int num_threads, bool use_simd) {
  if (!x_f32.valid() || !weight.valid()) {
    return Status::Error(ErrorCode::InvalidArgument, "Invalid tensor in quantized_matmul");
  }
  if (x_f32.dtype() != DType::F32) {
    return Status::Error(ErrorCode::TypeMismatch, "Activations x must be F32");
  }
  if (weight.ndim() != 2) {
    return Status::Error(ErrorCode::ShapeMismatch, "Weight matrix must be 2D [N, K]");
  }
  const bool is_1d = (x_f32.ndim() == 1);
  if (!is_1d && x_f32.ndim() != 2) {
    return Status::Error(ErrorCode::ShapeMismatch, "Activations x must be 1D [K] or 2D [M, K]");
  }

  const int64_t M = is_1d ? 1 : x_f32.dim(0);
  const int64_t K = is_1d ? x_f32.dim(0) : x_f32.dim(1);
  const int64_t N = weight.dim(0);
  if (weight.dim(1) != K) {
    return Status::Error(ErrorCode::ShapeMismatch,
                         "quantized_matmul K mismatch: x has " + std::to_string(K) +
                             ", weight has " + std::to_string(weight.dim(1)));
  }
  if (bias_f32 && (bias_f32->dtype() != DType::F32 || bias_f32->numel() != N)) {
    return Status::Error(ErrorCode::ShapeMismatch, "Bias length mismatch with N");
  }

  auto xc = x_f32.is_contiguous() ? Expected<Tensor>(x_f32) : x_f32.contiguous();
  if (!xc) return xc;
  auto wc = weight.is_contiguous() ? Expected<Tensor>(weight) : weight.contiguous();
  if (!wc) return wc;
  Tensor bc;
  if (bias_f32) {
    auto bias = bias_f32->is_contiguous() ? Expected<Tensor>(*bias_f32) : bias_f32->contiguous();
    if (!bias) return bias;
    bc = std::move(bias).value();
  }
  auto out_res = Tensor::zeros(is_1d ? std::vector<int64_t>{N} : std::vector<int64_t>{M, N}, DType::F32);
  if (!out_res) return out_res;
  Tensor out = std::move(out_res).value();

  const float* px = xc.value().data_as<float>();
  float* po = out.data_as<float>();
  const float* pb = bias_f32 ? bc.data_as<float>() : nullptr;
  const uint8_t* pw = wc.value().raw_data();
  const size_t row_bytes = tensor_nbytes(weight.dtype(), K);

  auto& pool = get_pool();
  int threads = num_threads > 0 ? num_threads : static_cast<int>(pool.size());
  const int64_t work_ops = M * N * K;

  if (work_ops < 131072 || threads <= 1 || N < 16) {
    for (int64_t m = 0; m < M; ++m) {
      const float* x_row = px + m * K;
      float* o_row = po + m * N;
      for (int64_t n = 0; n < N; ++n) {
        float v = dot_quantized_row(weight.dtype(), pw + static_cast<size_t>(n) * row_bytes,
                                    x_row, K, use_simd);
        if (pb) v += pb[n];
        o_row[n] = v;
      }
    }
    return out;
  }

  pool.parallel_for(N, threads, [&](int64_t n_start, int64_t n_end) {
    for (int64_t n = n_start; n < n_end; ++n) {
      const uint8_t* w_row = pw + static_cast<size_t>(n) * row_bytes;
      const float b = pb ? pb[n] : 0.0f;
      for (int64_t m = 0; m < M; ++m) {
        po[m * N + n] = dot_quantized_row(weight.dtype(), w_row, px + m * K, K, use_simd) + b;
      }
    }
  });
  return out;
}

}  // namespace gecko::quant
