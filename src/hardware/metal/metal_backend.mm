#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "gecko/hardware.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <mutex>
#include <sstream>
#include <unordered_map>

namespace gecko {

namespace {

const char* kEmbeddedMetalSource = R"METAL(
#include <metal_stdlib>
using namespace metal;

inline void get_scale_min_k4_metal(uint j, device const uchar* q, thread uint& d, thread uint& m) {
  if (j < 4u) {
    d = q[j] & 63u;
    m = q[j + 4u] & 63u;
  } else {
    d = (q[j + 4u] & 0x0Fu) | ((q[j - 4u] >> 6) << 4);
    m = (q[j + 4u] >> 4) | ((q[j] >> 6) << 4);
  }
}

inline void tg_reduce_and_store(
    float partial, uint lid, uint m, uint n, uint N,
    device float* C, device const float* bias, uint has_bias, threadgroup float* smem) {
  smem[lid] = partial;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lid < 32u) smem[lid] += smem[lid + 32u];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lid < 16u) smem[lid] += smem[lid + 16u];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lid < 8u) smem[lid] += smem[lid + 8u];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lid < 4u) smem[lid] += smem[lid + 4u];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lid < 2u) smem[lid] += smem[lid + 2u];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lid == 0u) {
    float val = smem[0] + smem[1];
    if (has_bias != 0u) val += bias[n];
    C[m * N + n] = val;
  }
}

kernel void gecko_matmul_f32(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant uint3& dims [[buffer(3)]],
    device const float* bias [[buffer(4)]],
    constant uint& has_bias [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]]) {
  uint n = tgid.x;
  uint m = tgid.y;
  if (m >= dims.x || n >= dims.y) return;
  device const float* row_a = A + m * dims.z;
  device const float* row_b = B + n * dims.z;
  float acc = 0.0f;
  for (uint k = lid; k < dims.z; k += 64u) acc = fma(row_a[k], row_b[k], acc);
  threadgroup float smem[64];
  tg_reduce_and_store(acc, lid, m, n, dims.y, C, bias, has_bias, smem);
}

kernel void gecko_matmul_f16(
    device const float* A [[buffer(0)]],
    device const ushort* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant uint3& dims [[buffer(3)]],
    device const float* bias [[buffer(4)]],
    constant uint& has_bias [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]]) {
  uint n = tgid.x;
  uint m = tgid.y;
  if (m >= dims.x || n >= dims.y) return;
  device const float* row_a = A + m * dims.z;
  device const ushort* row_b = B + n * dims.z;
  float acc = 0.0f;
  for (uint k = lid; k < dims.z; k += 64u) acc = fma(row_a[k], float(as_type<half>(row_b[k])), acc);
  threadgroup float smem[64];
  tg_reduce_and_store(acc, lid, m, n, dims.y, C, bias, has_bias, smem);
}

kernel void gecko_matvec_q8_0(
    device const float* A [[buffer(0)]],
    device const uchar* W_q8 [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant uint3& dims [[buffer(3)]],
    device const float* bias [[buffer(4)]],
    constant uint& has_bias [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]]) {
  uint n = tgid.x;
  uint m = tgid.y;
  if (m >= dims.x || n >= dims.y) return;
  const uint nb = dims.z / 32u;
  const uint row_bytes = nb * 34u;
  device const uchar* row_ptr = W_q8 + n * row_bytes;
  device const float* row_a = A + m * dims.z;
  float total = 0.0f;
  for (uint b = lid; b < nb; b += 64u) {
    device const uchar* blk = row_ptr + b * 34u;
    ushort d_bits = uint(blk[0]) | (uint(blk[1]) << 8);
    float d = float(as_type<half>(d_bits));
    device const char* qs = (device const char*)(blk + 2u);
    float sub = 0.0f;
    uint k_base = b * 32u;
    for (uint j = 0; j < 32u; ++j) sub = fma(float(qs[j]), row_a[k_base + j], sub);
    total = fma(d, sub, total);
  }
  threadgroup float smem[64];
  tg_reduce_and_store(total, lid, m, n, dims.y, C, bias, has_bias, smem);
}

kernel void gecko_matvec_q4_k(
    device const float* A [[buffer(0)]],
    device const uchar* W_q4k [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant uint3& dims [[buffer(3)]],
    device const float* bias [[buffer(4)]],
    constant uint& has_bias [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]]) {
  uint n = tgid.x;
  uint m = tgid.y;
  if (m >= dims.x || n >= dims.y) return;
  const uint nb = dims.z / 256u;
  const uint row_bytes = nb * 144u;
  device const uchar* row_ptr = W_q4k + n * row_bytes;
  device const float* row_a = A + m * dims.z;
  const uint total_chunks = nb * 8u;
  float sum = 0.0f;
  for (uint chunk = lid; chunk < total_chunks; chunk += 64u) {
    uint b = chunk >> 3;
    uint is = chunk & 7u;
    device const uchar* blk = row_ptr + b * 144u;
    ushort d_bits = uint(blk[0]) | (uint(blk[1]) << 8);
    ushort m_bits = uint(blk[2]) | (uint(blk[3]) << 8);
    float d = float(as_type<half>(d_bits));
    float dmin = float(as_type<half>(m_bits));
    uint sc_u = 0u, m_u = 0u;
    get_scale_min_k4_metal(is, blk + 4u, sc_u, m_u);
    float d_sub = d * float(sc_u), m_sub = dmin * float(m_u);
    device const uchar* qs = blk + 16u + (is >> 1) * 32u;
    uint shift = (is & 1u) * 4u;
    device const float* x_base = row_a + b * 256u + is * 32u;
    float sq = 0.0f, sx = 0.0f;
    for (uint l = 0u; l < 32u; ++l) {
      float x = x_base[l];
      sq = fma(float((qs[l] >> shift) & 0x0Fu), x, sq);
      sx += x;
    }
    sum += d_sub * sq - m_sub * sx;
  }
  threadgroup float smem[64];
  tg_reduce_and_store(sum, lid, m, n, dims.y, C, bias, has_bias, smem);
}

kernel void gecko_matvec_q6_k(
    device const float* A [[buffer(0)]],
    device const uchar* W_q6k [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant uint3& dims [[buffer(3)]],
    device const float* bias [[buffer(4)]],
    constant uint& has_bias [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]]) {
  uint n = tgid.x;
  uint m = tgid.y;
  if (m >= dims.x || n >= dims.y) return;
  const uint nb = dims.z / 256u;
  const uint row_bytes = nb * 210u;
  device const uchar* row_ptr = W_q6k + n * row_bytes;
  device const float* row_a = A + m * dims.z;
  const uint total_subs = nb * 4u;
  float sum = 0.0f;
  for (uint sub = lid; sub < total_subs; sub += 64u) {
    uint b = sub >> 2;
    uint half_sel = (sub >> 1) & 1u;
    uint is = sub & 1u;
    device const uchar* blk = row_ptr + b * 210u;
    device const uchar* ql = blk + half_sel * 64u;
    device const uchar* qh = blk + 128u + half_sel * 32u;
    device const char* sc = (device const char*)(blk + 192u + half_sel * 8u);
    ushort d_bits = uint(blk[208]) | (uint(blk[209]) << 8);
    float d = float(as_type<half>(d_bits));
    device const float* x_base = row_a + b * 256u + half_sel * 128u;
    float bsum = 0.0f;
    uint l_start = is * 16u;
    float sc0 = float(sc[is + 0u]), sc2 = float(sc[is + 2u]);
    float sc4 = float(sc[is + 4u]), sc6 = float(sc[is + 6u]);
    for (uint l = l_start; l < l_start + 16u; ++l) {
      int q1 = int((ql[l + 0u] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
      int q2 = int((ql[l + 32u] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
      int q3 = int((ql[l + 0u] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
      int q4 = int((ql[l + 32u] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
      bsum = fma(sc0 * float(q1), x_base[l + 0u], bsum);
      bsum = fma(sc2 * float(q2), x_base[l + 32u], bsum);
      bsum = fma(sc4 * float(q3), x_base[l + 64u], bsum);
      bsum = fma(sc6 * float(q4), x_base[l + 96u], bsum);
    }
    sum = fma(d, bsum, sum);
  }
  threadgroup float smem[64];
  tg_reduce_and_store(sum, lid, m, n, dims.y, C, bias, has_bias, smem);
}

kernel void gecko_rms_norm_f32(
    device const float* X [[buffer(0)]],
    device const float* W [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant uint& hidden [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    uint row [[thread_position_in_grid]]) {
  device const float* rx = X + row * hidden;
  device float* ro = Out + row * hidden;
  float sq = 0.0f;
  for (uint i = 0; i < hidden; ++i) sq = fma(rx[i], rx[i], sq);
  float inv = rsqrt(sq / float(hidden) + eps);
  for (uint i = 0; i < hidden; ++i) ro[i] = rx[i] * inv * W[i];
}

kernel void gecko_swiglu_f32(
    device const float* Gate [[buffer(0)]],
    device const float* Up [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint idx [[thread_position_in_grid]]) {
  if (idx >= count) return;
  float g = Gate[idx];
  Out[idx] = (g / (1.0f + exp(-g))) * Up[idx];
}
)METAL";

std::string load_metal_source() {
#ifdef GECKO_SOURCE_DIR
  std::string path = std::string(GECKO_SOURCE_DIR) + "/shaders/metal/gecko_kernels.metal";
  std::ifstream ifs(path);
  if (ifs.is_open()) {
    std::ostringstream oss;
    oss << ifs.rdbuf();
    if (!oss.str().empty()) return oss.str();
  }
#endif
  return kEmbeddedMetalSource;
}

struct UInt3 {
  uint32_t x, y, z;
};

struct CacheKey {
  const void* ptr;
  size_t bytes;
  bool operator==(const CacheKey& o) const noexcept { return ptr == o.ptr && bytes == o.bytes; }
};

struct CacheKeyHash {
  size_t operator()(const CacheKey& k) const noexcept {
    return std::hash<const void*>{}(k.ptr) ^ (std::hash<size_t>{}(k.bytes) << 1);
  }
};

}  // namespace

class MetalBackend final : public IBackend {
public:
  MetalBackend() {
    @autoreleasepool {
      device_ = MTLCreateSystemDefaultDevice();
      if (!device_) {
        unavailable_reason_ = "MTLCreateSystemDefaultDevice() returned null (no Metal GPU available)";
        return;
      }
      queue_ = [device_ newCommandQueue];
      if (!queue_) {
        unavailable_reason_ = "Failed to create Metal command queue";
        device_ = nil;
        return;
      }

      std::string src = load_metal_source();
      NSString* nsSrc = [NSString stringWithUTF8String:src.c_str()];
      NSError* err = nil;
      MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
      library_ = [device_ newLibraryWithSource:nsSrc options:opts error:&err];
      if (!library_) {
        unavailable_reason_ = err ? [[err localizedDescription] UTF8String]
                                  : "Failed to compile Metal shader library";
        queue_ = nil;
        device_ = nil;
        return;
      }

      auto make_pso = [&](const char* fn_name) -> id<MTLComputePipelineState> {
        id<MTLFunction> fn = [library_ newFunctionWithName:[NSString stringWithUTF8String:fn_name]];
        if (!fn) return nil;
        NSError* pso_err = nil;
        return [device_ newComputePipelineStateWithFunction:fn error:&pso_err];
      };

      pso_matmul_f32_ = make_pso("gecko_matmul_f32");
      pso_matmul_f16_ = make_pso("gecko_matmul_f16");
      pso_matvec_q8_ = make_pso("gecko_matvec_q8_0");
      pso_matvec_q4k_ = make_pso("gecko_matvec_q4_k");
      pso_matvec_q6k_ = make_pso("gecko_matvec_q6_k");
      pso_rmsnorm_ = make_pso("gecko_rms_norm_f32");
      pso_swiglu_ = make_pso("gecko_swiglu_f32");

      if (!pso_matmul_f32_ || !pso_matmul_f16_ || !pso_matvec_q8_ ||
          !pso_matvec_q4k_ || !pso_matvec_q6k_ || !pso_rmsnorm_ || !pso_swiglu_) {
        unavailable_reason_ = "Failed to build one or more Metal compute pipeline states";
        return;
      }
      available_ = true;
    }
  }

  ~MetalBackend() override {
    reset_caches();
    pso_matmul_f32_ = nil;
    pso_matmul_f16_ = nil;
    pso_matvec_q8_ = nil;
    pso_matvec_q4k_ = nil;
    pso_matvec_q6k_ = nil;
    pso_rmsnorm_ = nil;
    pso_swiglu_ = nil;
    library_ = nil;
    queue_ = nil;
    device_ = nil;
  }

  [[nodiscard]] DeviceType type() const noexcept override { return DeviceType::Metal; }
  [[nodiscard]] std::string name() const override { return "metal"; }
  [[nodiscard]] bool is_available() const noexcept override { return available_; }

  void reset_caches() override {
    {
      std::lock_guard<std::mutex> lock(cache_mtx_);
      weight_cache_.clear();
      cached_weight_bytes_ = 0;
    }
    std::lock_guard<std::mutex> slock(scratch_mtx_);
    scratch_a_ = nil;
    scratch_a_cap_ = 0;
    scratch_c_ = nil;
    scratch_c_cap_ = 0;
    zero_bias_buf_ = nil;
  }

  [[nodiscard]] BackendStats stats() const override {
    std::lock_guard<std::mutex> lock(cache_mtx_);
    BackendStats s = stats_;
    s.cached_weight_bytes = cached_weight_bytes_;
    return s;
  }

  [[nodiscard]] HardwareDeviceInfo device_info() const override {
    HardwareDeviceInfo d;
    d.device_type = DeviceType::Metal;
    d.id = available_ ? "metal:0" : "metal:unavailable";
    if (!available_) {
      d.name = "Apple Metal GPU";
      d.available = false;
      d.unavailable_reason = unavailable_reason_;
      return d;
    }
    @autoreleasepool {
      d.name = [[device_ name] UTF8String];
      d.available = true;
      d.unified_memory = [device_ hasUnifiedMemory];
      d.memory_bytes = static_cast<uint64_t>([device_ recommendedMaxWorkingSetSize]);
      d.capabilities = d.unified_memory
          ? "Metal Compute (F32, F16, Q8_0, Q4_K, Q6_K), Unified Memory"
          : "Metal Compute (F32, F16, Q8_0, Q4_K, Q6_K), VRAM Weight Cache";
    }
    return d;
  }

  Expected<Tensor> matmul(const Tensor& x_f32, const Tensor& weight,
                          const Tensor* bias_f32) override {
    if (!available_) return Status::Error(ErrorCode::BackendUnavailable, unavailable_reason_);
    if (!x_f32.valid() || !weight.valid() || x_f32.dtype() != DType::F32 || weight.ndim() != 2) {
      return Status::Error(ErrorCode::InvalidArgument, "Invalid tensors for Metal matmul");
    }

    id<MTLComputePipelineState> pso = nil;
    switch (weight.dtype()) {
      case DType::F32: pso = pso_matmul_f32_; break;
      case DType::F16: pso = pso_matmul_f16_; break;
      case DType::Q8_0: pso = pso_matvec_q8_; break;
      case DType::Q4_K: pso = pso_matvec_q4k_; break;
      case DType::Q6_K: pso = pso_matvec_q6k_; break;
      default:
        return Status::Error(ErrorCode::UnsupportedFormat,
                             std::string("Metal compute unsupported for dtype ") + dtype_info(weight.dtype()).name);
    }

    const bool is_1d = (x_f32.ndim() == 1);
    const uint32_t M = is_1d ? 1u : static_cast<uint32_t>(x_f32.dim(0));
    const uint32_t K = static_cast<uint32_t>(is_1d ? x_f32.dim(0) : x_f32.dim(1));
    const uint32_t N = static_cast<uint32_t>(weight.dim(0));
    if (static_cast<uint32_t>(weight.dim(1)) != K) {
      return Status::Error(ErrorCode::ShapeMismatch, "Metal matmul K dimension mismatch");
    }

    Tensor xc = x_f32.is_contiguous() ? x_f32 : x_f32.contiguous().value();
    auto out_res = Tensor::zeros(is_1d ? std::vector<int64_t>{N} : std::vector<int64_t>{M, N}, DType::F32);
    if (!out_res) return out_res;
    Tensor out = std::move(out_res).value();

    const double t0 = now_ms();
    @autoreleasepool {
      std::lock_guard<std::mutex> slock(scratch_mtx_);
      id<MTLBuffer> bufA = ensure_scratch_a(xc.nbytes());
      id<MTLBuffer> bufC = ensure_scratch_c(out.nbytes());
      if (!bufA || !bufC) {
        return Status::Error(ErrorCode::OutOfMemory, "Failed to allocate Metal scratch buffers");
      }
      std::memcpy([bufA contents], xc.raw_data(), xc.nbytes());

      id<MTLBuffer> bufB = get_or_cache_weight(weight.raw_data(), weight.nbytes());
      if (!bufB) {
        return Status::Error(ErrorCode::OutOfMemory, "Failed to allocate Metal buffer for weights");
      }

      uint32_t has_bias = (bias_f32 && bias_f32->valid() && bias_f32->dtype() == DType::F32) ? 1u : 0u;
      id<MTLBuffer> bufBias = has_bias
          ? get_or_cache_weight(bias_f32->raw_data(), bias_f32->nbytes())
          : ensure_zero_bias();

      UInt3 dims{M, N, K};
      id<MTLCommandBuffer> cmd = [queue_ commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

      [enc setComputePipelineState:pso];
      [enc setBuffer:bufA offset:0 atIndex:0];
      [enc setBuffer:bufB offset:0 atIndex:1];
      [enc setBuffer:bufC offset:0 atIndex:2];
      [enc setBytes:&dims length:sizeof(dims) atIndex:3];
      [enc setBuffer:bufBias offset:0 atIndex:4];
      [enc setBytes:&has_bias length:sizeof(has_bias) atIndex:5];

      MTLSize tg_grid = MTLSizeMake(N, M, 1);
      MTLSize tg_size = MTLSizeMake(64, 1, 1);
      [enc dispatchThreadgroups:tg_grid threadsPerThreadgroup:tg_size];
      [enc endEncoding];
      [cmd commit];
      [cmd waitUntilCompleted];

      if (cmd.status != MTLCommandBufferStatusCompleted) {
        return Status::Error(ErrorCode::InternalError, "Metal command buffer failed during matmul");
      }
      std::memcpy(out.raw_data(), [bufC contents], out.nbytes());

      {
        std::lock_guard<std::mutex> lock(cache_mtx_);
        stats_.kernel_dispatches += 1;
        stats_.host_to_device_bytes += xc.nbytes();
        stats_.total_compute_ms += (now_ms() - t0);
      }
    }
    return out;
  }

  Expected<Tensor> rms_norm(const Tensor& x_f32, const Tensor& weight_f32, float eps) override {
    if (!available_) return Status::Error(ErrorCode::BackendUnavailable, unavailable_reason_);
    if (!x_f32.valid() || !weight_f32.valid() || x_f32.dtype() != DType::F32 ||
        weight_f32.dtype() != DType::F32) {
      return Status::Error(ErrorCode::TypeMismatch, "Metal rms_norm requires F32 tensors");
    }
    Tensor xc = x_f32.is_contiguous() ? x_f32 : x_f32.contiguous().value();
    const uint32_t hidden = static_cast<uint32_t>(xc.shape().back());
    const uint32_t rows = static_cast<uint32_t>(xc.numel() / hidden);
    auto out_res = Tensor::zeros(xc.shape(), DType::F32);
    if (!out_res) return out_res;
    Tensor out = std::move(out_res).value();

    const double t0 = now_ms();
    @autoreleasepool {
      MTLResourceOptions opts = MTLResourceStorageModeShared;
      id<MTLBuffer> bufX = [device_ newBufferWithBytes:xc.raw_data() length:xc.nbytes() options:opts];
      id<MTLBuffer> bufW = get_or_cache_weight(weight_f32.raw_data(), weight_f32.nbytes());
      id<MTLBuffer> bufO = [device_ newBufferWithLength:out.nbytes() options:opts];

      id<MTLCommandBuffer> cmd = [queue_ commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
      [enc setComputePipelineState:pso_rmsnorm_];
      [enc setBuffer:bufX offset:0 atIndex:0];
      [enc setBuffer:bufW offset:0 atIndex:1];
      [enc setBuffer:bufO offset:0 atIndex:2];
      [enc setBytes:&hidden length:sizeof(hidden) atIndex:3];
      [enc setBytes:&eps length:sizeof(eps) atIndex:4];

      NSUInteger tg_w = std::min<NSUInteger>(pso_rmsnorm_.maxTotalThreadsPerThreadgroup, rows);
      [enc dispatchThreads:MTLSizeMake(rows, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(std::max<NSUInteger>(1, tg_w), 1, 1)];
      [enc endEncoding];
      [cmd commit];
      [cmd waitUntilCompleted];
      std::memcpy(out.raw_data(), [bufO contents], out.nbytes());

      std::lock_guard<std::mutex> lock(cache_mtx_);
      stats_.kernel_dispatches += 1;
      stats_.host_to_device_bytes += xc.nbytes();
      stats_.total_compute_ms += (now_ms() - t0);
    }
    return out;
  }

  Expected<Tensor> swiglu(const Tensor& gate_f32, const Tensor& up_f32) override {
    if (!available_) return Status::Error(ErrorCode::BackendUnavailable, unavailable_reason_);
    if (!gate_f32.valid() || !up_f32.valid() || gate_f32.shape() != up_f32.shape() ||
        gate_f32.dtype() != DType::F32 || up_f32.dtype() != DType::F32) {
      return Status::Error(ErrorCode::InvalidArgument, "Invalid tensors for Metal swiglu");
    }
    Tensor gc = gate_f32.is_contiguous() ? gate_f32 : gate_f32.contiguous().value();
    Tensor uc = up_f32.is_contiguous() ? up_f32 : up_f32.contiguous().value();
    const uint32_t count = static_cast<uint32_t>(gc.numel());
    auto out_res = Tensor::zeros(gc.shape(), DType::F32);
    if (!out_res) return out_res;
    Tensor out = std::move(out_res).value();

    const double t0 = now_ms();
    @autoreleasepool {
      MTLResourceOptions opts = MTLResourceStorageModeShared;
      id<MTLBuffer> bufG = [device_ newBufferWithBytes:gc.raw_data() length:gc.nbytes() options:opts];
      id<MTLBuffer> bufU = [device_ newBufferWithBytes:uc.raw_data() length:uc.nbytes() options:opts];
      id<MTLBuffer> bufO = [device_ newBufferWithLength:out.nbytes() options:opts];

      id<MTLCommandBuffer> cmd = [queue_ commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
      [enc setComputePipelineState:pso_swiglu_];
      [enc setBuffer:bufG offset:0 atIndex:0];
      [enc setBuffer:bufU offset:0 atIndex:1];
      [enc setBuffer:bufO offset:0 atIndex:2];
      [enc setBytes:&count length:sizeof(count) atIndex:3];

      NSUInteger tg_w = std::min<NSUInteger>(pso_swiglu_.maxTotalThreadsPerThreadgroup, count);
      [enc dispatchThreads:MTLSizeMake(count, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(std::max<NSUInteger>(1, tg_w), 1, 1)];
      [enc endEncoding];
      [cmd commit];
      [cmd waitUntilCompleted];
      std::memcpy(out.raw_data(), [bufO contents], out.nbytes());

      std::lock_guard<std::mutex> lock(cache_mtx_);
      stats_.kernel_dispatches += 1;
      stats_.host_to_device_bytes += gc.nbytes() + uc.nbytes();
      stats_.total_compute_ms += (now_ms() - t0);
    }
    return out;
  }

private:
  id<MTLBuffer> ensure_scratch_a(size_t bytes) {
    if (!scratch_a_ || scratch_a_cap_ < bytes) {
      size_t cap = std::max<size_t>(bytes, 256u * 1024u);
      scratch_a_ = [device_ newBufferWithLength:cap options:MTLResourceStorageModeShared];
      scratch_a_cap_ = scratch_a_ ? cap : 0;
    }
    return scratch_a_;
  }

  id<MTLBuffer> ensure_scratch_c(size_t bytes) {
    if (!scratch_c_ || scratch_c_cap_ < bytes) {
      size_t cap = std::max<size_t>(bytes, 1024u * 1024u);
      scratch_c_ = [device_ newBufferWithLength:cap options:MTLResourceStorageModeShared];
      scratch_c_cap_ = scratch_c_ ? cap : 0;
    }
    return scratch_c_;
  }

  id<MTLBuffer> ensure_zero_bias() {
    if (!zero_bias_buf_) {
      float z = 0.0f;
      zero_bias_buf_ = [device_ newBufferWithBytes:&z length:sizeof(float) options:MTLResourceStorageModeShared];
    }
    return zero_bias_buf_;
  }

  id<MTLBuffer> get_or_cache_weight(const void* raw_ptr, size_t nbytes) {
    CacheKey key{raw_ptr, nbytes};
    {
      std::lock_guard<std::mutex> lock(cache_mtx_);
      auto it = weight_cache_.find(key);
      if (it != weight_cache_.end()) return it->second;
    }

    // Use StorageModeManaged on discrete GPU so weights reside in VRAM with 0 PCIe copies after first upload.
    MTLResourceOptions opts = [device_ hasUnifiedMemory]
        ? MTLResourceStorageModeShared
        : MTLResourceStorageModeManaged;
    id<MTLBuffer> buf = [device_ newBufferWithBytes:raw_ptr length:nbytes options:opts];
    if (!buf) return nil;
    if (opts == MTLResourceStorageModeManaged) {
      [buf didModifyRange:NSMakeRange(0, nbytes)];
    }

    std::lock_guard<std::mutex> lock(cache_mtx_);
    // Cap weight cache at ~3.5 GB so AMD Radeon Pro 5300M (4 GB VRAM) gracefully falls back to CPU for extra tensors
    if (![device_ hasUnifiedMemory] && cached_weight_bytes_ + nbytes > 3500ull * 1024ull * 1024ull) {
      return buf;  // Return temporary buffer without overflowing VRAM cache
    }
    weight_cache_[key] = buf;
    cached_weight_bytes_ += nbytes;
    stats_.host_to_device_bytes += nbytes;
    return buf;
  }

  id<MTLDevice> device_ = nil;
  id<MTLCommandQueue> queue_ = nil;
  id<MTLLibrary> library_ = nil;
  id<MTLComputePipelineState> pso_matmul_f32_ = nil;
  id<MTLComputePipelineState> pso_matmul_f16_ = nil;
  id<MTLComputePipelineState> pso_matvec_q8_ = nil;
  id<MTLComputePipelineState> pso_matvec_q4k_ = nil;
  id<MTLComputePipelineState> pso_matvec_q6k_ = nil;
  id<MTLComputePipelineState> pso_rmsnorm_ = nil;
  id<MTLComputePipelineState> pso_swiglu_ = nil;
  bool available_ = false;
  std::string unavailable_reason_;

  mutable std::mutex cache_mtx_;
  std::unordered_map<CacheKey, id<MTLBuffer>, CacheKeyHash> weight_cache_;
  uint64_t cached_weight_bytes_ = 0;
  BackendStats stats_;

  mutable std::mutex scratch_mtx_;
  id<MTLBuffer> scratch_a_ = nil;
  size_t scratch_a_cap_ = 0;
  id<MTLBuffer> scratch_c_ = nil;
  size_t scratch_c_cap_ = 0;
  id<MTLBuffer> zero_bias_buf_ = nil;
};

std::shared_ptr<IBackend> make_metal_backend() {
  return std::make_shared<MetalBackend>();
}

}  // namespace gecko
