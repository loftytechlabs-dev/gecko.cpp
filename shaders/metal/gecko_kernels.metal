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
    float partial,
    uint lid,
    uint m,
    uint n,
    uint N,
    device float* C,
    device const float* bias,
    uint has_bias,
    threadgroup float* smem) {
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
    constant uint3& dims [[buffer(3)]],  // x=M, y=N, z=K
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
  for (uint k = lid; k < dims.z; k += 64u) {
    acc = fma(row_a[k], row_b[k], acc);
  }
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
  for (uint k = lid; k < dims.z; k += 64u) {
    acc = fma(row_a[k], float(as_type<half>(row_b[k])), acc);
  }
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
    for (uint j = 0; j < 32u; ++j) {
      sub = fma(float(qs[j]), row_a[k_base + j], sub);
    }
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

  // 8 independent 32-element sub-blocks per Q4_K block -> high lane occupancy across K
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
    float d_sub = d * float(sc_u);
    float m_sub = dmin * float(m_u);

    device const uchar* qs = blk + 16u + (is >> 1) * 32u;
    uint shift = (is & 1u) * 4u;
    device const float* x_base = row_a + b * 256u + is * 32u;

    float sq = 0.0f;
    float sx = 0.0f;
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

  // 4 tasks per Q6_K block: 2 halves x 2 16-element scale groups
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
    float sc0 = float(sc[is + 0u]);
    float sc2 = float(sc[is + 2u]);
    float sc4 = float(sc[is + 4u]);
    float sc6 = float(sc[is + 6u]);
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
  for (uint i = 0; i < hidden; ++i) {
    float v = rx[i];
    sq = fma(v, v, sq);
  }
  float inv = rsqrt(sq / float(hidden) + eps);
  for (uint i = 0; i < hidden; ++i) {
    ro[i] = rx[i] * inv * W[i];
  }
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
