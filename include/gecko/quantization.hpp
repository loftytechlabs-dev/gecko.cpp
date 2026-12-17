#pragma once

#include "gecko/core.hpp"
#include "gecko/tensor.hpp"

#include <cstdint>
#include <vector>

namespace gecko::quant {

// Exact block dequantization into dst[0..k). k must be a multiple of the block size.
Status dequantize_row(DType dt, const void* src, float* dst, int64_t k);
Expected<Tensor> dequantize_tensor(const Tensor& src);

// Reference quantizers (useful for KV compression & round-trip validation tests).
Status quantize_row_q8_0(const float* src, void* dst, int64_t k);
Status quantize_row_q4_0(const float* src, void* dst, int64_t k);
Status quantize_row_q4_k(const float* src, void* dst, int64_t k);

// Decodes a single embedding row [dim] from any supported dtype (including Q4_K, Q6_K, Q8_0, etc.).
Status lookup_embedding_row(const Tensor& table, int32_t token_id, float* dst_f32);

// Quantized dot product on a single weight row and an F32 activation vector.
// Uses AVX2/FMA/F16C or ARM NEON when available and enabled; scalar path available for parity tests.
float dot_quantized_row(DType dt, const void* w_row, const float* x_f32, int64_t k,
                        bool use_simd = true);

// Computes Y[M, N] = X[M, K] @ W[N, K]^T directly on quantized/mixed-precision W without
// materializing full FP32 weights in memory.
Expected<Tensor> quantized_matmul(const Tensor& x_f32, const Tensor& weight,
                                  const Tensor* bias_f32 = nullptr,
                                  int num_threads = 0, bool use_simd = true);

}  // namespace gecko::quant
