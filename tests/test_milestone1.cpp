#include "gecko/core.hpp"
#include "gecko/memory.hpp"
#include "gecko/tensor.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>

namespace {
bool approx_eq(float a, float b, float tol = 1e-4f) {
  return std::fabs(a - b) <= tol;
}
}  // namespace

int main() {
  using namespace gecko;

  // 1. CPU detection & FP16/BF16 round-trip
  auto cpu = detect_cpu_features();
  assert(!cpu.arch.empty());
  assert(cpu.logical_cores >= 1);
  std::cout << "[M1] CPU: " << cpu.brand << " arch=" << cpu.arch
            << " avx2=" << cpu.avx2 << " neon=" << cpu.neon << "\n";

  for (float v : {0.0f, -0.0f, 1.0f, -3.25f, 65504.0f, 0.0009765625f}) {
    float f16_rt = fp16_to_fp32_scalar(fp32_to_fp16_scalar(v));
    assert(approx_eq(f16_rt, v, 1e-2f));
    float bf16_rt = bf16_to_fp32_scalar(fp32_to_bf16_scalar(v));
    assert(approx_eq(bf16_rt, v, std::fabs(v) * 0.01f + 1e-5f));
  }

  // 2. MemoryPool buffer reuse & MappedFile bounds checks
  {
    MemoryPool pool(1024 * 1024);
    {
      auto b1 = pool.acquire(2048);
      assert(b1.ok());
      assert(pool.allocations_count() == 1);
      assert(pool.pool_hits_count() == 0);
    }
    assert(pool.cached_bytes() == 4096);
    {
      auto b2 = pool.acquire(3000);
      assert(b2.ok());
      assert(pool.allocations_count() == 1);
      assert(pool.pool_hits_count() == 1);
    }
  }

  {
    const std::string tmp_path = (std::filesystem::temp_directory_path() / "gecko_m1_mmap_test.bin").string();
    {
      std::ofstream ofs(tmp_path, std::ios::binary);
      ofs << "GECKO_TEST_PAYLOAD";
    }
    auto mf = MappedFile::open(tmp_path);
    assert(mf.ok());
    assert(mf.value()->size_bytes() == 18);
    assert(mf.value()->in_bounds(0, 18));
    assert(!mf.value()->in_bounds(10, 9));
    std::remove(tmp_path.c_str());
  }

  // 3. Tensor views, transpose, reshape, broadcasting, and reference math ops
  auto a = Tensor::from_f32({2, 3}, {1, 2, 3, 4, 5, 6}).value();
  auto b = Tensor::from_f32({1, 3}, {10, 20, 30}).value();
  auto added = ops::add(a, b).value().to_f32_vector().value();
  assert((added == std::vector<float>{11, 22, 33, 14, 25, 36}));

  auto at = a.transpose(0, 1).value();
  assert(!at.is_contiguous());
  assert(at.dim(0) == 3 && at.dim(1) == 2);
  auto at_vec = at.to_f32_vector().value();
  assert((at_vec == std::vector<float>{1, 4, 2, 5, 3, 6}));

  auto mm_ref = ops::matmul(a, a, /*transpose_b=*/true, /*use_accelerate=*/false).value().to_f32_vector().value();
  auto mm_acc = ops::matmul(a, a, /*transpose_b=*/true, /*use_accelerate=*/true).value().to_f32_vector().value();
  // [1,2,3] . [1,2,3]=14, [1,2,3].[4,5,6]=32, [4,5,6].[4,5,6]=77
  assert(approx_eq(mm_ref[0], 14.0f) && approx_eq(mm_ref[1], 32.0f) &&
         approx_eq(mm_ref[2], 32.0f) && approx_eq(mm_ref[3], 77.0f));
  for (size_t i = 0; i < mm_ref.size(); ++i) assert(approx_eq(mm_ref[i], mm_acc[i]));

  // Softmax
  auto sm = ops::softmax(Tensor::from_f32({1, 3}, {1.0f, 2.0f, 3.0f}).value()).value().to_f32_vector().value();
  float sm_sum = sm[0] + sm[1] + sm[2];
  assert(approx_eq(sm_sum, 1.0f, 1e-5f));
  assert(sm[2] > sm[1] && sm[1] > sm[0]);

  // RMSNorm
  auto rn = ops::rms_norm(Tensor::from_f32({1, 2}, {3.0f, 4.0f}).value(),
                          Tensor::from_f32({2}, {1.0f, 2.0f}).value(), 0.0f)
                .value()
                .to_f32_vector()
                .value();
  // rms = sqrt((9+16)/2) = sqrt(12.5)
  float rms = std::sqrt(12.5f);
  assert(approx_eq(rn[0], 3.0f / rms));
  assert(approx_eq(rn[1], (4.0f / rms) * 2.0f));

  // SwiGLU & GELU
  auto sg = ops::swiglu(Tensor::from_f32({2}, {0.0f, 2.0f}).value(),
                        Tensor::from_f32({2}, {1.0f, 3.0f}).value())
                .value()
                .to_f32_vector()
                .value();
  assert(approx_eq(sg[0], 0.0f));
  assert(approx_eq(sg[1], (2.0f / (1.0f + std::exp(-2.0f))) * 3.0f));

  // RoPE preservation of vector norm
  auto rope_in = Tensor::from_f32({2, 1, 4}, {1.0f, 2.0f, 3.0f, 4.0f, 0.5f, -1.0f, 2.0f, 1.5f}).value();
  auto rope_out = ops::apply_rope(rope_in, {0, 5}, 4, 10000.0f, ops::RopeStyle::NeoX).value().to_f32_vector().value();
  // Position 0 must be identity
  assert(approx_eq(rope_out[0], 1.0f) && approx_eq(rope_out[1], 2.0f) &&
         approx_eq(rope_out[2], 3.0f) && approx_eq(rope_out[3], 4.0f));
  // Position 5 must preserve L2 norm
  float n_in = 0.25f + 1.0f + 4.0f + 2.25f;
  float n_out = rope_out[4] * rope_out[4] + rope_out[5] * rope_out[5] +
                rope_out[6] * rope_out[6] + rope_out[7] * rope_out[7];
  assert(approx_eq(n_in, n_out, 1e-5f));

  // Causal mask
  auto scores = Tensor::from_f32({1, 3, 3}, {1, 2, 3, 4, 5, 6, 7, 8, 9}).value();
  assert(ops::apply_causal_mask(scores, 0).ok());
  auto masked_sm = ops::softmax(scores).value().to_f32_vector().value();
  assert(approx_eq(masked_sm[0], 1.0f));
  assert(approx_eq(masked_sm[1], 0.0f));
  assert(approx_eq(masked_sm[2], 0.0f));

  std::cout << "[M1] All Milestone 1 tests PASSED!\n";
  return 0;
}
