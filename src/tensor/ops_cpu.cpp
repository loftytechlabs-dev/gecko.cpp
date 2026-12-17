#include "gecko/tensor.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#if defined(__APPLE__) && defined(GECKO_HAS_ACCELERATE) && GECKO_HAS_ACCELERATE
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#endif

namespace gecko::ops {

namespace {

bool broadcast_shapes(const std::vector<int64_t>& a, const std::vector<int64_t>& b,
                      std::vector<int64_t>& out_shape,
                      std::vector<int64_t>& a_bstrides,
                      std::vector<int64_t>& b_bstrides,
                      const std::vector<int64_t>& a_strides,
                      const std::vector<int64_t>& b_strides) {
  const size_t nd = std::max(a.size(), b.size());
  out_shape.resize(nd);
  a_bstrides.assign(nd, 0);
  b_bstrides.assign(nd, 0);
  for (size_t i = 0; i < nd; ++i) {
    size_t out_idx = nd - 1 - i;
    int64_t da = (i < a.size()) ? a[a.size() - 1 - i] : 1;
    int64_t db = (i < b.size()) ? b[b.size() - 1 - i] : 1;
    if (da != db && da != 1 && db != 1) return false;
    out_shape[out_idx] = std::max(da, db);
    if (da > 1 && i < a.size()) a_bstrides[out_idx] = a_strides[a.size() - 1 - i];
    if (db > 1 && i < b.size()) b_bstrides[out_idx] = b_strides[b.size() - 1 - i];
  }
  return true;
}

template <typename Fn>
Expected<Tensor> binary_op_f32(const Tensor& a, const Tensor& b, Fn&& fn) {
  if (!a.valid() || !b.valid()) {
    return Status::Error(ErrorCode::InvalidArgument, "Invalid tensor input");
  }
  if (a.dtype() != DType::F32 || b.dtype() != DType::F32) {
    return Status::Error(ErrorCode::TypeMismatch, "CPU binary ops currently require F32 tensors");
  }
  std::vector<int64_t> out_shape, sa, sb;
  if (!broadcast_shapes(a.shape(), b.shape(), out_shape, sa, sb, a.strides(), b.strides())) {
    return Status::Error(ErrorCode::ShapeMismatch, "Shapes are not broadcast-compatible");
  }
  auto out_res = Tensor::zeros(out_shape, DType::F32);
  if (!out_res) return out_res;
  Tensor out = std::move(out_res).value();

  const float* pa = a.data_as<float>();
  const float* pb = b.data_as<float>();
  float* po = out.data_as<float>();
  const int64_t total = out.numel();

  // Fast path: identical contiguous shapes
  if (a.shape() == b.shape() && a.is_contiguous() && b.is_contiguous()) {
    for (int64_t i = 0; i < total; ++i) {
      po[i] = fn(pa[i], pb[i]);
    }
    return out;
  }

  const size_t rank = out_shape.size();
  std::vector<int64_t> idx(rank, 0);
  for (int64_t linear = 0; linear < total; ++linear) {
    int64_t oa = 0, ob = 0;
    for (size_t d = 0; d < rank; ++d) {
      oa += idx[d] * sa[d];
      ob += idx[d] * sb[d];
    }
    po[linear] = fn(pa[oa], pb[ob]);
    for (size_t d = rank; d > 0; --d) {
      idx[d - 1]++;
      if (idx[d - 1] < out_shape[d - 1]) break;
      idx[d - 1] = 0;
    }
  }
  return out;
}

}  // namespace

Expected<Tensor> add(const Tensor& a, const Tensor& b) {
  return binary_op_f32(a, b, [](float x, float y) { return x + y; });
}

Expected<Tensor> mul(const Tensor& a, const Tensor& b) {
  return binary_op_f32(a, b, [](float x, float y) { return x * y; });
}

Expected<Tensor> scale(const Tensor& a, float scalar) {
  if (!a.valid() || a.dtype() != DType::F32) {
    return Status::Error(ErrorCode::TypeMismatch, "scale requires valid F32 tensor");
  }
  Tensor ac = a.is_contiguous() ? a : ([&]() {
    auto r = a.contiguous();
    return r ? r.value() : Tensor{};
  })();
  auto out_res = Tensor::zeros(ac.shape(), DType::F32);
  if (!out_res) return out_res;
  Tensor out = std::move(out_res).value();
  const float* src = ac.data_as<float>();
  float* dst = out.data_as<float>();
  const int64_t n = ac.numel();
  for (int64_t i = 0; i < n; ++i) dst[i] = src[i] * scalar;
  return out;
}

Expected<float> dot(const Tensor& a, const Tensor& b) {
  if (!a.valid() || !b.valid() || a.dtype() != DType::F32 || b.dtype() != DType::F32) {
    return Status::Error(ErrorCode::TypeMismatch, "dot requires valid F32 tensors");
  }
  if (a.ndim() != 1 || b.ndim() != 1 || a.dim(0) != b.dim(0)) {
    return Status::Error(ErrorCode::ShapeMismatch, "dot requires 1D tensors of equal length");
  }
  const float* pa = a.data_as<float>();
  const float* pb = b.data_as<float>();
  const int64_t sa = a.strides()[0];
  const int64_t sb = b.strides()[0];
  double sum = 0.0;
  for (int64_t i = 0; i < a.dim(0); ++i) {
    sum += static_cast<double>(pa[i * sa]) * static_cast<double>(pb[i * sb]);
  }
  return static_cast<float>(sum);
}

Expected<Tensor> matmul(const Tensor& a, const Tensor& b, bool transpose_b, bool use_accelerate) {
  if (!a.valid() || !b.valid() || a.dtype() != DType::F32 || b.dtype() != DType::F32) {
    return Status::Error(ErrorCode::TypeMismatch, "matmul requires valid F32 tensors");
  }
  if (a.ndim() != 2 || b.ndim() != 2) {
    return Status::Error(ErrorCode::ShapeMismatch, "matmul requires 2D tensors");
  }

  const int64_t M = a.dim(0);
  const int64_t K = a.dim(1);
  const int64_t Kb = transpose_b ? b.dim(1) : b.dim(0);
  const int64_t N = transpose_b ? b.dim(0) : b.dim(1);
  if (K != Kb) {
    return Status::Error(ErrorCode::ShapeMismatch,
                         "matmul K dimension mismatch: " + std::to_string(K) + " vs " + std::to_string(Kb));
  }

  Tensor ac = a.is_contiguous() ? a : a.contiguous().value();
  Tensor bc = b.is_contiguous() ? b : b.contiguous().value();

  auto out_res = Tensor::zeros({M, N}, DType::F32);
  if (!out_res) return out_res;
  Tensor out = std::move(out_res).value();

  const float* pa = ac.data_as<float>();
  const float* pb = bc.data_as<float>();
  float* pc = out.data_as<float>();

#if defined(__APPLE__) && defined(GECKO_HAS_ACCELERATE) && GECKO_HAS_ACCELERATE
  if (use_accelerate && M >= 4 && N >= 4 && K >= 4) {
    cblas_sgemm(CblasRowMajor, CblasNoTrans, transpose_b ? CblasTrans : CblasNoTrans,
                static_cast<int>(M), static_cast<int>(N), static_cast<int>(K), 1.0f, pa,
                static_cast<int>(K), pb, static_cast<int>(transpose_b ? K : N), 0.0f, pc,
                static_cast<int>(N));
    return out;
  }
#else
  (void)use_accelerate;
#endif

  if (transpose_b) {
    for (int64_t m = 0; m < M; ++m) {
      const float* row_a = pa + m * K;
      float* row_c = pc + m * N;
      for (int64_t n = 0; n < N; ++n) {
        const float* row_b = pb + n * K;
        double acc = 0.0;
        for (int64_t k = 0; k < K; ++k) {
          acc += static_cast<double>(row_a[k]) * static_cast<double>(row_b[k]);
        }
        row_c[n] = static_cast<float>(acc);
      }
    }
  } else {
    for (int64_t m = 0; m < M; ++m) {
      const float* row_a = pa + m * K;
      float* row_c = pc + m * N;
      for (int64_t k = 0; k < K; ++k) {
        const float aik = row_a[k];
        const float* row_b = pb + k * N;
        for (int64_t n = 0; n < N; ++n) {
          row_c[n] += aik * row_b[n];
        }
      }
    }
  }
  return out;
}

Expected<Tensor> batched_matmul(const Tensor& a, const Tensor& b, bool transpose_b) {
  if (!a.valid() || !b.valid() || a.dtype() != DType::F32 || b.dtype() != DType::F32) {
    return Status::Error(ErrorCode::TypeMismatch, "batched_matmul requires valid F32 tensors");
  }
  if (a.ndim() == 2 && b.ndim() == 2) {
    return matmul(a, b, transpose_b);
  }
  if (a.ndim() < 3 || a.ndim() != b.ndim()) {
    return Status::Error(ErrorCode::ShapeMismatch, "batched_matmul requires matching >=3D tensors");
  }
  const size_t nd = a.ndim();
  int64_t batch = 1;
  std::vector<int64_t> out_shape;
  for (size_t i = 0; i < nd - 2; ++i) {
    if (a.dim(i) != b.dim(i)) {
      return Status::Error(ErrorCode::ShapeMismatch, "Batch dimension mismatch");
    }
    batch *= a.dim(i);
    out_shape.push_back(a.dim(i));
  }
  const int64_t M = a.dim(nd - 2);
  const int64_t K = a.dim(nd - 1);
  const int64_t Kb = transpose_b ? b.dim(nd - 1) : b.dim(nd - 2);
  const int64_t N = transpose_b ? b.dim(nd - 2) : b.dim(nd - 1);
  if (K != Kb) {
    return Status::Error(ErrorCode::ShapeMismatch, "batched_matmul K mismatch");
  }
  out_shape.push_back(M);
  out_shape.push_back(N);

  Tensor ac = a.is_contiguous() ? a : a.contiguous().value();
  Tensor bc = b.is_contiguous() ? b : b.contiguous().value();
  auto out_res = Tensor::zeros(out_shape, DType::F32);
  if (!out_res) return out_res;
  Tensor out = std::move(out_res).value();

  const int64_t a_stride = M * K;
  const int64_t b_stride = Kb * N;
  const int64_t c_stride = M * N;

  const float* pa = ac.data_as<float>();
  const float* pb = bc.data_as<float>();
  float* pc = out.data_as<float>();

  for (int64_t bi = 0; bi < batch; ++bi) {
    const float* ba = pa + bi * a_stride;
    const float* bb = pb + bi * b_stride;
    float* bcout = pc + bi * c_stride;
    for (int64_t m = 0; m < M; ++m) {
      for (int64_t n = 0; n < N; ++n) {
        double acc = 0.0;
        if (transpose_b) {
          for (int64_t k = 0; k < K; ++k) {
            acc += static_cast<double>(ba[m * K + k]) * static_cast<double>(bb[n * K + k]);
          }
        } else {
          for (int64_t k = 0; k < K; ++k) {
            acc += static_cast<double>(ba[m * K + k]) * static_cast<double>(bb[k * N + n]);
          }
        }
        bcout[m * N + n] = static_cast<float>(acc);
      }
    }
  }
  return out;
}

Expected<Tensor> matvec(const Tensor& mat, const Tensor& vec) {
  if (!mat.valid() || !vec.valid() || mat.dtype() != DType::F32 || vec.dtype() != DType::F32) {
    return Status::Error(ErrorCode::TypeMismatch, "matvec requires valid F32 tensors");
  }
  if (mat.ndim() != 2 || vec.ndim() != 1 || mat.dim(1) != vec.dim(0)) {
    return Status::Error(ErrorCode::ShapeMismatch, "matvec requires mat:[M,K] and vec:[K]");
  }
  Tensor mc = mat.is_contiguous() ? mat : mat.contiguous().value();
  Tensor vc = vec.is_contiguous() ? vec : vec.contiguous().value();
  const int64_t M = mc.dim(0);
  const int64_t K = mc.dim(1);
  auto out_res = Tensor::zeros({M}, DType::F32);
  if (!out_res) return out_res;
  Tensor out = std::move(out_res).value();
  const float* pm = mc.data_as<float>();
  const float* pv = vc.data_as<float>();
  float* po = out.data_as<float>();
  for (int64_t m = 0; m < M; ++m) {
    const float* row = pm + m * K;
    double acc = 0.0;
    for (int64_t k = 0; k < K; ++k) {
      acc += static_cast<double>(row[k]) * static_cast<double>(pv[k]);
    }
    po[m] = static_cast<float>(acc);
  }
  return out;
}

Expected<Tensor> softmax(const Tensor& x) {
  if (!x.valid() || x.dtype() != DType::F32) {
    return Status::Error(ErrorCode::TypeMismatch, "softmax requires F32 tensor");
  }
  Tensor xc = x.is_contiguous() ? x : x.contiguous().value();
  auto out_res = Tensor::zeros(xc.shape(), DType::F32);
  if (!out_res) return out_res;
  Tensor out = std::move(out_res).value();

  const int64_t last = xc.shape().back();
  const int64_t rows = xc.numel() / last;
  const float* px = xc.data_as<float>();
  float* po = out.data_as<float>();

  for (int64_t r = 0; r < rows; ++r) {
    const float* row_in = px + r * last;
    float* row_out = po + r * last;
    float mx = -std::numeric_limits<float>::infinity();
    for (int64_t i = 0; i < last; ++i) {
      if (row_in[i] > mx) mx = row_in[i];
    }
    double sum = 0.0;
    for (int64_t i = 0; i < last; ++i) {
      float v = std::exp(row_in[i] - mx);
      row_out[i] = v;
      sum += static_cast<double>(v);
    }
    const double inv = sum > 0.0 ? (1.0 / sum) : 0.0;
    for (int64_t i = 0; i < last; ++i) {
      row_out[i] = static_cast<float>(static_cast<double>(row_out[i]) * inv);
    }
  }
  return out;
}

Expected<Tensor> rms_norm(const Tensor& x, const Tensor& weight, float eps) {
  if (!x.valid() || !weight.valid() || x.dtype() != DType::F32 || weight.dtype() != DType::F32) {
    return Status::Error(ErrorCode::TypeMismatch, "rms_norm requires F32 tensors");
  }
  const int64_t hidden = x.shape().back();
  if (weight.ndim() != 1 || weight.dim(0) != hidden) {
    return Status::Error(ErrorCode::ShapeMismatch, "rms_norm weight mismatch with last axis");
  }
  Tensor xc = x.is_contiguous() ? x : x.contiguous().value();
  auto out_res = Tensor::zeros(xc.shape(), DType::F32);
  if (!out_res) return out_res;
  Tensor out = std::move(out_res).value();

  const int64_t rows = xc.numel() / hidden;
  const float* px = xc.data_as<float>();
  const float* pw = weight.data_as<float>();
  float* po = out.data_as<float>();

  for (int64_t r = 0; r < rows; ++r) {
    const float* row_in = px + r * hidden;
    float* row_out = po + r * hidden;
    double sq_sum = 0.0;
    for (int64_t i = 0; i < hidden; ++i) {
      double v = static_cast<double>(row_in[i]);
      sq_sum += v * v;
    }
    const double inv_rms = 1.0 / std::sqrt(sq_sum / static_cast<double>(hidden) + eps);
    for (int64_t i = 0; i < hidden; ++i) {
      row_out[i] = static_cast<float>(static_cast<double>(row_in[i]) * inv_rms) * pw[i];
    }
  }
  return out;
}

Expected<Tensor> layer_norm(const Tensor& x, const Tensor& weight, const Tensor* bias, float eps) {
  if (!x.valid() || !weight.valid() || x.dtype() != DType::F32 || weight.dtype() != DType::F32) {
    return Status::Error(ErrorCode::TypeMismatch, "layer_norm requires F32 tensors");
  }
  const int64_t hidden = x.shape().back();
  if (weight.ndim() != 1 || weight.dim(0) != hidden) {
    return Status::Error(ErrorCode::ShapeMismatch, "layer_norm weight mismatch");
  }
  if (bias && (bias->dtype() != DType::F32 || bias->ndim() != 1 || bias->dim(0) != hidden)) {
    return Status::Error(ErrorCode::ShapeMismatch, "layer_norm bias mismatch");
  }
  Tensor xc = x.is_contiguous() ? x : x.contiguous().value();
  auto out_res = Tensor::zeros(xc.shape(), DType::F32);
  if (!out_res) return out_res;
  Tensor out = std::move(out_res).value();

  const int64_t rows = xc.numel() / hidden;
  const float* px = xc.data_as<float>();
  const float* pw = weight.data_as<float>();
  const float* pb = bias ? bias->data_as<float>() : nullptr;
  float* po = out.data_as<float>();

  for (int64_t r = 0; r < rows; ++r) {
    const float* row_in = px + r * hidden;
    float* row_out = po + r * hidden;
    double mean = 0.0;
    for (int64_t i = 0; i < hidden; ++i) mean += row_in[i];
    mean /= static_cast<double>(hidden);

    double var = 0.0;
    for (int64_t i = 0; i < hidden; ++i) {
      double d = row_in[i] - mean;
      var += d * d;
    }
    var /= static_cast<double>(hidden);
    const double inv = 1.0 / std::sqrt(var + eps);
    for (int64_t i = 0; i < hidden; ++i) {
      float v = static_cast<float>((row_in[i] - mean) * inv) * pw[i];
      if (pb) v += pb[i];
      row_out[i] = v;
    }
  }
  return out;
}

Expected<Tensor> silu(const Tensor& x) {
  if (!x.valid() || x.dtype() != DType::F32) {
    return Status::Error(ErrorCode::TypeMismatch, "silu requires F32 tensor");
  }
  Tensor xc = x.is_contiguous() ? x : x.contiguous().value();
  auto out_res = Tensor::zeros(xc.shape(), DType::F32);
  if (!out_res) return out_res;
  Tensor out = std::move(out_res).value();
  const float* px = xc.data_as<float>();
  float* po = out.data_as<float>();
  const int64_t n = xc.numel();
  for (int64_t i = 0; i < n; ++i) {
    float v = px[i];
    po[i] = v / (1.0f + std::exp(-v));
  }
  return out;
}

Expected<Tensor> gelu(const Tensor& x) {
  if (!x.valid() || x.dtype() != DType::F32) {
    return Status::Error(ErrorCode::TypeMismatch, "gelu requires F32 tensor");
  }
  Tensor xc = x.is_contiguous() ? x : x.contiguous().value();
  auto out_res = Tensor::zeros(xc.shape(), DType::F32);
  if (!out_res) return out_res;
  Tensor out = std::move(out_res).value();
  const float* px = xc.data_as<float>();
  float* po = out.data_as<float>();
  const int64_t n = xc.numel();
  constexpr float kInvSqrt2 = 0.70710678118654752440f;
  for (int64_t i = 0; i < n; ++i) {
    float v = px[i];
    po[i] = 0.5f * v * (1.0f + std::erf(v * kInvSqrt2));
  }
  return out;
}

Expected<Tensor> swiglu(const Tensor& gate, const Tensor& up) {
  if (!gate.valid() || !up.valid() || gate.dtype() != DType::F32 || up.dtype() != DType::F32) {
    return Status::Error(ErrorCode::TypeMismatch, "swiglu requires F32 tensors");
  }
  if (gate.shape() != up.shape()) {
    return Status::Error(ErrorCode::ShapeMismatch, "swiglu gate and up shapes must match");
  }
  Tensor gc = gate.is_contiguous() ? gate : gate.contiguous().value();
  Tensor uc = up.is_contiguous() ? up : up.contiguous().value();
  auto out_res = Tensor::zeros(gc.shape(), DType::F32);
  if (!out_res) return out_res;
  Tensor out = std::move(out_res).value();
  const float* pg = gc.data_as<float>();
  const float* pu = uc.data_as<float>();
  float* po = out.data_as<float>();
  const int64_t n = gc.numel();
  for (int64_t i = 0; i < n; ++i) {
    float g = pg[i];
    po[i] = (g / (1.0f + std::exp(-g))) * pu[i];
  }
  return out;
}

Expected<Tensor> embedding_lookup(const Tensor& table, const std::vector<int32_t>& token_ids) {
  if (!table.valid() || table.ndim() != 2) {
    return Status::Error(ErrorCode::ShapeMismatch, "embedding_lookup requires 2D [vocab, dim] table");
  }
  if (table.dtype() != DType::F32 && table.dtype() != DType::F16 && table.dtype() != DType::BF16) {
    return Status::Error(ErrorCode::TypeMismatch,
                         "ops::embedding_lookup supports F32/F16/BF16 directly; use quantization helper for Q*");
  }
  if (token_ids.empty()) {
    return Status::Error(ErrorCode::InvalidArgument, "Empty token_ids");
  }
  const int64_t vocab = table.dim(0);
  const int64_t dim = table.dim(1);
  auto out_res = Tensor::zeros({static_cast<int64_t>(token_ids.size()), dim}, DType::F32);
  if (!out_res) return out_res;
  Tensor out = std::move(out_res).value();
  float* po = out.data_as<float>();

  for (size_t t = 0; t < token_ids.size(); ++t) {
    int32_t id = token_ids[t];
    if (id < 0 || id >= vocab) {
      return Status::Error(ErrorCode::OutOfRange, "Token id out of embedding vocabulary range");
    }
    float* dst = po + static_cast<int64_t>(t) * dim;
    if (table.dtype() == DType::F32) {
      const float* row = table.data_as<float>() + static_cast<int64_t>(id) * dim;
      std::memcpy(dst, row, static_cast<size_t>(dim) * sizeof(float));
    } else if (table.dtype() == DType::F16) {
      const uint16_t* row = table.data_as<uint16_t>() + static_cast<int64_t>(id) * dim;
      for (int64_t j = 0; j < dim; ++j) dst[j] = fp16_to_fp32_scalar(row[j]);
    } else {
      const uint16_t* row = table.data_as<uint16_t>() + static_cast<int64_t>(id) * dim;
      for (int64_t j = 0; j < dim; ++j) dst[j] = bf16_to_fp32_scalar(row[j]);
    }
  }
  return out;
}

Expected<Tensor> apply_rope(const Tensor& x, const std::vector<int32_t>& positions,
                            int64_t head_dim, float theta_base, RopeStyle style) {
  if (!x.valid() || x.dtype() != DType::F32) {
    return Status::Error(ErrorCode::TypeMismatch, "apply_rope requires F32 tensor");
  }
  if (x.ndim() != 3) {
    return Status::Error(ErrorCode::ShapeMismatch, "apply_rope expects [seq_len, n_heads, head_dim]");
  }
  const int64_t seq_len = x.dim(0);
  const int64_t n_heads = x.dim(1);
  if (x.dim(2) != head_dim || (head_dim % 2) != 0) {
    return Status::Error(ErrorCode::ShapeMismatch, "head_dim mismatch or odd head_dim");
  }
  if (static_cast<int64_t>(positions.size()) != seq_len) {
    return Status::Error(ErrorCode::ShapeMismatch, "positions length must equal seq_len");
  }

  Tensor xc = x.is_contiguous() ? x : x.contiguous().value();
  auto out_res = Tensor::zeros(xc.shape(), DType::F32);
  if (!out_res) return out_res;
  Tensor out = std::move(out_res).value();

  const float* px = xc.data_as<float>();
  float* po = out.data_as<float>();
  const int64_t half = head_dim / 2;

  for (int64_t s = 0; s < seq_len; ++s) {
    const float pos = static_cast<float>(positions[static_cast<size_t>(s)]);
    for (int64_t h = 0; h < n_heads; ++h) {
      const float* in_head = px + (s * n_heads + h) * head_dim;
      float* out_head = po + (s * n_heads + h) * head_dim;
      for (int64_t i = 0; i < half; ++i) {
        const float freq = 1.0f / std::pow(theta_base, static_cast<float>(2 * i) / static_cast<float>(head_dim));
        const float angle = pos * freq;
        const float c = std::cos(angle);
        const float sn = std::sin(angle);
        if (style == RopeStyle::NeoX) {
          const float x0 = in_head[i];
          const float x1 = in_head[i + half];
          out_head[i] = x0 * c - x1 * sn;
          out_head[i + half] = x0 * sn + x1 * c;
        } else {
          const float x0 = in_head[2 * i];
          const float x1 = in_head[2 * i + 1];
          out_head[2 * i] = x0 * c - x1 * sn;
          out_head[2 * i + 1] = x0 * sn + x1 * c;
        }
      }
    }
  }
  return out;
}

Expected<float> reduce_sum(const Tensor& x) {
  if (!x.valid() || x.dtype() != DType::F32) {
    return Status::Error(ErrorCode::TypeMismatch, "reduce_sum requires F32 tensor");
  }
  Tensor xc = x.is_contiguous() ? x : x.contiguous().value();
  const float* px = xc.data_as<float>();
  double acc = 0.0;
  for (int64_t i = 0; i < xc.numel(); ++i) acc += px[i];
  return static_cast<float>(acc);
}

Expected<float> reduce_max(const Tensor& x) {
  if (!x.valid() || x.dtype() != DType::F32) {
    return Status::Error(ErrorCode::TypeMismatch, "reduce_max requires F32 tensor");
  }
  Tensor xc = x.is_contiguous() ? x : x.contiguous().value();
  const float* px = xc.data_as<float>();
  float mx = -std::numeric_limits<float>::infinity();
  for (int64_t i = 0; i < xc.numel(); ++i) {
    if (px[i] > mx) mx = px[i];
  }
  return mx;
}

Expected<int64_t> argmax(const Tensor& x) {
  if (!x.valid() || x.dtype() != DType::F32) {
    return Status::Error(ErrorCode::TypeMismatch, "argmax requires F32 tensor");
  }
  Tensor xc = x.is_contiguous() ? x : x.contiguous().value();
  const float* px = xc.data_as<float>();
  int64_t best = 0;
  float mx = -std::numeric_limits<float>::infinity();
  for (int64_t i = 0; i < xc.numel(); ++i) {
    if (px[i] > mx) {
      mx = px[i];
      best = i;
    }
  }
  return best;
}

Status apply_causal_mask(Tensor& scores, int64_t start_pos) {
  if (!scores.valid() || scores.dtype() != DType::F32 || !scores.is_contiguous() || scores.ndim() < 2) {
    return Status::Error(ErrorCode::InvalidArgument, "apply_causal_mask requires contiguous >=2D F32 tensor");
  }
  const size_t nd = scores.ndim();
  const int64_t q_len = scores.dim(nd - 2);
  const int64_t kv_len = scores.dim(nd - 1);
  const int64_t outer = scores.numel() / (q_len * kv_len);
  float* data = scores.data_as<float>();
  const float neg_inf = -std::numeric_limits<float>::infinity();

  for (int64_t b = 0; b < outer; ++b) {
    float* mat = data + b * q_len * kv_len;
    for (int64_t q = 0; q < q_len; ++q) {
      const int64_t abs_pos = start_pos + q;
      for (int64_t k = 0; k < kv_len; ++k) {
        if (k > abs_pos) {
          mat[q * kv_len + k] = neg_inf;
        }
      }
    }
  }
  return Status::Ok();
}

}  // namespace gecko::ops
