#include "gecko/gguf.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <set>

namespace gecko {

std::optional<std::string> GgufMetadataValue::as_string() const {
  if (auto* p = std::get_if<std::string>(&data)) return *p;
  return std::nullopt;
}

std::optional<int64_t> GgufMetadataValue::as_int() const {
  if (auto* p = std::get_if<int64_t>(&data)) return *p;
  if (auto* u = std::get_if<uint64_t>(&data)) {
    if (*u <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
      return static_cast<int64_t>(*u);
    }
  }
  return std::nullopt;
}

std::optional<uint64_t> GgufMetadataValue::as_uint() const {
  if (auto* u = std::get_if<uint64_t>(&data)) return *u;
  if (auto* p = std::get_if<int64_t>(&data); p && *p >= 0) return static_cast<uint64_t>(*p);
  return std::nullopt;
}

std::optional<double> GgufMetadataValue::as_double() const {
  if (auto* d = std::get_if<double>(&data)) return *d;
  if (auto* p = std::get_if<int64_t>(&data)) return static_cast<double>(*p);
  if (auto* u = std::get_if<uint64_t>(&data)) return static_cast<double>(*u);
  return std::nullopt;
}

std::optional<bool> GgufMetadataValue::as_bool() const {
  if (auto* b = std::get_if<bool>(&data)) return *b;
  return std::nullopt;
}

namespace {

constexpr uint32_t GGUF_MAGIC = 0x46554747u;  // "GGUF" little-endian

class BinaryReader {
public:
  BinaryReader(const uint8_t* data, size_t size) : data_(data), size_(size) {}

  [[nodiscard]] size_t offset() const noexcept { return pos_; }
  [[nodiscard]] size_t size() const noexcept { return size_; }

  template <typename T>
  Expected<T> read() {
    if (pos_ > size_ || sizeof(T) > size_ - pos_) {
      return Status::Error(ErrorCode::CorruptedModel, "Unexpected EOF reading GGUF binary");
    }
    T val{};
    std::memcpy(&val, data_ + pos_, sizeof(T));
    pos_ += sizeof(T);
    return val;
  }

  Expected<std::string> read_string() {
    auto len_res = read<uint64_t>();
    if (!len_res) return len_res.status();
    const uint64_t len = len_res.value();
    if (len > 16ull * 1024ull * 1024ull) {
      return Status::Error(ErrorCode::CorruptedModel, "GGUF string length exceeds sanity limit");
    }
    if (pos_ > size_ || len > size_ - pos_) {
      return Status::Error(ErrorCode::CorruptedModel, "GGUF string extends past EOF");
    }
    std::string s(reinterpret_cast<const char*>(data_ + pos_), static_cast<size_t>(len));
    pos_ += static_cast<size_t>(len);
    return s;
  }

private:
  const uint8_t* data_;
  size_t size_;
  size_t pos_ = 0;
};

Expected<DType> gguf_type_to_dtype(uint32_t raw_type) {
  switch (raw_type) {
    case 0: return DType::F32;
    case 1: return DType::F16;
    case 2: return DType::Q4_0;
    case 3: return DType::Q4_1;
    case 6: return DType::Q5_0;
    case 7: return DType::Q5_1;
    case 8: return DType::Q8_0;
    case 10: return DType::Q2_K;
    case 11: return DType::Q3_K;
    case 12: return DType::Q4_K;
    case 13: return DType::Q5_K;
    case 14: return DType::Q6_K;
    case 24: return DType::I8;
    case 26: return DType::I32;
    case 30: return DType::BF16;
    default:
      return Status::Error(ErrorCode::UnsupportedFormat,
                           "Unsupported GGUF tensor dtype id: " + std::to_string(raw_type));
  }
}

Status skip_or_read_scalar_into_array(BinaryReader& reader, GgufValueType elem_type,
                                       uint64_t count, GgufMetadataValue& out) {
  if (count > 20000000ull) {
    return Status::Error(ErrorCode::CorruptedModel, "GGUF array count exceeds limit");
  }
  out.type = GgufValueType::ARRAY;
  out.array_elem_type = elem_type;

  if (elem_type == GgufValueType::STRING) {
    std::vector<std::string> vec;
    vec.reserve(static_cast<size_t>(count));
    for (uint64_t i = 0; i < count; ++i) {
      auto s = reader.read_string();
      if (!s) return s.status();
      vec.push_back(std::move(s).value());
    }
    out.data = std::move(vec);
    return Status::Ok();
  }

  if (elem_type == GgufValueType::INT32 || elem_type == GgufValueType::INT8 ||
      elem_type == GgufValueType::INT16 || elem_type == GgufValueType::INT64) {
    std::vector<int64_t> vec;
    vec.reserve(static_cast<size_t>(count));
    for (uint64_t i = 0; i < count; ++i) {
      int64_t v = 0;
      if (elem_type == GgufValueType::INT8) {
        auto r = reader.read<int8_t>();
        if (!r) return r.status();
        v = r.value();
      } else if (elem_type == GgufValueType::INT16) {
        auto r = reader.read<int16_t>();
        if (!r) return r.status();
        v = r.value();
      } else if (elem_type == GgufValueType::INT32) {
        auto r = reader.read<int32_t>();
        if (!r) return r.status();
        v = r.value();
      } else {
        auto r = reader.read<int64_t>();
        if (!r) return r.status();
        v = r.value();
      }
      vec.push_back(v);
    }
    out.data = std::move(vec);
    return Status::Ok();
  }

  if (elem_type == GgufValueType::UINT8 || elem_type == GgufValueType::UINT16 ||
      elem_type == GgufValueType::UINT32 || elem_type == GgufValueType::UINT64 ||
      elem_type == GgufValueType::BOOL) {
    std::vector<uint64_t> vec;
    vec.reserve(static_cast<size_t>(count));
    for (uint64_t i = 0; i < count; ++i) {
      uint64_t v = 0;
      if (elem_type == GgufValueType::UINT8 || elem_type == GgufValueType::BOOL) {
        auto r = reader.read<uint8_t>();
        if (!r) return r.status();
        v = r.value();
      } else if (elem_type == GgufValueType::UINT16) {
        auto r = reader.read<uint16_t>();
        if (!r) return r.status();
        v = r.value();
      } else if (elem_type == GgufValueType::UINT32) {
        auto r = reader.read<uint32_t>();
        if (!r) return r.status();
        v = r.value();
      } else {
        auto r = reader.read<uint64_t>();
        if (!r) return r.status();
        v = r.value();
      }
      vec.push_back(v);
    }
    out.data = std::move(vec);
    return Status::Ok();
  }

  if (elem_type == GgufValueType::FLOAT32 || elem_type == GgufValueType::FLOAT64) {
    std::vector<double> vec;
    vec.reserve(static_cast<size_t>(count));
    for (uint64_t i = 0; i < count; ++i) {
      if (elem_type == GgufValueType::FLOAT32) {
        auto r = reader.read<float>();
        if (!r) return r.status();
        vec.push_back(static_cast<double>(r.value()));
      } else {
        auto r = reader.read<double>();
        if (!r) return r.status();
        vec.push_back(r.value());
      }
    }
    out.data = std::move(vec);
    return Status::Ok();
  }

  return Status::Error(ErrorCode::CorruptedModel, "Unsupported nested GGUF array element type");
}

Expected<GgufMetadataValue> read_meta_value(BinaryReader& reader, GgufValueType type) {
  GgufMetadataValue val;
  val.type = type;
  switch (type) {
    case GgufValueType::UINT8: {
      auto r = reader.read<uint8_t>();
      if (!r) return r.status();
      val.data = static_cast<uint64_t>(r.value());
      return val;
    }
    case GgufValueType::INT8: {
      auto r = reader.read<int8_t>();
      if (!r) return r.status();
      val.data = static_cast<int64_t>(r.value());
      return val;
    }
    case GgufValueType::UINT16: {
      auto r = reader.read<uint16_t>();
      if (!r) return r.status();
      val.data = static_cast<uint64_t>(r.value());
      return val;
    }
    case GgufValueType::INT16: {
      auto r = reader.read<int16_t>();
      if (!r) return r.status();
      val.data = static_cast<int64_t>(r.value());
      return val;
    }
    case GgufValueType::UINT32: {
      auto r = reader.read<uint32_t>();
      if (!r) return r.status();
      val.data = static_cast<uint64_t>(r.value());
      return val;
    }
    case GgufValueType::INT32: {
      auto r = reader.read<int32_t>();
      if (!r) return r.status();
      val.data = static_cast<int64_t>(r.value());
      return val;
    }
    case GgufValueType::UINT64: {
      auto r = reader.read<uint64_t>();
      if (!r) return r.status();
      val.data = r.value();
      return val;
    }
    case GgufValueType::INT64: {
      auto r = reader.read<int64_t>();
      if (!r) return r.status();
      val.data = r.value();
      return val;
    }
    case GgufValueType::FLOAT32: {
      auto r = reader.read<float>();
      if (!r) return r.status();
      val.data = static_cast<double>(r.value());
      return val;
    }
    case GgufValueType::FLOAT64: {
      auto r = reader.read<double>();
      if (!r) return r.status();
      val.data = r.value();
      return val;
    }
    case GgufValueType::BOOL: {
      auto r = reader.read<uint8_t>();
      if (!r) return r.status();
      val.data = (r.value() != 0);
      return val;
    }
    case GgufValueType::STRING: {
      auto r = reader.read_string();
      if (!r) return r.status();
      val.data = std::move(r).value();
      return val;
    }
    case GgufValueType::ARRAY: {
      auto et_res = reader.read<uint32_t>();
      if (!et_res) return et_res.status();
      auto cnt_res = reader.read<uint64_t>();
      if (!cnt_res) return cnt_res.status();
      Status st = skip_or_read_scalar_into_array(reader, static_cast<GgufValueType>(et_res.value()),
                                                 cnt_res.value(), val);
      if (!st.ok()) return st;
      return val;
    }
  }
  return Status::Error(ErrorCode::CorruptedModel, "Unknown GGUF metadata value type");
}

}  // namespace

Expected<std::shared_ptr<GgufFile>> GgufFile::open(const std::string& path) {
  auto mf_res = MappedFile::open(path);
  if (!mf_res) return mf_res.status();

  auto gf = std::shared_ptr<GgufFile>(new GgufFile());
  gf->mapped_ = std::move(mf_res).value();
  auto mapped_keep = gf->mapped_;
  gf->shared_buffer_ = Buffer::wrap_external(
      const_cast<uint8_t*>(gf->mapped_->data()),
      gf->mapped_->size_bytes(),
      DeviceType::CPU,
      [mapped_keep](void*) mutable { mapped_keep.reset(); });

  BinaryReader reader(gf->mapped_->data(), gf->mapped_->size_bytes());

  auto magic = reader.read<uint32_t>();
  if (!magic || magic.value() != GGUF_MAGIC) {
    return Status::Error(ErrorCode::CorruptedModel, "Invalid GGUF magic header");
  }
  auto version = reader.read<uint32_t>();
  if (!version) return version.status();
  if (version.value() < 2 || version.value() > 3) {
    return Status::Error(ErrorCode::UnsupportedFormat,
                         "Unsupported GGUF version: " + std::to_string(version.value()));
  }

  auto tensor_cnt = reader.read<uint64_t>();
  if (!tensor_cnt) return tensor_cnt.status();
  auto meta_cnt = reader.read<uint64_t>();
  if (!meta_cnt) return meta_cnt.status();

  if (tensor_cnt.value() > 200000ull || meta_cnt.value() > 200000ull) {
    return Status::Error(ErrorCode::CorruptedModel, "GGUF tensor or metadata count out of bounds");
  }

  gf->info_.version = version.value();
  gf->info_.file_size_bytes = gf->mapped_->size_bytes();
  gf->info_.tensor_count = tensor_cnt.value();

  for (uint64_t i = 0; i < meta_cnt.value(); ++i) {
    auto key_res = reader.read_string();
    if (!key_res) return key_res.status();
    auto vtype_res = reader.read<uint32_t>();
    if (!vtype_res) return vtype_res.status();
    auto val_res = read_meta_value(reader, static_cast<GgufValueType>(vtype_res.value()));
    if (!val_res) return val_res.status();
    gf->metadata_.emplace(std::move(key_res).value(), std::move(val_res).value());
  }

  uint32_t alignment = 32;
  if (auto al = gf->meta_int("general.alignment"); al && *al >= 1 && (*al & (*al - 1)) == 0) {
    alignment = static_cast<uint32_t>(*al);
  }
  gf->info_.alignment = alignment;

  gf->tensors_.reserve(static_cast<size_t>(tensor_cnt.value()));
  uint64_t total_params = 0;
  for (uint64_t i = 0; i < tensor_cnt.value(); ++i) {
    GgufTensorDesc desc;
    auto name_res = reader.read_string();
    if (!name_res) return name_res.status();
    desc.name = std::move(name_res).value();

    auto ndims_res = reader.read<uint32_t>();
    if (!ndims_res) return ndims_res.status();
    uint32_t nd = ndims_res.value();
    if (nd == 0 || nd > 4) {
      return Status::Error(ErrorCode::CorruptedModel,
                           "GGUF tensor has invalid ndims=" + std::to_string(nd) + " for " + desc.name);
    }

    std::vector<int64_t> gguf_dims(nd);
    uint64_t numel = 1;
    for (uint32_t d = 0; d < nd; ++d) {
      auto dim_res = reader.read<uint64_t>();
      if (!dim_res) return dim_res.status();
      if (dim_res.value() == 0 || dim_res.value() > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
        return Status::Error(ErrorCode::CorruptedModel, "Invalid GGUF tensor dimension");
      }
      if (numel > std::numeric_limits<uint64_t>::max() / dim_res.value()) {
        return Status::Error(ErrorCode::CorruptedModel, "GGUF tensor numel overflow");
      }
      numel *= dim_res.value();
      gguf_dims[d] = static_cast<int64_t>(dim_res.value());
    }
    // Reverse GGML innermost-first dims -> row-major outermost-first C order.
    desc.shape.assign(gguf_dims.rbegin(), gguf_dims.rend());

    auto dtype_raw = reader.read<uint32_t>();
    if (!dtype_raw) return dtype_raw.status();
    auto dt_res = gguf_type_to_dtype(dtype_raw.value());
    if (!dt_res) return dt_res.status();
    desc.dtype = dt_res.value();

    auto off_res = reader.read<uint64_t>();
    if (!off_res) return off_res.status();
    desc.relative_offset = off_res.value();
    desc.nbytes = tensor_nbytes(desc.dtype, static_cast<int64_t>(numel));

    total_params += numel;
    gf->info_.dtype_counts[dtype_info(desc.dtype).name] += 1;
    gf->tensor_index_[desc.name] = gf->tensors_.size();
    gf->tensors_.push_back(std::move(desc));
  }
  gf->info_.total_params = total_params;

  // Aligned data section start offset
  const uint64_t hdr_end = static_cast<uint64_t>(reader.offset());
  const uint64_t rem = hdr_end % alignment;
  const uint64_t data_offset = rem == 0 ? hdr_end : (hdr_end + (alignment - rem));
  if (data_offset > gf->mapped_->size_bytes()) {
    return Status::Error(ErrorCode::CorruptedModel, "GGUF tensor data offset exceeds file size");
  }
  gf->info_.data_offset = data_offset;

  for (auto& t : gf->tensors_) {
    if (t.relative_offset > std::numeric_limits<uint64_t>::max() - data_offset) {
      return Status::Error(ErrorCode::CorruptedModel, "GGUF tensor offset integer overflow");
    }
    uint64_t abs_off = data_offset + t.relative_offset;
    if (!gf->mapped_->in_bounds(static_cast<size_t>(abs_off), t.nbytes)) {
      return Status::Error(ErrorCode::CorruptedModel,
                           "GGUF tensor payload out of file bounds: " + t.name);
    }
    t.absolute_offset = static_cast<size_t>(abs_off);
  }

  // Extract normalized architectural summary
  gf->info_.architecture = gf->meta_string("general.architecture").value_or("unknown");
  gf->info_.name = gf->meta_string("general.name").value_or("");
  gf->info_.license = gf->meta_string("general.license").value_or("");

  const std::string& pfx = gf->info_.architecture;
  auto arch_int = [&](const char* suffix) -> std::optional<int64_t> {
    if (auto v = gf->meta_int(pfx + "." + suffix)) return v;
    return std::nullopt;
  };
  auto arch_dbl = [&](const char* suffix) -> std::optional<double> {
    if (auto v = gf->meta_double(pfx + "." + suffix)) return v;
    return std::nullopt;
  };

  if (auto v = arch_int("context_length")) gf->info_.context_length = static_cast<uint32_t>(*v);
  if (auto v = arch_int("embedding_length")) gf->info_.embedding_length = static_cast<uint32_t>(*v);
  if (auto v = arch_int("block_count")) gf->info_.block_count = static_cast<uint32_t>(*v);
  if (auto v = arch_int("attention.head_count")) gf->info_.head_count = static_cast<uint32_t>(*v);
  if (auto v = arch_int("attention.head_count_kv")) gf->info_.head_count_kv = static_cast<uint32_t>(*v);
  else gf->info_.head_count_kv = gf->info_.head_count;
  if (auto v = arch_int("feed_forward_length")) gf->info_.feed_forward_length = static_cast<uint32_t>(*v);
  if (auto v = arch_dbl("rope.freq_base")) gf->info_.rope_freq_base = static_cast<float>(*v);
  if (auto v = arch_dbl("attention.layer_norm_rms_epsilon")) gf->info_.rms_norm_eps = static_cast<float>(*v);

  if (auto* toks = gf->get_meta("tokenizer.ggml.tokens")) {
    if (auto* vec = std::get_if<std::vector<std::string>>(&toks->data)) {
      gf->info_.vocab_size = static_cast<uint32_t>(vec->size());
    }
  }
  if (gf->info_.vocab_size == 0) {
    if (auto* emb = gf->find_tensor("token_embd.weight"); emb && emb->shape.size() == 2) {
      gf->info_.vocab_size = static_cast<uint32_t>(emb->shape[0]);
    }
  }

  // Derive readable preset label (e.g., Q4_K_M when Q4_K + Q6_K mix, or dominant quant)
  bool has_q4k = gf->info_.dtype_counts.count("Q4_K") > 0;
  bool has_q5k = gf->info_.dtype_counts.count("Q5_K") > 0;
  bool has_q6k = gf->info_.dtype_counts.count("Q6_K") > 0;
  if (has_q4k && has_q6k) {
    gf->info_.quantization_label = "Q4_K_M";
  } else if (has_q5k && has_q6k) {
    gf->info_.quantization_label = "Q5_K_M";
  } else if (has_q4k) {
    gf->info_.quantization_label = "Q4_K_S";
  } else {
    std::string dominant = "F32";
    uint64_t best = 0;
    for (const auto& [k, cnt] : gf->info_.dtype_counts) {
      if (cnt > best) {
        best = cnt;
        dominant = k;
      }
    }
    gf->info_.quantization_label = dominant;
  }

  return gf;
}

const GgufMetadataValue* GgufFile::get_meta(const std::string& key) const {
  auto it = metadata_.find(key);
  return it == metadata_.end() ? nullptr : &it->second;
}

std::optional<std::string> GgufFile::meta_string(const std::string& key) const {
  if (auto* m = get_meta(key)) return m->as_string();
  return std::nullopt;
}

std::optional<int64_t> GgufFile::meta_int(const std::string& key) const {
  if (auto* m = get_meta(key)) return m->as_int();
  return std::nullopt;
}

std::optional<double> GgufFile::meta_double(const std::string& key) const {
  if (auto* m = get_meta(key)) return m->as_double();
  return std::nullopt;
}

const GgufTensorDesc* GgufFile::find_tensor(const std::string& name) const {
  auto it = tensor_index_.find(name);
  if (it == tensor_index_.end()) return nullptr;
  return &tensors_[it->second];
}

Expected<Tensor> GgufFile::get_tensor(const std::string& name) const {
  const GgufTensorDesc* desc = find_tensor(name);
  if (!desc) {
    return Status::Error(ErrorCode::NotFound, "Tensor not found in GGUF: " + name);
  }
  auto t_res = Tensor::from_buffer(desc->shape, desc->dtype, shared_buffer_, desc->absolute_offset);
  if (t_res) t_res.value().set_name(desc->name);
  return t_res;
}

}  // namespace gecko
