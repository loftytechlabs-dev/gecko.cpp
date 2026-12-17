#include "gecko/gguf.hpp"

#include <cstring>
#include <string>

namespace gecko {

namespace {
Expected<DType> parse_st_dtype(const std::string& s) {
  if (s == "F32") return DType::F32;
  if (s == "F16") return DType::F16;
  if (s == "BF16") return DType::BF16;
  if (s == "I32") return DType::I32;
  if (s == "I8") return DType::I8;
  return Status::Error(ErrorCode::UnsupportedFormat, "Unsupported SafeTensors dtype: " + s);
}
}  // namespace

Expected<std::shared_ptr<SafeTensorsFile>> SafeTensorsFile::open(const std::string& path) {
  auto mf_res = MappedFile::open(path);
  if (!mf_res) return mf_res.status();
  auto st = std::shared_ptr<SafeTensorsFile>(new SafeTensorsFile());
  st->mapped_ = std::move(mf_res).value();

  if (st->mapped_->size_bytes() < 8) {
    return Status::Error(ErrorCode::CorruptedModel, "SafeTensors file shorter than 8 bytes");
  }
  uint64_t hdr_len = 0;
  std::memcpy(&hdr_len, st->mapped_->data(), sizeof(hdr_len));
  if (hdr_len == 0 || hdr_len > 128ull * 1024ull * 1024ull ||
      !st->mapped_->in_bounds(8, static_cast<size_t>(hdr_len))) {
    return Status::Error(ErrorCode::CorruptedModel, "Invalid SafeTensors header length");
  }

  auto mapped_keep = st->mapped_;
  st->shared_buffer_ = Buffer::wrap_external(
      const_cast<uint8_t*>(st->mapped_->data()),
      st->mapped_->size_bytes(),
      DeviceType::CPU,
      [mapped_keep](void*) mutable { mapped_keep.reset(); });

  const size_t data_base = 8 + static_cast<size_t>(hdr_len);
  const std::string hdr(reinterpret_cast<const char*>(st->mapped_->data() + 8),
                        static_cast<size_t>(hdr_len));

  // Minimal strict scanner for top-level tensor JSON objects ("name":{"dtype":"...","shape":[...],"data_offsets":[a,b]})
  size_t pos = hdr.find('{');
  if (pos == std::string::npos) {
    return Status::Error(ErrorCode::CorruptedModel, "Malformed SafeTensors JSON header");
  }
  ++pos;
  while (pos < hdr.size()) {
    while (pos < hdr.size() && (hdr[pos] == ' ' || hdr[pos] == '\n' || hdr[pos] == '\r' || hdr[pos] == ',' || hdr[pos] == '\t')) {
      ++pos;
    }
    if (pos >= hdr.size() || hdr[pos] == '}') break;
    if (hdr[pos] != '"') break;
    size_t key_end = hdr.find('"', pos + 1);
    if (key_end == std::string::npos) break;
    std::string key = hdr.substr(pos + 1, key_end - pos - 1);
    pos = hdr.find(':', key_end);
    if (pos == std::string::npos) break;
    size_t obj_start = hdr.find('{', pos);
    if (obj_start == std::string::npos) break;
    int depth = 0;
    size_t obj_end = obj_start;
    for (; obj_end < hdr.size(); ++obj_end) {
      if (hdr[obj_end] == '{') depth++;
      else if (hdr[obj_end] == '}') {
        depth--;
        if (depth == 0) break;
      }
    }
    if (depth != 0) {
      return Status::Error(ErrorCode::CorruptedModel, "Unclosed SafeTensors entry JSON");
    }
    std::string obj = hdr.substr(obj_start, obj_end - obj_start + 1);
    pos = obj_end + 1;

    if (key == "__metadata__") continue;

    auto extract_str = [&](const char* field) -> std::string {
      std::string pat = std::string("\"") + field + "\"";
      size_t p = obj.find(pat);
      if (p == std::string::npos) return {};
      p = obj.find('"', p + pat.size() + 1);
      if (p == std::string::npos) return {};
      size_t e = obj.find('"', p + 1);
      return e == std::string::npos ? std::string{} : obj.substr(p + 1, e - p - 1);
    };
    auto extract_arr = [&](const char* field) -> std::vector<int64_t> {
      std::vector<int64_t> vals;
      std::string pat = std::string("\"") + field + "\"";
      size_t p = obj.find(pat);
      if (p == std::string::npos) return vals;
      size_t lb = obj.find('[', p);
      size_t rb = obj.find(']', lb);
      if (lb == std::string::npos || rb == std::string::npos) return vals;
      std::string inner = obj.substr(lb + 1, rb - lb - 1);
      size_t cur = 0;
      while (cur < inner.size()) {
        while (cur < inner.size() && (inner[cur] == ' ' || inner[cur] == ',')) ++cur;
        if (cur >= inner.size()) break;
        size_t next = inner.find(',', cur);
        std::string tok = inner.substr(cur, next == std::string::npos ? inner.size() - cur : next - cur);
        vals.push_back(std::stoll(tok));
        if (next == std::string::npos) break;
        cur = next + 1;
      }
      return vals;
    };

    auto dt_res = parse_st_dtype(extract_str("dtype"));
    if (!dt_res) return dt_res.status();
    auto shape = extract_arr("shape");
    auto offs = extract_arr("data_offsets");
    if (offs.size() != 2 || offs[0] < 0 || offs[1] < offs[0]) {
      return Status::Error(ErrorCode::CorruptedModel, "Invalid SafeTensors data_offsets for " + key);
    }
    const size_t abs_off = data_base + static_cast<size_t>(offs[0]);
    const size_t len = static_cast<size_t>(offs[1] - offs[0]);
    if (!st->mapped_->in_bounds(abs_off, len)) {
      return Status::Error(ErrorCode::CorruptedModel, "SafeTensors payload out of bounds for " + key);
    }
    st->index_[key] = st->entries_.size();
    st->entries_.push_back(SafeTensorEntry{key, dt_res.value(), std::move(shape), abs_off, len});
  }

  return st;
}

Expected<Tensor> SafeTensorsFile::get_tensor(const std::string& name) const {
  auto it = index_.find(name);
  if (it == index_.end()) {
    return Status::Error(ErrorCode::NotFound, "Tensor not found in SafeTensors: " + name);
  }
  const auto& e = entries_[it->second];
  auto res = Tensor::from_buffer(e.shape, e.dtype, shared_buffer_, e.absolute_offset);
  if (res) res.value().set_name(e.name);
  return res;
}

}  // namespace gecko
