#include "gecko/model_manager.hpp"

#include "gecko/scheduler.hpp"
#include "gecko/transformer.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>

#if defined(GECKO_HAS_SQLITE3) && GECKO_HAS_SQLITE3
#include <sqlite3.h>
#endif

namespace fs = std::filesystem;

namespace gecko {

namespace {

// Self-contained FIPS 180-4 SHA-256 implementation (zero external crypto dependency).
struct Sha256 {
  uint32_t state[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                       0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
  uint64_t bit_len = 0;
  uint8_t buf[64]{};
  size_t buf_len = 0;

  static constexpr uint32_t K[64] = {
      0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
      0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
      0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
      0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
      0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
      0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
      0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
      0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

  static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

  void transform(const uint8_t block[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
      w[i] = (uint32_t(block[i * 4]) << 24) | (uint32_t(block[i * 4 + 1]) << 16) |
             (uint32_t(block[i * 4 + 2]) << 8) | uint32_t(block[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
      uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
    for (int i = 0; i < 64; ++i) {
      uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      uint32_t ch = (e & f) ^ ((~e) & g);
      uint32_t tmp1 = h + S1 + ch + K[i] + w[i];
      uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      uint32_t tmp2 = S0 + maj;
      h = g; g = f; f = e; e = d + tmp1;
      d = c; c = b; b = a; a = tmp1 + tmp2;
    }
    state[0] += a; state[1] += b; state[2] += c; state[3] += d;
    state[4] += e; state[5] += f; state[6] += g; state[7] += h;
  }

  void update(const uint8_t* data, size_t len) {
    for (size_t i = 0; i < len; ++i) {
      buf[buf_len++] = data[i];
      if (buf_len == 64) {
        transform(buf);
        bit_len += 512;
        buf_len = 0;
      }
    }
  }

  std::string finalize_hex() {
    uint64_t total_bits = bit_len + buf_len * 8;
    buf[buf_len++] = 0x80u;
    if (buf_len > 56) {
      while (buf_len < 64) buf[buf_len++] = 0;
      transform(buf);
      buf_len = 0;
    }
    while (buf_len < 56) buf[buf_len++] = 0;
    for (int i = 7; i >= 0; --i) buf[buf_len++] = static_cast<uint8_t>((total_bits >> (i * 8)) & 0xFFu);
    transform(buf);

    static const char* hex = "0123456789abcdef";
    std::string out;
    out.reserve(64);
    for (int i = 0; i < 8; ++i) {
      for (int s = 28; s >= 0; s -= 4) {
        out.push_back(hex[(state[i] >> s) & 0xFu]);
      }
    }
    return out;
  }
};

int64_t unix_now_ms() {
  return std::chrono::duration_cast<std::chrono::milliseconds>(
             std::chrono::system_clock::now().time_since_epoch())
      .count();
}

}  // namespace

ModelManager::ModelManager(std::string storage_dir, std::string db_path)
    : storage_dir_(std::move(storage_dir)),
      db_path_(db_path.empty() ? (storage_dir_ + "/gecko_models.sqlite") : std::move(db_path)) {
  std::error_code ec;
  fs::create_directories(storage_dir_, ec);
  init_db();
}

ModelManager::~ModelManager() {
#if defined(GECKO_HAS_SQLITE3) && GECKO_HAS_SQLITE3
  if (sqlite_db_) {
    sqlite3_close(static_cast<sqlite3*>(sqlite_db_));
    sqlite_db_ = nullptr;
  }
#endif
}

void ModelManager::init_db() {
#if defined(GECKO_HAS_SQLITE3) && GECKO_HAS_SQLITE3
  sqlite3* db = nullptr;
  if (sqlite3_open(db_path_.c_str(), &db) == SQLITE_OK && db) {
    const char* ddl =
        "CREATE TABLE IF NOT EXISTS models ("
        "id TEXT PRIMARY KEY,"
        "name TEXT NOT NULL,"
        "path TEXT NOT NULL UNIQUE,"
        "architecture TEXT NOT NULL,"
        "quantization TEXT NOT NULL,"
        "license TEXT,"
        "file_size_bytes INTEGER NOT NULL,"
        "total_params INTEGER NOT NULL,"
        "context_length INTEGER NOT NULL,"
        "sha256 TEXT,"
        "added_at INTEGER NOT NULL,"
        "last_used_at INTEGER NOT NULL DEFAULT 0);";
    sqlite3_exec(db, ddl, nullptr, nullptr, nullptr);
    sqlite_db_ = db;
  }
#endif
}

Expected<std::string> ModelManager::compute_sha256(const std::string& file_path) {
  std::ifstream ifs(file_path, std::ios::binary);
  if (!ifs.is_open()) {
    return Status::Error(ErrorCode::IoError, "Cannot open file for SHA-256: " + file_path);
  }
  Sha256 sha;
  std::vector<uint8_t> chunk(65536);
  while (ifs) {
    ifs.read(reinterpret_cast<char*>(chunk.data()), static_cast<std::streamsize>(chunk.size()));
    std::streamsize got = ifs.gcount();
    if (got > 0) sha.update(chunk.data(), static_cast<size_t>(got));
  }
  return sha.finalize_hex();
}

Expected<ModelRecord> ModelManager::inspect_gguf(const std::string& path) const {
  auto gf_res = GgufFile::open(path);
  if (!gf_res) return gf_res.status();
  const auto& info = gf_res.value()->info();
  const auto hw = BackendRegistry::instance().detect_hardware();
  const auto est = InferenceScheduler::estimate_memory(info, LoadOptions{}, hw);

  ModelRecord rec;
  rec.name = !info.name.empty() ? info.name : fs::path(path).stem().string();
  rec.path = fs::weakly_canonical(path).string();
  rec.architecture = info.architecture;
  rec.quantization = info.quantization_label;
  rec.license = info.license;
  rec.file_size_bytes = info.file_size_bytes;
  rec.total_params = info.total_params;
  rec.context_length = info.context_length;
  rec.architecture_supported = (ArchitectureRegistry::instance().find(info.architecture) != nullptr);
  rec.fits_host_memory = est.fits_in_memory;
  return rec;
}

Expected<ModelRecord> ModelManager::register_local_gguf(const std::string& path) {
  auto rec_res = inspect_gguf(path);
  if (!rec_res) return rec_res;
  ModelRecord rec = std::move(rec_res).value();
  rec.added_at = unix_now_ms();
  rec.id = "mdl_" + std::to_string(std::hash<std::string>{}(rec.path));

  std::lock_guard<std::mutex> lock(db_mutex_);

#if defined(GECKO_HAS_SQLITE3) && GECKO_HAS_SQLITE3
  if (sqlite_db_) {
    const char* sql =
        "INSERT OR REPLACE INTO models "
        "(id,name,path,architecture,quantization,license,file_size_bytes,total_params,context_length,sha256,added_at,last_used_at) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?);";
    sqlite3_stmt* stmt = nullptr;
    if (sqlite3_prepare_v2(static_cast<sqlite3*>(sqlite_db_), sql, -1, &stmt, nullptr) == SQLITE_OK) {
      sqlite3_bind_text(stmt, 1, rec.id.c_str(), -1, SQLITE_TRANSIENT);
      sqlite3_bind_text(stmt, 2, rec.name.c_str(), -1, SQLITE_TRANSIENT);
      sqlite3_bind_text(stmt, 3, rec.path.c_str(), -1, SQLITE_TRANSIENT);
      sqlite3_bind_text(stmt, 4, rec.architecture.c_str(), -1, SQLITE_TRANSIENT);
      sqlite3_bind_text(stmt, 5, rec.quantization.c_str(), -1, SQLITE_TRANSIENT);
      sqlite3_bind_text(stmt, 6, rec.license.c_str(), -1, SQLITE_TRANSIENT);
      sqlite3_bind_int64(stmt, 7, static_cast<sqlite3_int64>(rec.file_size_bytes));
      sqlite3_bind_int64(stmt, 8, static_cast<sqlite3_int64>(rec.total_params));
      sqlite3_bind_int(stmt, 9, static_cast<int>(rec.context_length));
      sqlite3_bind_text(stmt, 10, rec.sha256.c_str(), -1, SQLITE_TRANSIENT);
      sqlite3_bind_int64(stmt, 11, rec.added_at);
      sqlite3_bind_int64(stmt, 12, rec.last_used_at);
      sqlite3_step(stmt);
      sqlite3_finalize(stmt);
    }
  }
#endif
  if (!sqlite_db_) {
    auto existing = std::find_if(fallback_models_.begin(), fallback_models_.end(),
                                 [&](const ModelRecord& model) { return model.path == rec.path; });
    if (existing != fallback_models_.end()) *existing = rec;
    else fallback_models_.push_back(rec);
  }
  return rec;
}

Expected<ModelRecord> ModelManager::import_gguf(const std::string& src_path, bool move_file) {
  auto check = inspect_gguf(src_path);
  if (!check) return check.status();
  std::string dst = (fs::path(storage_dir_) / fs::path(src_path).filename()).string();
  std::error_code ec;
  if (fs::weakly_canonical(src_path, ec) != fs::weakly_canonical(dst, ec)) {
    if (move_file) {
      fs::rename(src_path, dst, ec);
    } else {
      fs::copy_file(src_path, dst, fs::copy_options::overwrite_existing, ec);
    }
    if (ec) {
      return Status::Error(ErrorCode::IoError, "Failed to import GGUF file: " + ec.message());
    }
  }
  return register_local_gguf(dst);
}

std::vector<ModelRecord> ModelManager::list_models() const {
  std::lock_guard<std::mutex> lock(db_mutex_);
  std::vector<ModelRecord> out;
#if defined(GECKO_HAS_SQLITE3) && GECKO_HAS_SQLITE3
  if (sqlite_db_) {
    const char* sql =
      "SELECT id,name,path,architecture,quantization,license,file_size_bytes,total_params,context_length,sha256,added_at,last_used_at "
      "FROM models ORDER BY last_used_at DESC, added_at DESC;";
    sqlite3_stmt* stmt = nullptr;
    if (sqlite3_prepare_v2(static_cast<sqlite3*>(sqlite_db_), sql, -1, &stmt, nullptr) == SQLITE_OK) {
      while (sqlite3_step(stmt) == SQLITE_ROW) {
        ModelRecord r;
        auto col_s = [&](int idx) -> std::string {
          const unsigned char* t = sqlite3_column_text(stmt, idx);
          return t ? reinterpret_cast<const char*>(t) : "";
        };
        r.id = col_s(0);
        r.name = col_s(1);
        r.path = col_s(2);
        r.architecture = col_s(3);
        r.quantization = col_s(4);
        r.license = col_s(5);
        r.file_size_bytes = static_cast<uint64_t>(sqlite3_column_int64(stmt, 6));
        r.total_params = static_cast<uint64_t>(sqlite3_column_int64(stmt, 7));
        r.context_length = static_cast<uint32_t>(sqlite3_column_int(stmt, 8));
        r.sha256 = col_s(9);
        r.added_at = sqlite3_column_int64(stmt, 10);
        r.last_used_at = sqlite3_column_int64(stmt, 11);
        r.architecture_supported = (ArchitectureRegistry::instance().find(r.architecture) != nullptr);
        out.push_back(std::move(r));
      }
      sqlite3_finalize(stmt);
    }
  }
#endif
  if (!sqlite_db_) out = fallback_models_;
  return out;
}

Status ModelManager::delete_model(const std::string& id, bool remove_file) {
  std::string path_to_del;
  {
    std::lock_guard<std::mutex> lock(db_mutex_);
#if defined(GECKO_HAS_SQLITE3) && GECKO_HAS_SQLITE3
    if (sqlite_db_) {
      sqlite3_stmt* q = nullptr;
      if (sqlite3_prepare_v2(static_cast<sqlite3*>(sqlite_db_), "SELECT path FROM models WHERE id = ?;", -1, &q, nullptr) == SQLITE_OK) {
        sqlite3_bind_text(q, 1, id.c_str(), -1, SQLITE_TRANSIENT);
        if (sqlite3_step(q) == SQLITE_ROW) {
          const unsigned char* t = sqlite3_column_text(q, 0);
          if (t) path_to_del = reinterpret_cast<const char*>(t);
        }
        sqlite3_finalize(q);
      }
      sqlite3_stmt* stmt = nullptr;
      if (sqlite3_prepare_v2(static_cast<sqlite3*>(sqlite_db_), "DELETE FROM models WHERE id = ?;", -1, &stmt, nullptr) == SQLITE_OK) {
        sqlite3_bind_text(stmt, 1, id.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_step(stmt);
        sqlite3_finalize(stmt);
      }
    }
#endif
    if (!sqlite_db_) {
      auto it = std::find_if(fallback_models_.begin(), fallback_models_.end(),
                             [&](const ModelRecord& model) { return model.id == id; });
      if (it != fallback_models_.end()) {
        path_to_del = it->path;
        fallback_models_.erase(it);
      }
    }
  }
  if (remove_file && !path_to_del.empty()) {
    std::error_code ec;
    fs::remove(path_to_del, ec);
  }
  return Status::Ok();
}

Status ModelManager::mark_used(const std::string& id) {
  std::lock_guard<std::mutex> lock(db_mutex_);
#if defined(GECKO_HAS_SQLITE3) && GECKO_HAS_SQLITE3
  if (sqlite_db_) {
    sqlite3_stmt* stmt = nullptr;
    if (sqlite3_prepare_v2(static_cast<sqlite3*>(sqlite_db_),
                           "UPDATE models SET last_used_at = ? WHERE id = ?;",
                           -1, &stmt, nullptr) == SQLITE_OK) {
      sqlite3_bind_int64(stmt, 1, unix_now_ms());
      sqlite3_bind_text(stmt, 2, id.c_str(), -1, SQLITE_TRANSIENT);
      sqlite3_step(stmt);
      sqlite3_finalize(stmt);
    }
  }
#endif
  if (!sqlite_db_) {
    auto it = std::find_if(fallback_models_.begin(), fallback_models_.end(),
                           [&](const ModelRecord& model) { return model.id == id; });
    if (it != fallback_models_.end()) it->last_used_at = unix_now_ms();
  }
  return Status::Ok();
}

}  // namespace gecko
