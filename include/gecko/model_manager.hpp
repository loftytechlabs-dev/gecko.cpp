#pragma once

#include "gecko/core.hpp"
#include "gecko/gguf.hpp"
#include "gecko/hardware.hpp"

#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace gecko {

struct ModelRecord {
  std::string id;
  std::string name;
  std::string path;
  std::string architecture;
  std::string quantization;
  std::string license;
  uint64_t file_size_bytes = 0;
  uint64_t total_params = 0;
  uint32_t context_length = 0;
  std::string sha256;
  int64_t added_at = 0;
  int64_t last_used_at = 0;
  bool architecture_supported = false;
  bool fits_host_memory = false;
};

class ModelManager {
public:
  explicit ModelManager(std::string storage_dir, std::string db_path = "");
  ~ModelManager();

  [[nodiscard]] Expected<ModelRecord> inspect_gguf(const std::string& path) const;
  [[nodiscard]] Expected<ModelRecord> register_local_gguf(const std::string& path);
  [[nodiscard]] Expected<ModelRecord> import_gguf(const std::string& src_path, bool move_file = false);
  [[nodiscard]] std::vector<ModelRecord> list_models() const;
  Status delete_model(const std::string& id, bool remove_file = false);
  Status mark_used(const std::string& id);

  [[nodiscard]] static Expected<std::string> compute_sha256(const std::string& file_path);

private:
  std::string storage_dir_;
  std::string db_path_;
  void* sqlite_db_ = nullptr;
  std::vector<ModelRecord> fallback_models_;
  mutable std::mutex db_mutex_;
  void init_db();
};

}  // namespace gecko
