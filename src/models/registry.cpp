#include "gecko/transformer.hpp"

#include <memory>

namespace gecko {

std::shared_ptr<IArchitectureAdapter> make_qwen2_llama_adapter();

ArchitectureRegistry::ArchitectureRegistry() {
  register_adapter(make_qwen2_llama_adapter());
}

ArchitectureRegistry& ArchitectureRegistry::instance() {
  static ArchitectureRegistry reg;
  return reg;
}

void ArchitectureRegistry::register_adapter(std::shared_ptr<IArchitectureAdapter> adapter) {
  if (adapter) adapters_.push_back(std::move(adapter));
}

std::shared_ptr<IArchitectureAdapter> ArchitectureRegistry::find(const std::string& arch) const {
  for (const auto& a : adapters_) {
    if (a->supports(arch)) return a;
  }
  return nullptr;
}

std::vector<std::string> ArchitectureRegistry::supported_architectures() const {
  return {"qwen2", "llama", "mistral", "smollm"};
}

}  // namespace gecko
