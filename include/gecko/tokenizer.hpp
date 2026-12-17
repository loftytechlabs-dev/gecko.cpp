#pragma once

#include "gecko/core.hpp"
#include "gecko/gguf.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace gecko {

struct ChatMessage {
  std::string role;
  std::string content;
};

enum class TokenizerKind {
  ByteLevelBPE = 0,  // GPT-2 / Qwen2 / Llama-3 style
  SentencePiece = 1, // LLaMA / Mistral / Gemma ▁ style
};

class Tokenizer {
public:
  static Expected<Tokenizer> from_gguf(const GgufFile& gguf);
  static Expected<Tokenizer> from_vocab(std::vector<std::string> tokens,
                                        std::vector<std::string> merges,
                                        TokenizerKind kind = TokenizerKind::ByteLevelBPE,
                                        int32_t bos_id = -1,
                                        int32_t eos_id = -1,
                                        std::string chat_template = "");

  [[nodiscard]] size_t vocab_size() const noexcept { return id_to_token_.size(); }
  [[nodiscard]] TokenizerKind kind() const noexcept { return kind_; }
  [[nodiscard]] int32_t bos_id() const noexcept { return bos_id_; }
  [[nodiscard]] int32_t eos_id() const noexcept { return eos_id_; }
  [[nodiscard]] bool add_bos_default() const noexcept { return add_bos_default_; }
  [[nodiscard]] const std::string& chat_template() const noexcept { return chat_template_; }
  [[nodiscard]] const std::vector<int32_t>& stop_token_ids() const noexcept { return stop_token_ids_; }

  [[nodiscard]] std::vector<int32_t> encode(const std::string& text,
                                            bool add_bos = false,
                                            bool parse_special = true) const;

  [[nodiscard]] std::string decode(const std::vector<int32_t>& ids,
                                   bool skip_special = true) const;

  [[nodiscard]] std::string decode_token(int32_t id, bool skip_special = true) const;

  [[nodiscard]] bool is_special_token(int32_t id) const noexcept;
  [[nodiscard]] std::optional<int32_t> token_to_id(const std::string& token) const;
  [[nodiscard]] const std::string& id_to_token(int32_t id) const;

  // Formats conversation messages into a model prompt (supports Qwen ChatML, Llama-3, and fallback).
  [[nodiscard]] std::string apply_chat_template(const std::vector<ChatMessage>& messages,
                                                bool add_generation_prompt = true) const;

private:
  TokenizerKind kind_ = TokenizerKind::ByteLevelBPE;
  std::string pre_type_;
  std::string chat_template_;
  int32_t bos_id_ = -1;
  int32_t eos_id_ = -1;
  int32_t unk_id_ = 0;
  bool add_bos_default_ = false;

  std::vector<std::string> id_to_token_;
  std::vector<int32_t> token_types_;  // GGUF token type: 1=normal, 2=unknown, 3=control, 4=user, 6=byte
  std::unordered_map<std::string, int32_t> token_to_id_;
  std::unordered_map<std::string, int32_t> special_tokens_;
  std::unordered_map<std::string, uint32_t> bpe_ranks_;
  std::vector<int32_t> stop_token_ids_;

  [[nodiscard]] std::vector<std::string> pretokenize_byte_bpe(const std::string& text) const;
  [[nodiscard]] std::vector<int32_t> encode_segment(const std::string& text) const;
};

// Incremental UTF-8 safe streaming decoder across token boundaries.
class IncrementalDecoder {
public:
  explicit IncrementalDecoder(const Tokenizer& tokenizer, bool skip_special = true)
      : tok_(tokenizer), skip_special_(skip_special) {}

  [[nodiscard]] std::string push_token(int32_t id);
  [[nodiscard]] std::string flush();

private:
  const Tokenizer& tok_;
  bool skip_special_ = true;
  std::string pending_utf8_;
};

}  // namespace gecko
