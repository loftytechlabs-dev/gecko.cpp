#include "gecko/tokenizer.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <limits>
#include <sstream>

namespace gecko {

namespace {

std::string cp_to_utf8(uint32_t cp) {
  std::string out;
  if (cp < 0x80) {
    out.push_back(static_cast<char>(cp));
  } else if (cp < 0x800) {
    out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else if (cp < 0x10000) {
    out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else {
    out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  }
  return out;
}

bool decode_utf8_cp(const std::string& s, size_t& pos, uint32_t& out_cp, size_t& out_len) {
  if (pos >= s.size()) return false;
  uint8_t b0 = static_cast<uint8_t>(s[pos]);
  if (b0 < 0x80) {
    out_cp = b0;
    out_len = 1;
    pos += 1;
    return true;
  }
  if ((b0 & 0xE0u) == 0xC0u && pos + 1 < s.size()) {
    out_cp = ((b0 & 0x1Fu) << 6) | (static_cast<uint8_t>(s[pos + 1]) & 0x3Fu);
    out_len = 2;
    pos += 2;
    return true;
  }
  if ((b0 & 0xF0u) == 0xE0u && pos + 2 < s.size()) {
    out_cp = ((b0 & 0x0Fu) << 12) | ((static_cast<uint8_t>(s[pos + 1]) & 0x3Fu) << 6) |
             (static_cast<uint8_t>(s[pos + 2]) & 0x3Fu);
    out_len = 3;
    pos += 3;
    return true;
  }
  if ((b0 & 0xF8u) == 0xF0u && pos + 3 < s.size()) {
    out_cp = ((b0 & 0x07u) << 18) | ((static_cast<uint8_t>(s[pos + 1]) & 0x3Fu) << 12) |
             ((static_cast<uint8_t>(s[pos + 2]) & 0x3Fu) << 6) |
             (static_cast<uint8_t>(s[pos + 3]) & 0x3Fu);
    out_len = 4;
    pos += 4;
    return true;
  }
  out_cp = b0;
  out_len = 1;
  pos += 1;
  return true;
}

bool peek_utf8_cp(const std::string& s, size_t pos, uint32_t& out_cp, size_t& next_pos) {
  next_pos = pos;
  size_t len = 1;
  return decode_utf8_cp(s, next_pos, out_cp, len);
}

bool is_unicode_letter(uint32_t cp) {
  if ((cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z')) return true;
  if (cp >= 0xC0 && cp <= 0x024F && cp != 0xD7 && cp != 0xF7) return true;
  if (cp >= 0x0370 && cp <= 0x052F) return true;
  if (cp >= 0x0590 && cp <= 0x06FF) return true;
  if (cp >= 0x0900 && cp <= 0x1FFF) return true;
  if (cp >= 0x3040 && cp <= 0x30FF) return true;
  if (cp >= 0x3400 && cp <= 0x9FFF) return true;
  if (cp >= 0xAC00 && cp <= 0xD7AF) return true;
  return false;
}

bool is_unicode_digit(uint32_t cp) {
  return cp >= '0' && cp <= '9';
}

bool is_newline(uint32_t cp) {
  return cp == '\n' || cp == '\r';
}

bool is_horiz_space(uint32_t cp) {
  return cp == ' ' || cp == '\t' || cp == 0x00A0;
}

struct ByteUnicodeTable {
  std::array<std::string, 256> b2u;
  std::unordered_map<uint32_t, uint8_t> u2b;

  ByteUnicodeTable() {
    std::array<bool, 256> direct{};
    for (int b = '!'; b <= '~'; ++b) direct[static_cast<size_t>(b)] = true;
    for (int b = 0xA1; b <= 0xAC; ++b) direct[static_cast<size_t>(b)] = true;
    for (int b = 0xAE; b <= 0xFF; ++b) direct[static_cast<size_t>(b)] = true;

    uint32_t n = 0;
    for (int b = 0; b < 256; ++b) {
      uint32_t cp = direct[static_cast<size_t>(b)] ? static_cast<uint32_t>(b) : (256u + n++);
      b2u[static_cast<size_t>(b)] = cp_to_utf8(cp);
      u2b[cp] = static_cast<uint8_t>(b);
    }
  }
};

const ByteUnicodeTable& get_byte_unicode() {
  static const ByteUnicodeTable tbl;
  return tbl;
}

std::vector<std::string> split_utf8_chars(const std::string& s) {
  std::vector<std::string> out;
  size_t pos = 0;
  while (pos < s.size()) {
    size_t start = pos;
    uint32_t cp = 0;
    size_t len = 1;
    decode_utf8_cp(s, pos, cp, len);
    out.push_back(s.substr(start, pos - start));
  }
  return out;
}

std::string replace_all_copy(std::string s, const std::string& from, const std::string& to) {
  size_t pos = 0;
  while ((pos = s.find(from, pos)) != std::string::npos) {
    s.replace(pos, from.size(), to);
    pos += to.size();
  }
  return s;
}

}  // namespace

Expected<Tokenizer> Tokenizer::from_gguf(const GgufFile& gguf) {
  const auto* tok_meta = gguf.get_meta("tokenizer.ggml.tokens");
  if (!tok_meta) {
    return Status::Error(ErrorCode::CorruptedModel, "GGUF missing tokenizer.ggml.tokens");
  }
  const auto* tokens_ptr = std::get_if<std::vector<std::string>>(&tok_meta->data);
  if (!tokens_ptr || tokens_ptr->empty()) {
    return Status::Error(ErrorCode::CorruptedModel, "GGUF tokenizer.ggml.tokens is empty or invalid");
  }

  std::vector<std::string> merges;
  if (const auto* merge_meta = gguf.get_meta("tokenizer.ggml.merges")) {
    if (const auto* mp = std::get_if<std::vector<std::string>>(&merge_meta->data)) {
      merges = *mp;
    }
  }

  std::string model_type = gguf.meta_string("tokenizer.ggml.model").value_or("gpt2");
  TokenizerKind kind = (model_type == "llama" || model_type == "spm")
                           ? TokenizerKind::SentencePiece
                           : TokenizerKind::ByteLevelBPE;

  int32_t bos = static_cast<int32_t>(gguf.meta_int("tokenizer.ggml.bos_token_id").value_or(-1));
  int32_t eos = static_cast<int32_t>(gguf.meta_int("tokenizer.ggml.eos_token_id").value_or(-1));
  std::string chat_tpl = gguf.meta_string("tokenizer.chat_template").value_or("");

  auto tok_res = Tokenizer::from_vocab(*tokens_ptr, std::move(merges), kind, bos, eos, std::move(chat_tpl));
  if (!tok_res) return tok_res;

  Tokenizer& tok = tok_res.value();
  tok.pre_type_ = gguf.meta_string("tokenizer.ggml.pre").value_or("");
  if (auto ab = gguf.get_meta("tokenizer.ggml.add_bos_token"); ab && ab->as_bool()) {
    tok.add_bos_default_ = *ab->as_bool();
  }
  if (const auto* tt_meta = gguf.get_meta("tokenizer.ggml.token_type")) {
    if (const auto* tvec = std::get_if<std::vector<int64_t>>(&tt_meta->data)) {
      tok.token_types_.resize(tok.id_to_token_.size(), 1);
      for (size_t i = 0; i < std::min(tvec->size(), tok.id_to_token_.size()); ++i) {
        tok.token_types_[i] = static_cast<int32_t>((*tvec)[i]);
        if ((*tvec)[i] == 3 || (*tvec)[i] == 4) {
          tok.special_tokens_[tok.id_to_token_[i]] = static_cast<int32_t>(i);
        }
      }
    }
  }
  for (const char* stop_name : {"<|im_end|>", "<|endoftext|>", "<|eot_id|>"}) {
    if (auto it = tok.token_to_id_.find(stop_name); it != tok.token_to_id_.end()) {
      if (std::find(tok.stop_token_ids_.begin(), tok.stop_token_ids_.end(), it->second) ==
          tok.stop_token_ids_.end()) {
        tok.stop_token_ids_.push_back(it->second);
      }
    }
  }

  return tok_res;
}

Expected<Tokenizer> Tokenizer::from_vocab(std::vector<std::string> tokens,
                                          std::vector<std::string> merges,
                                          TokenizerKind kind,
                                          int32_t bos_id,
                                          int32_t eos_id,
                                          std::string chat_template) {
  if (tokens.empty()) {
    return Status::Error(ErrorCode::InvalidArgument, "Vocabulary cannot be empty");
  }
  Tokenizer tok;
  tok.kind_ = kind;
  tok.bos_id_ = bos_id;
  tok.eos_id_ = eos_id;
  tok.chat_template_ = std::move(chat_template);
  tok.id_to_token_ = std::move(tokens);
  tok.token_types_.assign(tok.id_to_token_.size(), 1);
  tok.token_to_id_.reserve(tok.id_to_token_.size());

  for (size_t i = 0; i < tok.id_to_token_.size(); ++i) {
    const std::string& s = tok.id_to_token_[i];
    tok.token_to_id_[s] = static_cast<int32_t>(i);
    if ((s.size() >= 4 && s.rfind("<|", 0) == 0 && s.substr(s.size() - 2) == "|>") ||
        s == "<s>" || s == "</s>" || s == "<unk>" || s == "<bos>" || s == "<eos>") {
      tok.special_tokens_[s] = static_cast<int32_t>(i);
      tok.token_types_[i] = 3;
    }
  }
  if (bos_id >= 0 && static_cast<size_t>(bos_id) < tok.id_to_token_.size()) {
    tok.special_tokens_[tok.id_to_token_[static_cast<size_t>(bos_id)]] = bos_id;
    tok.token_types_[static_cast<size_t>(bos_id)] = 3;
  }
  if (eos_id >= 0 && static_cast<size_t>(eos_id) < tok.id_to_token_.size()) {
    tok.special_tokens_[tok.id_to_token_[static_cast<size_t>(eos_id)]] = eos_id;
    tok.token_types_[static_cast<size_t>(eos_id)] = 3;
    tok.stop_token_ids_.push_back(eos_id);
  }
  if (auto it = tok.token_to_id_.find("<|im_end|>"); it != tok.token_to_id_.end()) {
    if (std::find(tok.stop_token_ids_.begin(), tok.stop_token_ids_.end(), it->second) ==
        tok.stop_token_ids_.end()) {
      tok.stop_token_ids_.push_back(it->second);
    }
  }
  if (auto it = tok.token_to_id_.find("<unk>"); it != tok.token_to_id_.end()) {
    tok.unk_id_ = it->second;
  }

  tok.bpe_ranks_.reserve(merges.size());
  for (size_t i = 0; i < merges.size(); ++i) {
    tok.bpe_ranks_[merges[i]] = static_cast<uint32_t>(i);
  }

  return tok;
}

std::vector<std::string> Tokenizer::pretokenize_byte_bpe(const std::string& text) const {
  std::vector<std::string> chunks;
  size_t i = 0;
  const size_t n = text.size();

  const bool single_digit_split =
      (pre_type_ == "qwen2" || pre_type_ == "smollm" || pre_type_ == "llama3" ||
       pre_type_ == "llama-bpe");
  const bool attach_punct_to_letters =
      (pre_type_ == "qwen2" || pre_type_ == "llama3" || pre_type_ == "llama-bpe");
  const bool attach_punct_newlines =
      (pre_type_ == "qwen2" || pre_type_ == "llama3" || pre_type_ == "llama-bpe");
  const int max_digits = single_digit_split ? 1 : 3;

  while (i < n) {
    uint32_t cp = 0;
    size_t next_i = i;
    peek_utf8_cp(text, i, cp, next_i);

    if (cp == '\'' && i + 1 < n) {
      std::string rem = text.substr(i, std::min<size_t>(3, n - i));
      std::string lower;
      for (char ch : rem) lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
      if (lower.rfind("'re", 0) == 0 || lower.rfind("'ve", 0) == 0 || lower.rfind("'ll", 0) == 0) {
        chunks.push_back(text.substr(i, 3));
        i += 3;
        continue;
      }
      if (lower.rfind("'s", 0) == 0 || lower.rfind("'t", 0) == 0 || lower.rfind("'m", 0) == 0 ||
          lower.rfind("'d", 0) == 0) {
        chunks.push_back(text.substr(i, 2));
        i += 2;
        continue;
      }
    }

    if (is_newline(cp)) {
      size_t start = i;
      while (i < n) {
        uint32_t c2 = 0;
        size_t ni = i;
        peek_utf8_cp(text, i, c2, ni);
        if (!is_newline(c2)) break;
        i = ni;
      }
      chunks.push_back(text.substr(start, i - start));
      continue;
    }

    if (cp == ' ' && next_i < n) {
      uint32_t nc = 0;
      size_t n2 = next_i;
      peek_utf8_cp(text, next_i, nc, n2);

      if (is_unicode_letter(nc)) {
        size_t start = i;
        i = next_i;
        while (i < n) {
          uint32_t c2 = 0;
          size_t ni = i;
          peek_utf8_cp(text, i, c2, ni);
          if (!is_unicode_letter(c2)) break;
          i = ni;
        }
        chunks.push_back(text.substr(start, i - start));
        continue;
      }
      if (!single_digit_split && is_unicode_digit(nc)) {
        size_t start = i;
        i = next_i;
        int cnt = 0;
        while (i < n && cnt < max_digits) {
          uint32_t c2 = 0;
          size_t ni = i;
          peek_utf8_cp(text, i, c2, ni);
          if (!is_unicode_digit(c2)) break;
          i = ni;
          ++cnt;
        }
        chunks.push_back(text.substr(start, i - start));
        continue;
      }
      if (!is_horiz_space(nc) && !is_newline(nc) && !is_unicode_digit(nc)) {
        size_t start = i;
        i = next_i;
        while (i < n) {
          uint32_t c2 = 0;
          size_t ni = i;
          peek_utf8_cp(text, i, c2, ni);
          if (is_unicode_letter(c2) || is_unicode_digit(c2) || is_horiz_space(c2) || is_newline(c2)) break;
          i = ni;
        }
        if (attach_punct_newlines) {
          while (i < n) {
            uint32_t c2 = 0;
            size_t ni = i;
            peek_utf8_cp(text, i, c2, ni);
            if (!is_newline(c2)) break;
            i = ni;
          }
        }
        chunks.push_back(text.substr(start, i - start));
        continue;
      }
    }

    // [^\r\n\p{L}\p{N}]?\p{L}+ (Qwen2 / Llama3 BPE rule: single non-letter/digit/newline before letters, e.g. ".id", "_id", "(x")
    if (attach_punct_to_letters && !is_unicode_letter(cp) && !is_unicode_digit(cp) && !is_newline(cp) &&
        next_i < n) {
      uint32_t nc = 0;
      size_t n2 = next_i;
      peek_utf8_cp(text, next_i, nc, n2);
      if (is_unicode_letter(nc)) {
        size_t start = i;
        i = next_i;
        while (i < n) {
          uint32_t c2 = 0;
          size_t ni = i;
          peek_utf8_cp(text, i, c2, ni);
          if (!is_unicode_letter(c2)) break;
          i = ni;
        }
        chunks.push_back(text.substr(start, i - start));
        continue;
      }
    }

    if (is_horiz_space(cp)) {
      size_t start = i;
      while (i < n) {
        uint32_t c2 = 0;
        size_t ni = i;
        peek_utf8_cp(text, i, c2, ni);
        if (!is_horiz_space(c2)) break;
        if (c2 == ' ' && ni < n) {
          uint32_t c3 = 0;
          size_t ni3 = ni;
          peek_utf8_cp(text, ni, c3, ni3);
          if (!is_horiz_space(c3) && !is_newline(c3) && !(single_digit_split && is_unicode_digit(c3))) {
            break;
          }
        }
        i = ni;
      }
      if (i > start) {
        chunks.push_back(text.substr(start, i - start));
        continue;
      }
    }

    if (is_unicode_letter(cp)) {
      size_t start = i;
      i = next_i;
      while (i < n) {
        uint32_t c2 = 0;
        size_t ni = i;
        peek_utf8_cp(text, i, c2, ni);
        if (!is_unicode_letter(c2)) break;
        i = ni;
      }
      chunks.push_back(text.substr(start, i - start));
      continue;
    }

    if (is_unicode_digit(cp)) {
      size_t start = i;
      i = next_i;
      int cnt = 1;
      while (i < n && cnt < max_digits) {
        uint32_t c2 = 0;
        size_t ni = i;
        peek_utf8_cp(text, i, c2, ni);
        if (!is_unicode_digit(c2)) break;
        i = ni;
        ++cnt;
      }
      chunks.push_back(text.substr(start, i - start));
      continue;
    }

    size_t start = i;
    i = next_i;
    while (i < n) {
      uint32_t c2 = 0;
      size_t ni = i;
      peek_utf8_cp(text, i, c2, ni);
      if (is_unicode_letter(c2) || is_unicode_digit(c2) || is_horiz_space(c2) || is_newline(c2)) break;
      i = ni;
    }
    if (attach_punct_newlines) {
      while (i < n) {
        uint32_t c2 = 0;
        size_t ni = i;
        peek_utf8_cp(text, i, c2, ni);
        if (!is_newline(c2)) break;
        i = ni;
      }
    }
    chunks.push_back(text.substr(start, i - start));
  }
  return chunks;
}

std::vector<int32_t> Tokenizer::encode_segment(const std::string& text) const {
  if (text.empty()) return {};
  std::vector<int32_t> result;

  if (kind_ == TokenizerKind::SentencePiece) {
    std::string sp = replace_all_copy(text, " ", "\xE2\x96\x81");
    auto symbols = split_utf8_chars(sp);
    while (symbols.size() > 1) {
      uint32_t best_rank = std::numeric_limits<uint32_t>::max();
      size_t best_idx = std::numeric_limits<size_t>::max();
      for (size_t j = 0; j + 1 < symbols.size(); ++j) {
        auto it = bpe_ranks_.find(symbols[j] + " " + symbols[j + 1]);
        if (it != bpe_ranks_.end() && it->second < best_rank) {
          best_rank = it->second;
          best_idx = j;
        }
      }
      if (best_idx == std::numeric_limits<size_t>::max()) break;
      symbols[best_idx] += symbols[best_idx + 1];
      symbols.erase(symbols.begin() + static_cast<ptrdiff_t>(best_idx + 1));
    }
    for (const auto& sym : symbols) {
      if (auto it = token_to_id_.find(sym); it != token_to_id_.end()) {
        result.push_back(it->second);
      } else {
        for (unsigned char b : sym) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "<0x%02X>", b);
          if (auto bit = token_to_id_.find(buf); bit != token_to_id_.end()) {
            result.push_back(bit->second);
          } else {
            result.push_back(unk_id_);
          }
        }
      }
    }
    return result;
  }

  const auto& b2u = get_byte_unicode().b2u;
  auto chunks = pretokenize_byte_bpe(text);
  for (const auto& chunk : chunks) {
    std::vector<std::string> word;
    word.reserve(chunk.size());
    for (unsigned char byte : chunk) {
      word.push_back(b2u[byte]);
    }
    while (word.size() > 1) {
      uint32_t best_rank = std::numeric_limits<uint32_t>::max();
      size_t best_idx = std::numeric_limits<size_t>::max();
      for (size_t j = 0; j + 1 < word.size(); ++j) {
        auto it = bpe_ranks_.find(word[j] + " " + word[j + 1]);
        if (it != bpe_ranks_.end() && it->second < best_rank) {
          best_rank = it->second;
          best_idx = j;
        }
      }
      if (best_idx == std::numeric_limits<size_t>::max()) break;
      word[best_idx] += word[best_idx + 1];
      word.erase(word.begin() + static_cast<ptrdiff_t>(best_idx + 1));
    }
    for (const auto& tok : word) {
      if (auto it = token_to_id_.find(tok); it != token_to_id_.end()) {
        result.push_back(it->second);
      } else {
        for (const auto& ch : split_utf8_chars(tok)) {
          if (auto cit = token_to_id_.find(ch); cit != token_to_id_.end()) {
            result.push_back(cit->second);
          } else {
            result.push_back(unk_id_);
          }
        }
      }
    }
  }
  return result;
}

std::vector<int32_t> Tokenizer::encode(const std::string& text,
                                       bool add_bos,
                                       bool parse_special) const {
  std::vector<int32_t> ids;
  if (add_bos && bos_id_ >= 0) {
    ids.push_back(bos_id_);
  }
  if (!parse_special || special_tokens_.empty()) {
    auto seg = encode_segment(text);
    ids.insert(ids.end(), seg.begin(), seg.end());
    return ids;
  }

  std::vector<std::pair<std::string, int32_t>> specials(special_tokens_.begin(),
                                                        special_tokens_.end());
  std::sort(specials.begin(), specials.end(), [](const auto& a, const auto& b) {
    return a.first.size() > b.first.size();
  });

  size_t pos = 0;
  size_t seg_start = 0;
  while (pos < text.size()) {
    bool matched = false;
    for (const auto& [sp, sp_id] : specials) {
      if (!sp.empty() && text.compare(pos, sp.size(), sp) == 0) {
        if (pos > seg_start) {
          auto seg = encode_segment(text.substr(seg_start, pos - seg_start));
          ids.insert(ids.end(), seg.begin(), seg.end());
        }
        ids.push_back(sp_id);
        pos += sp.size();
        seg_start = pos;
        matched = true;
        break;
      }
    }
    if (!matched) ++pos;
  }
  if (seg_start < text.size()) {
    auto seg = encode_segment(text.substr(seg_start));
    ids.insert(ids.end(), seg.begin(), seg.end());
  }
  return ids;
}

bool Tokenizer::is_special_token(int32_t id) const noexcept {
  if (id < 0 || static_cast<size_t>(id) >= token_types_.size()) return false;
  return token_types_[static_cast<size_t>(id)] == 3 ||
         token_types_[static_cast<size_t>(id)] == 4 ||
         id == bos_id_ || id == eos_id_;
}

std::optional<int32_t> Tokenizer::token_to_id(const std::string& token) const {
  auto it = token_to_id_.find(token);
  return it == token_to_id_.end() ? std::nullopt : std::optional<int32_t>(it->second);
}

const std::string& Tokenizer::id_to_token(int32_t id) const {
  static const std::string empty;
  if (id < 0 || static_cast<size_t>(id) >= id_to_token_.size()) return empty;
  return id_to_token_[static_cast<size_t>(id)];
}

std::string Tokenizer::decode_token(int32_t id, bool skip_special) const {
  if (id < 0 || static_cast<size_t>(id) >= id_to_token_.size()) return "";
  if (skip_special && is_special_token(id)) return "";
  const std::string& piece = id_to_token_[static_cast<size_t>(id)];

  if (kind_ == TokenizerKind::SentencePiece) {
    if (piece.size() == 6 && piece.rfind("<0x", 0) == 0 && piece.back() == '>') {
      unsigned int byte_val = 0;
      if (std::sscanf(piece.c_str(), "<0x%02X>", &byte_val) == 1) {
        return std::string(1, static_cast<char>(byte_val));
      }
    }
    return replace_all_copy(piece, "\xE2\x96\x81", " ");
  }

  const auto& u2b = get_byte_unicode().u2b;
  std::string out;
  out.reserve(piece.size());
  size_t pos = 0;
  while (pos < piece.size()) {
    uint32_t cp = 0;
    size_t len = 1;
    size_t before = pos;
    decode_utf8_cp(piece, pos, cp, len);
    auto it = u2b.find(cp);
    if (it != u2b.end()) {
      out.push_back(static_cast<char>(it->second));
    } else {
      out.append(piece, before, pos - before);
    }
  }
  return out;
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids, bool skip_special) const {
  std::string out;
  for (int32_t id : ids) {
    out += decode_token(id, skip_special);
  }
  return out;
}

std::string Tokenizer::apply_chat_template(const std::vector<ChatMessage>& messages,
                                           bool add_generation_prompt) const {
  std::ostringstream oss;
  const bool is_chatml =
      chat_template_.find("<|im_start|>") != std::string::npos ||
      token_to_id_.count("<|im_start|>") > 0;
  const bool is_llama3 =
      chat_template_.find("<|start_header_id|>") != std::string::npos ||
      token_to_id_.count("<|start_header_id|>") > 0;

  if (is_chatml) {
    for (const auto& m : messages) {
      oss << "<|im_start|>" << m.role << "\n" << m.content << "<|im_end|>\n";
    }
    if (add_generation_prompt) {
      oss << "<|im_start|>assistant\n";
    }
    return oss.str();
  }

  if (is_llama3) {
    for (const auto& m : messages) {
      oss << "<|start_header_id|>" << m.role << "<|end_header_id|>\n\n"
          << m.content << "<|eot_id|>";
    }
    if (add_generation_prompt) {
      oss << "<|start_header_id|>assistant<|end_header_id|>\n\n";
    }
    return oss.str();
  }

  for (const auto& m : messages) {
    oss << m.role << ": " << m.content << "\n";
  }
  if (add_generation_prompt) {
    oss << "assistant: ";
  }
  return oss.str();
}

std::string IncrementalDecoder::push_token(int32_t id) {
  pending_utf8_ += tok_.decode_token(id, skip_special_);
  size_t valid_end = 0;
  while (valid_end < pending_utf8_.size()) {
    uint8_t b = static_cast<uint8_t>(pending_utf8_[valid_end]);
    size_t need = 1;
    if (b < 0x80) need = 1;
    else if ((b & 0xE0u) == 0xC0u) need = 2;
    else if ((b & 0xF0u) == 0xE0u) need = 3;
    else if ((b & 0xF8u) == 0xF0u) need = 4;
    else {
      ++valid_end;
      continue;
    }
    if (valid_end + need > pending_utf8_.size()) break;
    valid_end += need;
  }
  std::string ready = pending_utf8_.substr(0, valid_end);
  pending_utf8_.erase(0, valid_end);
  return ready;
}

std::string IncrementalDecoder::flush() {
  std::string rest = std::move(pending_utf8_);
  pending_utf8_.clear();
  return rest;
}

}  // namespace gecko
