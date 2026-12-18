#include "gecko/gecko.h"
#include "gecko/generation.hpp"
#include "gecko/gguf.hpp"
#include "gecko/quantization.hpp"
#include "gecko/server.hpp"
#include "gecko/sql_engine.hpp"

#include <atomic>
#include <cassert>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_fail = 0;

void verify(bool ok, const std::string& label, const std::string& msg = "") {
  if (!ok) {
    std::cerr << "[FAIL] " << label << (msg.empty() ? "" : (": " + msg)) << "\n";
    ++g_fail;
  } else {
    std::cout << "[PASS] " << label << (msg.empty() ? "" : (" (" + msg + ")")) << "\n";
  }
}

void w32(std::vector<uint8_t>& b, uint32_t v) {
  uint8_t x[4];
  std::memcpy(x, &v, 4);
  b.insert(b.end(), x, x + 4);
}
void w64(std::vector<uint8_t>& b, uint64_t v) {
  uint8_t x[8];
  std::memcpy(x, &v, 8);
  b.insert(b.end(), x, x + 8);
}
void wf32(std::vector<uint8_t>& b, float v) {
  uint8_t x[4];
  std::memcpy(x, &v, 4);
  b.insert(b.end(), x, x + 4);
}
void wstr(std::vector<uint8_t>& b, const std::string& s) {
  w64(b, s.size());
  b.insert(b.end(), s.begin(), s.end());
}
void kv_str(std::vector<uint8_t>& b, const std::string& k, const std::string& v) {
  wstr(b, k);
  w32(b, 8);
  wstr(b, v);
}
void kv_u32(std::vector<uint8_t>& b, const std::string& k, uint32_t v) {
  wstr(b, k);
  w32(b, 4);
  w32(b, v);
}
void kv_f32(std::vector<uint8_t>& b, const std::string& k, float v) {
  wstr(b, k);
  w32(b, 6);
  wf32(b, v);
}
void kv_sarr(std::vector<uint8_t>& b, const std::string& k, const std::vector<std::string>& arr) {
  wstr(b, k);
  w32(b, 9);
  w32(b, 8);
  w64(b, arr.size());
  for (const auto& s : arr) wstr(b, s);
}

struct TensorEntry {
  std::string name;
  std::vector<uint64_t> gguf_dims;
  uint32_t dtype_id;
  std::vector<uint8_t> bytes;
  uint64_t rel_off = 0;
};

TensorEntry make_f32(const std::string& name, std::vector<uint64_t> dims, float seed) {
  uint64_t n = 1;
  for (auto d : dims) n *= d;
  std::vector<uint8_t> bytes(n * 4);
  for (uint64_t i = 0; i < n; ++i) {
    float v = 0.05f * std::sin(seed + static_cast<float>(i) * 0.37f);
    std::memcpy(bytes.data() + i * 4, &v, 4);
  }
  return {name, std::move(dims), 0, std::move(bytes), 0};
}

TensorEntry make_ones(const std::string& name, uint64_t n) {
  std::vector<uint8_t> bytes(n * 4);
  for (uint64_t i = 0; i < n; ++i) {
    float v = 1.0f;
    std::memcpy(bytes.data() + i * 4, &v, 4);
  }
  return {name, {n}, 0, std::move(bytes), 0};
}

TensorEntry make_q8_0(const std::string& name, uint64_t inner_k, uint64_t outer_n, float seed) {
  std::vector<float> fp(inner_k * outer_n);
  for (size_t i = 0; i < fp.size(); ++i) {
    fp[i] = 0.07f * std::cos(seed + static_cast<float>(i) * 0.19f);
  }
  size_t row_bytes = gecko::tensor_nbytes(gecko::DType::Q8_0, static_cast<int64_t>(inner_k));
  std::vector<uint8_t> bytes(outer_n * row_bytes);
  for (uint64_t r = 0; r < outer_n; ++r) {
    auto st = gecko::quant::quantize_row_q8_0(fp.data() + r * inner_k, bytes.data() + r * row_bytes,
                                             static_cast<int64_t>(inner_k));
    assert(st.ok());
  }
  return {name, {inner_k, outer_n}, 8, std::move(bytes), 0};
}

void write_micro_gguf(const std::string& path, const std::string& arch = "qwen2", bool drop_weight = false) {
  std::vector<TensorEntry> ts;
  ts.push_back(make_q8_0("token_embd.weight", 32, 32, 1.0f));
  ts.push_back(make_ones("output_norm.weight", 32));
  for (int l = 0; l < 2; ++l) {
    std::string p = "blk." + std::to_string(l) + ".";
    float s = 2.0f + static_cast<float>(l) * 10.0f;
    ts.push_back(make_ones(p + "attn_norm.weight", 32));
    ts.push_back(make_q8_0(p + "attn_q.weight", 32, 32, s + 0.1f));
    if (!(drop_weight && l == 1)) ts.push_back(make_q8_0(p + "attn_k.weight", 32, 16, s + 0.2f));
    ts.push_back(make_q8_0(p + "attn_v.weight", 32, 16, s + 0.3f));
    ts.push_back(make_f32(p + "attn_q.bias", {32}, s + 0.4f));
    ts.push_back(make_f32(p + "attn_k.bias", {16}, s + 0.5f));
    ts.push_back(make_f32(p + "attn_v.bias", {16}, s + 0.6f));
    ts.push_back(make_q8_0(p + "attn_output.weight", 32, 32, s + 0.7f));
    ts.push_back(make_ones(p + "ffn_norm.weight", 32));
    ts.push_back(make_q8_0(p + "ffn_gate.weight", 32, 64, s + 0.8f));
    ts.push_back(make_q8_0(p + "ffn_up.weight", 32, 64, s + 0.9f));
    ts.push_back(make_q8_0(p + "ffn_down.weight", 64, 32, s + 1.0f));
  }
  uint64_t off = 0;
  for (auto& t : ts) {
    t.rel_off = off;
    uint64_t sz = t.bytes.size();
    off += (sz + 31ull) & ~31ull;
  }
  std::vector<std::string> vocab;
  for (int i = 0; i < 32; ++i) vocab.push_back("tok_" + std::to_string(i));
  vocab[0] = "<|endoftext|>";
  vocab[1] = "<|im_start|>";
  vocab[2] = "<|im_end|>";

  std::vector<uint8_t> out;
  w32(out, 0x46554747u);
  w32(out, 3);
  w64(out, ts.size());
  w64(out, 11);
  kv_str(out, "general.architecture", arch);
  kv_str(out, "general.name", "Gecko-Stress-Tiny");
  kv_u32(out, arch + ".context_length", 128);
  kv_u32(out, arch + ".embedding_length", 32);
  kv_u32(out, arch + ".block_count", 2);
  kv_u32(out, arch + ".attention.head_count", 4);
  kv_u32(out, arch + ".attention.head_count_kv", 2);
  kv_u32(out, arch + ".feed_forward_length", 64);
  kv_f32(out, arch + ".rope.freq_base", 1000000.0f);
  kv_str(out, "tokenizer.ggml.model", "gpt2");
  kv_sarr(out, "tokenizer.ggml.tokens", vocab);
  for (const auto& t : ts) {
    wstr(out, t.name);
    w32(out, static_cast<uint32_t>(t.gguf_dims.size()));
    for (auto d : t.gguf_dims) w64(out, d);
    w32(out, t.dtype_id);
    w64(out, t.rel_off);
  }
  while (out.size() % 32 != 0) out.push_back(0);
  for (const auto& t : ts) {
    out.insert(out.end(), t.bytes.begin(), t.bytes.end());
    while (out.size() % 32 != 0) out.push_back(0);
  }
  std::ofstream ofs(path, std::ios::binary);
  ofs.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
}

void write_raw_bytes(const std::string& path, const std::vector<uint8_t>& bytes) {
  std::ofstream ofs(path, std::ios::binary);
  ofs.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
}

}  // namespace

int main() {
  using namespace gecko;

  const std::string dir = (std::filesystem::temp_directory_path() / "gecko_stress_tests").string();
  std::filesystem::create_directories(dir);

  // 1. Invalid & corrupted GGUF handling
  {
    verify(!GgufFile::open(dir + "/missing.gguf").ok(), "missing_gguf_rejected");

    write_raw_bytes(dir + "/truncated.gguf", {0x47, 0x47, 0x55, 0x46, 0x03});
    verify(!GgufFile::open(dir + "/truncated.gguf").ok(), "truncated_gguf_rejected");

    write_raw_bytes(dir + "/bad_magic.gguf", {0x4a, 0x55, 0x4e, 0x4b, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0});
    verify(!GgufFile::open(dir + "/bad_magic.gguf").ok(), "bad_magic_rejected");

    std::vector<uint8_t> absurd;
    w32(absurd, 0x46554747u);
    w32(absurd, 3);
    w64(absurd, 1000000000ull);
    w64(absurd, 0);
    write_raw_bytes(dir + "/absurd_tensors.gguf", absurd);
    verify(!GgufFile::open(dir + "/absurd_tensors.gguf").ok(), "absurd_tensor_count_rejected");

    write_micro_gguf(dir + "/unsupported_arch.gguf", "falcon_unknown", false);
    auto u_res = TransformerModel::load_from_gguf(dir + "/unsupported_arch.gguf");
    verify(!u_res.ok() && u_res.status().code == ErrorCode::UnsupportedArchitecture, "unsupported_arch_error");

    write_micro_gguf(dir + "/missing_tensor.gguf", "qwen2", true);
    auto m_res = TransformerModel::load_from_gguf(dir + "/missing_tensor.gguf");
    verify(!m_res.ok(), "corrupted_missing_tensor_rejected");
  }

  // 2. OOM budget validation
  {
    GgufModelInfo giant;
    giant.file_size_bytes = 512ull * 1024ull * 1024ull * 1024ull;  // 512 GB
    giant.context_length = 32768;
    giant.block_count = 80;
    giant.head_count_kv = 8;
    giant.embedding_length = 8192;
    auto hw = BackendRegistry::instance().detect_hardware();
    auto est = InferenceScheduler::estimate_memory(giant, LoadOptions{.device = "cpu"}, hw);
    Status bst = InferenceScheduler::validate_budget(est);
    verify(!bst.ok() && bst.code == ErrorCode::OutOfMemory, "oom_budget_rejected");
  }

  // 3. Repeated load/generate/unload cycles + context overflow + concurrent sessions + cancellation
  const std::string tiny_gguf = dir + "/valid_tiny.gguf";
  write_micro_gguf(tiny_gguf, "qwen2", false);
  {
    GenerationEngine engine;
    for (int cycle = 0; cycle < 10; ++cycle) {
      Status st = engine.load_model(tiny_gguf, LoadOptions{.device = "cpu", .context_length = 64});
      verify(st.ok(), "load_cycle_" + std::to_string(cycle));
      auto s1 = engine.create_session("s1");
      verify(s1.ok(), "session_create_" + std::to_string(cycle));
      auto gen = engine.generate("s1", "tok_3 tok_4", SamplingParams{.temperature = 0.0f, .max_tokens = 4});
      verify(gen.ok() && !gen.value().token_ids.empty(), "generate_cycle_" + std::to_string(cycle));
      engine.unload_model();
      verify(!engine.is_model_loaded(), "unload_cycle_" + std::to_string(cycle));
    }

    verify(engine.load_model(tiny_gguf, LoadOptions{.device = "cpu", .context_length = 64}).ok(), "reload_for_stress");

    // Context overflow check (>64 tokens)
    auto s_ovf = engine.create_session("ovf").value();
    std::string long_prompt;
    for (int i = 0; i < 80; ++i) long_prompt += "tok_3 ";
    auto ovf_res = engine.generate(s_ovf, long_prompt, SamplingParams{.max_tokens = 4});
    verify(!ovf_res.ok() && ovf_res.status().code == ErrorCode::OutOfRange, "context_overflow_rejected");

    // Cancellation via streaming callback
    auto s_can = engine.create_session("can").value();
    int tok_seen = 0;
    auto can_res = engine.generate(s_can, "tok_5 tok_6", SamplingParams{.temperature = 0.0f, .max_tokens = 12},
                                   [&](int32_t, const std::string&) {
                                     return (++tok_seen) < 2;
                                   });
    verify(can_res.ok() && can_res.value().stats.finish_reason == "cancelled" && tok_seen == 2,
           "stream_callback_cancellation");

    // Concurrent sessions + shared-session mutex isolation check
    auto sa = engine.create_session("sess_a").value();
    auto sb = engine.create_session("sess_b").value();
    std::atomic<int> err_cnt{0};
    std::vector<std::thread> workers;
    for (int t = 0; t < 4; ++t) {
      workers.emplace_back([&, t]() {
        const std::string& sid = (t % 2 == 0) ? sa : sb;
        for (int iter = 0; iter < 5; ++iter) {
          auto g = engine.generate(sid, "tok_4 tok_5 tok_6", SamplingParams{.temperature = 0.0f, .max_tokens = 4});
          if (!g.ok()) {
            std::cerr << "  worker err: " << g.status().message << "\n";
            err_cnt.fetch_add(1);
          } else if (g.value().token_ids.empty() && g.value().stats.finish_reason != "stop") {
            std::cerr << "  worker empty finish_reason=" << g.value().stats.finish_reason << "\n";
            err_cnt.fetch_add(1);
          }
        }
      });
    }
    for (auto& w : workers) w.join();
    verify(err_cnt.load() == 0, "concurrent_session_inference", "errors=" + std::to_string(err_cnt.load()));
  }

  // 4. C ABI lifecycle + null argument safety
  {
    verify(gecko_init() == GECKO_OK, "c_api_init");
    verify(gecko_load_model(nullptr, nullptr) == GECKO_ERR_INVALID_ARG, "c_api_null_path");
    gecko_load_options_t lo{"cpu", 64, 1, 0, 1};
    verify(gecko_load_model(tiny_gguf.c_str(), &lo) == GECKO_OK, "c_api_load_tiny");
    char sid[64]{};
    verify(gecko_create_session(nullptr, sid, sizeof(sid)) == GECKO_OK, "c_api_session");
    gecko_sampling_options_t sp{0.0f, 1, 1.0f, 0.0f, 1.0f, 1, 3};
    char out[256]{};
    size_t written = 0;
    verify(gecko_generate(sid, "tok_3 tok_4", &sp, out, sizeof(out), &written) == GECKO_OK, "c_api_generate");
    gecko_metrics_t metrics{};
    verify(gecko_get_metrics(&metrics) == GECKO_OK && metrics.generated_tokens > 0, "c_api_metrics");
    verify(gecko_unload_model() == GECKO_OK, "c_api_unload");
    gecko_shutdown();
  }

  // 5. HTTP Server remote bind guard + start/stop stress
  {
    auto eng = std::make_shared<GenerationEngine>();
    GeckoHttpServer srv(eng);
    Status sec = srv.start(HttpServerConfig{.host = "0.0.0.0", .port = 0, .allow_remote = false});
    verify(!sec.ok() && sec.code == ErrorCode::SecurityViolation, "http_remote_bind_security_guard");

    Status loc = srv.start(HttpServerConfig{.host = "127.0.0.1", .port = 0});
    verify(loc.ok() && srv.bound_port() > 0, "http_ephemeral_bind_ok");
    srv.stop();
    verify(!srv.is_running(), "http_clean_stop");
  }

  // 6. SQL safety policy & destructive checks (C++ core)
  {
    std::vector<sql::SchemaTable> schema = {
        {"users", {{"id", "INTEGER", true, false, "", ""}, {"email", "TEXT", false, false, "", ""}}},
    };
    auto r1 = sql::validate_sql("SELECT id, email FROM users LIMIT 10;", schema);
    verify(r1.valid && r1.kind == sql::SqlStatementKind::Select && !r1.requires_confirmation, "sql_select_safe");
    auto r2 = sql::validate_sql("DELETE FROM users;", schema);
    verify(r2.kind == sql::SqlStatementKind::Delete && r2.missing_where_clause && r2.requires_confirmation,
           "sql_delete_missing_where_flagged");
    auto r3 = sql::validate_sql("SELECT 1; DROP TABLE users;", schema);
    verify(!r3.valid && r3.multiple_statements, "sql_multi_statement_blocked");
  }

  std::filesystem::remove_all(dir);
  return g_fail == 0 ? 0 : 1;
}
