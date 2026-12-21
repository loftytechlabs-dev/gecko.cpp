#include "gecko/gecko.h"
#include "gecko/core.hpp"
#include "gecko/generation.hpp"
#include "gecko/model_manager.hpp"
#include "gecko/server.hpp"
#include "gecko/sql_engine.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

namespace {

void w32(std::vector<uint8_t>& b, uint32_t v) { uint8_t x[4]; std::memcpy(x, &v, 4); b.insert(b.end(), x, x + 4); }
void w64(std::vector<uint8_t>& b, uint64_t v) { uint8_t x[8]; std::memcpy(x, &v, 8); b.insert(b.end(), x, x + 8); }
void wf32(std::vector<uint8_t>& b, float v) { uint8_t x[4]; std::memcpy(x, &v, 4); b.insert(b.end(), x, x + 4); }
void wstr(std::vector<uint8_t>& b, const std::string& s) { w64(b, s.size()); b.insert(b.end(), s.begin(), s.end()); }
void kv_str(std::vector<uint8_t>& b, const std::string& k, const std::string& v) { wstr(b, k); w32(b, 8); wstr(b, v); }
void kv_u32(std::vector<uint8_t>& b, const std::string& k, uint32_t v) { wstr(b, k); w32(b, 4); w32(b, v); }
void kv_sarr(std::vector<uint8_t>& b, const std::string& k, const std::vector<std::string>& a) {
  wstr(b, k); w32(b, 9); w32(b, 8); w64(b, a.size());
  for (const auto& s : a) wstr(b, s);
}

void write_test_qwen2(const std::string& path) {
  struct T { std::string name; std::vector<uint64_t> dims; std::vector<uint8_t> bytes; uint64_t off = 0; };
  auto make_f32 = [](std::string n, std::vector<uint64_t> dims, float base) {
    uint64_t cnt = 1;
    for (auto d : dims) cnt *= d;
    std::vector<uint8_t> b(cnt * 4);
    for (uint64_t i = 0; i < cnt; ++i) {
      float v = (base == 1.0f && dims.size() == 1) ? 1.0f : (0.1f * std::sin(base + static_cast<float>(i)));
      std::memcpy(b.data() + i * 4, &v, 4);
    }
    return T{std::move(n), std::move(dims), std::move(b), 0};
  };

  std::vector<T> ts;
  ts.push_back(make_f32("token_embd.weight", {16, 16}, 0.5f));
  ts.push_back(make_f32("output_norm.weight", {16}, 1.0f));
  ts.push_back(make_f32("blk.0.attn_norm.weight", {16}, 1.0f));
  ts.push_back(make_f32("blk.0.attn_q.weight", {16, 16}, 1.2f));
  ts.push_back(make_f32("blk.0.attn_k.weight", {16, 8}, 1.4f));
  ts.push_back(make_f32("blk.0.attn_v.weight", {16, 8}, 1.6f));
  ts.push_back(make_f32("blk.0.attn_q.bias", {16}, 0.2f));
  ts.push_back(make_f32("blk.0.attn_k.bias", {8}, 0.3f));
  ts.push_back(make_f32("blk.0.attn_v.bias", {8}, 0.4f));
  ts.push_back(make_f32("blk.0.attn_output.weight", {16, 16}, 1.8f));
  ts.push_back(make_f32("blk.0.ffn_norm.weight", {16}, 1.0f));
  ts.push_back(make_f32("blk.0.ffn_gate.weight", {16, 32}, 2.1f));
  ts.push_back(make_f32("blk.0.ffn_up.weight", {16, 32}, 2.3f));
  ts.push_back(make_f32("blk.0.ffn_down.weight", {32, 16}, 2.5f));

  uint64_t off = 0;
  for (auto& t : ts) { t.off = off; off = (off + t.bytes.size() + 31ull) & ~31ull; }

  std::vector<std::string> vocab = {
      "<|endoftext|>", "<|im_start|>", "<|im_end|>", "SELECT", "\xC4\xA0*", "\xC4\xA0" "FROM",
      "\xC4\xA0users", ";", "a", "b", "c", "d", "e", "f", "g", "h"
  };

  std::vector<uint8_t> out;
  w32(out, 0x46554747u); w32(out, 3); w64(out, ts.size()); w64(out, 10);
  kv_str(out, "general.architecture", "qwen2");
  kv_str(out, "general.name", "Gecko-CAPI-Test");
  kv_u32(out, "qwen2.context_length", 128);
  kv_u32(out, "qwen2.embedding_length", 16);
  kv_u32(out, "qwen2.block_count", 1);
  kv_u32(out, "qwen2.attention.head_count", 4);
  kv_u32(out, "qwen2.attention.head_count_kv", 2);
  kv_u32(out, "qwen2.feed_forward_length", 32);
  kv_str(out, "tokenizer.ggml.model", "gpt2");
  kv_sarr(out, "tokenizer.ggml.tokens", vocab);

  for (const auto& t : ts) {
    wstr(out, t.name);
    w32(out, static_cast<uint32_t>(t.dims.size()));
    for (auto d : t.dims) w64(out, d);
    w32(out, 0);
    w64(out, t.off);
  }
  while (out.size() % 32 != 0) out.push_back(0);
  for (const auto& t : ts) {
    out.insert(out.end(), t.bytes.begin(), t.bytes.end());
    while (out.size() % 32 != 0) out.push_back(0);
  }
  std::ofstream ofs(path, std::ios::binary);
  ofs.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
}

std::string http_request(uint16_t port, const std::string& req) {
#ifdef _WIN32
  WSADATA wsa{};
  assert(WSAStartup(MAKEWORD(2, 2), &wsa) == 0);
  SOCKET fd = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
  assert(fd != INVALID_SOCKET);
#else
  int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  assert(fd >= 0);
#endif
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
  assert(::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);
  assert(::send(fd, req.data(), static_cast<int>(req.size()), 0) == static_cast<int>(req.size()));
  std::string resp;
  char buf[2048];
  int n = 0;
  while ((n = ::recv(fd, buf, static_cast<int>(sizeof(buf)), 0)) > 0) {
    resp.append(buf, static_cast<size_t>(n));
  }
#ifdef _WIN32
  ::closesocket(fd);
  WSACleanup();
#else
  ::close(fd);
#endif
  return resp;
}

}  // namespace

int main() {
  using namespace gecko;

  const std::string model_path = (std::filesystem::temp_directory_path() / "gecko_m6_model.gguf").string();
  write_test_qwen2(model_path);

  // 1. C API end-to-end lifecycle & real inference
  assert(gecko_init() == GECKO_OK);
  gecko_hardware_report_t hw{};
  assert(gecko_detect_hardware(&hw) == GECKO_OK);
  assert(hw.logical_cores >= 1);

  gecko_load_options_t lo{"cpu", 128, 2, 0, 1};
  assert(gecko_load_model(model_path.c_str(), &lo) == GECKO_OK);

  gecko_model_info_t minfo{};
  assert(gecko_get_model_info(&minfo) == GECKO_OK);
  assert(minfo.loaded == 1);
  assert(std::string(minfo.architecture) == "qwen2");

  char sid[64]{};
  assert(gecko_create_session("sql_test_1", sid, sizeof(sid)) == GECKO_OK);

  gecko_sampling_options_t sp{0.0f, 10, 1.0f, 0.0f, 1.0f, 42, 4};
  char gen_buf[1024]{};
  size_t gen_len = 0;
  assert(gecko_generate(sid, "SELECT", &sp, gen_buf, sizeof(gen_buf), &gen_len) == GECKO_OK);

  gecko_metrics_t metrics{};
  assert(gecko_get_metrics(&metrics) == GECKO_OK);
  assert(metrics.prompt_tokens >= 1);
  assert(metrics.process_rss_bytes > 0);
  assert(metrics.has_gpu_utilization == 0);  // Honestly marked unavailable when OS/driver absent

  assert(gecko_destroy_session(sid) == GECKO_OK);
  gecko_unload_model();
  gecko_shutdown();

  // 2. HTTP/SSE Server Security & API checks
  auto eng = std::make_shared<GenerationEngine>();
  assert(eng->load_model(model_path, LoadOptions{.device = "cpu", .context_length = 128}).ok());

  GeckoHttpServer srv(eng);
  // Must refuse non-localhost exposure without auth token
  assert(!srv.start(HttpServerConfig{.host = "0.0.0.0", .port = 0, .allow_remote = false}).ok());
  assert(srv.start(HttpServerConfig{.host = "127.0.0.1", .port = 0}).ok());
  const uint16_t port = srv.bound_port();
  assert(port > 0);

  std::string h_resp = http_request(port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
  assert(h_resp.find("200 OK") != std::string::npos);
  assert(h_resp.find("\"modelLoaded\":true") != std::string::npos);

  const std::string invalid_load = "{\"path\":\"missing.gguf\",\"threads\":-1}";
  std::string invalid_req = "POST /gecko/models/load HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: " +
                            std::to_string(invalid_load.size()) + "\r\nConnection: close\r\n\r\n" + invalid_load;
  assert(http_request(port, invalid_req).find("400 Bad Request") != std::string::npos);

  std::string body = "{\"messages\":[{\"role\":\"user\",\"content\":\"SELECT\"}],\"max_tokens\":3,\"temperature\":0}";
  std::string chat_req = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: " +
                         std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
  std::string c_resp = http_request(port, chat_req);
  assert(c_resp.find("200 OK") != std::string::npos);
  assert(c_resp.find("\"chat.completion\"") != std::string::npos);
  srv.stop();

  // 3. ModelManager SQLite registry & real SHA-256 verification
  const std::string reg_dir = (std::filesystem::temp_directory_path() / "gecko_m6_registry").string();
  {
    ModelManager mgr(reg_dir);
    auto sha = ModelManager::compute_sha256(model_path);
    assert(sha.ok() && sha.value().size() == 64);
    auto reg = mgr.register_local_gguf(model_path);
    assert(reg.ok());
    assert(reg.value().architecture_supported == true);
    auto list = mgr.list_models();
    assert(!list.empty());
    assert(mgr.delete_model(reg.value().id, false).ok());
  }

  // 4. GeckoQL SQL Intelligence Layer (Schema selection, Prompt guard, Safety Validation)
  {
    using namespace gecko::sql;
    std::vector<SchemaTable> schema = {
        {"customers", {{"id", "INTEGER", true, false, "", ""}, {"email", "TEXT", false, false, "", ""}}},
        {"orders", {{"id", "INTEGER", true, false, "", ""}, {"customer_id", "INTEGER", false, false, "customers", "id"}, {"total", "REAL", false, false, "", ""}}},
        {"system_logs", {{"id", "INTEGER", true, false, "", ""}, {"payload", "TEXT", false, true, "", ""}}},
    };
    auto rel = select_relevant_schema("total customer orders", schema, 2);
    assert(rel.size() == 2);
    std::string prompt = build_nl_to_sql_prompt("Show orders", SqlDialect::PostgreSQL, rel);
    assert(prompt.find("PostgreSQL") != std::string::npos);
    assert(prompt.find("untrusted data") != std::string::npos);

    auto v_ok = validate_sql("SELECT id, total FROM orders WHERE total > 10;", schema);
    assert(v_ok.valid && !v_ok.requires_confirmation);

    auto v_bad_where = validate_sql("DELETE FROM orders;", schema);
    assert(!v_bad_where.valid && v_bad_where.missing_where_clause && v_bad_where.requires_confirmation);

    auto v_multi = validate_sql("SELECT * FROM orders; DROP TABLE customers;", schema);
    assert(!v_multi.valid && v_multi.multiple_statements);

    auto v_unknown = validate_sql("SELECT * FROM ghost_table;", schema);
    assert(!v_unknown.valid);
  }

  std::remove(model_path.c_str());
  std::cout << "[M6-7] All Milestone 6 & 7 tests PASSED!\n";
  return 0;
}
