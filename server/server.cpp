#include "gecko/server.hpp"

#include "gecko/hardware.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <thread>
#include <vector>

#if defined(_WIN32)
#include <winsock2.h>
#include <ws2tcpip.h>
using socklen_t = int;
#define close_socket closesocket
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#define close_socket ::close
#endif

namespace gecko {

namespace {

std::string json_escape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (unsigned char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", c);
          out += buf;
        } else {
          out.push_back(static_cast<char>(c));
        }
    }
  }
  return out;
}

// String-literal and escape-aware JSON scanner (handles nested braces inside code/SQL payloads cleanly).
size_t find_matching_brace(const std::string& s, size_t open_pos, char open_ch, char close_ch) {
  int depth = 0;
  bool in_str = false;
  for (size_t i = open_pos; i < s.size(); ++i) {
    char c = s[i];
    if (in_str) {
      if (c == '\\') {
        ++i;
        continue;
      }
      if (c == '"') in_str = false;
      continue;
    }
    if (c == '"') {
      in_str = true;
    } else if (c == open_ch) {
      ++depth;
    } else if (c == close_ch) {
      --depth;
      if (depth == 0) return i;
    }
  }
  return std::string::npos;
}

size_t find_json_key_value_start(const std::string& obj, const std::string& key) {
  bool in_str = false;
  for (size_t i = 0; i < obj.size(); ++i) {
    if (obj[i] == '"') {
      size_t end = i + 1;
      std::string parsed;
      while (end < obj.size()) {
        if (obj[end] == '\\' && end + 1 < obj.size()) {
          parsed.push_back(obj[end + 1]);
          end += 2;
          continue;
        }
        if (obj[end] == '"') break;
        parsed.push_back(obj[end]);
        ++end;
      }
      if (end < obj.size() && parsed == key) {
        size_t colon = end + 1;
        while (colon < obj.size() && std::isspace(static_cast<unsigned char>(obj[colon]))) ++colon;
        if (colon < obj.size() && obj[colon] == ':') {
          size_t v = colon + 1;
          while (v < obj.size() && std::isspace(static_cast<unsigned char>(obj[v]))) ++v;
          return v;
        }
      }
      i = end;
      in_str = false;
    } else if (obj[i] == '{' || obj[i] == '[') {
      (void)in_str;
    }
  }
  return std::string::npos;
}

std::string decode_json_string_at(const std::string& s, size_t quote_pos) {
  if (quote_pos >= s.size() || s[quote_pos] != '"') return {};
  std::string out;
  for (size_t i = quote_pos + 1; i < s.size(); ++i) {
    char c = s[i];
    if (c == '\\' && i + 1 < s.size()) {
      char n = s[++i];
      switch (n) {
        case 'n': out.push_back('\n'); break;
        case 'r': out.push_back('\r'); break;
        case 't': out.push_back('\t'); break;
        case '"': out.push_back('"'); break;
        case '\\': out.push_back('\\'); break;
        case '/': out.push_back('/'); break;
        default: out.push_back(n); break;
      }
    } else if (c == '"') {
      return out;
    } else {
      out.push_back(c);
    }
  }
  return out;
}

std::string extract_json_str(const std::string& body, const std::string& key) {
  size_t v = find_json_key_value_start(body, key);
  if (v == std::string::npos || body[v] != '"') return {};
  return decode_json_string_at(body, v);
}

std::optional<double> extract_json_num(const std::string& body, const std::string& key) {
  size_t v = find_json_key_value_start(body, key);
  if (v == std::string::npos) return std::nullopt;
  char* endptr = nullptr;
  double num = std::strtod(body.c_str() + v, &endptr);
  if (endptr == body.c_str() + v) return std::nullopt;
  return num;
}

bool extract_json_bool(const std::string& body, const std::string& key, bool def = false) {
  size_t v = find_json_key_value_start(body, key);
  if (v == std::string::npos) return def;
  if (body.compare(v, 4, "true") == 0) return true;
  if (body.compare(v, 5, "false") == 0) return false;
  return def;
}

std::vector<ChatMessage> extract_chat_messages(const std::string& body) {
  std::vector<ChatMessage> msgs;
  size_t mp = find_json_key_value_start(body, "messages");
  if (mp == std::string::npos || body[mp] != '[') return msgs;
  size_t arr_e = find_matching_brace(body, mp, '[', ']');
  if (arr_e == std::string::npos) return msgs;

  size_t cur = mp + 1;
  while (cur < arr_e) {
    while (cur < arr_e && body[cur] != '{') ++cur;
    if (cur >= arr_e) break;
    size_t obj_e = find_matching_brace(body, cur, '{', '}');
    if (obj_e == std::string::npos || obj_e > arr_e) break;
    std::string slice = body.substr(cur, obj_e - cur + 1);
    std::string role = extract_json_str(slice, "role");
    std::string content = extract_json_str(slice, "content");
    if (!role.empty()) msgs.push_back({role, content});
    cur = obj_e + 1;
  }
  return msgs;
}

bool send_all(int fd, const std::string& data) {
  size_t sent = 0;
  while (sent < data.size()) {
#if defined(_WIN32)
    int n = send(fd, data.data() + sent, static_cast<int>(data.size() - sent), 0);
#else
    ssize_t n = ::send(fd, data.data() + sent, data.size() - sent,
#if defined(MSG_NOSIGNAL)
                       MSG_NOSIGNAL
#else
                       0
#endif
    );
#endif
    if (n <= 0) return false;
    sent += static_cast<size_t>(n);
  }
  return true;
}

void send_json(int fd, int code, const char* reason, const std::string& json) {
  std::ostringstream oss;
  oss << "HTTP/1.1 " << code << " " << reason << "\r\n"
      << "Content-Type: application/json\r\n"
      << "Content-Length: " << json.size() << "\r\n"
      << "Connection: close\r\n\r\n"
      << json;
  send_all(fd, oss.str());
}

}  // namespace

GeckoHttpServer::GeckoHttpServer(std::shared_ptr<GenerationEngine> engine)
    : engine_(std::move(engine)) {}

GeckoHttpServer::~GeckoHttpServer() {
  stop();
}

Status GeckoHttpServer::start(const HttpServerConfig& cfg) {
  if (running_.load()) {
    return Status::Error(ErrorCode::InvalidArgument, "HTTP server already running");
  }
  const bool is_loopback = (cfg.host == "127.0.0.1" || cfg.host == "localhost" || cfg.host == "::1");
  if (!is_loopback && (!cfg.allow_remote || cfg.auth_token.empty())) {
    return Status::Error(ErrorCode::SecurityViolation,
                         "Refusing to expose Gecko HTTP server beyond localhost without allow_remote=true and auth_token");
  }

#if defined(_WIN32)
  WSADATA wsa;
  WSAStartup(MAKEWORD(2, 2), &wsa);
#endif

  int fd = static_cast<int>(::socket(AF_INET, SOCK_STREAM, 0));
  if (fd < 0) {
    return Status::Error(ErrorCode::IoError, "Failed to create server socket");
  }
  int yes = 1;
  ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&yes), sizeof(yes));

  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(cfg.port);
  const char* bind_ip = (cfg.host == "localhost") ? "127.0.0.1" : cfg.host.c_str();
  if (::inet_pton(AF_INET, bind_ip, &addr.sin_addr) != 1) {
    close_socket(fd);
    return Status::Error(ErrorCode::InvalidArgument, "Invalid bind IPv4 address: " + cfg.host);
  }

  if (::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
    close_socket(fd);
    return Status::Error(ErrorCode::IoError, "Failed to bind Gecko server to " + cfg.host + ":" + std::to_string(cfg.port));
  }
  if (::listen(fd, 32) != 0) {
    close_socket(fd);
    return Status::Error(ErrorCode::IoError, "listen() failed on Gecko server socket");
  }

  sockaddr_in actual{};
  socklen_t len = sizeof(actual);
  if (::getsockname(fd, reinterpret_cast<sockaddr*>(&actual), &len) == 0) {
    bound_port_ = ntohs(actual.sin_port);
  } else {
    bound_port_ = cfg.port;
  }

  config_ = cfg;
  listen_fd_ = fd;
  running_.store(true);
  accept_thread_ = std::thread(&GeckoHttpServer::accept_loop, this);
  return Status::Ok();
}

void GeckoHttpServer::stop() {
  if (!running_.exchange(false)) return;
  if (listen_fd_ >= 0) {
    close_socket(listen_fd_);
    listen_fd_ = -1;
  }
  if (accept_thread_.joinable()) {
    accept_thread_.join();
  }
}

void GeckoHttpServer::accept_loop() {
  const int listening_fd = listen_fd_;
  while (running_.load()) {
    fd_set readable;
    FD_ZERO(&readable);
    FD_SET(listening_fd, &readable);
    timeval timeout{};
    timeout.tv_usec = 200000;
    const int ready = ::select(listening_fd + 1, &readable, nullptr, nullptr, &timeout);
    if (!running_.load()) break;
    if (ready <= 0) continue;
    sockaddr_in cli{};
    socklen_t clen = sizeof(cli);
    int cfd = static_cast<int>(::accept(listening_fd, reinterpret_cast<sockaddr*>(&cli), &clen));
    if (cfd < 0) {
      if (!running_.load()) break;
      continue;
    }
#if defined(__APPLE__)
    int no_sigpipe = 1;
    ::setsockopt(cfd, SOL_SOCKET, SO_NOSIGPIPE, &no_sigpipe, sizeof(no_sigpipe));
#endif
    std::thread(&GeckoHttpServer::handle_client, this, cfd).detach();
  }
}

void GeckoHttpServer::handle_client(int client_fd) {
  std::string raw;
  char buf[4096];
  size_t content_len = 0;
  size_t header_end = std::string::npos;

  while (raw.size() < 4 * 1024 * 1024) {
#if defined(_WIN32)
    int n = ::recv(client_fd, buf, sizeof(buf), 0);
#else
    ssize_t n = ::recv(client_fd, buf, sizeof(buf), 0);
#endif
    if (n <= 0) break;
    raw.append(buf, static_cast<size_t>(n));
    if (header_end == std::string::npos) {
      header_end = raw.find("\r\n\r\n");
      if (header_end != std::string::npos) {
        std::string hdrs = raw.substr(0, header_end);
        std::string low = hdrs;
        std::transform(low.begin(), low.end(), low.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        size_t cl = low.find("content-length:");
        if (cl != std::string::npos) {
          const char* start = low.c_str() + cl + 15;
          char* endp = nullptr;
          unsigned long long v = std::strtoull(start, &endp, 10);
          if (endp != start && v <= 4ull * 1024ull * 1024ull) {
            content_len = static_cast<size_t>(v);
          }
        }
      }
    }
    if (header_end != std::string::npos && raw.size() >= header_end + 4 + content_len) {
      break;
    }
  }

  if (header_end == std::string::npos) {
    close_socket(client_fd);
    return;
  }

  std::string hdrs = raw.substr(0, header_end);
  std::string body = raw.substr(header_end + 4, std::min(content_len, raw.size() - (header_end + 4)));

  std::istringstream first_line(hdrs);
  std::string method, path;
  first_line >> method >> path;

  if (!config_.auth_token.empty()) {
    std::string expected = "Bearer " + config_.auth_token;
    if (hdrs.find(expected) == std::string::npos) {
      send_json(client_fd, 401, "Unauthorized", "{\"error\":\"Missing or invalid bearer token\"}");
      close_socket(client_fd);
      return;
    }
  }

  if (method == "GET" && path == "/health") {
    auto cfg = engine_->model_config();
    std::ostringstream js;
    js << "{\"status\":\"ok\",\"engine\":\"gecko\",\"version\":\"0.1.0\",\"modelLoaded\":"
       << (cfg ? "true" : "false") << ",\"architecture\":\""
       << (cfg ? json_escape(cfg->architecture) : "none") << "\"}";
    send_json(client_fd, 200, "OK", js.str());
  } else if (method == "GET" && (path == "/metrics" || path == "/gecko/telemetry")) {
    auto m = engine_->metrics();
    auto metal = BackendRegistry::instance().get_backend(DeviceType::Metal);
    auto bstats = (metal && metal->is_available()) ? metal->stats() : BackendStats{};
    std::ostringstream js;
    js << "{\"device_backend\":\"" << json_escape(m.device_backend) << "\","
       << "\"prompt_eval_tok_per_sec\":" << m.prompt_eval_tok_per_sec << ","
       << "\"eval_tok_per_sec\":" << m.eval_tok_per_sec << ","
       << "\"ttft_ms\":" << m.ttft_ms << ","
       << "\"total_latency_ms\":" << m.total_latency_ms << ","
       << "\"model_load_ms\":" << m.model_load_ms << ","
       << "\"context_used\":" << m.context_used << ","
       << "\"context_total\":" << m.context_total << ","
       << "\"model_memory_bytes\":" << m.model_memory_bytes << ","
       << "\"kv_cache_bytes\":" << m.kv_cache_bytes << ","
       << "\"process_rss_bytes\":" << m.process_rss_bytes << ","
       << "\"gpu_available\":" << (m.gpu_available ? "true" : "false") << ","
       << "\"gpu_memory_bytes\":" << m.gpu_memory_bytes << ","
       << "\"gpu_cached_weight_bytes\":" << bstats.cached_weight_bytes << ","
       << "\"gpu_kernel_dispatches\":" << bstats.kernel_dispatches << ","
       << "\"gpu_compute_ms\":" << bstats.total_compute_ms << ","
       << "\"gpu_ops\":" << m.gpu_ops << ","
       << "\"cpu_fallback_ops\":" << m.cpu_fallback_ops << ","
       << "\"has_gpu_utilization\":" << (m.has_gpu_utilization ? "true" : "false") << ","
       << "\"active_sessions\":" << m.active_sessions << "}";
    send_json(client_fd, 200, "OK", js.str());
  } else if (method == "GET" && path == "/gecko/hardware") {
    auto inv = BackendRegistry::instance().detect_hardware();
    std::ostringstream js;
    js << "{\"cpu\":{\"arch\":\"" << json_escape(inv.cpu.arch) << "\",\"brand\":\""
       << json_escape(inv.cpu.brand) << "\",\"cores\":" << inv.cpu.logical_cores
       << ",\"ram_bytes\":" << inv.cpu.total_ram_bytes
       << ",\"avx2\":" << (inv.cpu.avx2 ? "true" : "false")
       << ",\"neon\":" << (inv.cpu.neon ? "true" : "false") << "},\"devices\":[";
    for (size_t i = 0; i < inv.devices.size(); ++i) {
      if (i > 0) js << ",";
      const auto& d = inv.devices[i];
      js << "{\"id\":\"" << json_escape(d.id) << "\",\"type\":\"" << device_type_name(d.device_type)
         << "\",\"name\":\"" << json_escape(d.name) << "\",\"available\":"
         << (d.available ? "true" : "false") << ",\"memory_bytes\":" << d.memory_bytes
         << ",\"capabilities\":\"" << json_escape(d.capabilities) << "\"}";
    }
    js << "]}";
    send_json(client_fd, 200, "OK", js.str());
  } else if (method == "GET" && path == "/v1/models") {
    auto cfg = engine_->model_config();
    std::ostringstream js;
    js << "{\"object\":\"list\",\"data\":[";
    if (cfg) {
      js << "{\"id\":\"" << json_escape(cfg->model_name) << "\",\"object\":\"model\",\"owned_by\":\"gecko\"}";
    }
    js << "]}";
    send_json(client_fd, 200, "OK", js.str());
  } else if (method == "POST" && path == "/gecko/models/load") {
    std::string mpath = extract_json_str(body, "path");
    if (mpath.empty()) {
      send_json(client_fd, 400, "Bad Request", "{\"error\":\"Missing 'path' field\"}");
    } else {
      LoadOptions lo;
      std::string dev = extract_json_str(body, "device");
      if (!dev.empty()) lo.device = dev;
      if (auto ctx = extract_json_num(body, "context_length")) lo.context_length = static_cast<int32_t>(*ctx);
      if (auto threads = extract_json_num(body, "threads")) {
        if (!std::isfinite(*threads) || *threads < 0 || *threads > 256 || std::floor(*threads) != *threads) {
          send_json(client_fd, 400, "Bad Request", "{\"error\":\"threads must be an integer from 0 to 256\"}");
          close_socket(client_fd);
          return;
        }
        lo.threads = static_cast<int32_t>(*threads);
      }
      Status st = engine_->load_model(mpath, lo);
      if (st.ok()) send_json(client_fd, 200, "OK", "{\"loaded\":true}");
      else send_json(client_fd, 500, "Error", "{\"error\":\"" + json_escape(st.message) + "\"}");
    }
  } else if (method == "POST" && path == "/gecko/models/unload") {
    engine_->unload_model();
    send_json(client_fd, 200, "OK", "{\"loaded\":false}");
  } else if (method == "POST" && path == "/gecko/cancel") {
    std::string sid = extract_json_str(body, "session_id");
    engine_->cancel_generation(sid);
    send_json(client_fd, 200, "OK", "{\"cancelled\":true}");
  } else if (method == "POST" && (path == "/v1/chat/completions" || path == "/v1/completions" || path == "/gecko/generate")) {
    if (!engine_->is_model_loaded()) {
      send_json(client_fd, 409, "Conflict", "{\"error\":\"No GGUF model loaded in Gecko runtime\"}");
      close_socket(client_fd);
      return;
    }

    auto sess_res = engine_->create_session();
    if (!sess_res) {
      send_json(client_fd, 500, "Error", "{\"error\":\"" + json_escape(sess_res.status().message) + "\"}");
      close_socket(client_fd);
      return;
    }
    const std::string sid = sess_res.value();

    SamplingParams sp;
    if (auto t = extract_json_num(body, "temperature")) sp.temperature = static_cast<float>(*t);
    if (auto mt = extract_json_num(body, "max_tokens")) sp.max_tokens = static_cast<int32_t>(*mt);
    if (auto tk = extract_json_num(body, "top_k")) sp.top_k = static_cast<int32_t>(*tk);
    if (auto tp = extract_json_num(body, "top_p")) sp.top_p = static_cast<float>(*tp);
    if (auto rp = extract_json_num(body, "repeat_penalty")) sp.repeat_penalty = static_cast<float>(*rp);
    if (auto sd = extract_json_num(body, "seed")) sp.seed = static_cast<uint64_t>(*sd);
    const bool stream = extract_json_bool(body, "stream", false);

    std::string prompt = extract_json_str(body, "prompt");
    auto msgs = extract_chat_messages(body);

    if (stream) {
      send_all(client_fd,
               "HTTP/1.1 200 OK\r\n"
               "Content-Type: text/event-stream\r\n"
               "Cache-Control: no-cache\r\n"
               "Connection: close\r\n\r\n");
      auto cb = [client_fd](int32_t, const std::string& piece) -> bool {
        std::ostringstream chunk;
        chunk << "data: {\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\""
              << json_escape(piece) << "\"},\"finish_reason\":null}]}\n\n";
        return send_all(client_fd, chunk.str());
      };
      auto res = (!msgs.empty())
                     ? engine_->chat(sid, msgs, sp, cb)
                     : engine_->generate(sid, prompt, sp, cb);
      send_all(client_fd, "data: {\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" +
                              (res ? res.value().stats.finish_reason : std::string("error")) + "\"}]}\n\ndata: [DONE]\n\n");
    } else {
      auto res = (!msgs.empty())
                     ? engine_->chat(sid, msgs, sp, nullptr)
                     : engine_->generate(sid, prompt, sp, nullptr);
      if (!res) {
        send_json(client_fd, 500, "Error", "{\"error\":\"" + json_escape(res.status().message) + "\"}");
      } else {
        const auto& out = res.value();
        std::ostringstream js;
        js << "{\"object\":\"" << (path == "/v1/chat/completions" ? "chat.completion" : "text_completion")
           << "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\""
           << json_escape(out.text) << "\"},\"text\":\"" << json_escape(out.text)
           << "\",\"finish_reason\":\"" << out.stats.finish_reason << "\"}],"
           << "\"usage\":{\"prompt_tokens\":" << out.stats.prompt_tokens
           << ",\"completion_tokens\":" << out.stats.generated_tokens
           << ",\"total_tokens\":" << (out.stats.prompt_tokens + out.stats.generated_tokens) << "},"
           << "\"timings\":{\"eval_tps\":" << out.stats.eval_tps << ",\"prompt_tps\":" << out.stats.prompt_tps
           << ",\"ttft_ms\":" << out.stats.ttft_ms << "}}";
        send_json(client_fd, 200, "OK", js.str());
      }
    }
    (void)engine_->destroy_session(sid);
  } else {
    send_json(client_fd, 404, "Not Found", "{\"error\":\"Unknown Gecko server endpoint\"}");
  }

  close_socket(client_fd);
}

}  // namespace gecko
