#include "gecko/gecko.h"
#include "gecko/generation.hpp"
#include "gecko/hardware.hpp"
#include "gecko/model_manager.hpp"
#include "gecko/server.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace {

std::string cli_json_escape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (size_t i = 0; i < s.size();) {
    unsigned char c = static_cast<unsigned char>(s[i]);
    if (c == '"') { out += "\\\""; ++i; }
    else if (c == '\\') { out += "\\\\"; ++i; }
    else if (c == '\n') { out += "\\n"; ++i; }
    else if (c == '\r') { out += "\\r"; ++i; }
    else if (c == '\t') { out += "\\t"; ++i; }
    else if (c < 0x20 || c == 0x7f) {
      char buf[8];
      std::snprintf(buf, sizeof(buf), "\\u%04x", c);
      out += buf;
      ++i;
    } else if (c < 0x80) {
      out.push_back(static_cast<char>(c));
      ++i;
    } else {
      // Only emit multi-byte UTF-8 verbatim if valid; otherwise hex-escape byte
      size_t seq_len = 0;
      if ((c & 0xE0) == 0xC0) seq_len = 2;
      else if ((c & 0xF0) == 0xE0) seq_len = 3;
      else if ((c & 0xF8) == 0xF0) seq_len = 4;
      bool valid = seq_len >= 2 && i + seq_len <= s.size();
      if (valid) {
        for (size_t k = 1; k < seq_len; ++k) {
          if ((static_cast<unsigned char>(s[i + k]) & 0xC0) != 0x80) valid = false;
        }
      }
      if (valid) {
        out.append(s, i, seq_len);
        i += seq_len;
      } else {
        char buf[8];
        std::snprintf(buf, sizeof(buf), "\\u%04x", c);
        out += buf;
        ++i;
      }
    }
  }
  return out;
}

std::atomic<bool> g_stop_server{false};
void on_sigint(int) {
  g_stop_server.store(true);
}

std::optional<int32_t> parse_threads(const char* value) {
  char* end = nullptr;
  const long parsed = std::strtol(value, &end, 10);
  if (end == value || *end != '\0' || parsed < 0 || parsed > 256) return std::nullopt;
  return static_cast<int32_t>(parsed);
}

void print_usage() {
  std::cout << "Gecko CLI — Native C++20 AI Inference Engine (LoftyTech Labs)\n"
            << "Usage:\n"
            << "  gecko hardware\n"
            << "  gecko model inspect <model.gguf>\n"
            << "  gecko run <model.gguf> --prompt \"...\" [--device auto|cpu|metal] [--threads 0|N] [--max-tokens 256] [--temp 0.0]\n"
            << "  gecko tokenize <model.gguf> --prompt \"...\"\n"
            << "  gecko logits <model.gguf> --prompt \"...\" [--device cpu|metal] [--top-k 10] [--dump-f32 path]\n"
            << "  gecko chat <model.gguf> [--device auto|cpu|metal] [--threads 0|N]\n"
            << "  gecko benchmark <model.gguf> [--device auto|cpu|metal] [--threads 0|N] [--tokens 32]\n"
            << "  gecko serve [model.gguf] [--host 127.0.0.1] [--port 8080] [--device auto|cpu|metal] [--threads 0|N]\n";
}

}  // namespace

int main(int argc, char** argv) {
  using namespace gecko;

  if (argc < 2) {
    print_usage();
    return 1;
  }

  std::string cmd = argv[1];

  if (cmd == "hardware") {
    auto inv = BackendRegistry::instance().detect_hardware();
    std::cout << "CPU: " << (inv.cpu.brand.empty() ? inv.cpu.arch : inv.cpu.brand) << "\n"
              << "Arch: " << inv.cpu.arch << "  Cores: " << inv.cpu.logical_cores
              << "  RAM: " << (inv.cpu.total_ram_bytes / (1024ull * 1024ull)) << " MB\n"
              << "SIMD: NEON=" << (inv.cpu.neon ? "yes" : "no")
              << " AVX2=" << (inv.cpu.avx2 ? "yes" : "no")
              << " FMA=" << (inv.cpu.fma ? "yes" : "no")
              << " F16C=" << (inv.cpu.f16c ? "yes" : "no")
              << " AVX512F=" << (inv.cpu.avx512f ? "yes" : "no") << "\n\nBackends:\n";
    for (const auto& d : inv.devices) {
      std::cout << "  - [" << (d.available ? "AVAILABLE" : "UNAVAILABLE") << "] "
                << d.name << " (" << device_type_name(d.device_type) << ")";
      if (d.memory_bytes > 0) {
        std::cout << "  Mem=" << (d.memory_bytes / (1024ull * 1024ull)) << " MB";
      }
      if (!d.capabilities.empty()) std::cout << "  (" << d.capabilities << ")";
      if (!d.unavailable_reason.empty()) std::cout << "\n      Reason: " << d.unavailable_reason;
      std::cout << "\n";
    }
    return 0;
  }

  if (cmd == "model" && argc >= 4 && std::string(argv[2]) == "inspect") {
    ModelManager mgr("/tmp/gecko_cli_models");
    auto res = mgr.inspect_gguf(argv[3]);
    if (!res) {
      std::cerr << "Error inspecting model: " << res.status().message << "\n";
      return 1;
    }
    const auto& r = res.value();
    std::cout << "Name:         " << r.name << "\n"
              << "Path:         " << r.path << "\n"
              << "Architecture: " << r.architecture << " (supported=" << (r.architecture_supported ? "yes" : "no") << ")\n"
              << "Quantization: " << r.quantization << "\n"
              << "Parameters:   " << r.total_params << "\n"
              << "Context Len:  " << r.context_length << "\n"
              << "File Size:    " << (r.file_size_bytes / (1024.0 * 1024.0)) << " MB\n"
              << "Fits Memory:  " << (r.fits_host_memory ? "yes" : "no") << "\n";
    if (!r.license.empty()) std::cout << "License:      " << r.license << "\n";
    return 0;
  }

  if (cmd == "run" && argc >= 3) {
    std::string model_path = argv[2];
    std::string prompt = "SELECT 1;";
    std::string device = "auto";
    int32_t threads = 0;
    int32_t max_tokens = 256;
    float temp = 0.0f;
    float repeat_penalty = 1.0f;

    for (int i = 3; i < argc; ++i) {
      std::string arg = argv[i];
      if (arg == "--prompt" && i + 1 < argc) prompt = argv[++i];
      else if (arg == "--device" && i + 1 < argc) device = argv[++i];
      else if (arg == "--threads") {
        auto value = i + 1 < argc ? parse_threads(argv[++i]) : std::nullopt;
        if (!value) { std::cerr << "--threads must be an integer from 0 to 256\n"; return 1; }
        threads = *value;
      }
      else if (arg == "--max-tokens" && i + 1 < argc) max_tokens = std::stoi(argv[++i]);
      else if (arg == "--temp" && i + 1 < argc) temp = std::stof(argv[++i]);
      else if (arg == "--repeat-penalty" && i + 1 < argc) repeat_penalty = std::stof(argv[++i]);
    }

    GenerationEngine engine;
    LoadOptions lo;
    lo.device = device;
    lo.threads = threads;
    Status st = engine.load_model(model_path, lo);
    if (!st.ok()) {
      std::cerr << "Load failed: " << st.message << "\n";
      return 1;
    }
    auto sid = engine.create_session();
    if (!sid) {
      std::cerr << "Session creation failed: " << sid.status().message << "\n";
      return 1;
    }
    SamplingParams sp;
    sp.max_tokens = max_tokens;
    sp.temperature = temp;
    sp.repeat_penalty = repeat_penalty;
    auto out = engine.generate(sid.value(), prompt, sp, [](int32_t, const std::string& piece) {
      std::cout << piece << std::flush;
      return true;
    });
    std::cout << "\n";
    if (!out) {
      std::cerr << "Generation error: " << out.status().message << "\n";
      return 1;
    }
    const auto& s = out.value().stats;
    const auto m = engine.metrics();
    std::cerr << "[gecko] prompt_toks=" << s.prompt_tokens << " gen_toks=" << s.generated_tokens
              << " ttft=" << s.ttft_ms << "ms eval_tps=" << s.eval_tps
              << " backend=" << m.device_backend
              << " gpu_ops=" << m.gpu_ops
              << " cpu_fallback_ops=" << m.cpu_fallback_ops
              << " gpu_dispatches=" << m.gpu_kernel_dispatches << "\n";
    return 0;
  }

  if (cmd == "tokenize" && argc >= 3) {
    std::string model_path = argv[2];
    std::string prompt;
    for (int i = 3; i < argc; ++i) {
      if (std::string(argv[i]) == "--prompt" && i + 1 < argc) prompt = argv[++i];
    }
    auto gf = GgufFile::open(model_path);
    if (!gf) {
      std::cerr << "GGUF open error: " << gf.status().message << "\n";
      return 1;
    }
    auto tok_res = Tokenizer::from_gguf(*gf.value());
    if (!tok_res) {
      std::cerr << "Tokenizer error: " << tok_res.status().message << "\n";
      return 1;
    }
    const auto& tok = tok_res.value();
    auto ids = tok.encode(prompt, tok.add_bos_default(), true);
    std::cout << "{\"add_bos_default\":" << (tok.add_bos_default() ? "true" : "false")
              << ",\"tokens\":[";
    for (size_t i = 0; i < ids.size(); ++i) {
      if (i > 0) std::cout << ",";
      std::cout << ids[i];
    }
    std::cout << "],\"pieces\":[";
    for (size_t i = 0; i < ids.size(); ++i) {
      if (i > 0) std::cout << ",";
      std::cout << "\"" << cli_json_escape(tok.decode_token(ids[i])) << "\"";
    }
    std::cout << "]}\n";
    return 0;
  }

  if (cmd == "logits" && argc >= 3) {
    std::string model_path = argv[2];
    std::string prompt = "SELECT 1";
    std::string device = "cpu";
    std::string dump_path;
    int top_k = 10;
    for (int i = 3; i < argc; ++i) {
      std::string arg = argv[i];
      if (arg == "--prompt" && i + 1 < argc) prompt = argv[++i];
      else if (arg == "--device" && i + 1 < argc) device = argv[++i];
      else if (arg == "--top-k" && i + 1 < argc) top_k = std::stoi(argv[++i]);
      else if (arg == "--dump-f32" && i + 1 < argc) dump_path = argv[++i];
    }
    auto model_res = TransformerModel::load_from_gguf(model_path);
    if (!model_res) {
      std::cerr << "Load error: " << model_res.status().message << "\n";
      return 1;
    }
    auto model = std::move(model_res).value();
    if (device == "metal" || device == "auto") {
      auto metal = BackendRegistry::instance().get_backend(DeviceType::Metal);
      if (metal && metal->is_available()) {
        model->set_gpu_matmul_hook(
            [metal](const Tensor& x, const Tensor& w, const Tensor* bias) {
              return metal->matmul(x, w, bias);
            },
            model->config().num_hidden_layers);
      } else if (device == "metal") {
        std::cerr << "Metal unavailable\n";
        return 1;
      }
    }
    const auto& tok = model->tokenizer();
    auto ids = tok.encode(prompt, tok.add_bos_default(), true);
    if (ids.empty() && tok.bos_id() >= 0) ids.push_back(tok.bos_id());
    const auto& cfg = model->config();
    auto kv = KVCache::create("logits", cfg.num_hidden_layers, cfg.num_key_value_heads,
                              cfg.head_dim, std::max<int64_t>(256, static_cast<int64_t>(ids.size()) + 16), DType::F32);
    if (!kv) {
      std::cerr << "KV error: " << kv.status().message << "\n";
      return 1;
    }
    auto logits_res = model->forward(ids, 0, kv.value(), 0, true);
    if (!logits_res) {
      std::cerr << "Forward error: " << logits_res.status().message << "\n";
      return 1;
    }
    const Tensor& logits = logits_res.value();
    const float* lp = logits.data_as<float>();
    const int64_t vocab = logits.numel();
    if (!dump_path.empty()) {
      std::ofstream ofs(dump_path, std::ios::binary);
      ofs.write(reinterpret_cast<const char*>(lp), static_cast<std::streamsize>(vocab * sizeof(float)));
    }
    std::vector<int32_t> order(static_cast<size_t>(vocab));
    std::iota(order.begin(), order.end(), 0);
    int k = std::min<int>(top_k, static_cast<int>(vocab));
    std::partial_sort(order.begin(), order.begin() + k, order.end(),
                      [lp](int32_t a, int32_t b) { return lp[a] > lp[b]; });
    float max_l = lp[order[0]];
    double sum_exp = 0.0;
    for (int64_t i = 0; i < vocab; ++i) sum_exp += std::exp(static_cast<double>(lp[i] - max_l));
    double min_l = max_l;
    for (int64_t i = 0; i < vocab; ++i) min_l = std::min<double>(min_l, lp[i]);

    std::cout << std::setprecision(7)
              << "{\"vocab_size\":" << vocab
              << ",\"prompt_tokens\":" << ids.size()
              << ",\"gpu_ops\":" << model->gpu_ops_executed()
              << ",\"cpu_fallback_ops\":" << model->cpu_fallback_ops_executed()
              << ",\"min_logit\":" << min_l
              << ",\"max_logit\":" << max_l
              << ",\"topk\":[";
    for (int i = 0; i < k; ++i) {
      if (i > 0) std::cout << ",";
      int32_t id = order[static_cast<size_t>(i)];
      double prob = std::exp(static_cast<double>(lp[id] - max_l)) / sum_exp;
      double lprob = std::log(std::max(prob, 1e-30));
      std::cout << "{\"id\":" << id
                << ",\"piece\":\"" << cli_json_escape(tok.decode_token(id)) << "\""
                << ",\"logit\":" << lp[id]
                << ",\"logprob\":" << lprob
                << ",\"prob\":" << prob << "}";
    }
    std::cout << "]}\n";
    return 0;
  }

  if (cmd == "chat" && argc >= 3) {
    std::string model_path = argv[2];
    std::string device = "auto";
    int32_t threads = 0;
    for (int i = 3; i < argc; ++i) {
      if (std::string(argv[i]) == "--device" && i + 1 < argc) device = argv[++i];
      else if (std::string(argv[i]) == "--threads") {
        auto value = i + 1 < argc ? parse_threads(argv[++i]) : std::nullopt;
        if (!value) { std::cerr << "--threads must be an integer from 0 to 256\n"; return 1; }
        threads = *value;
      }
    }
    GenerationEngine engine;
    Status st = engine.load_model(model_path, LoadOptions{.device = device, .threads = threads});
    if (!st.ok()) {
      std::cerr << "Load failed: " << st.message << "\n";
      return 1;
    }
    auto sid = engine.create_session().value();
    std::vector<ChatMessage> history;
    std::string line;
    std::cout << "Gecko Interactive Chat (type 'exit' to quit)\n> " << std::flush;
    while (std::getline(std::cin, line)) {
      if (line == "exit" || line == "quit") break;
      history.push_back({"user", line});
      auto res = engine.chat(sid, history, SamplingParams{}, [](int32_t, const std::string& piece) {
        std::cout << piece << std::flush;
        return true;
      });
      std::cout << "\n> " << std::flush;
      if (res) history.push_back({"assistant", res.value().text});
      else std::cerr << "[error] " << res.status().message << "\n> " << std::flush;
    }
    return 0;
  }

  if (cmd == "benchmark" && argc >= 3) {
    std::string model_path = argv[2];
    std::string device = "auto";
    int32_t threads = 0;
    int32_t gen_tokens = 32;
    for (int i = 3; i < argc; ++i) {
      std::string arg = argv[i];
      if (arg == "--device" && i + 1 < argc) device = argv[++i];
      else if (arg == "--threads") {
        auto value = i + 1 < argc ? parse_threads(argv[++i]) : std::nullopt;
        if (!value) { std::cerr << "--threads must be an integer from 0 to 256\n"; return 1; }
        threads = *value;
      }
      else if (arg == "--tokens" && i + 1 < argc) gen_tokens = std::stoi(argv[++i]);
    }
    GenerationEngine engine;
    Status st = engine.load_model(model_path, LoadOptions{.device = device, .threads = threads});
    if (!st.ok()) {
      std::cerr << "Benchmark load failed: " << st.message << "\n";
      return 1;
    }
    auto sid = engine.create_session().value();
    auto res = engine.generate(sid, "SELECT id, name FROM users ORDER BY id LIMIT 10;",
                               SamplingParams{.temperature = 0.0f, .max_tokens = gen_tokens});
    if (!res) {
      std::cerr << "Benchmark run failed: " << res.status().message << "\n";
      return 1;
    }
    const auto& s = res.value().stats;
    const auto m = engine.metrics();
    std::cout << "{\n"
              << "  \"device_backend\": \"" << m.device_backend << "\",\n"
              << "  \"threads\": " << threads << ",\n"
              << "  \"model_load_ms\": " << m.model_load_ms << ",\n"
              << "  \"prompt_tokens\": " << s.prompt_tokens << ",\n"
              << "  \"generated_tokens\": " << s.generated_tokens << ",\n"
              << "  \"ttft_ms\": " << s.ttft_ms << ",\n"
              << "  \"prompt_tps\": " << s.prompt_tps << ",\n"
              << "  \"eval_tps\": " << s.eval_tps << ",\n"
              << "  \"gpu_ops\": " << m.gpu_ops << ",\n"
              << "  \"cpu_fallback_ops\": " << m.cpu_fallback_ops << ",\n"
              << "  \"gpu_kernel_dispatches\": " << m.gpu_kernel_dispatches << ",\n"
              << "  \"gpu_cached_weight_bytes\": " << m.gpu_cached_weight_bytes << ",\n"
              << "  \"rss_bytes\": " << m.process_rss_bytes << "\n"
              << "}\n";
    return 0;
  }

  if (cmd == "serve") {
    auto engine = std::make_shared<GenerationEngine>();
    std::string model_path;
    std::string host = "127.0.0.1";
    uint16_t port = 8080;
    std::string device = "auto";
    int32_t threads = 0;
    for (int i = 2; i < argc; ++i) {
      std::string arg = argv[i];
      if (arg == "--host" && i + 1 < argc) host = argv[++i];
      else if (arg == "--port" && i + 1 < argc) port = static_cast<uint16_t>(std::stoi(argv[++i]));
      else if (arg == "--device" && i + 1 < argc) device = argv[++i];
      else if (arg == "--threads") {
        auto value = i + 1 < argc ? parse_threads(argv[++i]) : std::nullopt;
        if (!value) { std::cerr << "--threads must be an integer from 0 to 256\n"; return 1; }
        threads = *value;
      }
      else if (arg.rfind("--", 0) != 0 && model_path.empty()) model_path = arg;
    }
    if (!model_path.empty()) {
      Status st = engine->load_model(model_path, LoadOptions{.device = device, .threads = threads});
      if (!st.ok()) {
        std::cerr << "Failed to load model: " << st.message << "\n";
        return 1;
      }
    }
    GeckoHttpServer srv(engine);
    Status st = srv.start(HttpServerConfig{.host = host, .port = port});
    if (!st.ok()) {
      std::cerr << "Server failed: " << st.message << "\n";
      return 1;
    }
    std::cout << "Gecko Server listening on http://" << host << ":" << srv.bound_port() << "\n";
    std::signal(SIGINT, on_sigint);
    while (!g_stop_server.load()) {
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    srv.stop();
    return 0;
  }

  print_usage();
  return 1;
}
