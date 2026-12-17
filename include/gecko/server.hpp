#pragma once

#include "gecko/core.hpp"
#include "gecko/generation.hpp"

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <thread>

namespace gecko {

struct HttpServerConfig {
  std::string host = "127.0.0.1";
  uint16_t port = 8080;
  bool allow_remote = false;
  std::string auth_token;  // Required when allow_remote is true
};

class GeckoHttpServer {
public:
  explicit GeckoHttpServer(std::shared_ptr<GenerationEngine> engine);
  ~GeckoHttpServer();

  Status start(const HttpServerConfig& cfg);
  void stop();

  [[nodiscard]] bool is_running() const noexcept { return running_.load(); }
  [[nodiscard]] uint16_t bound_port() const noexcept { return bound_port_; }
  [[nodiscard]] const std::string& host() const noexcept { return config_.host; }

private:
  void accept_loop();
  void handle_client(int client_fd);

  std::shared_ptr<GenerationEngine> engine_;
  HttpServerConfig config_;
  int listen_fd_ = -1;
  uint16_t bound_port_ = 0;
  std::atomic<bool> running_{false};
  std::thread accept_thread_;
};

}  // namespace gecko
