#include "gecko/generation.hpp"

#include <algorithm>

namespace gecko {

Status GenerationEngine::load_model(const std::string& gguf_path, const LoadOptions& opts) {
  if (opts.threads < 0 || opts.threads > 256) {
    return Status::Error(ErrorCode::InvalidArgument, "threads must be between 0 (auto) and 256");
  }
  const double t0 = now_ms();
  auto gf_res = GgufFile::open(gguf_path);
  if (!gf_res) return gf_res.status();

  const auto hw = BackendRegistry::instance().detect_hardware();
  if (opts.device != "auto" && opts.device != "cpu") {
    auto req_backend = BackendRegistry::instance().get_backend_by_name(opts.device);
    if (!req_backend || !req_backend->is_available()) {
      std::string reason = req_backend ? req_backend->device_info().unavailable_reason : "Unknown backend";
      return Status::Error(ErrorCode::BackendUnavailable,
                           "Requested backend '" + opts.device + "' is unavailable: " + reason);
    }
  }

  auto est = InferenceScheduler::estimate_memory(gf_res.value()->info(), opts, hw);
  Status budget_st = InferenceScheduler::validate_budget(est);
  if (!budget_st.ok()) return budget_st;

  auto model_res = TransformerModel::load_from_gguf(gguf_path);
  if (!model_res) return model_res.status();
  auto model = std::move(model_res).value();

  auto selected_backend = BackendRegistry::instance().get_backend(est.selected_device);
  if (selected_backend && selected_backend->is_available() &&
      est.selected_device != DeviceType::CPU && est.recommended_gpu_layers > 0) {
    model->set_gpu_matmul_hook(
        [selected_backend](const Tensor& x, const Tensor& w, const Tensor* bias) {
          return selected_backend->matmul(x, w, bias);
        },
        est.recommended_gpu_layers);
  }

  const double load_ms = now_ms() - t0;

  std::lock_guard<std::mutex> lock(engine_mutex_);
  sessions_.clear();
  model_ = std::move(model);
  load_opts_ = opts;
  int32_t model_ctx = static_cast<int32_t>(model_->config().context_length);
  effective_ctx_len_ = opts.context_length > 0 ? std::min(opts.context_length, model_ctx) : model_ctx;

  telemetry_.reset();
  uint64_t gpu_mem = 0;
  bool gpu_avail = false;
  for (const auto& d : hw.devices) {
    if (d.device_type == est.selected_device && d.available && d.device_type != DeviceType::CPU) {
      gpu_avail = true;
      gpu_mem = d.memory_bytes;
    }
  }
  telemetry_.set_device_info(device_type_name(est.selected_device), gpu_avail, gpu_mem);
  telemetry_.set_model_loaded(load_ms, gf_res.value()->info().file_size_bytes, effective_ctx_len_);
  return Status::Ok();
}

void GenerationEngine::unload_model() {
  std::lock_guard<std::mutex> lock(engine_mutex_);
  for (auto& [id, sess] : sessions_) {
    sess->cancelled.store(true);
  }
  sessions_.clear();
  model_.reset();
  if (auto metal = BackendRegistry::instance().get_backend(DeviceType::Metal)) {
    metal->reset_caches();
  }
  telemetry_.reset();
}

bool GenerationEngine::is_model_loaded() const {
  std::lock_guard<std::mutex> lock(engine_mutex_);
  return model_ != nullptr;
}

Expected<std::string> GenerationEngine::create_session(const std::string& custom_id) {
  std::lock_guard<std::mutex> lock(engine_mutex_);
  if (!model_) {
    return Status::Error(ErrorCode::InvalidArgument, "No model loaded");
  }
  std::string sid = custom_id.empty() ? ("sess_" + std::to_string(next_session_seq_++)) : custom_id;
  if (sessions_.count(sid) > 0) {
    return sid;
  }
  const auto& cfg = model_->config();
  auto cache_res = KVCache::create(sid, cfg.num_hidden_layers, cfg.num_key_value_heads,
                                   cfg.head_dim, effective_ctx_len_, DType::F32);
  if (!cache_res) return cache_res.status();
  auto sess = std::make_shared<SessionState>(std::move(cache_res).value());
  sessions_.emplace(sid, sess);

  uint64_t total_kv = 0;
  for (const auto& [k, v] : sessions_) total_kv += v->cache.memory_bytes();
  telemetry_.set_sessions(static_cast<uint32_t>(sessions_.size()), 0, total_kv, 0);
  return sid;
}

Status GenerationEngine::destroy_session(const std::string& session_id) {
  std::lock_guard<std::mutex> lock(engine_mutex_);
  auto it = sessions_.find(session_id);
  if (it == sessions_.end()) {
    return Status::Error(ErrorCode::NotFound, "Session not found: " + session_id);
  }
  it->second->cancelled.store(true);
  sessions_.erase(it);
  uint64_t total_kv = 0;
  for (const auto& [k, v] : sessions_) total_kv += v->cache.memory_bytes();
  telemetry_.set_sessions(static_cast<uint32_t>(sessions_.size()), 0, total_kv, 0);
  return Status::Ok();
}

Status GenerationEngine::clear_session(const std::string& session_id) {
  std::shared_ptr<SessionState> sess;
  {
    std::lock_guard<std::mutex> lock(engine_mutex_);
    auto it = sessions_.find(session_id);
    if (it == sessions_.end()) {
      return Status::Error(ErrorCode::NotFound, "Session not found: " + session_id);
    }
    sess = it->second;
  }
  std::lock_guard<std::mutex> slock(sess->session_mutex);
  sess->cache.clear();
  return Status::Ok();
}

Expected<GenerationOutput> GenerationEngine::generate(const std::string& session_id,
                                                      const std::string& prompt,
                                                      const SamplingParams& params,
                                                      TokenStreamCallback stream_cb) {
  std::shared_ptr<TransformerModel> model;
  std::shared_ptr<SessionState> sess;
  LoadOptions opts;
  {
    std::lock_guard<std::mutex> lock(engine_mutex_);
    if (!model_) {
      return Status::Error(ErrorCode::InvalidArgument, "No model loaded in GenerationEngine");
    }
    auto it = sessions_.find(session_id);
    if (it == sessions_.end()) {
      return Status::Error(ErrorCode::NotFound, "Invalid session_id: " + session_id);
    }
    model = model_;
    sess = it->second;
    opts = load_opts_;
    sess->cancelled.store(false);
  }
  std::lock_guard<std::mutex> slock(sess->session_mutex);

  const auto& tok = model->tokenizer();
  std::vector<int32_t> prompt_ids = tok.encode(prompt, tok.add_bos_default(), true);
  if (prompt_ids.empty() && tok.bos_id() >= 0) {
    prompt_ids.push_back(tok.bos_id());
  }
  if (prompt_ids.empty()) {
    return Status::Error(ErrorCode::InvalidArgument, "Encoded prompt produced 0 tokens");
  }
  if (static_cast<int64_t>(prompt_ids.size()) >= sess->cache.max_seq_len()) {
    return Status::Error(ErrorCode::OutOfRange, "Prompt exceeds configured context window");
  }

  // Intra-session prompt prefix caching (never crosses sessions)
  // Always keep at least 1 uncached tail token so prefill computes fresh logits.
  int64_t reuse_pos = sess->cache.prefix_match_len(prompt_ids);
  if (reuse_pos >= static_cast<int64_t>(prompt_ids.size())) {
    reuse_pos = static_cast<int64_t>(prompt_ids.size()) - 1;
  }
  if (reuse_pos > 0) {
    (void)sess->cache.truncate(reuse_pos);
  } else {
    sess->cache.clear();
    reuse_pos = 0;
  }

  std::vector<int32_t> to_prefill(prompt_ids.begin() + reuse_pos, prompt_ids.end());
  const double t_start = now_ms();
  auto prefill_res = model->forward(to_prefill, reuse_pos, sess->cache, opts.threads, opts.use_simd);
  if (!prefill_res) return prefill_res.status();
  const double t_prefill_end = now_ms();
  const double prefill_ms = t_prefill_end - t_start;

  Sampler sampler(params);
  IncrementalDecoder inc_dec(tok, true);
  std::vector<int32_t> history = prompt_ids;
  std::vector<int32_t> generated_ids;
  std::string out_text;

  Tensor cur_logits = std::move(prefill_res).value();
  int64_t cur_pos = static_cast<int64_t>(prompt_ids.size());
  double ttft_ms = prefill_ms;
  std::string finish_reason = "length";

  auto is_stop_id = [&](int32_t id) {
    for (int32_t st : params.stop_token_ids) if (st == id) return true;
    for (int32_t st : tok.stop_token_ids()) if (st == id) return true;
    return false;
  };

  for (int32_t step = 0; step < params.max_tokens; ++step) {
    if (sess->cancelled.load()) {
      finish_reason = "cancelled";
      break;
    }
    if (cur_pos >= sess->cache.max_seq_len()) {
      finish_reason = "length";
      break;
    }

    auto samp_res = sampler.sample(cur_logits, history);
    if (!samp_res) return samp_res.status();
    const int32_t next_id = samp_res.value().token_id;

    if (step == 0) {
      ttft_ms = now_ms() - t_start;
    }

    if (is_stop_id(next_id)) {
      finish_reason = "stop";
      break;
    }

    generated_ids.push_back(next_id);
    history.push_back(next_id);

    std::string piece = inc_dec.push_token(next_id);
    out_text += piece;
    if (check_stop_sequences(out_text, params.stop_sequences)) {
      finish_reason = "stop";
      break;
    }
    if (stream_cb && !piece.empty()) {
      if (!stream_cb(next_id, piece)) {
        finish_reason = "cancelled";
        break;
      }
    }

    if (step + 1 < params.max_tokens && cur_pos < sess->cache.max_seq_len()) {
      auto step_res = model->forward({next_id}, cur_pos, sess->cache, opts.threads, opts.use_simd);
      if (!step_res) return step_res.status();
      cur_logits = std::move(step_res).value();
      ++cur_pos;
    }
  }

  std::string tail = inc_dec.flush();
  if (!tail.empty() && finish_reason != "cancelled") {
    out_text += tail;
    if (stream_cb) (void)stream_cb(-1, tail);
  }
  sess->cache.record_prompt_tokens(history);

  const double t_end = now_ms();
  const double decode_ms = std::max(0.0, t_end - t_prefill_end);
  GenerationOutput out;
  out.text = std::move(out_text);
  out.token_ids = std::move(generated_ids);
  out.stats.prompt_tokens = to_prefill.size();
  out.stats.generated_tokens = out.token_ids.size();
  out.stats.ttft_ms = ttft_ms;
  out.stats.prefill_ms = prefill_ms;
  out.stats.decode_ms = decode_ms;
  out.stats.total_ms = t_end - t_start;
  out.stats.prompt_tps = prefill_ms > 0.0 ? (static_cast<double>(to_prefill.size()) * 1000.0 / prefill_ms) : 0.0;
  out.stats.eval_tps = decode_ms > 0.0 ? (static_cast<double>(out.token_ids.size()) * 1000.0 / decode_ms) : 0.0;
  out.stats.finish_reason = finish_reason;

  telemetry_.record_generation(to_prefill.size(), out.token_ids.size(), prefill_ms, decode_ms, ttft_ms);
  uint32_t active_cnt = 0;
  uint64_t total_kv = 0;
  {
    std::lock_guard<std::mutex> lock(engine_mutex_);
    active_cnt = static_cast<uint32_t>(sessions_.size());
    for (const auto& [k, v] : sessions_) total_kv += v->cache.memory_bytes();
  }
  telemetry_.set_sessions(active_cnt, 0, total_kv, cur_pos);
  BackendStats bstats;
  if (auto metal = BackendRegistry::instance().get_backend(DeviceType::Metal); metal && metal->is_available()) {
    bstats = metal->stats();
  }
  telemetry_.set_backend_ops(model->gpu_ops_executed(), model->cpu_fallback_ops_executed(),
                             bstats.cached_weight_bytes, bstats.kernel_dispatches, bstats.total_compute_ms);
  return out;
}

Expected<GenerationOutput> GenerationEngine::chat(const std::string& session_id,
                                                  const std::vector<ChatMessage>& messages,
                                                  const SamplingParams& params,
                                                  TokenStreamCallback stream_cb) {
  std::shared_ptr<TransformerModel> model;
  {
    std::lock_guard<std::mutex> lock(engine_mutex_);
    model = model_;
  }
  if (!model) {
    return Status::Error(ErrorCode::InvalidArgument, "No model loaded");
  }
  std::string formatted = model->tokenizer().apply_chat_template(messages, true);
  return generate(session_id, formatted, params, std::move(stream_cb));
}

void GenerationEngine::cancel_generation(const std::string& session_id) {
  std::lock_guard<std::mutex> lock(engine_mutex_);
  if (session_id.empty()) {
    for (auto& [k, v] : sessions_) v->cancelled.store(true);
    return;
  }
  auto it = sessions_.find(session_id);
  if (it != sessions_.end()) it->second->cancelled.store(true);
}

std::optional<ModelConfig> GenerationEngine::model_config() const {
  std::lock_guard<std::mutex> lock(engine_mutex_);
  return model_ ? std::optional<ModelConfig>(model_->config()) : std::nullopt;
}

std::optional<GgufModelInfo> GenerationEngine::gguf_info() const {
  std::lock_guard<std::mutex> lock(engine_mutex_);
  return model_ ? std::optional<GgufModelInfo>(model_->gguf_info()) : std::nullopt;
}

RuntimeTelemetry GenerationEngine::metrics() const {
  return telemetry_.snapshot();
}

const Tokenizer* GenerationEngine::tokenizer() const {
  std::lock_guard<std::mutex> lock(engine_mutex_);
  return model_ ? &model_->tokenizer() : nullptr;
}

}  // namespace gecko
