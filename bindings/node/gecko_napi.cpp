#include <node_api.h>

#include "gecko/gecko.h"

#include <cstring>
#include <string>

namespace {

napi_value throw_gecko(napi_env env, const char* fallback) {
  const char* msg = gecko_last_error();
  napi_throw_error(env, nullptr, (msg && msg[0]) ? msg : fallback);
  return nullptr;
}

std::string get_str(napi_env env, napi_value v) {
  size_t len = 0;
  napi_get_value_string_utf8(env, v, nullptr, 0, &len);
  std::string out(len, '\0');
  if (len > 0) napi_get_value_string_utf8(env, v, out.data(), len + 1, &len);
  return out;
}

napi_value wrap_init(napi_env env, napi_callback_info) {
  if (gecko_init() != GECKO_OK) return throw_gecko(env, "gecko_init failed");
  napi_value undef;
  napi_get_undefined(env, &undef);
  return undef;
}

napi_value wrap_detect_hardware(napi_env env, napi_callback_info) {
  gecko_hardware_report_t hw{};
  if (gecko_detect_hardware(&hw) != GECKO_OK) return throw_gecko(env, "gecko_detect_hardware failed");
  napi_value obj;
  napi_create_object(env, &obj);
  auto set_s = [&](const char* k, const char* s) {
    napi_value v;
    napi_create_string_utf8(env, s ? s : "", NAPI_AUTO_LENGTH, &v);
    napi_set_named_property(env, obj, k, v);
  };
  auto set_b = [&](const char* k, bool b) {
    napi_value v;
    napi_get_boolean(env, b, &v);
    napi_set_named_property(env, obj, k, v);
  };
  auto set_n = [&](const char* k, double d) {
    napi_value v;
    napi_create_double(env, d, &v);
    napi_set_named_property(env, obj, k, v);
  };
  set_s("cpuArch", hw.cpu_arch);
  set_s("cpuBrand", hw.cpu_brand);
  set_n("logicalCores", hw.logical_cores);
  set_n("totalRamBytes", static_cast<double>(hw.total_ram_bytes));
  set_b("cpuAvx2", hw.cpu_avx2 != 0);
  set_b("cpuNeon", hw.cpu_neon != 0);
  set_b("metalAvailable", hw.metal_available != 0);
  set_s("metalName", hw.metal_name);
  set_n("metalMemoryBytes", static_cast<double>(hw.metal_memory_bytes));
  set_b("cudaAvailable", hw.cuda_available != 0);
  set_b("vulkanAvailable", hw.vulkan_available != 0);
  set_s("recommendedBackend", hw.recommended_backend);
  return obj;
}

napi_value wrap_load_model(napi_env env, napi_callback_info info) {
  size_t argc = 2;
  napi_value argv[2];
  napi_get_cb_info(env, info, &argc, argv, nullptr, nullptr);
  if (argc < 1) {
    napi_throw_type_error(env, nullptr, "loadModel(path, opts?) requires gguf path");
    return nullptr;
  }
  std::string path = get_str(env, argv[0]);
  std::string dev = "auto";
  gecko_load_options_t lo{"auto", 0, 0, -1, 1};
  if (argc >= 2) {
    napi_valuetype vt;
    napi_typeof(env, argv[1], &vt);
    if (vt == napi_object) {
      napi_value prop;
      if (napi_get_named_property(env, argv[1], "device", &prop) == napi_ok) {
        napi_valuetype pvt;
        napi_typeof(env, prop, &pvt);
        if (pvt == napi_string) {
          dev = get_str(env, prop);
          lo.device = dev.c_str();
        }
      }
      if (napi_get_named_property(env, argv[1], "contextLength", &prop) == napi_ok) {
        int32_t v = 0;
        if (napi_get_value_int32(env, prop, &v) == napi_ok) lo.context_length = v;
      }
      if (napi_get_named_property(env, argv[1], "threads", &prop) == napi_ok) {
        int32_t v = 0;
        if (napi_get_value_int32(env, prop, &v) == napi_ok) lo.threads = v;
      }
      if (napi_get_named_property(env, argv[1], "gpuLayers", &prop) == napi_ok) {
        int32_t v = -1;
        if (napi_get_value_int32(env, prop, &v) == napi_ok) lo.gpu_layers = v;
      }
    }
  }
  if (gecko_load_model(path.c_str(), &lo) != GECKO_OK) return throw_gecko(env, "gecko_load_model failed");
  napi_value undef;
  napi_get_undefined(env, &undef);
  return undef;
}

napi_value wrap_unload_model(napi_env env, napi_callback_info) {
  gecko_unload_model();
  napi_value undef;
  napi_get_undefined(env, &undef);
  return undef;
}

napi_value wrap_create_session(napi_env env, napi_callback_info info) {
  size_t argc = 1;
  napi_value argv[1];
  napi_get_cb_info(env, info, &argc, argv, nullptr, nullptr);
  std::string req;
  if (argc >= 1) {
    napi_valuetype vt;
    napi_typeof(env, argv[0], &vt);
    if (vt == napi_string) req = get_str(env, argv[0]);
  }
  char sid[128]{};
  if (gecko_create_session(req.empty() ? nullptr : req.c_str(), sid, sizeof(sid)) != GECKO_OK) {
    return throw_gecko(env, "gecko_create_session failed");
  }
  napi_value out;
  napi_create_string_utf8(env, sid, NAPI_AUTO_LENGTH, &out);
  return out;
}

napi_value wrap_generate(napi_env env, napi_callback_info info) {
  size_t argc = 3;
  napi_value argv[3];
  napi_get_cb_info(env, info, &argc, argv, nullptr, nullptr);
  if (argc < 2) {
    napi_throw_type_error(env, nullptr, "generate(sessionId, prompt, opts?) requires 2 args");
    return nullptr;
  }
  std::string sid = get_str(env, argv[0]);
  std::string prompt = get_str(env, argv[1]);
  gecko_sampling_options_t sp{0.0f, 40, 0.95f, 0.05f, 1.05f, 42, 256};
  if (argc >= 3) {
    napi_valuetype vt;
    napi_typeof(env, argv[2], &vt);
    if (vt == napi_object) {
      napi_value prop;
      double dv = 0;
      int32_t iv = 0;
      if (napi_get_named_property(env, argv[2], "temperature", &prop) == napi_ok &&
          napi_get_value_double(env, prop, &dv) == napi_ok) sp.temperature = static_cast<float>(dv);
      if (napi_get_named_property(env, argv[2], "maxTokens", &prop) == napi_ok &&
          napi_get_value_int32(env, prop, &iv) == napi_ok) sp.max_tokens = iv;
    }
  }
  std::string out(65536, '\0');
  size_t written = 0;
  if (gecko_generate(sid.c_str(), prompt.c_str(), &sp, out.data(), out.size(), &written) != GECKO_OK) {
    return throw_gecko(env, "gecko_generate failed");
  }
  napi_value res;
  napi_create_string_utf8(env, out.data(), written, &res);
  return res;
}

napi_value wrap_cancel(napi_env env, napi_callback_info info) {
  size_t argc = 1;
  napi_value argv[1];
  napi_get_cb_info(env, info, &argc, argv, nullptr, nullptr);
  std::string sid = (argc >= 1) ? get_str(env, argv[0]) : "";
  gecko_cancel_generation(sid.c_str());
  napi_value undef;
  napi_get_undefined(env, &undef);
  return undef;
}

napi_value wrap_destroy_session(napi_env env, napi_callback_info info) {
  size_t argc = 1;
  napi_value argv[1];
  napi_get_cb_info(env, info, &argc, argv, nullptr, nullptr);
  if (argc >= 1) gecko_destroy_session(get_str(env, argv[0]).c_str());
  napi_value undef;
  napi_get_undefined(env, &undef);
  return undef;
}

napi_value wrap_get_metrics(napi_env env, napi_callback_info) {
  gecko_metrics_t m{};
  gecko_get_metrics(&m);
  napi_value obj;
  napi_create_object(env, &obj);
  auto set_n = [&](const char* k, double d) {
    napi_value v;
    napi_create_double(env, d, &v);
    napi_set_named_property(env, obj, k, v);
  };
  auto set_b = [&](const char* k, bool b) {
    napi_value v;
    napi_get_boolean(env, b, &v);
    napi_set_named_property(env, obj, k, v);
  };
  napi_value dv;
  napi_create_string_utf8(env, m.device_backend, NAPI_AUTO_LENGTH, &dv);
  napi_set_named_property(env, obj, "deviceBackend", dv);
  set_n("promptEvalTokPerSec", m.prompt_eval_tok_per_sec);
  set_n("evalTokPerSec", m.eval_tok_per_sec);
  set_n("ttftMs", m.ttft_ms);
  set_n("totalLatencyMs", m.total_latency_ms);
  set_n("modelLoadMs", m.model_load_ms);
  set_n("generatedTokens", static_cast<double>(m.generated_tokens));
  set_n("promptTokens", static_cast<double>(m.prompt_tokens));
  set_n("contextUsed", static_cast<double>(m.context_used));
  set_n("contextTotal", static_cast<double>(m.context_total));
  set_n("modelMemoryBytes", static_cast<double>(m.model_memory_bytes));
  set_n("kvCacheBytes", static_cast<double>(m.kv_cache_bytes));
  set_n("processRssBytes", static_cast<double>(m.process_rss_bytes));
  set_n("gpuMemoryBytes", static_cast<double>(m.gpu_memory_bytes));
  set_b("gpuAvailable", m.gpu_available != 0);
  set_b("hasGpuUtilization", m.has_gpu_utilization != 0);
  set_n("activeSessions", m.active_sessions);
  return obj;
}

napi_value wrap_shutdown(napi_env env, napi_callback_info) {
  gecko_shutdown();
  napi_value undef;
  napi_get_undefined(env, &undef);
  return undef;
}

napi_value InitModule(napi_env env, napi_value exports) {
  napi_property_descriptor props[] = {
      {"init", nullptr, wrap_init, nullptr, nullptr, nullptr, napi_default, nullptr},
      {"detectHardware", nullptr, wrap_detect_hardware, nullptr, nullptr, nullptr, napi_default, nullptr},
      {"loadModel", nullptr, wrap_load_model, nullptr, nullptr, nullptr, napi_default, nullptr},
      {"unloadModel", nullptr, wrap_unload_model, nullptr, nullptr, nullptr, napi_default, nullptr},
      {"createSession", nullptr, wrap_create_session, nullptr, nullptr, nullptr, napi_default, nullptr},
      {"generate", nullptr, wrap_generate, nullptr, nullptr, nullptr, napi_default, nullptr},
      {"cancelGeneration", nullptr, wrap_cancel, nullptr, nullptr, nullptr, napi_default, nullptr},
      {"destroySession", nullptr, wrap_destroy_session, nullptr, nullptr, nullptr, napi_default, nullptr},
      {"getMetrics", nullptr, wrap_get_metrics, nullptr, nullptr, nullptr, napi_default, nullptr},
      {"shutdown", nullptr, wrap_shutdown, nullptr, nullptr, nullptr, napi_default, nullptr},
  };
  napi_define_properties(env, exports, sizeof(props) / sizeof(props[0]), props);
  return exports;
}

}  // namespace

NAPI_MODULE(NODE_GYP_MODULE_NAME, InitModule)
