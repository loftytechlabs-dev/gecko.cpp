# Gecko Build, Native API & Integration Guide

## 1. Public C ABI (`include/gecko/gecko.h`)

All public symbols use C linkage with strict null/bounds validation and thread-safe lifecycle management:

- `gecko_init()` / `gecko_shutdown()`
- `gecko_detect_hardware(gecko_hardware_report_t*)`
- `gecko_load_model(const char* gguf_path, const gecko_load_options_t*)`
- `gecko_unload_model()`
- `gecko_create_session(const char* requested_id, char* out_id, size_t cap)`
- `gecko_generate(...)` / `gecko_generate_stream(..., gecko_stream_callback_t, void*)`
- `gecko_cancel_generation(const char* session_id)`
- `gecko_get_model_info(gecko_model_info_t*)`
- `gecko_get_metrics(gecko_metrics_t*)`
- `gecko_destroy_session(const char* session_id)`

## 2. Node.js & Electron Integration

When `node_api.h` is found at CMake configure time, `build/gecko_node.node` is compiled automatically.
- TypeScript definitions: `bindings/node/index.d.ts`
- Loader wrapper: `bindings/node/index.js`
- Alternatively, run Gecko as an isolated localhost worker via `./build/gecko serve --host 127.0.0.1 --port 11472` (never invoke native inference inside an Electron renderer process).

## 3. HTTP/SSE Server Endpoints (`gecko serve`)

Binds strictly to `127.0.0.1` by default (non-loopback bindings require `allow_remote = true` and bearer `auth_token`):
- `GET /health`
- `GET /metrics`
- `GET /v1/models`
- `POST /v1/chat/completions` (supports `"stream": true` OpenAI SSE)
- `POST /v1/completions`
- `POST /gecko/models/load`
- `POST /gecko/models/unload`
- `POST /gecko/generate`
- `POST /gecko/cancel`
- `GET /gecko/hardware`
- `GET /gecko/telemetry`
