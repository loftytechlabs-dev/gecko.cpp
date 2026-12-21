<div align="center">

<img src="assets/logo.png" alt="gecko.cpp Logo" width="112" />

# gecko.cpp

**Native C++20 AI Inference Engine by Lofty Tech Labs**

*Intelligence at the hardware level — independent transformer execution, zero external ML runtime dependencies.*

<p>
  <img src="https://img.shields.io/badge/C%2B%2B-20-10B981?style=flat-square&logo=cplusplus&logoColor=white" alt="C++20" />
  <img src="https://img.shields.io/badge/Build-CMake-111312?style=flat-square&logo=cmake&logoColor=white" alt="CMake" />
  <img src="https://img.shields.io/badge/Apple_Silicon_%26_Intel-Metal_GPU-0D9488?style=flat-square&logo=apple&logoColor=white" alt="Metal GPU" />
  <img src="https://img.shields.io/badge/SIMD-AVX2_%7C_NEON_%7C_Accelerate-111312?style=flat-square" alt="SIMD" />
  <img src="https://img.shields.io/badge/API-C_ABI_%7C_Node--API_%7C_Python_%7C_SSE-10B981?style=flat-square" alt="APIs" />
  <img src="https://img.shields.io/badge/Tests-7%2F7_CTest_%2B_ASan-10B981?style=flat-square" alt="Tests 7/7" />
  <img src="https://img.shields.io/badge/License-MIT-374151?style=flat-square" alt="MIT License" />
</p>

[![Gecko Cross-Platform CI](https://github.com/loftytechlabs-dev/gecko.cpp/actions/workflows/build.yml/badge.svg?branch=main)](https://github.com/loftytechlabs-dev/gecko.cpp/actions/workflows/build.yml)

[Overview](#overview) · [Architecture](#architecture) · [Capabilities](#capabilities--hardware-matrix) · [Quick Start](#cli-quick-start) · [APIs & Bindings](#apis--language-bindings) · [Benchmarks](#verified-benchmarks--numerical-parity) · [Build](#building-from-source)

</div>

---

## Overview

**`gecko.cpp`** is a standalone, cross-platform **C++20** neural network inference runtime engineered by **Lofty Tech Labs**. It loads pretrained GGUF models via zero-copy OS memory mapping, executes quantized transformer layers directly on CPU SIMD (`AVX2 + FMA + F16C`, `ARM NEON`), Apple Accelerate, and **Apple Metal** GPU shaders, and exposes a stable C ABI alongside **Node-API**, **Python `ctypes`**, **CLI**, and an **OpenAI-compatible HTTP/SSE server**.

`gecko.cpp` powers **[GeckoQL](https://github.com/loftytechlabs-dev/GeckoQL)** (our local-first AI SQL workspace) and is built as a reusable C++ library with **zero runtime dependencies** on `llama.cpp`, `GGML`, `Ollama`, `MLX`, `ONNX Runtime`, `PyTorch`, or `TensorFlow`.

### Design Principles

- **Zero External Inference Dependencies** — Tensor operations, GGUF v2/v3 parsing, BPE tokenization, dequantization, KV cache, attention, and samplers are independently implemented in C++20 and Objective-C++ / Metal.
- **Zero-Copy GGUF Memory Mapping** — Validates headers, alignment, tensor offsets, and integer overflow bounds before mapping weights directly from disk without duplicating multi-gigabyte buffers.
- **Unified Quantized Math** — Evaluates `F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q4_K`, `Q5_K`, and `Q6_K` blocks directly on CPU rather than inflating whole models into FP32. Metal projection kernels cover the formats listed in the capability table.
- **Measured Fallbacks, No Fake Telemetry** — Every token comes from model forward passes. Unsupported GPU projection formats fall back to CPU and increment `cpu_fallback_ops`; unsupported devices and architectures fail explicitly. Throughput, TTFT, RSS, and VRAM numbers come from live engine counters.
- **Safety-First SQL Intelligence (`gecko::sql`)** — Schema-aware table selection, SQL dialect prompting (`PostgreSQL`, `MySQL`, `SQLite`, `MSSQL`, `DuckDB`), and literal/comment-safe validation (`validate_sql`) isolate model generation from execution policy.

---

## Architecture

<div align="center">
  <img src="assets/architecture.png" alt="gecko.cpp Architecture Diagram" width="100%" />
</div>

### Core Subsystems

| Layer | Directory | Responsibility |
| :--- | :--- | :--- |
| **Tensor & Memory** | [`src/tensor/`](src/tensor/), [`src/memory/`](src/memory/) | Strided non-contiguous `Tensor` views, 64-byte aligned allocators, reference-counted storage, buffer pooling |
| **Model Formats** | [`src/formats/gguf/`](src/formats/gguf/), [`src/formats/safetensors/`](src/formats/safetensors/) | Bounds-checked GGUF v2/v3 binary parser, OS `mmap` weight loader, SafeTensors header & tensor reader |
| **Quantization Engine** | [`src/quantization/`](src/quantization/) | Block-wise dequantization and fused `AVX2 + FMA + F16C` / `NEON` / Metal kernels for `F32`–`Q6_K` |
| **Tokenizer** | [`src/tokenizer/`](src/tokenizer/) | Unicode-aware BPE (GPT-2 / Qwen2 single-digit & punctuation pre-tokenization), incremental UTF-8 streaming, ChatML & Llama-3 templates |
| **Transformer & Attention** | [`src/transformer/`](src/transformer/), [`src/attention/`](src/attention/), [`src/models/`](src/models/) | Causal Grouped-Query Attention (GQA), NeoX & Interleaved RoPE, RMSNorm, SwiGLU FFN, model architecture registry |
| **KV Cache & Generation** | [`src/cache/`](src/cache/), [`src/sampling/`](src/sampling/), [`src/generation/`](src/generation/) | Per-layer session-isolated KV cache with prefix reuse, split prefill/decode loops, Greedy / Temp / Top-k / Top-p / Min-p & repetition penalties |
| **Hardware & Scheduler** | [`src/hardware/`](src/hardware/), [`shaders/metal/`](shaders/metal/), [`src/scheduler/`](src/scheduler/) | Persistent thread pool, Apple Metal GPU buffer/command queue cache, hardware discovery, memory-budget-aware scheduling |
| **SQL Intelligence** | [`src/sql/`](src/sql/) | Relevant schema ranking (`select_relevant_schema`), multi-dialect prompt builders, SQL safety & missing-`WHERE` validation |
| **API & Server** | [`src/api/`](src/api/), [`server/`](server/), [`cli/`](cli/) | C ABI (`include/gecko/gecko.h`), raw socket OpenAI + native HTTP/SSE server, standalone CLI & benchmark suite |

---

## Capabilities & Hardware Matrix

`gecko.cpp` strictly distinguishes between verified production paths and progressive backends:

| Capability / Backend | Status | Details |
| :--- | :--- | :--- |
| **CPU Reference + Thread Pool** | CI verified on macOS, Linux, Windows | Portable scalar path and persistent workers; `--threads N` selects the CPU worker count (0 = auto) |
| **CPU SIMD (`AVX2` + `FMA` + `F16C` / `NEON`)** | Verified | Fused quantized dot-product kernels (`Q8_0`, `Q4_K`, `Q6_K`) + Apple Accelerate `cblas_sgemm` on macOS |
| **Apple Metal GPU** | Benchmarked on Radeon Pro 5300M | Projection kernels for `F32`, `F16`, `Q8_0`, `Q4_K`, `Q6_K` with cached VRAM weight residency; `Q5_K` projections use reported CPU fallback |
| **GGUF Architectures** | Verified | `Qwen2` / `Qwen2.5-Coder` (`0.5B`–`3B+`), `Llama` / `SmolLM2` (`135M+`), `Mistral` GQA topologies |
| **NVIDIA CUDA & Vulkan** | Progressive | Native probes report exact device/driver availability without fake operational claims; compute shaders in progress |

There are **no Radeon AI PRO R9700 results** yet. Gecko has no ROCm inference backend, and its Vulkan path does not execute model kernels. On an R9700 host, `--device auto` currently selects CPU inference; explicitly requesting an unavailable GPU backend fails.

---

## CLI Quick Start

Build the CLI, then download the model and quantization combinations used in our benchmarks. The [`hf` command](https://huggingface.co/docs/huggingface_hub/guides/cli) comes with `huggingface_hub`:

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j
python3 -m pip install -U huggingface_hub
mkdir -p models
hf download Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF qwen2.5-coder-1.5b-instruct-q4_k_m.gguf --local-dir models
hf download bartowski/SmolLM2-135M-Instruct-GGUF SmolLM2-135M-Instruct-Q8_0.gguf --local-dir models
```

The model files are hosted by [Qwen](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF/blob/main/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf) and [bartowski](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/blob/main/SmolLM2-135M-Instruct-Q8_0.gguf). On Windows, the CLI binary is `build/Release/gecko.exe` with the default CMake generator.

Once built, the `gecko` binary executes local inspection, streaming inference, benchmarking, and server hosting:

```bash
# Detect CPU cores, SIMD ISA (AVX2/NEON), RAM, and Metal VRAM
./build/gecko hardware

# Inspect GGUF metadata, tensor layout, quantization mix, and memory estimate
./build/gecko model inspect ./models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf

# Execute local single-turn inference on Metal GPU or CPU
./build/gecko run ./models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf \
  --prompt "Write a PostgreSQL query finding top 5 customers by spend." \
  --device cpu --threads 8 \
  --max-tokens 256 \
  --temp 0.0

# Interactive multi-turn terminal chat (maintains session KV cache)
./build/gecko chat ./models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf --device auto --threads 8

# Inspect exact token IDs or compare top-k / raw FP32 logits between CPU and Metal
./build/gecko tokenize ./models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf --prompt "SELECT * FROM orders;"
./build/gecko logits ./models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf --prompt "SELECT" --device cpu --top-k 10

# Measure real prefill & decode throughput
./build/gecko benchmark ./models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf --device cpu --threads 8 --tokens 32
```

`--threads 0` (default) uses up to 12 logical cores; explicit values from 1 to 256 are supported. On an 8-core machine, compare `--threads 4`, `8`, and `12` with the same model and prompt. The best setting depends on CPU topology and memory bandwidth; Metal projection kernels do not use this CPU setting.

### Local OpenAI-Compatible & Native HTTP Server

```bash
./build/gecko serve ./models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf \
  --host 127.0.0.1 \
  --port 8080 \
  --device auto --threads 8
```

Supported endpoints on `127.0.0.1:8080` (binds localhost by default):

- `GET /health` & `GET /metrics` — Engine status, loaded model metadata, TTFT, prefill/decode tok/s, RSS, and GPU VRAM counters
- `GET /v1/models`, `POST /v1/completions`, `POST /v1/chat/completions` — Standard OpenAI payloads with Server-Sent Events (`stream: true`)
- `POST /gecko/models/load`, `POST /gecko/models/unload`, `POST /gecko/generate`, `POST /gecko/cancel`, `GET /gecko/hardware`, `GET /gecko/telemetry` — Direct native engine control

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "local",
    "messages": [{"role": "user", "content": "Explain SQL LEFT JOIN vs INNER JOIN concisely."}],
    "temperature": 0.0,
    "max_tokens": 128,
    "stream": true
  }'
```

---

## APIs & Language Bindings

### C ABI (`include/gecko/gecko.h`)

Embed `libgecko.dylib` / `libgecko.so` / `gecko.dll` directly in C, C++, Rust, or Swift applications using the stable C interface:

```c
#include "gecko/gecko.h"
#include <stdio.h>

int main(void) {
  if (gecko_init() != GECKO_OK) return 1;

  gecko_hardware_report_t hw;
  gecko_detect_hardware(&hw);
  printf("Backend: %s (%s)\n", hw.recommended_backend, hw.cpu_brand);

  gecko_load_options_t load_opts = {
    .device = "auto",
    .context_length = 4096,
    .threads = 0,
    .gpu_layers = -1,
    .use_simd = 1
  };
  if (gecko_load_model("./models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf", &load_opts) == GECKO_OK) {
    char session_id[64] = {0};
    gecko_create_session(NULL, session_id, sizeof(session_id));

    gecko_sampling_options_t samp = {
      .temperature = 0.0f, .top_k = 40, .top_p = 0.95f,
      .min_p = 0.05f, .repeat_penalty = 1.05f, .seed = 42, .max_tokens = 128
    };
    char out[16384] = {0};
    size_t written = 0;
    gecko_generate(session_id, "SELECT * FROM users;", &samp, out, sizeof(out), &written);
    printf("%.*s\n", (int)written, out);

    gecko_destroy_session(session_id);
    gecko_unload_model();
  }

  gecko_shutdown();
  return 0;
}
```

### Node.js / Electron (`bindings/node`)

Typed Native Addon (`gecko_node.node` with full TypeScript definitions in [`bindings/node/index.d.ts`](bindings/node/index.d.ts)):

```ts
import { loadGeckoAddon } from './bindings/node/index.js';

const gecko = loadGeckoAddon();
gecko.init();

const hw = gecko.detectHardware();
console.log(hw.recommendedBackend, hw.metalAvailable ? hw.metalName : hw.cpuBrand);

gecko.loadModel('./models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf', {
  device: 'auto',
  contextLength: 4096,
  threads: 8,
  useSimd: true,
});

const sid = gecko.createSession();
const sql = gecko.generate(sid, 'Count active orders grouped by status', {
  temperature: 0.0,
  maxTokens: 128,
});
console.log(sql, gecko.getMetrics());

gecko.destroySession(sid);
gecko.unloadModel();
gecko.shutdown();
```

### Python (`bindings/python/gecko.py`)

Zero-dependency `ctypes` wrapper targeting `libgecko`:

```python
from bindings.python.gecko import GeckoRuntime

rt = GeckoRuntime()
hw = rt.detect_hardware()
print(f"CPU={hw.cpu_brand.decode()} | Recommended={hw.recommended_backend.decode()}")

rt.load_model("./models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf", device="auto", context_length=4096, threads=8)
sid = rt.create_session()
print(rt.generate(sid, "Explain B-Tree indexes in two sentences.", max_tokens=96, temperature=0.0))
rt.shutdown()
```

---

## Verified Benchmarks & Numerical Parity

<div align="center">
  <img src="assets/benchmarks.png" alt="gecko.cpp Verified Benchmarks and Correctness" width="100%" />
</div>

All numbers below are reproducible measurements recorded in [`GECKO_VALIDATION_REPORT.md`](GECKO_VALIDATION_REPORT.md) and [`benchmarks/results/real_bench.json`](benchmarks/results/real_bench.json) on consumer hardware (**Intel Core i7-9750H**, 12 threads, 16 GB RAM, AVX2/FMA/F16C + **AMD Radeon Pro 5300M** with 4,080 MB Metal VRAM):

### Real GGUF Model Throughput

| Model | Backend | gecko prefill | llama.cpp prefill | gecko decode | llama.cpp decode |
| :--- | :--- | ---: | ---: | ---: | ---: |
| SmolLM2-135M-Instruct `Q8_0` | CPU | 275.59 | 203.79 | 72.66 | 111.76 |
| SmolLM2-135M-Instruct `Q8_0` | Metal | 81.53 | 245.89 | 17.54 | 112.83 |
| Qwen2.5-Coder-1.5B-Instruct `Q4_K_M` | CPU | 20.00 | 62.59 | 11.87 | 17.74 |
| Qwen2.5-Coder-1.5B-Instruct `Q4_K_M` | Metal | 20.45 | 79.97 | 9.46 | 16.74 |

All rates are tokens per second on the same Intel i7-9750H host and GGUF files. Gecko medians come from three warmed HTTP server runs; llama.cpp values come from `llama-bench -p 32 -n 32 -r 3`. The harnesses differ, so treat this as a directional comparison. Gecko CPU decode is 65% of llama.cpp for SmolLM2 and 67% for Qwen; Qwen prefill is 32%. Metal trails further on this discrete PCIe GPU. The current bottlenecks are per-layer GPU synchronization and CPU prefill efficiency; next work is fused dispatch, fewer transfers, and kernel/parallelism profiling. These numbers predate configurable `--threads` and are not a claim about its speedup.

> **Hardware Residency:** On `Qwen2.5-Coder 1.5B Q4_K_M`, Metal caches **934.4 MB** directly in VRAM and executes **20,488 / 20,488** linear projection operations on GPU across a 32-token trace with `0` CPU linear fallbacks. On the measured Radeon Pro 5300M, CPU AVX2 decode is faster than Metal; Apple Silicon performance has not been established by these measurements.

### Numerical Correctness, Stability & SQL Evaluation

| Verification Suite | Measured Result | Scope |
| :--- | :--- | :--- |
| **CPU vs Metal Logit Parity** | **1.000000000000** cosine sim | Max diff `1.29e-05` across all `151,936` Qwen2.5-Coder vocab logits |
| **Reference Logit & Token Baseline** | **8/8** tokens, **6/6** Top-1 | Greedy token IDs and Top-1 logits verified against external reference (`ref_compare.py`) |
| **SQL Execution Evaluation** | **7/7** exact row match | Live SQLite queries compiled by `Qwen2.5-Coder 1.5B Q4_K_M` (`benchmarks/sql_eval.py`) |
| **Unit, Stress & Memory Safety** | **7/7** CTest + **ASan/UBSan** | Corrupted GGUF rejection, cancellation, thread safety, zero leaks (`GECKO_ENABLE_SANITIZERS=ON`) |

---

## Building from Source

### macOS (Apple Silicon & Intel — Metal + Accelerate)

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

To build a **Universal macOS binary** (`arm64` + `x86_64`):

```bash
cmake -B build-arm64 -DCMAKE_BUILD_TYPE=Release -DGECKO_TARGET_ARCH=arm64 -DCMAKE_OSX_ARCHITECTURES=arm64
cmake -B build-x86_64 -DCMAKE_BUILD_TYPE=Release -DGECKO_TARGET_ARCH=x86_64 -DCMAKE_OSX_ARCHITECTURES=x86_64
cmake --build build-arm64 -j && cmake --build build-x86_64 -j
lipo -create build-arm64/gecko build-x86_64/gecko -output gecko-universal
```

### Linux (GCC / Clang + AVX2 or ARM NEON)

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
ctest --test-dir build --output-on-failure
```

### Windows (MSVC / Visual Studio 2022)

```powershell
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j
ctest --test-dir build -C Release --output-on-failure
```

### Optional Sanitizer Build (ASan + UBSan)

```bash
cmake -B build-asan -DCMAKE_BUILD_TYPE=RelWithDebInfo -DGECKO_ENABLE_SANITIZERS=ON
cmake --build build-asan -j
ctest --test-dir build-asan --output-on-failure
```

### Reproducible Benchmarking & Reference Parity

```bash
# Built-in C++ microbenchmark & GGUF throughput runner
./build/gecko-bench [model.gguf] [--device auto|cpu|metal]

# Automated SQL execution accuracy suite
python3 benchmarks/sql_eval.py --model ./models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf

# Cross-check tokenization and greedy logits against an external reference binary
python3 benchmarks/ref_compare.py --model ./models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf
```

---

## Repository Structure

```text
gecko.cpp/
├── CMakeLists.txt              # Cross-platform build & CTest configuration
├── include/gecko/              # Public C ABI (gecko.h) & C++20 subsystem headers
├── src/
│   ├── api/                    # C ABI lifecycle, session, & telemetry bridge
│   ├── attention/              # Causal GQA & attention kernels
│   ├── cache/                  # Session-isolated KV cache & prefix reuse
│   ├── core/                   # Status codes, typed errors, logging
│   ├── formats/                # Bounds-checked GGUF & SafeTensors loaders
│   ├── generation/             # Autoregressive prefill & decode execution
│   ├── hardware/               # CPU SIMD/Accelerate, Metal, CUDA/Vulkan probes
│   ├── memory/                 # Aligned buffers, ref-counted storage, mmap
│   ├── models/                 # Architecture registry & Qwen2/Llama topologies
│   ├── quantization/           # F32..Q6_K dequantization & fused dot kernels
│   ├── sampling/               # Greedy, Top-k, Top-p, Min-p, penalty samplers
│   ├── scheduler/              # Memory-aware device & session scheduler
│   ├── sql/                    # Schema selection, dialect prompts, safety guard
│   ├── telemetry/              # Live TPS, TTFT, RSS & Metal VRAM counters
│   ├── tensor/                 # Multidimensional tensor & strided view engine
│   └── tokenizer/              # BPE tokenizer & ChatML / Llama-3 templates
├── shaders/metal/              # Native Apple Metal compute shaders (.metal)
├── cli/                        # Standalone `gecko` CLI tool
├── server/                     # Local OpenAI-compatible HTTP/SSE server
├── bindings/
│   ├── node/                   # Native Node-API addon & TypeScript types
│   └── python/                 # Zero-dependency ctypes SDK
├── benchmarks/                 # Microbenchmarks, SQL eval & reference comparison
├── examples/                   # Minimal C embedding example
├── tests/                      # 7 CTest unit, parity & stress suites
└── docs/                       # Architecture & C ABI reference docs
```

---

## Ecosystem & License

- **Desktop Platform:** **[GeckoQL](https://github.com/loftytechlabs-dev/GeckoQL)** — Local-first AI-native SQL workbench and visual analytics studio by **Lofty Tech Labs**, pre-bundled with a Universal `gecko.cpp` runtime.
- **Technical Docs:** [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) · [`docs/BUILD_AND_API.md`](docs/BUILD_AND_API.md) · [`GECKO_VALIDATION_REPORT.md`](GECKO_VALIDATION_REPORT.md)

---

<div align="center">

Built with C++20 and Metal by **Lofty Tech Labs** · Licensed under the **MIT License**

</div>
