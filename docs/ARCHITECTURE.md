# Gecko Architecture & Capability Matrix

Capability status last reviewed 2026-12-18. The maintained [capability and hardware matrix](../README.md#capabilities--hardware-matrix) is in the README; this document describes how the components fit together.

## 1. Subsystem Separation

- **Core & Memory (`src/core`, `src/memory`)**: Cross-platform CPUID/`sysctl` feature discovery (`AVX2`, `FMA`, `F16C`, `AVX-512`, `ARM NEON`), 64-byte aligned allocator, bucketed `MemoryPool`, and cross-platform read-only `MappedFile` (`mmap` / `MapViewOfFile`).
- **Tensor Engine (`src/tensor`)**: Multidimensional row-major views (`reshape`, `transpose`, `slice`, zero-copy strides), broadcasting (`add`, `mul`), dot/matvec/matmul (with macOS `Accelerate` BLAS), `softmax`, `rms_norm`, `layer_norm`, `silu`, `swiglu`, `gelu`, NeoX/Interleaved `apply_rope`, causal masking, and scalar IEEE-754 F16/BF16 converters.
- **Quantization (`src/quantization`)**: Independent block structs and dequantization/dot kernels for `F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q4_K`, `Q5_K`, and `Q6_K`, plus reference quantizers (`Q8_0`, `Q4_0`, `Q4_K`) and AVX2+FMA+F16C SIMD dot products.
- **Model Formats (`src/formats/gguf`, `src/formats/safetensors`)**: Overflow-checked GGUF v2/v3 parser extracting architecture hyperparameters, tokenizer metadata, quantization presets (`Q4_K_M`, `Q5_K_M`, etc.), and zero-copy mmap `Tensor` buffers. Also includes a SafeTensors mmap header reader.
- **Tokenizer (`src/tokenizer`)**: Independent GPT-2/Qwen2 byte-level BPE + SentencePiece fallback, special token parsing, ChatML & Llama-3 templates, and UTF-8 safe `IncrementalDecoder`.
- **Transformer, Attention & KV Cache (`src/transformer`, `src/models`, `src/attention`, `src/cache`)**: Extensible `ArchitectureRegistry` (`qwen2`, `llama`, `mistral`, `smollm`), session-isolated `KVCache` with context overflow protection and intra-session prefix matching, GQA causal attention, and optional weight tying (`output.weight` fallback to `token_embd.weight`).
- **Hardware Backends (`src/hardware`)**:
  - `cpu`: Multi-threaded CPU + AVX2/FMA/F16C + macOS Accelerate BLAS.
  - `metal`: Native Objective-C++ runtime compiling projection kernels for F32, F16, Q8_0, Q4_K, and Q6_K. Unsupported projection formats take the CPU path and increment the fallback counter.
  - `cuda` / `vulkan`: Explicit probes that honestly report `available = false` when CUDA/Vulkan runtimes are not linked.
- **Scheduler, Generation, Telemetry & SQL Layer (`src/scheduler`, `src/generation`, `src/telemetry`, `src/sql`)**: Memory estimation & OOM guard, prefill/decode stats (TTFT, prompt/eval TPS, RSS), a `ModelManager` with SQLite persistence when SQLite is available and an in-memory registry otherwise, pure-C++20 SHA-256 verification, and isolated SQL compiler helpers (dialect prompting, schema selection, literal/comment-safe SQL validation, missing-`WHERE` & multi-statement guards).

---

## 2. Verification

The [cross-platform CI workflow](https://github.com/loftytechlabs-dev/gecko.cpp/actions/workflows/build.yml) builds and runs the native CTest suite on macOS, Ubuntu, and Windows. The real-model throughput measurements in the README were taken on an Intel Mac with Radeon Pro 5300M; CI success does not imply GPU performance validation on Linux, Windows, or an R9700.
