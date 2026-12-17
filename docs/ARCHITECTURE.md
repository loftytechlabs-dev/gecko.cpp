# Gecko Architecture & Capability Matrix

## 1. Subsystem Separation

- **Core & Memory (`src/core`, `src/memory`)**: Cross-platform CPUID/`sysctl` feature discovery (`AVX2`, `FMA`, `F16C`, `AVX-512`, `ARM NEON`), 64-byte aligned allocator, bucketed `MemoryPool`, and cross-platform read-only `MappedFile` (`mmap` / `MapViewOfFile`).
- **Tensor Engine (`src/tensor`)**: Multidimensional row-major views (`reshape`, `transpose`, `slice`, zero-copy strides), broadcasting (`add`, `mul`), dot/matvec/matmul (with macOS `Accelerate` BLAS), `softmax`, `rms_norm`, `layer_norm`, `silu`, `swiglu`, `gelu`, NeoX/Interleaved `apply_rope`, causal masking, and scalar IEEE-754 F16/BF16 converters.
- **Quantization (`src/quantization`)**: Independent block structs and dequantization/dot kernels for `F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q4_K`, `Q5_K`, and `Q6_K`, plus reference quantizers (`Q8_0`, `Q4_0`, `Q4_K`) and AVX2+FMA+F16C SIMD dot products.
- **Model Formats (`src/formats/gguf`, `src/formats/safetensors`)**: Overflow-checked GGUF v2/v3 parser extracting architecture hyperparameters, tokenizer metadata, quantization presets (`Q4_K_M`, `Q5_K_M`, etc.), and zero-copy mmap `Tensor` buffers. Also includes a SafeTensors mmap header reader.
- **Tokenizer (`src/tokenizer`)**: Independent GPT-2/Qwen2 byte-level BPE + SentencePiece fallback, special token parsing, ChatML & Llama-3 templates, and UTF-8 safe `IncrementalDecoder`.
- **Transformer, Attention & KV Cache (`src/transformer`, `src/models`, `src/attention`, `src/cache`)**: Extensible `ArchitectureRegistry` (`qwen2`, `llama`, `mistral`, `smollm`), session-isolated `KVCache` with context overflow protection and intra-session prefix matching, GQA causal attention, and optional weight tying (`output.weight` fallback to `token_embd.weight`).
- **Hardware Backends (`src/hardware`)**:
  - `cpu`: Multi-threaded CPU + AVX2/FMA/F16C + macOS Accelerate BLAS.
  - `metal`: Native Objective-C++ runtime compiling `shaders/metal/gecko_kernels.metal` (`gecko_matmul_f32`, `gecko_matvec_q8_0`, `gecko_rms_norm_f32`, `gecko_swiglu_f32`).
  - `cuda` / `vulkan`: Explicit probes that honestly report `available = false` when CUDA/Vulkan runtimes are not linked.
- **Scheduler, Generation, Telemetry & SQL Layer (`src/scheduler`, `src/generation`, `src/telemetry`, `src/sql`)**: Memory estimation & OOM guard, prefill/decode stats (TTFT, prompt/eval TPS, RSS), SQLite-backed `ModelManager` with pure-C++20 SHA-256 verification, and isolated SQL compiler helpers (dialect prompting, schema selection, literal/comment-safe SQL validation, missing-`WHERE` & multi-statement guards).

---

## 2. Explicit Capability Matrix

| Component / Capability | Status | Notes |
| --- | --- | --- |
| Core CPU detection, aligned memory pool, POSIX/Win32 `mmap` | **Implemented & Tested** | Tested in `test_milestone1` |
| F32/F16/BF16 Tensor ops, Accelerate BLAS, RoPE, RMSNorm, SwiGLU | **Implemented & Tested** | Tested in `test_milestone1` |
| GGUF v2/v3 parser, bounds checks, SafeTensors header mmap | **Implemented & Tested** | Tested with synthetic valid/corrupt GGUF in `test_milestone2` |
| Dequant (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`) & AVX2 dot | **Implemented & Tested** | SIMD vs Scalar parity tested in `test_milestone2` |
| Byte-level BPE & SentencePiece tokenizer, ChatML/Llama-3 templates | **Implemented & Tested** | Tested in `test_milestone2` |
| Qwen2/Llama Transformer + GQA + KV Cache + Sampling | **Implemented & Tested** | Tested end-to-end on synthetic 2-layer Qwen2 GGUF (`test_milestone3_4`); external multi-billion-param GGUF weights not yet benchmarked locally (no `.gguf` files downloaded on host) |
| Apple Metal compute shaders (`F32` matmul, `Q8_0` matvec, `RMSNorm`, `SwiGLU`) | **Implemented & Tested** | Verified against CPU reference on AMD Radeon Pro 5300M (`test_milestone5`) |
| Metal `Q4_K` / `Q5_K` / `Q6_K` dedicated GPU kernels | **Partial / CPU Fallback** | Handled by CPU SIMD path until dedicated Metal K-quant shaders are added |
| NVIDIA CUDA & Vulkan GPU execution | **Unsupported (Honest Stub)** | Explicitly reports `available = false`; requires CUDA/Vulkan SDK targets |
| C ABI (`gecko.h`), Node-API (`gecko_node.node`), Python ctypes, HTTP/SSE Server, CLI | **Implemented & Tested** | Verified in `test_milestone6_7`, `./build/gecko`, `./build/gecko-bench`, Python & Node tests |
| Windows & Linux binary builds | **Configured (Unverified Locally)** | Clean CMake/Win32/POSIX abstractions & GitHub Actions matrix in `.github/workflows/build.yml`; compiled/tested on macOS `x86_64` host only |
