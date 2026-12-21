"""Python ctypes binding for Gecko C API (libgecko.dylib / libgecko.so / gecko.dll)."""

from __future__ import annotations

import ctypes
import os
import sys
from ctypes import c_char, c_char_p, c_double, c_float, c_int, c_int32, c_int64, c_size_t, c_uint32, c_uint64, c_void_p


def _default_lib_path() -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.abspath(os.path.join(here, "..", ".."))
    ext = ".dylib" if sys.platform == "darwin" else (".dll" if os.name == "nt" else ".so")
    candidates = [
        os.path.join(root, "build", f"libgecko{ext}"),
        os.path.join(root, "build", f"gecko{ext}"),
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    return candidates[0]


class GeckoHardwareReport(ctypes.Structure):
    _fields_ = [
        ("cpu_arch", c_char * 32),
        ("cpu_brand", c_char * 128),
        ("logical_cores", c_uint32),
        ("total_ram_bytes", c_uint64),
        ("cpu_avx2", c_int32),
        ("cpu_neon", c_int32),
        ("metal_available", c_int32),
        ("metal_name", c_char * 128),
        ("metal_memory_bytes", c_uint64),
        ("cuda_available", c_int32),
        ("vulkan_available", c_int32),
        ("recommended_backend", c_char * 32),
    ]


class GeckoLoadOptions(ctypes.Structure):
    _fields_ = [
        ("device", c_char_p),
        ("context_length", c_int32),
        ("threads", c_int32),
        ("gpu_layers", c_int32),
        ("use_simd", c_int32),
    ]


class GeckoSamplingOptions(ctypes.Structure):
    _fields_ = [
        ("temperature", c_float),
        ("top_k", c_int32),
        ("top_p", c_float),
        ("min_p", c_float),
        ("repeat_penalty", c_float),
        ("seed", c_uint64),
        ("max_tokens", c_int32),
    ]


class GeckoModelInfo(ctypes.Structure):
    _fields_ = [
        ("name", c_char * 128),
        ("architecture", c_char * 64),
        ("quantization", c_char * 32),
        ("total_params", c_uint64),
        ("file_size_bytes", c_uint64),
        ("context_length", c_uint32),
        ("vocab_size", c_uint32),
        ("hidden_size", c_uint32),
        ("num_layers", c_uint32),
        ("num_heads", c_uint32),
        ("num_kv_heads", c_uint32),
        ("loaded", c_int32),
    ]


class GeckoMetrics(ctypes.Structure):
    _fields_ = [
        ("prompt_eval_tok_per_sec", c_double),
        ("eval_tok_per_sec", c_double),
        ("ttft_ms", c_double),
        ("total_latency_ms", c_double),
        ("model_load_ms", c_double),
        ("generated_tokens", c_uint64),
        ("prompt_tokens", c_uint64),
        ("context_used", c_int64),
        ("context_total", c_int64),
        ("model_memory_bytes", c_uint64),
        ("kv_cache_bytes", c_uint64),
        ("process_rss_bytes", c_uint64),
        ("gpu_memory_bytes", c_uint64),
        ("gpu_available", c_int32),
        ("has_gpu_utilization", c_int32),
        ("gpu_utilization_pct", c_double),
        ("device_backend", c_char * 32),
        ("active_sessions", c_uint32),
        ("queue_length", c_uint32),
    ]


class GeckoRuntime:
    def __init__(self, lib_path: str | None = None):
        self._lib = ctypes.CDLL(lib_path or _default_lib_path())
        self._lib.gecko_last_error.restype = c_char_p
        self._lib.gecko_init.restype = c_int
        self._lib.gecko_detect_hardware.argtypes = [ctypes.POINTER(GeckoHardwareReport)]
        self._lib.gecko_detect_hardware.restype = c_int
        self._lib.gecko_load_model.argtypes = [c_char_p, ctypes.POINTER(GeckoLoadOptions)]
        self._lib.gecko_load_model.restype = c_int
        self._lib.gecko_create_session.argtypes = [c_char_p, c_void_p, c_size_t]
        self._lib.gecko_create_session.restype = c_int
        self._lib.gecko_generate.argtypes = [
            c_char_p, c_char_p, ctypes.POINTER(GeckoSamplingOptions),
            c_void_p, c_size_t, ctypes.POINTER(c_size_t),
        ]
        self._lib.gecko_generate.restype = c_int
        self._lib.gecko_get_model_info.argtypes = [ctypes.POINTER(GeckoModelInfo)]
        self._lib.gecko_get_metrics.argtypes = [ctypes.POINTER(GeckoMetrics)]
        self._lib.gecko_destroy_session.argtypes = [c_char_p]
        rc = self._lib.gecko_init()
        if rc != 0:
            raise RuntimeError(self._last_error())

    def _last_error(self) -> str:
        msg = self._lib.gecko_last_error()
        return msg.decode("utf-8", errors="replace") if msg else "Gecko error"

    def detect_hardware(self) -> GeckoHardwareReport:
        rep = GeckoHardwareReport()
        if self._lib.gecko_detect_hardware(ctypes.byref(rep)) != 0:
            raise RuntimeError(self._last_error())
        return rep

    def load_model(self, gguf_path: str, device: str = "auto", context_length: int = 4096,
                   threads: int = 0) -> None:
        opts = GeckoLoadOptions(device=device.encode("utf-8"), context_length=context_length,
                               threads=threads, gpu_layers=-1, use_simd=1)
        if self._lib.gecko_load_model(gguf_path.encode("utf-8"), ctypes.byref(opts)) != 0:
            raise RuntimeError(self._last_error())

    def create_session(self, requested_id: str = "") -> str:
        buf = ctypes.create_string_buffer(64)
        req = requested_id.encode("utf-8") if requested_id else None
        if self._lib.gecko_create_session(req, buf, 64) != 0:
            raise RuntimeError(self._last_error())
        return buf.value.decode("utf-8")

    def generate(self, session_id: str, prompt: str, max_tokens: int = 128, temperature: float = 0.0) -> str:
        sp = GeckoSamplingOptions(temperature=temperature, top_k=40, top_p=0.95, min_p=0.05,
                                 repeat_penalty=1.05, seed=42, max_tokens=max_tokens)
        out = ctypes.create_string_buffer(65536)
        written = c_size_t(0)
        rc = self._lib.gecko_generate(
            session_id.encode("utf-8"), prompt.encode("utf-8"), ctypes.byref(sp),
            out, 65536, ctypes.byref(written),
        )
        if rc != 0:
            raise RuntimeError(self._last_error())
        return out.raw[: written.value].decode("utf-8", errors="replace")

    def shutdown(self) -> None:
        self._lib.gecko_shutdown()
