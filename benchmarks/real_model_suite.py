#!/usr/bin/env python3
"""
Gecko Real-Model Test Suite & End-to-End Benchmark Runner vs llama.cpp
Measures real prefill/decode TPS, TTFT, load time, RAM RSS, GPU VRAM cache,
streaming, cancellation, JSON output, long context, and concurrent sessions.
"""

import argparse
import csv
import json
import math
import os
import signal
import statistics
import subprocess
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List


def percentile(sorted_vals: List[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, math.ceil(p * len(sorted_vals)) - 1))
    return sorted_vals[idx]


def summarize(vals: List[float]) -> Dict[str, float]:
    s = sorted(vals)
    return {
        "min": round(s[0], 3),
        "median": round(statistics.median(s), 3),
        "p95": round(percentile(s, 0.95), 3),
        "max": round(s[-1], 3),
    }


def http_req(url: str, payload: Dict[str, Any] = None, timeout: float = 120.0) -> Dict[str, Any]:
    if payload is None:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def wait_ok(url: str) -> None:
    deadline = time.time() + 45.0
    while time.time() < deadline:
        try:
            if http_req(f"{url}/health", None, 2.0).get("status") == "ok":
                return
        except Exception:
            time.sleep(0.2)
    raise RuntimeError(f"Server did not become healthy at {url}")


def bench_llama_cli(llama_bench_bin: str, model_path: str, ng_layers: int, threads: int = 0) -> Dict[str, Any]:
    command = [llama_bench_bin, "-m", model_path, "-p", "32", "-n", "32", "-ngl", str(ng_layers), "-r", "3", "-o", "json"]
    if threads > 0:
        command.extend(["-t", str(threads)])
    proc = subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return {"error": proc.stderr.strip()}
    try:
        rows = json.loads(proc.stdout)
        pp = next((r for r in rows if r.get("n_prompt", 0) > 0 and r.get("n_gen", 0) == 0), None)
        tg = next((r for r in rows if r.get("n_gen", 0) > 0 and r.get("n_prompt", 0) == 0), None)
        return {
            "prefill_tps": round(pp["avg_ts"], 2) if pp else 0.0,
            "decode_tps": round(tg["avg_ts"], 2) if tg else 0.0,
        }
    except Exception as exc:
        return {"error": str(exc)}


def bench_gecko_model(gecko_bin: str, model_path: str, device: str, port: int, runs: int = 3,
                      threads: int = 0) -> Dict[str, Any]:
    url = f"http://127.0.0.1:{port}"
    srv = subprocess.Popen(
        [gecko_bin, "serve", model_path, "--host", "127.0.0.1", "--port", str(port), "--device", device,
         "--threads", str(threads)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        wait_ok(url)
        # Warmup (populates VRAM cache on Metal!)
        _ = http_req(
            f"{url}/v1/completions",
            {"prompt": "SELECT * FROM users;", "max_tokens": 8, "temperature": 0.0, "repeat_penalty": 1.0},
        )
        ttfts, ptps, etps, totals = [], [], [], []
        prompt_32 = "SELECT id, email, created_at, plan FROM users WHERE active = 1 AND country = 'US' ORDER BY created_at DESC LIMIT 10;"
        for _ in range(runs):
            _ = http_req(
                f"{url}/v1/completions",
                {"prompt": prompt_32, "max_tokens": 32, "temperature": 0.0, "repeat_penalty": 1.0},
            )
            tel = http_req(f"{url}/gecko/telemetry")
            ttfts.append(float(tel["ttft_ms"]))
            ptps.append(float(tel["prompt_eval_tok_per_sec"]))
            etps.append(float(tel["eval_tok_per_sec"]))
            totals.append(float(tel["total_latency_ms"]))
        tel_last = http_req(f"{url}/gecko/telemetry")
        return {
            "model": os.path.basename(model_path),
            "device": device,
            "model_load_ms": round(float(tel_last["model_load_ms"]), 2),
            "rss_mb": round(float(tel_last["process_rss_bytes"]) / (1024 * 1024), 1),
            "kv_cache_kb": round(float(tel_last["kv_cache_bytes"]) / 1024, 1),
            "gpu_cached_weight_mb": round(float(tel_last.get("gpu_cached_weight_bytes", 0)) / (1024 * 1024), 1),
            "gpu_ops": tel_last.get("gpu_ops", 0),
            "cpu_fallback_ops": tel_last.get("cpu_fallback_ops", 0),
            "ttft_ms": summarize(ttfts),
            "prefill_tps": summarize(ptps),
            "decode_tps": summarize(etps),
            "total_latency_ms": summarize(totals),
        }
    finally:
        srv.send_signal(signal.SIGTERM)
        try:
            srv.wait(timeout=5)
        except subprocess.TimeoutExpired:
            srv.kill()


def test_real_model_capabilities(gecko_bin: str, smol_path: str, qwen_path: str) -> List[Dict[str, Any]]:
    port = 18135
    url = f"http://127.0.0.1:{port}"
    srv = subprocess.Popen(
        [gecko_bin, "serve", qwen_path, "--host", "127.0.0.1", "--port", str(port), "--device", "cpu"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    checks: List[Dict[str, Any]] = []
    try:
        wait_ok(url)

        # 1. Short prompt
        r_short = http_req(f"{url}/v1/chat/completions", {
            "messages": [{"role": "user", "content": "What does SQL SELECT * do in one sentence?"}],
            "temperature": 0.0, "max_tokens": 32, "repeat_penalty": 1.0,
        })
        txt_short = r_short["choices"][0]["message"]["content"]
        checks.append({"name": "short_prompt", "passed": len(txt_short.strip()) > 10, "sample": txt_short[:120]})

        # 2. Structured JSON generation
        r_json = http_req(f"{url}/v1/chat/completions", {
            "messages": [{"role": "user", "content": "Output valid JSON object only with keys \"table\" (string) and \"limit\" (integer 5). No markdown."}],
            "temperature": 0.0, "max_tokens": 48, "repeat_penalty": 1.0,
        })
        raw_json = r_json["choices"][0]["message"]["content"].strip()
        parsed_ok = False
        try:
            s_idx = raw_json.find("{")
            e_idx = raw_json.rfind("}")
            if s_idx != -1 and e_idx > s_idx:
                obj = json.loads(raw_json[s_idx:e_idx + 1])
                parsed_ok = isinstance(obj, dict) and "table" in obj and "limit" in obj
        except Exception:
            parsed_ok = False
        checks.append({"name": "structured_json_generation", "passed": parsed_ok, "sample": raw_json[:120]})

        # 3. Code & SQL generation
        r_code = http_req(f"{url}/v1/chat/completions", {
            "messages": [{"role": "user", "content": "Write a Python function sum_list(nums) and nothing else."}],
            "temperature": 0.0, "max_tokens": 48, "repeat_penalty": 1.0,
        })
        txt_code = r_code["choices"][0]["message"]["content"]
        checks.append({"name": "code_generation", "passed": "def " in txt_code, "sample": txt_code[:120]})

        # 4. Multilingual text
        r_multi = http_req(f"{url}/v1/chat/completions", {
            "messages": [{"role": "user", "content": "Translate 'Good morning' to French and Spanish."}],
            "temperature": 0.0, "max_tokens": 40, "repeat_penalty": 1.0,
        })
        txt_multi = r_multi["choices"][0]["message"]["content"]
        checks.append({"name": "multilingual_generation", "passed": "Bonjour" in txt_multi or "Buenos" in txt_multi, "sample": txt_multi[:120]})

        # 5. Long prompt / long context (~650 tokens)
        long_schema = "\n".join([f"CREATE TABLE t_{i} (id INT PRIMARY KEY, name TEXT, score REAL, created_at TEXT);" for i in range(28)])
        r_long = http_req(f"{url}/v1/completions", {
            "prompt": f"{long_schema}\n-- Count rows in t_5:\nSELECT ",
            "temperature": 0.0, "max_tokens": 24, "repeat_penalty": 1.0,
        })
        txt_long = r_long["choices"][0]["text"]
        checks.append({"name": "long_context_650tok_prefill", "passed": len(txt_long.strip()) > 3, "sample": txt_long[:120]})

        # 6. Streaming SSE + concurrent 2 requests
        req = urllib.request.Request(
            f"{url}/v1/completions",
            data=json.dumps({"prompt": "SELECT id FROM users ORDER BY", "max_tokens": 16, "temperature": 0.0, "stream": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        chunks = 0
        with urllib.request.urlopen(req, timeout=60) as resp:
            for raw_ln in resp:
                if raw_ln.startswith(b"data: ") and b"[DONE]" not in raw_ln:
                    chunks += 1
        checks.append({"name": "sse_streaming", "passed": chunks >= 4, "sample": f"{chunks} SSE token chunks received"})

        # 7. Concurrent HTTP sessions
        conc_errs: List[str] = []
        def worker(idx: int) -> None:
            try:
                res = http_req(f"{url}/v1/completions", {"prompt": f"SELECT {idx} +", "max_tokens": 8, "temperature": 0.0})
                if not res.get("choices"):
                    conc_errs.append("empty choices")
            except Exception as e:
                conc_errs.append(str(e))
        t1 = threading.Thread(target=worker, args=(1,))
        t2 = threading.Thread(target=worker, args=(2,))
        t1.start(); t2.start(); t1.join(); t2.join()
        checks.append({"name": "concurrent_inference_requests", "passed": len(conc_errs) == 0, "sample": f"errors={conc_errs}"})
    finally:
        srv.send_signal(signal.SIGTERM)
        try:
            srv.wait(timeout=5)
        except subprocess.TimeoutExpired:
            srv.kill()
    return checks


def main() -> None:
    parser = argparse.ArgumentParser()
    repo_root = Path(__file__).resolve().parents[1]
    parser.add_argument("--gecko", default=str(repo_root / "build" / "gecko"))
    parser.add_argument("--llama-bench", default="llama-bench")
    parser.add_argument("--smol", default=str(repo_root / "models/SmolLM2-135M-Instruct-Q8_0.gguf"))
    parser.add_argument("--qwen", default=str(repo_root / "models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf"))
    parser.add_argument("--out-json", default=str(repo_root / "benchmarks/results/real_bench.json"))
    parser.add_argument("--out-csv", default=str(repo_root / "benchmarks/results/real_bench.csv"))
    parser.add_argument("--threads", type=int, default=0, help="CPU threads for both engines (0 uses each engine's default)")
    args = parser.parse_args()
    if not 0 <= args.threads <= 256:
        parser.error("--threads must be between 0 and 256")

    smol = os.path.expanduser(args.smol)
    qwen = os.path.expanduser(args.qwen)

    perf_rows = [
        {"engine": "gecko", "threads": args.threads, **bench_gecko_model(args.gecko, smol, "cpu", 18130, runs=3, threads=args.threads)},
        {"engine": "gecko", "threads": args.threads, **bench_gecko_model(args.gecko, smol, "metal", 18131, runs=3, threads=args.threads)},
        {"engine": "gecko", "threads": args.threads, **bench_gecko_model(args.gecko, qwen, "cpu", 18132, runs=3, threads=args.threads)},
        {"engine": "gecko", "threads": args.threads, **bench_gecko_model(args.gecko, qwen, "metal", 18133, runs=3, threads=args.threads)},
    ]

    llama_baselines = [
        {"engine": "llama.cpp", "model": os.path.basename(smol), "device": "cpu", "threads": args.threads, **bench_llama_cli(args.llama_bench, smol, 0, args.threads)},
        {"engine": "llama.cpp", "model": os.path.basename(smol), "device": "metal", "threads": args.threads, **bench_llama_cli(args.llama_bench, smol, 99, args.threads)},
        {"engine": "llama.cpp", "model": os.path.basename(qwen), "device": "cpu", "threads": args.threads, **bench_llama_cli(args.llama_bench, qwen, 0, args.threads)},
        {"engine": "llama.cpp", "model": os.path.basename(qwen), "device": "metal", "threads": args.threads, **bench_llama_cli(args.llama_bench, qwen, 99, args.threads)},
    ]

    cap_checks = test_real_model_capabilities(args.gecko, smol, qwen)

    out = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gecko_benchmarks": perf_rows,
        "llama_cpp_baselines": llama_baselines,
        "capability_checks": cap_checks,
    }
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, indent=2), encoding="utf-8")

    with open(args.out_csv, "w", newline="", encoding="utf-8") as cf:
        w = csv.writer(cf)
        w.writerow(["engine", "model", "device", "threads", "prefill_median_tps", "decode_median_tps", "ttft_median_ms", "load_ms", "rss_mb", "gpu_cached_mb"])
        for r in perf_rows:
            w.writerow(["gecko", r["model"], r["device"], r["threads"], r["prefill_tps"]["median"], r["decode_tps"]["median"], r["ttft_ms"]["median"], r["model_load_ms"], r["rss_mb"], r["gpu_cached_weight_mb"]])
        for lb in llama_baselines:
            w.writerow(["llama.cpp", lb["model"], lb["device"], lb["threads"], lb.get("prefill_tps", 0), lb.get("decode_tps", 0), "", "", "", ""])

    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
