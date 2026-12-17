#!/usr/bin/env python3
"""
Gecko External Reference Comparison Harness
Compares Gecko (CPU and Metal) directly against llama.cpp (/usr/local/bin/llama-server)
for exact tokenization, final logit/logprob distributions, CPU vs Metal parity,
and greedy token-by-token generation using identical GGUF files.
"""

import argparse
import json
import math
import os
import signal
import struct
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple


PROMPTS = [
    ("english_math", "What is 2 + 2?"),
    ("sql_join", "SELECT u.id, COUNT(o.id) AS total FROM users u LEFT JOIN orders o ON o.user_id = u.id WHERE o.amount >= 99.50 GROUP BY u.id ORDER BY total DESC LIMIT 10;"),
    ("digits_punct", "Order #1234567890 costs $4,299.95 (2025-12-31) -> +42%"),
    ("json_code", '{"query": "SELECT * FROM items", "limit": 5, "ok": true}\ndef foo(x: int) -> int: return x * 2'),
    ("multilingual_utf8", "Résumé café naïve — 日本語テスト SELECT 이름 FROM 고객 WHERE 금액 > 1000;"),
    ("chatml_math", "<|im_start|>user\nWhat is 2 + 2?<|im_end|>\n<|im_start|>assistant\n"),
    ("chatml_sql", "<|im_start|>user\nWrite SQL to select top 5 users by score.<|im_end|>\n<|im_start|>assistant\n"),
    ("chatml_json", "<|im_start|>user\nReturn valid JSON with keys table and limit for top 5 orders.<|im_end|>\n<|im_start|>assistant\n"),
]

GEN_PROMPTS = [
    ("smol_math", "What is 2 + 2?", "<|im_start|>user\nWhat is 2 + 2?<|im_end|>\n<|im_start|>assistant\n", 24),
    ("sql_top5", "SQL top 5", "<|im_start|>user\nWrite SQL to select top 5 users by score.<|im_end|>\n<|im_start|>assistant\n", 32),
    ("json_struct", "JSON struct", "<|im_start|>user\nReturn valid JSON with keys \"action\" and \"limit\" only.<|im_end|>\n<|im_start|>assistant\n", 24),
    ("code_py", "Python code", "<|im_start|>user\nWrite a Python function add(a, b) that returns a + b.<|im_end|>\n<|im_start|>assistant\n", 24),
]


def http_post_json(url: str, payload: Dict[str, Any], timeout: float = 60.0) -> Dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def http_get_json(url: str, timeout: float = 5.0) -> Dict[str, Any]:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_gecko_cli(gecko_bin: str, args: List[str]) -> Tuple[int, str, str]:
    proc = subprocess.run([gecko_bin, *args], capture_output=True, text=True, check=False)
    return proc.returncode, proc.stdout, proc.stderr


def wait_for_server(base_url: str, timeout_s: float = 30.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            res = http_get_json(f"{base_url}/health", timeout=1.5)
            if res.get("status") == "ok":
                return
        except Exception:
            time.sleep(0.25)
    raise RuntimeError(f"llama-server failed to become ready at {base_url}")


def read_f32_file(path: str) -> List[float]:
    raw = Path(path).read_bytes()
    count = len(raw) // 4
    return list(struct.unpack(f"<{count}f", raw[: count * 4]))


def compare_logit_vectors(a: List[float], b: List[float]) -> Dict[str, float]:
    n = min(len(a), len(b))
    max_abs = 0.0
    sum_abs = 0.0
    dot = 0.0
    na = 0.0
    nb = 0.0
    for i in range(n):
        va, vb = a[i], b[i]
        diff = abs(va - vb)
        if diff > max_abs:
            max_abs = diff
        sum_abs += diff
        dot += va * vb
        na += va * va
        nb += vb * vb
    cos = dot / (math.sqrt(na) * math.sqrt(nb)) if na > 0.0 and nb > 0.0 else 0.0
    return {
        "vocab_compared": n,
        "max_abs_diff": max_abs,
        "mean_abs_diff": sum_abs / n if n else 0.0,
        "cosine_similarity": cos,
    }


def evaluate_model(
    gecko_bin: str,
    llama_server_bin: str,
    model_path: str,
    port: int,
    test_metal: bool,
) -> Dict[str, Any]:
    base_url = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(
        [
            llama_server_bin,
            "-m", model_path,
            "--host", "127.0.0.1",
            "--port", str(port),
            "-c", "2048",
            "-ngl", "0",
            "-np", "1",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        wait_for_server(base_url, timeout_s=45.0)
        report: Dict[str, Any] = {
            "model": os.path.basename(model_path),
            "model_path": model_path,
            "tokenization": [],
            "logits": [],
            "greedy_generation": [],
        }

        # 1. Tokenization comparison
        for name, prompt in PROMPTS:
            llama_tok = http_post_json(f"{base_url}/tokenize", {"content": prompt, "add_special": True})
            llama_ids = llama_tok.get("tokens", [])
            rc, out, err = run_gecko_cli(gecko_bin, ["tokenize", model_path, "--prompt", prompt])
            if rc != 0:
                report["tokenization"].append({"name": name, "error": err.strip(), "exact_match": False})
                continue
            ax_tok = json.loads(out)
            ax_ids = ax_tok.get("tokens", [])
            exact = (ax_ids == llama_ids)
            report["tokenization"].append({
                "name": name,
                "exact_match": exact,
                "gecko_count": len(ax_ids),
                "llama_count": len(llama_ids),
                "gecko_ids": ax_ids,
                "llama_ids": llama_ids,
            })

        # 2. Final logits & CPU vs Metal vs llama-server top-K logprob comparison
        with tempfile.TemporaryDirectory() as tmpdir:
            for name, prompt in PROMPTS[:4] + PROMPTS[5:7]:
                llama_comp = http_post_json(
                    f"{base_url}/completions",
                    {
                        "prompt": prompt,
                        "n_predict": 1,
                        "temperature": 0.0,
                        "top_k": 1,
                        "repeat_penalty": 1.0,
                        "n_probs": 5,
                        "cache_prompt": False,
                    },
                )
                l_probs = []
                probs_list = llama_comp.get("completion_probabilities") or []
                if probs_list and probs_list[0].get("probs"):
                    l_probs = probs_list[0]["probs"]
                else:
                    # newer llama-server uses top_logprobs
                    top_lp = probs_list[0].get("top_logprobs", []) if probs_list else []
                    l_probs = [
                        {"id": item.get("id"), "tok_str": item.get("token"), "prob": math.exp(item["logprob"])}
                        for item in top_lp
                    ]

                cpu_dump = os.path.join(tmpdir, f"{name}_cpu.f32")
                rc_c, out_c, err_c = run_gecko_cli(
                    gecko_bin, ["logits", model_path, "--prompt", prompt, "--device", "cpu", "--top-k", "5", "--dump-f32", cpu_dump]
                )
                ax_cpu = json.loads(out_c) if rc_c == 0 else {"error": err_c}

                entry: Dict[str, Any] = {
                    "name": name,
                    "llama_top1": l_probs[0] if l_probs else None,
                    "llama_top5": l_probs,
                    "gecko_cpu_top1": ax_cpu.get("topk", [None])[0] if "topk" in ax_cpu else None,
                    "gecko_cpu_top5": ax_cpu.get("topk", []),
                    "top1_matches_llama_cpu": (
                        bool(l_probs and ax_cpu.get("topk"))
                        and (l_probs[0].get("id") == ax_cpu["topk"][0]["id"] or l_probs[0].get("tok_str") == ax_cpu["topk"][0]["piece"])
                    ),
                }
                if l_probs and ax_cpu.get("topk"):
                    lp_llama = math.log(max(float(l_probs[0].get("prob", 1e-12)), 1e-30)) if "prob" in l_probs[0] else float(l_probs[0].get("logprob", 0.0))
                    lp_gecko = float(ax_cpu["topk"][0]["logprob"])
                    entry["top1_logprob_abs_diff_cpu_llama"] = abs(lp_llama - lp_gecko)

                if test_metal:
                    mtl_dump = os.path.join(tmpdir, f"{name}_metal.f32")
                    rc_m, out_m, err_m = run_gecko_cli(
                        gecko_bin, ["logits", model_path, "--prompt", prompt, "--device", "metal", "--top-k", "5", "--dump-f32", mtl_dump]
                    )
                    if rc_m == 0:
                        ax_mtl = json.loads(out_m)
                        v_cpu = read_f32_file(cpu_dump)
                        v_mtl = read_f32_file(mtl_dump)
                        vec_cmp = compare_logit_vectors(v_cpu, v_mtl)
                        entry["gecko_metal_top1"] = ax_mtl.get("topk", [None])[0]
                        entry["cpu_vs_metal"] = {
                            **vec_cmp,
                            "top1_match": bool(ax_cpu.get("topk") and ax_mtl.get("topk") and ax_cpu["topk"][0]["id"] == ax_mtl["topk"][0]["id"]),
                            "gpu_ops": ax_mtl.get("gpu_ops"),
                            "cpu_fallback_ops": ax_mtl.get("cpu_fallback_ops"),
                        }
                report["logits"].append(entry)

        # 3. Greedy multi-token decode parity
        for name, label, prompt, max_toks in GEN_PROMPTS:
            llama_gen = http_post_json(
                f"{base_url}/completions",
                {
                    "prompt": prompt,
                    "n_predict": max_toks,
                    "temperature": 0.0,
                    "top_k": 1,
                    "repeat_penalty": 1.0,
                    "cache_prompt": False,
                },
            )
            llama_text = llama_gen.get("content", "")

            rc_c, out_c, _ = run_gecko_cli(
                gecko_bin,
                ["run", model_path, "--prompt", prompt, "--device", "cpu", "--max-tokens", str(max_toks), "--temp", "0.0", "--repeat-penalty", "1.0"],
            )
            cpu_text = out_c.rstrip("\n") if rc_c == 0 else ""

            mtl_text = ""
            if test_metal:
                rc_m, out_m, _ = run_gecko_cli(
                    gecko_bin,
                    ["run", model_path, "--prompt", prompt, "--device", "metal", "--max-tokens", str(max_toks), "--temp", "0.0", "--repeat-penalty", "1.0"],
                )
                mtl_text = out_m.rstrip("\n") if rc_m == 0 else ""

            common_prefix_cpu = 0
            for c1, c2 in zip(cpu_text, llama_text):
                if c1 != c2:
                    break
                common_prefix_cpu += 1

            report["greedy_generation"].append({
                "name": name,
                "label": label,
                "max_tokens": max_toks,
                "exact_cpu_vs_llama": cpu_text.strip() == llama_text.strip(),
                "exact_cpu_vs_metal": (cpu_text == mtl_text) if test_metal else None,
                "common_prefix_chars_cpu_llama": common_prefix_cpu,
                "llama_text": llama_text,
                "gecko_cpu_text": cpu_text,
                "gecko_metal_text": mtl_text if test_metal else None,
            })

        return report
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def main() -> None:
    parser = argparse.ArgumentParser(description="Gecko vs llama.cpp reference harness")
    parser.add_argument("--gecko", default="/Users/akhilesh/Documents/antigravity/gecko/build/gecko")
    parser.add_argument("--llama-server", default="/usr/local/bin/llama-server")
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--metal", action="store_true")
    parser.add_argument("--out", default="/Users/akhilesh/Documents/antigravity/gecko/benchmarks/results/ref_compare.json")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    results = []
    for idx, m in enumerate(args.models):
        results.append(evaluate_model(args.gecko, args.llama_server, os.path.expanduser(m), 18110 + idx, args.metal))

    payload = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "models": results}
    Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
