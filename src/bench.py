"""Benchmark local Ollama and llama.cpp servers (TTFT, tokens/sec, RSS memory).

Uses streaming responses to measure Time To First Token (TTFT) accurately.
Run after starting Ollama (port 11434) and/or llama-cpp-python server (port 8080).
"""

from __future__ import annotations

import json
import subprocess
import time
import urllib.request
from typing import Any

PROMPTS = [
    ("Короткий", "Что такое KV-cache в LLM? Ответь в двух предложениях."),
    (
        "Средний",
        "Сравни Ollama и llama.cpp для локального запуска LLM на ноутбуке без GPU. "
        "Дай 4 коротких пункта.",
    ),
]


def _rss_mb(pattern: str) -> float:
    try:
        out = subprocess.check_output(
            ["pgrep", "-af", pattern], text=True, stderr=subprocess.DEVNULL
        )
    except subprocess.CalledProcessError:
        return 0.0
    total_kb = 0
    for line in out.splitlines():
        parts = line.split(maxsplit=1)
        if not parts or not parts[0].isdigit():
            continue
        pid = parts[0]
        try:
            with open(f"/proc/{pid}/status", encoding="utf-8") as fh:
                for row in fh:
                    if row.startswith("VmRSS:"):
                        total_kb += int(row.split()[1])
                        break
        except OSError:
            continue
    return round(total_kb / 1024, 1)


def bench_ollama(model: str, prompt: str, num_predict: int = 160) -> dict[str, Any]:
    url = "http://127.0.0.1:11434/api/chat"
    payload = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": True,
            "options": {"temperature": 0.2, "num_predict": num_predict},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url, data=payload, headers={"Content-Type": "application/json"}, method="POST"
    )
    t0 = time.perf_counter()
    ttft = None
    chunks = []
    final: dict[str, Any] = {}
    with urllib.request.urlopen(req, timeout=180) as resp:
        for raw in resp:
            line = raw.decode("utf-8").strip()
            if not line:
                continue
            data = json.loads(line)
            content = data.get("message", {}).get("content", "")
            if content:
                if ttft is None:
                    ttft = time.perf_counter() - t0
                chunks.append(content)
            if data.get("done"):
                final = data
                break
    total_s = time.perf_counter() - t0
    eval_count = int(final.get("eval_count", 0))
    eval_ns = int(final.get("eval_duration", 0))
    prompt_count = int(final.get("prompt_eval_count", 0))
    prompt_ns = int(final.get("prompt_eval_duration", 0))
    gen_tps = eval_count / (eval_ns / 1e9) if eval_ns else 0.0
    pp_tps = prompt_count / (prompt_ns / 1e9) if prompt_ns else 0.0
    return {
        "engine": f"Ollama ({model})",
        "ttft_s": round(ttft or total_s, 3),
        "total_s": round(total_s, 2),
        "prompt_tokens": prompt_count,
        "gen_tokens": eval_count,
        "prompt_tps": round(pp_tps, 2),
        "gen_tps": round(gen_tps, 2),
        "rss_mb": _rss_mb("ollama"),
        "preview": "".join(chunks).replace("\n", " ")[:140],
    }


def bench_llama_cpp(
    prompt: str, max_tokens: int = 160, port: int = 8080
) -> dict[str, Any]:
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    payload = json.dumps(
        {
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2,
            "max_tokens": max_tokens,
            "stream": True,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url, data=payload, headers={"Content-Type": "application/json"}, method="POST"
    )
    t0 = time.perf_counter()
    ttft = None
    chunks = []
    token_events = 0
    with urllib.request.urlopen(req, timeout=180) as resp:
        for raw in resp:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data: "):
                continue
            body = line[6:]
            if body == "[DONE]":
                break
            data = json.loads(body)
            delta = (
                data.get("choices", [{}])[0].get("delta", {}).get("content", "")
            )
            if delta:
                if ttft is None:
                    ttft = time.perf_counter() - t0
                chunks.append(delta)
                token_events += 1
    total_s = time.perf_counter() - t0
    gen_s = max(total_s - (ttft or 0.0), 1e-6)
    return {
        "engine": f"llama.cpp server (:{port})",
        "ttft_s": round(ttft or total_s, 3),
        "total_s": round(total_s, 2),
        "prompt_tokens": None,
        "gen_tokens": token_events,
        "prompt_tps": None,
        "gen_tps": round(max(token_events - 1, 1) / gen_s, 2),
        "rss_mb": _rss_mb("llama_cpp.server"),
        "preview": "".join(chunks).replace("\n", " ")[:140],
    }


def _check(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=2) as r:
            return r.status == 200
    except Exception:
        return False


def main() -> None:
    import sys

    target = sys.argv[1] if len(sys.argv) > 1 else "auto"
    model = sys.argv[2] if len(sys.argv) > 2 else "llama3.2:3b"
    results = []

    if target in ("auto", "ollama") and _check("http://127.0.0.1:11434/api/tags"):
        # Warm-up skipped on purpose only when caller runs separately
        for label, prompt in PROMPTS:
            res = bench_ollama(model, prompt)
            res["case"] = label
            results.append(res)
            print(json.dumps(res, ensure_ascii=False))
    elif target == "ollama":
        raise SystemExit("Ollama server is not reachable on http://127.0.0.1:11434")

    if target in ("auto", "llama") and _check("http://127.0.0.1:8080/v1/models"):
        for label, prompt in PROMPTS:
            res = bench_llama_cpp(prompt)
            res["case"] = label
            results.append(res)
            print(json.dumps(res, ensure_ascii=False))
    elif target == "llama":
        raise SystemExit("llama.cpp server is not reachable on http://127.0.0.1:8080")

    if not results:
        raise SystemExit("No local inference servers found on :11434 or :8080")


if __name__ == "__main__":
    main()
