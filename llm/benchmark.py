"""Lab 6: measure how fast your LLM server is, at concurrency 1 and 4.

    python -m llm.benchmark                       # your laptop (the gateway on port 8001)
    python -m llm.benchmark --base-url http://localhost:8003/v1 --model qwen2.5:3b --cost-per-hour 0.216  # cloud size
    python -m llm.benchmark --base-url https://<your-app>.azurecontainerapps.io/v1 --model qwen2.5:3b --cost-per-hour 0.216

For every concurrency level it sends --requests streaming chat requests (that many at the same time) and reports
  time to first token (TTFT)   how long you wait before the first word appears (median and worst)
  tokens per second            all generated tokens divided by the wall-clock time: the speed of the whole server
  cost per million tokens      only when you pass --cost-per-hour: hourly price / (tokens per second * 3600) * 1,000,000
Paste the table into COST.md. Needs nothing but the Python standard library.
"""

import argparse
import json
import statistics
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from llm import settings

PROMPT = "Explain in three sentences why a telecom company should watch customer churn."


def one_request(base_url: str, model: str, max_tokens: int) -> tuple[float, int, float]:
    """One streaming request. Returns (seconds to first token, completion tokens, total seconds)."""
    body = {
        "model": model,
        "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        **settings.NO_THINKING,  # answer straight away, without the thinking step (vLLM and Ollama)
    }
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    start, first, tokens = time.perf_counter(), None, 0
    with urllib.request.urlopen(req, timeout=900) as resp:
        for raw in resp:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            if chunk.get("usage"):
                tokens = chunk["usage"]["completion_tokens"]
            choices = chunk.get("choices") or []
            if choices and choices[0].get("delta", {}).get("content") and first is None:
                first = time.perf_counter() - start
    total = time.perf_counter() - start
    return (first if first is not None else total), tokens, total


def run_level(base_url: str, model: str, concurrency: int, requests: int, max_tokens: int) -> dict:
    wall = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = list(pool.map(lambda _: one_request(base_url, model, max_tokens), range(requests)))
    wall = time.perf_counter() - wall
    ttfts = [r[0] for r in results]
    tokens = sum(r[1] for r in results)
    return {
        "concurrency": concurrency,
        "ttft_median": statistics.median(ttfts),
        "ttft_worst": max(ttfts),
        "tokens_per_s": tokens / wall,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:8001/v1")
    ap.add_argument("--model", default=settings.model())
    ap.add_argument("--requests", type=int, default=8, help="requests per concurrency level")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--cost-per-hour", type=float, default=0.0, help="what the server costs per hour in USD (cloud only)")
    a = ap.parse_args()

    print("warming up (the first request is slow: the model loads into memory)...")
    one_request(a.base_url, a.model, 16)
    rows = [run_level(a.base_url, a.model, c, a.requests, a.max_tokens) for c in (1, 4)]

    print("\n| Concurrency | TTFT median (s) | TTFT worst (s) | Tokens/s (all requests) | $ per 1M tokens |")
    print("|---|---|---|---|---|")
    for r in rows:
        cost = "n/a"
        if a.cost_per_hour and r["tokens_per_s"]:
            cost = f"{a.cost_per_hour / (r['tokens_per_s'] * 3600) * 1_000_000:.2f}"
        print(f"| {r['concurrency']} | {r['ttft_median']:.2f} | {r['ttft_worst']:.2f} | {r['tokens_per_s']:.1f} | {cost} |")


if __name__ == "__main__":
    main()
