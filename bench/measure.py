#!/usr/bin/env python3
"""Measure prefill and decode speed of an OpenAI-compatible local server (vLLM, llama.cpp, MLX...).

Standard library only. Sends streaming chat completions with a prompt of roughly
--input-tokens tokens, at several concurrency levels, and prints JSON you can paste
into data/benchmarks.yaml (as a contributed benchmark, with your hardware and date).

Example:
  python bench/measure.py --base-url http://localhost:8000/v1 --model Qwen/Qwen3.6-35B-A3B \
      --input-tokens 32000 --output-tokens 512 --concurrency 1 4 8 --hardware "DGX Spark"
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

FILLER = "Revenue grew while margins narrowed and working capital increased. "


def make_prompt(input_tokens: int) -> str:
    # ~12 tokens per filler sentence is an approximation; the server's usage field gives the real count.
    n = max(1, input_tokens // 12)
    return (FILLER * n) + "\nSummarise the risks in the text above."


def one_request(base_url: str, model: str, prompt: str, output_tokens: int, timeout: float) -> dict:
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": output_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }).encode()
    req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    first = None
    chunks = 0
    usage = {}
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                obj = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            delta = choices[0].get("delta", {}) if choices else {}
            if delta.get("content"):
                if first is None:
                    first = time.perf_counter()
                chunks += 1
    end = time.perf_counter()
    ttft = (first - t0) if first else (end - t0)
    out_tokens = usage.get("completion_tokens") or chunks
    decode_time = max(end - (first or t0), 1e-9)
    return {
        "ttft_s": ttft,
        "output_tokens": out_tokens,
        "prompt_tokens": usage.get("prompt_tokens"),
        "decode_tok_s": (out_tokens - 1) / decode_time if out_tokens > 1 else 0.0,
        "total_s": end - t0,
    }


def run_level(args, c: int) -> dict:
    prompt = make_prompt(args.input_tokens)
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=c) as ex:
        results = list(ex.map(lambda _: one_request(args.base_url, args.model, prompt, args.output_tokens, args.timeout), range(c)))
    wall = time.perf_counter() - start
    prompt_tokens = [r["prompt_tokens"] for r in results if r["prompt_tokens"]]
    ptok = statistics.mean(prompt_tokens) if prompt_tokens else None
    ttft = statistics.median(r["ttft_s"] for r in results)
    return {
        "concurrency": c,
        "prompt_tokens": ptok,
        "median_ttft_s": round(ttft, 3),
        "prefill_tok_s_estimate": round(ptok / ttft, 1) if ptok and ttft > 0 else None,
        "median_decode_tok_s_per_request": round(statistics.median(r["decode_tok_s"] for r in results), 2),
        "aggregate_output_tok_s": round(sum(r["output_tokens"] for r in results) / wall, 1),
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base-url", default="http://localhost:8000/v1")
    p.add_argument("--model", required=True)
    p.add_argument("--input-tokens", type=int, default=2000)
    p.add_argument("--output-tokens", type=int, default=256)
    p.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 8])
    p.add_argument("--hardware", default="unknown", help="label for the box under test")
    p.add_argument("--timeout", type=float, default=600)
    a = p.parse_args(argv)
    out = {"hardware": a.hardware, "model": a.model, "input_tokens_requested": a.input_tokens,
           "output_tokens": a.output_tokens, "date": time.strftime("%Y-%m-%d"),
           "levels": [run_level(a, c) for c in a.concurrency]}
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
