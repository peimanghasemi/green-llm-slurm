"""Small load generator for an OpenAI-compatible endpoint (vLLM, llama.cpp, TGI).

Every request is logged as one JSON line with start/end time and token
counts, which ``greenllm report`` joins with the GPU power trace.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

DEFAULT_PROMPTS = [
    "Summarise the main idea of linear programming in three sentences.",
    "Explain what a Slurm job array is and when to use it.",
    "Write a short Python function that computes a moving average.",
    "List four ways to reduce the energy use of model inference.",
    "What is the difference between precision and recall?",
]


def load_prompts(path: Path | None) -> list[str]:
    if path is None:
        return DEFAULT_PROMPTS
    return [p.strip() for p in Path(path).read_text().splitlines() if p.strip()]


def make_sender(base_url: str, model: str, max_tokens: int, api_key: str = "local",
                timeout: float = 300.0) -> Callable[[str], dict]:
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}"}

    def send(prompt: str) -> dict:
        start = time.time()
        try:
            r = requests.post(url, headers=headers, timeout=timeout, json={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "temperature": 0.2,
            })
            r.raise_for_status()
            usage = r.json().get("usage", {})
            return {"start": start, "end": time.time(), "ok": True,
                    "prompt_tokens": usage.get("prompt_tokens", 0),
                    "completion_tokens": usage.get("completion_tokens", 0)}
        except Exception as exc:  # log the failure, keep the benchmark running
            return {"start": start, "end": time.time(), "ok": False,
                    "prompt_tokens": 0, "completion_tokens": 0, "error": str(exc)[:200]}

    return send


def run(prompts: list[str], n_requests: int, concurrency: int, log_path: Path,
        send: Callable[[str], dict]) -> list[dict]:
    jobs = [prompts[i % len(prompts)] for i in range(n_requests)]
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = list(pool.map(send, jobs))
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a") as fh:
        for res in results:
            fh.write(json.dumps(res) + "\n")
    return results
