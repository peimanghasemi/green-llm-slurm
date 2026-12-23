"""Command line interface: ``greenllm monitor | bench | report``."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from . import bench, energy, report


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="greenllm", description="Energy-aware local LLM serving on Slurm")
    sub = p.add_subparsers(dest="cmd", required=True)

    m = sub.add_parser("monitor", help="sample GPU power until stopped")
    m.add_argument("--out", type=Path, required=True)
    m.add_argument("--interval", type=float, default=1.0)
    m.add_argument("--duration", type=float, default=None)
    m.add_argument("--backend", choices=["auto", "nvml", "nvidia-smi"], default="auto")

    b = sub.add_parser("bench", help="send requests to an OpenAI-compatible endpoint")
    b.add_argument("--base-url", default="http://localhost:8000/v1")
    b.add_argument("--model", required=True)
    b.add_argument("--requests", type=int, default=50)
    b.add_argument("--concurrency", type=int, default=8)
    b.add_argument("--max-tokens", type=int, default=256)
    b.add_argument("--prompts", type=Path, default=None)
    b.add_argument("--log", type=Path, required=True)

    r = sub.add_parser("report", help="build an energy report for a job")
    r.add_argument("--power", type=Path, required=True)
    r.add_argument("--requests", type=Path, default=None)
    r.add_argument("--job", default=os.environ.get("SLURM_JOB_ID", "local"))
    r.add_argument("--model", default="unknown")
    r.add_argument("--carbon-intensity", type=float, default=None,
                   help="grid carbon intensity in gCO2e/kWh for your site")
    r.add_argument("--out-dir", type=Path, default=Path("reports"))

    a = p.parse_args(argv)

    if a.cmd == "monitor":
        n = energy.monitor(a.out, a.interval, a.duration, energy.get_reader(a.backend))
        print(f"wrote {n} sampling rounds to {a.out}")
    elif a.cmd == "bench":
        send = bench.make_sender(a.base_url, a.model, a.max_tokens,
                                 api_key=os.environ.get("OPENAI_API_KEY", "local"))
        res = bench.run(bench.load_prompts(a.prompts), a.requests, a.concurrency, a.log, send)
        ok = sum(x["ok"] for x in res)
        print(f"{ok}/{len(res)} requests succeeded, log: {a.log}")
    elif a.cmd == "report":
        samples = energy.read_samples(a.power)
        reqs = report.read_requests(a.requests) if a.requests else []
        rep = report.build_report(samples, reqs, a.job, a.model, a.carbon_intensity)
        md, js = report.save_report(rep, a.out_dir)
        print(rep.to_markdown())
        print(f"saved {md} and {js}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
