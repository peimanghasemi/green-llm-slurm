"""Turn a power trace and a request log into an energy report for one job."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from .energy import Sample, integrate_energy_wh, mean_utilisation


@dataclass
class Request:
    start: float
    end: float
    prompt_tokens: int
    completion_tokens: int
    ok: bool = True


@dataclass
class EnergyReport:
    job: str
    model: str
    gpus: int
    wall_time_s: float
    energy_wh: float
    mean_power_w: float
    mean_util_pct: float
    idle_share: float
    requests: int
    failed_requests: int
    output_tokens: int
    tokens_per_s: float
    wh_per_1k_output_tokens: float | None
    co2_g: float | None

    def to_markdown(self) -> str:
        rows = [
            ("Job", self.job),
            ("Model", self.model),
            ("GPUs", self.gpus),
            ("Wall time", f"{self.wall_time_s:.0f} s"),
            ("GPU energy", f"{self.energy_wh:.2f} Wh"),
            ("Mean power (all GPUs)", f"{self.mean_power_w:.0f} W"),
            ("Mean GPU utilisation", f"{self.mean_util_pct:.0f} %"),
            ("Idle share (util < 5 %)", f"{self.idle_share * 100:.0f} %"),
            ("Requests (failed)", f"{self.requests} ({self.failed_requests})"),
            ("Output tokens", self.output_tokens),
            ("Throughput", f"{self.tokens_per_s:.1f} tokens/s"),
            ("Energy per 1k output tokens",
             "n/a" if self.wh_per_1k_output_tokens is None else f"{self.wh_per_1k_output_tokens:.3f} Wh"),
            ("Estimated CO2e", "n/a (no carbon intensity given)" if self.co2_g is None else f"{self.co2_g:.1f} g"),
        ]
        lines = ["| Metric | Value |", "|---|---|"] + [f"| {k} | {v} |" for k, v in rows]
        return "\n".join(lines) + "\n"


def read_requests(path: Path) -> list[Request]:
    reqs = []
    with Path(path).open() as fh:
        for line in fh:
            if line.strip():
                d = json.loads(line)
                reqs.append(Request(d["start"], d["end"], int(d.get("prompt_tokens", 0)),
                                    int(d.get("completion_tokens", 0)), bool(d.get("ok", True))))
    return reqs


def build_report(
    samples: Sequence[Sample],
    requests: Sequence[Request] = (),
    job: str = "local",
    model: str = "unknown",
    carbon_g_per_kwh: float | None = None,
    idle_threshold_pct: float = 5.0,
) -> EnergyReport:
    if not samples:
        raise ValueError("no power samples")

    energy = integrate_energy_wh(samples)
    total_wh = sum(energy.values())
    t0 = min(s.timestamp for s in samples)
    t1 = max(s.timestamp for s in samples)
    wall = max(t1 - t0, 1e-9)

    idle = sum(1 for s in samples if s.util_pct < idle_threshold_pct) / len(samples)
    ok = [r for r in requests if r.ok]
    out_tokens = sum(r.completion_tokens for r in ok)

    return EnergyReport(
        job=job,
        model=model,
        gpus=len(energy),
        wall_time_s=wall,
        energy_wh=total_wh,
        mean_power_w=total_wh * 3600.0 / wall,
        mean_util_pct=mean_utilisation(samples),
        idle_share=idle,
        requests=len(requests),
        failed_requests=len(requests) - len(ok),
        output_tokens=out_tokens,
        tokens_per_s=out_tokens / wall,
        wh_per_1k_output_tokens=(total_wh / out_tokens * 1000.0) if out_tokens else None,
        co2_g=(total_wh / 1000.0 * carbon_g_per_kwh) if carbon_g_per_kwh is not None else None,
    )


def save_report(report: EnergyReport, out_dir: Path) -> tuple[Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    md = out_dir / f"energy_report_{report.job}.md"
    js = out_dir / f"energy_report_{report.job}.json"
    md.write_text(f"# Energy report: {report.job}\n\n" + report.to_markdown())
    js.write_text(json.dumps(asdict(report), indent=2))
    return md, js
