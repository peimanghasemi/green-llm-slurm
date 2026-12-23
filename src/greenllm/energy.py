"""GPU power sampling and energy accounting.

The monitor polls the GPUs at a fixed interval and integrates power over time
(trapezoidal rule) to get energy in watt-hours. Two backends are supported:

* ``nvml``       - uses the NVIDIA Management Library through ``pynvml``
* ``nvidia-smi`` - parses ``nvidia-smi --query-gpu`` output (no extra package)

Samples are written to a CSV file so that the energy of a job can be
recomputed or joined with request logs later.
"""

from __future__ import annotations

import csv
import shutil
import signal
import subprocess
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path


@dataclass(frozen=True)
class Sample:
    timestamp: float  # seconds since epoch
    gpu: int
    power_w: float
    util_pct: float
    mem_used_mib: float


# --------------------------------------------------------------------------
# Backends
# --------------------------------------------------------------------------

def _read_nvidia_smi() -> list[Sample]:
    out = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,power.draw,utilization.gpu,memory.used",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return parse_nvidia_smi(out, time.time())


def parse_nvidia_smi(text: str, timestamp: float) -> list[Sample]:
    """Parse the CSV printed by ``nvidia-smi --query-gpu``.

    Values reported as ``[N/A]`` are treated as zero so that a single
    unsupported field does not break the whole measurement.
    """
    samples = []
    for line in text.strip().splitlines():
        if not line.strip():
            continue
        fields = [f.strip() for f in line.split(",")]
        idx, power, util, mem = (fields + ["0"] * 4)[:4]

        def num(v: str) -> float:
            try:
                return float(v)
            except ValueError:
                return 0.0

        samples.append(Sample(timestamp, int(num(idx)), num(power), num(util), num(mem)))
    return samples


def _make_nvml_reader() -> Callable[[], list[Sample]]:
    import pynvml  # optional dependency

    pynvml.nvmlInit()
    handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in range(pynvml.nvmlDeviceGetCount())]

    def read() -> list[Sample]:
        now = time.time()
        res = []
        for i, h in enumerate(handles):
            power = pynvml.nvmlDeviceGetPowerUsage(h) / 1000.0  # mW -> W
            util = pynvml.nvmlDeviceGetUtilizationRates(h).gpu
            mem = pynvml.nvmlDeviceGetMemoryInfo(h).used / 2**20
            res.append(Sample(now, i, power, float(util), mem))
        return res

    return read


def get_reader(backend: str = "auto") -> Callable[[], list[Sample]]:
    if backend in ("auto", "nvml"):
        try:
            return _make_nvml_reader()
        except Exception:
            if backend == "nvml":
                raise
    if shutil.which("nvidia-smi") is None:
        raise RuntimeError("No GPU backend available: install pynvml or put nvidia-smi on PATH")
    return _read_nvidia_smi


# --------------------------------------------------------------------------
# Energy integration
# --------------------------------------------------------------------------

def integrate_energy_wh(samples: Iterable[Sample]) -> dict[int, float]:
    """Energy per GPU in Wh using the trapezoidal rule.

    Samples may come in any order and may mix several GPUs.
    """
    by_gpu: dict[int, list[Sample]] = {}
    for s in samples:
        by_gpu.setdefault(s.gpu, []).append(s)

    energy = {}
    for gpu, seq in by_gpu.items():
        seq.sort(key=lambda s: s.timestamp)
        joules = 0.0
        for a, b in pairwise(seq):
            dt = b.timestamp - a.timestamp
            if dt > 0:
                joules += 0.5 * (a.power_w + b.power_w) * dt
        energy[gpu] = joules / 3600.0
    return energy


def mean_utilisation(samples: Sequence[Sample]) -> float:
    return sum(s.util_pct for s in samples) / len(samples) if samples else 0.0


# --------------------------------------------------------------------------
# CSV I/O
# --------------------------------------------------------------------------

FIELDS = ["timestamp", "gpu", "power_w", "util_pct", "mem_used_mib"]


def write_samples(path: Path, samples: Iterable[Sample], append: bool = True) -> None:
    path = Path(path)
    new = not path.exists() or not append
    with path.open("a" if append else "w", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(FIELDS)
        for s in samples:
            w.writerow([f"{s.timestamp:.3f}", s.gpu, f"{s.power_w:.2f}", f"{s.util_pct:.1f}", f"{s.mem_used_mib:.0f}"])


def read_samples(path: Path) -> list[Sample]:
    with Path(path).open(newline="") as fh:
        return [
            Sample(float(r["timestamp"]), int(r["gpu"]), float(r["power_w"]),
                   float(r["util_pct"]), float(r["mem_used_mib"]))
            for r in csv.DictReader(fh)
        ]


# --------------------------------------------------------------------------
# Monitor loop
# --------------------------------------------------------------------------

def monitor(
    out_csv: Path,
    interval_s: float = 1.0,
    duration_s: float | None = None,
    reader: Callable[[], list[Sample]] | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    """Sample until ``duration_s`` has passed or SIGTERM/SIGINT is received.

    Slurm sends SIGTERM to job steps at the end of a job, so the monitor can
    simply run in the background of an sbatch script. Returns the number of
    sampling rounds.
    """
    reader = reader or get_reader()
    stop = {"flag": False}

    def _stop(*_):
        stop["flag"] = True

    old_term = signal.signal(signal.SIGTERM, _stop)
    old_int = signal.signal(signal.SIGINT, _stop)
    rounds = 0
    start = time.time()
    try:
        while not stop["flag"]:
            write_samples(out_csv, reader())
            rounds += 1
            if duration_s is not None and time.time() - start >= duration_s:
                break
            sleep(interval_s)
    finally:
        signal.signal(signal.SIGTERM, old_term)
        signal.signal(signal.SIGINT, old_int)
    return rounds
