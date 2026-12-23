import json

import pytest

from greenllm import cli
from greenllm.energy import (
    Sample,
    integrate_energy_wh,
    monitor,
    parse_nvidia_smi,
    read_samples,
    write_samples,
)
from greenllm.report import Request, build_report


def constant_trace(power_w, seconds, gpus=1, util=80.0, step=1.0):
    return [Sample(t * step, g, power_w, util, 1000.0)
            for t in range(int(seconds / step) + 1) for g in range(gpus)]


def test_constant_power_energy():
    # 300 W for one hour = 300 Wh
    e = integrate_energy_wh(constant_trace(300.0, 3600, step=10))
    assert e[0] == pytest.approx(300.0)


def test_linear_ramp_trapezoid_is_exact():
    s = [Sample(0, 0, 0.0, 0, 0), Sample(3600, 0, 200.0, 0, 0)]
    assert integrate_energy_wh(s)[0] == pytest.approx(100.0)


def test_multi_gpu_and_unsorted():
    s = constant_trace(100.0, 360, gpus=2)
    s.reverse()
    e = integrate_energy_wh(s)
    assert set(e) == {0, 1}
    assert e[0] == pytest.approx(10.0) and e[1] == pytest.approx(10.0)


def test_parse_nvidia_smi_handles_na():
    text = "0, 250.31, 97, 40000\n1, [N/A], 0, 512\n"
    s = parse_nvidia_smi(text, 5.0)
    assert [x.gpu for x in s] == [0, 1]
    assert s[0].power_w == pytest.approx(250.31)
    assert s[1].power_w == 0.0


def test_csv_roundtrip(tmp_path):
    p = tmp_path / "power.csv"
    write_samples(p, constant_trace(150.0, 5))
    write_samples(p, [Sample(6, 0, 150.0, 50, 10)])
    back = read_samples(p)
    assert len(back) == 7
    assert integrate_energy_wh(back)[0] == pytest.approx(150.0 * 6 / 3600)


def test_monitor_with_fake_reader(tmp_path):
    clock = {"t": 0.0}

    def reader():
        clock["t"] += 1.0
        return [Sample(clock["t"], 0, 200.0, 90.0, 1.0)]

    out = tmp_path / "p.csv"
    n = monitor(out, interval_s=0.0, duration_s=0.05, reader=reader, sleep=lambda _: None)
    assert n >= 1
    assert len(read_samples(out)) == n


def test_report_metrics():
    samples = constant_trace(400.0, 360)  # 40 Wh over 6 minutes
    reqs = [Request(0, 1, 50, 1000), Request(1, 2, 50, 1000), Request(2, 3, 0, 0, ok=False)]
    rep = build_report(samples, reqs, job="t", model="m", carbon_g_per_kwh=100.0)
    assert rep.energy_wh == pytest.approx(40.0)
    assert rep.mean_power_w == pytest.approx(400.0)
    assert rep.output_tokens == 2000
    assert rep.failed_requests == 1
    assert rep.wh_per_1k_output_tokens == pytest.approx(20.0)
    assert rep.co2_g == pytest.approx(4.0)
    assert "Energy per 1k output tokens" in rep.to_markdown()


def test_idle_share():
    busy = constant_trace(300.0, 9, util=90.0)
    idle = [Sample(10 + t, 0, 60.0, 0.0, 0) for t in range(10)]
    rep = build_report(busy + idle)
    assert rep.idle_share == pytest.approx(0.5)
    assert rep.wh_per_1k_output_tokens is None and rep.co2_g is None


def test_report_requires_samples():
    with pytest.raises(ValueError):
        build_report([])


def test_cli_report(tmp_path, capsys):
    power = tmp_path / "power.csv"
    write_samples(power, constant_trace(250.0, 120))
    log = tmp_path / "requests.jsonl"
    log.write_text("\n".join(json.dumps({"start": i, "end": i + 1, "ok": True,
                                         "prompt_tokens": 10, "completion_tokens": 500})
                             for i in range(4)))
    rc = cli.main(["report", "--power", str(power), "--requests", str(log),
                   "--job", "42", "--model", "test", "--out-dir", str(tmp_path)])
    assert rc == 0
    data = json.loads((tmp_path / "energy_report_42.json").read_text())
    assert data["output_tokens"] == 2000
    assert "GPU energy" in capsys.readouterr().out
