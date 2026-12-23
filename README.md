# green-llm-slurm

Run open-weight large language models on your own GPU cluster with Slurm, keep
all data on premises, and measure how much energy every job uses.

The repository is a small, practical starting point for a research computing
team that wants to offer local LLMs as a shared service. It has three parts.

| Part | What it gives you |
|---|---|
| `slurm/` | sbatch scripts that serve a model with [vLLM](https://github.com/vllm-project/vllm) behind an OpenAI-compatible API, or benchmark it under a fixed load |
| `src/greenllm/` | a small Python tool that samples GPU power, integrates it to energy and reports Wh per 1,000 output tokens, idle share and (optionally) CO2e |
| `policies/` | templates for data protection, responsible use of AI and compute resources, aligned with the GDPR and the EU AI Act |

## Why measure energy

Choosing a model is usually a decision about quality. On a shared cluster it is
also a decision about GPU hours and electricity. Measuring energy per job makes
the trade-off visible, for example between a 7B model in full precision, the same
model quantised, and a much larger model. The numbers help to

* pick the smallest model that is good enough for a task,
* find GPUs that are reserved but idle,
* report the footprint of AI services in a transparent way.

## Quick start

```bash
# on a login node
python -m venv ~/venvs/greenllm && source ~/venvs/greenllm/bin/activate
pip install -e ".[nvml,serve]"

# serve a model for 8 hours
sbatch --export=ALL,MODEL=Qwen/Qwen2.5-7B-Instruct-AWQ,QUANT=awq slurm/serve_vllm.sbatch

# compare two variants under the same load
for m in Qwen/Qwen2.5-7B-Instruct Qwen/Qwen2.5-7B-Instruct-AWQ; do
  sbatch --export=ALL,MODEL=$m,CARBON_INTENSITY=<gCO2e/kWh for your site> slurm/benchmark.sbatch
done
```

Each job writes `runs/<jobid>/power.csv`, `requests.jsonl` and an
`energy_report_<jobid>.md`:

```
| Metric | Value |
|---|---|
| GPU energy | ... Wh |
| Mean GPU utilisation | ... % |
| Idle share (util < 5 %) | ... % |
| Throughput | ... tokens/s |
| Energy per 1k output tokens | ... Wh |
| Estimated CO2e | ... g |
```

How users reach a running server is described in [docs/access.md](docs/access.md).

## The `greenllm` tool

```bash
greenllm monitor --out power.csv --interval 1           # runs until SIGTERM (end of Slurm job)
greenllm bench   --model <name> --requests 200 --concurrency 16 --log requests.jsonl
greenllm report  --power power.csv --requests requests.jsonl --model <name> --carbon-intensity 120
```

* Power is read through NVML (`pip install nvidia-ml-py`) or, as a fallback,
  from `nvidia-smi`. Unsupported fields (`[N/A]`) count as zero instead of failing.
* Energy is the trapezoidal integral of power over time, per GPU.
* Only token counts and timings are logged, never prompts or answers.
* GPU power covers the accelerators only. CPU, memory, network and cooling are
  not included, so the result is a lower bound for the job.

## Data protection by design

* The server listens on `127.0.0.1` of the compute node; access goes through an
  SSH tunnel with the user's own cluster account.
* Model weights come from a shared, read-only cache, and `HF_HUB_OFFLINE=1`
  stops any download at run time.
* Request logging and usage statistics of vLLM are switched off.
* `configs/models.yaml` records, for each model, the highest data
  classification it may be used with.

## Green AI practices

Measurement is the first step. The practices it supports are listed in
[docs/green-ai.md](docs/green-ai.md): right-sizing models, quantisation,
batching, short time limits for interactive jobs and releasing idle GPUs.

## Tests

```bash
pip install -e ".[dev]"
pytest
ruff check .
```

The tests run without a GPU: power traces are synthetic and the benchmark talks
to a small fake OpenAI-compatible server.

## Licence

MIT, see [LICENSE](LICENSE).
