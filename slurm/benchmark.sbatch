#!/bin/bash
# Start a model, run a fixed load against it and write an energy report.
# Run it once per model / quantisation to compare energy per 1k tokens:
#
#   for m in Qwen/Qwen2.5-7B-Instruct Qwen/Qwen2.5-7B-Instruct-AWQ; do
#     sbatch --export=ALL,MODEL=$m slurm/benchmark.sbatch
#   done

#SBATCH --job-name=llm-bench
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

MODEL=${MODEL:-Qwen/Qwen2.5-7B-Instruct}
QUANT=${QUANT:-}
PORT=${PORT:-8000}
N_REQ=${N_REQ:-200}
CONC=${CONC:-16}

export HF_HOME=${HF_HOME:-/shared/models/hf-cache}
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1

RUN_DIR=runs/${SLURM_JOB_ID}
mkdir -p "$RUN_DIR" logs
module load cuda 2>/dev/null || true
source "${VENV:-$HOME/venvs/greenllm}/bin/activate"

QUANT_ARG=()
[ -n "$QUANT" ] && QUANT_ARG=(--quantization "$QUANT")

python -m vllm.entrypoints.openai.api_server --model "$MODEL" \
    --host 127.0.0.1 --port "$PORT" "${QUANT_ARG[@]}" --disable-log-requests &
SERVER_PID=$!

# wait until the server answers (model loading can take a few minutes)
for _ in $(seq 1 120); do
    curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null && break
    sleep 5
done

# measure only the load phase, not model loading
greenllm monitor --out "$RUN_DIR/power.csv" --interval 0.5 &
MON_PID=$!

greenllm bench --base-url "http://127.0.0.1:$PORT/v1" --model "$MODEL" \
    --requests "$N_REQ" --concurrency "$CONC" --log "$RUN_DIR/requests.jsonl"

kill -TERM $MON_PID; wait $MON_PID || true
kill $SERVER_PID; wait $SERVER_PID 2>/dev/null || true

greenllm report --power "$RUN_DIR/power.csv" --requests "$RUN_DIR/requests.jsonl" \
    --job "$SLURM_JOB_ID" --model "$MODEL${QUANT:+ ($QUANT)}" --out-dir "$RUN_DIR" \
    ${CARBON_INTENSITY:+--carbon-intensity $CARBON_INTENSITY}
