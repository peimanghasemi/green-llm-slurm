#!/bin/bash
# Serve an open-weight LLM with vLLM on one GPU node and record its energy use.
#
# Usage:
#   sbatch --export=ALL,MODEL=Qwen/Qwen2.5-7B-Instruct slurm/serve_vllm.sbatch
#
# Users reach the server through an SSH tunnel to the node (see docs/access.md).
# Nothing leaves the cluster: weights are read from a shared cache and prompts
# are never logged, only token counts and timings.

#SBATCH --job-name=llm-serve
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

MODEL=${MODEL:-Qwen/Qwen2.5-7B-Instruct}
PORT=${PORT:-8000}
DTYPE=${DTYPE:-auto}
QUANT=${QUANT:-}                 # e.g. awq or gptq for quantised checkpoints
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.90}
MAX_LEN=${MAX_LEN:-8192}

export HF_HOME=${HF_HOME:-/shared/models/hf-cache}   # shared, read-only model cache
export HF_HUB_OFFLINE=1                               # never download at run time
export VLLM_NO_USAGE_STATS=1                          # no telemetry
export DO_NOT_TRACK=1

RUN_DIR=runs/${SLURM_JOB_ID}
mkdir -p "$RUN_DIR" logs

module load cuda 2>/dev/null || true
source "${VENV:-$HOME/venvs/greenllm}/bin/activate"

# 1) energy monitor in the background; Slurm sends SIGTERM at job end
greenllm monitor --out "$RUN_DIR/power.csv" --interval 1 &
MON_PID=$!
trap 'kill -TERM $MON_PID 2>/dev/null; wait $MON_PID 2>/dev/null;
      greenllm report --power "$RUN_DIR/power.csv" \
        $( [ -f "$RUN_DIR/requests.jsonl" ] && echo --requests "$RUN_DIR/requests.jsonl" ) \
        --job "$SLURM_JOB_ID" --model "$MODEL" --out-dir "$RUN_DIR" \
        ${CARBON_INTENSITY:+--carbon-intensity $CARBON_INTENSITY} || true' EXIT

echo "Serving $MODEL on $(hostname):$PORT (job $SLURM_JOB_ID)"

# 2) OpenAI-compatible server
QUANT_ARG=()
[ -n "$QUANT" ] && QUANT_ARG=(--quantization "$QUANT")

python -m vllm.entrypoints.openai.api_server \
    --model "$MODEL" \
    --host 127.0.0.1 --port "$PORT" \
    --dtype "$DTYPE" "${QUANT_ARG[@]}" \
    --gpu-memory-utilization "$GPU_MEM_UTIL" \
    --max-model-len "$MAX_LEN" \
    --disable-log-requests
