#!/bin/bash
# Matched CALM BF16 check for Qwen3-0.6B, 1.7B, and 4B on Great Lakes (A40).
# Submit from the repository root, pointing PY at a Python with torch + transformers 4.57.6:
#   PY=/path/to/python sbatch --output=/path/to/logs/%x-%j.out slurm/calm_bf16_small.sbatch
# Weights are downloaded at the pinned revisions to node-local storage and removed on exit.
#SBATCH --job-name=calm-bf16-small
#SBATCH --account=cse595f26_class
#SBATCH --partition=spgpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
set -eo pipefail

cd "${SLURM_SUBMIT_DIR:-.}"
PY="${PY:-python}"
MODEL_ROOT="${TMPDIR:-/tmp}/qwen3-bf16-${SLURM_JOB_ID:-local}"
export HF_HOME="$MODEL_ROOT/hf_home" HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false
mkdir -p "$MODEL_ROOT"
trap 'rm -rf "$MODEL_ROOT"' EXIT

nvidia-smi --query-gpu=name,memory.total --format=csv
df -h "$MODEL_ROOT" | tail -1
"$PY" -m style_judges.calm_bf16_small fetch --model-root "$MODEL_ROOT"
"$PY" -m style_judges.calm_bf16_small run --model-root "$MODEL_ROOT"
