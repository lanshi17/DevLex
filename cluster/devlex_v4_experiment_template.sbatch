#!/bin/bash
# DevLex v4 reusable Slurm template for furong GPU3 (A800-SXM4-80GB).
# Supports E2a (frozen_base), E2b (GP-CRA), and E4 (MRL-ListKD).
# Customize EXP_DIR, CONFIG_FILE, and optional EVAL_DIMS before submitting.
#SBATCH --job-name=devlex-v4-exp
#SBATCH --partition=GPU3
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

EXP_DIR="${EXP_DIR:-$PWD}"
CONFIG_FILE="${CONFIG_FILE:-config.yaml}"
VENV_ACTIVATE="${VENV_ACTIVATE:-/gpfs/hpc/home/lijc/yangzs/venvs/peft-cluster/bin/activate}"
EVAL_DIMS="${EVAL_DIMS:-}"
MULTI_CONCEPT_STRATEGY="${MULTI_CONCEPT_STRATEGY:-topk}"

cd "$EXP_DIR"
mkdir -p logs evaluation

echo "[devlex-v4] job=${SLURM_JOB_ID:-none} node=${SLURM_JOB_NODELIST:-none} host=$(hostname) started=$(date -Is)"
if [ -f "$VENV_ACTIVATE" ]; then
  # shellcheck disable=SC1090
  source "$VENV_ACTIVATE"
fi
export PYTHONPATH="$EXP_DIR/python"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv,noheader
fi

python -u python/devlex_ml/train_encoder.py --config "$CONFIG_FILE"
echo "[devlex-v4] training done $(date -Is)"

EVAL_ARGS=(
  --config "$CONFIG_FILE"
  --adapter adapter
  --concepts-dir data/concepts_v3
  --seen-concepts-dir data/concepts
  --benchmark data/eval_v3/ai_vague_queries_15000.jsonl
  --val-file data/training_v3/val.jsonl
  --multi-concept-strategy "$MULTI_CONCEPT_STRATEGY"
  --output evaluation/metrics_v3_15000.json
)
if [ -n "$EVAL_DIMS" ]; then
  EVAL_ARGS+=(--eval-dims "$EVAL_DIMS")
fi

python -u python/devlex_ml/eval_encoder.py "${EVAL_ARGS[@]}"
echo "[devlex-v4] eval done $(date -Is)"
