#!/bin/bash
# DevLex v4 Module 1C Stage 1: offline teacher score cache on furong GPU3.
# Generates data/training_v3/teacher_scores_8b_reranker.jsonl for E4 (MRL-ListKD).
#SBATCH --job-name=devlex-v4-teacher
#SBATCH --partition=GPU3
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

EXP_DIR="${EXP_DIR:-$PWD}"
VENV_ACTIVATE="${VENV_ACTIVATE:-/gpfs/hpc/home/lijc/yangzs/venvs/peft-cluster/bin/activate}"
TEACHER_BASE="${TEACHER_BASE:-/gpfs/hpc/home/lijc/yangzs/gpu15_data/models/embedding/8B/NVIDIA/Nemotron-3-Embed-8B-BF16}"
TEACHER_ADAPTER="${TEACHER_ADAPTER:-/gpfs/hpc/home/lijc/yangzs/peft-cluster-runs/experiments/devlex-v3-nemotron-3-embed-8b-lora-gpu3-20261223/adapter}"
RERANKER_MODEL="${RERANKER_MODEL:-/gpfs/hpc/home/lijc/yangzs/gpu15_data/models/rerank/≤1B/Qwen-Alibaba/Qwen3-Reranker-0.6B/snapshots/e61197ed45024b0ed8a2d74b80b4d909f1255473}"
TEACHER_OUTPUT="${TEACHER_OUTPUT:-data/training_v3/teacher_scores_8b_reranker.jsonl}"

cd "$EXP_DIR"
mkdir -p logs

echo "[devlex-v4-teacher] job=${SLURM_JOB_ID:-none} node=${SLURM_JOB_NODELIST:-none} host=$(hostname) started=$(date -Is)"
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

python -u python/devlex_ml/distill_teacher_scores.py \
  --train-file data/training_v3/train.jsonl \
  --concepts-dir data/concepts \
  --teacher-base-model "$TEACHER_BASE" \
  --teacher-adapter "$TEACHER_ADAPTER" \
  --reranker-model "$RERANKER_MODEL" \
  --top-m 24 \
  --dense-weight 0.4 \
  --batch-size 32 \
  --reranker-batch-size 16 \
  --max-length 192 \
  --output "$TEACHER_OUTPUT"

echo "[devlex-v4-teacher] done $(date -Is)"
