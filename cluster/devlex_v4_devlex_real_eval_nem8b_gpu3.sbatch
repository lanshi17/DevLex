#!/bin/bash
# DevLex-Real evaluation on existing Nemotron-8B adapters (E0/E1/E2a/E2b).
#SBATCH --job-name=devlex-v4-real-nem8b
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
EXP_ROOT="/gpfs/hpc/home/lijc/yangzs/peft-cluster-runs/experiments"
NEM_BASE="/gpfs/hpc/home/lijc/yangzs/gpu15_data/models/embedding/8B/NVIDIA/Nemotron-3-Embed-8B-BF16"

cd "$EXP_DIR"
mkdir -p logs evaluation
echo "[devlex-v4-real-nem8b] job=${SLURM_JOB_ID:-none} host=$(hostname) started=$(date -Is)"
if [ -f "$VENV_ACTIVATE" ]; then source "$VENV_ACTIVATE"; fi
export PYTHONPATH="$EXP_DIR/python"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv,noheader
fi

run_eval() {
  local label="$1"
  local adapter="$2"
  echo "[devlex-v4-real-nem8b] evaluating ${label}"
  python -u python/devlex_ml/eval_encoder.py \
    --base-model "$NEM_BASE" --adapter "$adapter" \
    --concepts-dir data/concepts_v3_ext \
    --seen-concepts-dir data/concepts \
    --benchmark data/eval_v4/devlex_real_eval.jsonl \
    --val-file /nonexistent \
    --multi-concept-strategy topk \
    --output "evaluation/${label}_devlex_real.json"
}

run_eval "e0_nem8b_v3" "$EXP_ROOT/devlex-v3-nemotron-3-embed-8b-lora-gpu3-20261223/adapter"
run_eval "e1_nem8b_cam" "$EXP_ROOT/devlex-v4-nemotron-3-embed-8b-cam-gpu3-20261225/adapter"
run_eval "e2a_nem8b_frozen_base" "$EXP_ROOT/devlex-v4-nemotron-3-embed-8b-frozen-base-gpu3-20261225/adapter"
run_eval "e2b_nem8b_gpcra" "$EXP_ROOT/devlex-v4-nemotron-3-embed-8b-gpcra-gpu3-20261225/adapter"

echo "[devlex-v4-real-nem8b] done $(date -Is)"
