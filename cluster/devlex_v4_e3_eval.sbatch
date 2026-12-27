#!/bin/bash
# DevLex v4 E3: zero-training ORCP / MMR / Top-K evaluation across existing adapters.
#SBATCH --job-name=devlex-v4-e3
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
NEM_BASE="/gpfs/hpc/home/lijc/yangzs/gpu15_data/models/embedding/8B/NVIDIA/Nemotron-3-Embed-8B-BF16"
QWEN_BASE="/gpfs/hpc/home/lijc/yangzs/gpu15_data/models/embedding/≤1B/Qwen-Alibaba/Qwen3-Embedding-0.6B/snapshots/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
EXP_ROOT="/gpfs/hpc/home/lijc/yangzs/peft-cluster-runs/experiments"
STRATEGIES="${STRATEGIES:-topk,mmr,residual_no_graph,residual}"

cd "$EXP_DIR"
mkdir -p logs evaluation

echo "[devlex-v4-e3] job=${SLURM_JOB_ID:-none} node=${SLURM_JOB_NODELIST:-none} host=$(hostname) started=$(date -Is)"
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

run_e3() {
  local label="$1"
  local base_model="$2"
  local adapter="$3"
  local eval_dim="${4:-}"
  echo "[devlex-v4-e3] evaluating ${label}"
  if [ -n "$eval_dim" ]; then
    python -u python/devlex_ml/eval_e3.py \
      --base-model "$base_model" --adapter "$adapter" \
      --concepts-dir data/concepts_v3 \
      --benchmark data/training/eval_benchmark.jsonl \
      --strategies "$STRATEGIES" --candidate-k 30 --eval-dim "$eval_dim" \
      --label "$label" --output "evaluation/${label}.json"
  else
    python -u python/devlex_ml/eval_e3.py \
      --base-model "$base_model" --adapter "$adapter" \
      --concepts-dir data/concepts_v3 \
      --benchmark data/training/eval_benchmark.jsonl \
      --strategies "$STRATEGIES" --candidate-k 30 \
      --label "$label" --output "evaluation/${label}.json"
  fi
}

run_e3 "e0_nem8b_v3" "$NEM_BASE" "$EXP_ROOT/devlex-v3-nemotron-3-embed-8b-lora-gpu3-20261223/adapter" ""
run_e3 "e1_nem8b_cam" "$NEM_BASE" "$EXP_ROOT/devlex-v4-nemotron-3-embed-8b-cam-gpu3-20261225/adapter" ""
run_e3 "e2a_nem8b_frozen_base" "$NEM_BASE" "$EXP_ROOT/devlex-v4-nemotron-3-embed-8b-frozen-base-gpu3-20261225/adapter" ""
run_e3 "e2b_nem8b_gpcra" "$NEM_BASE" "$EXP_ROOT/devlex-v4-nemotron-3-embed-8b-gpcra-gpu3-20261225/adapter" ""
run_e3 "e1_qwen06_cam" "$QWEN_BASE" "$EXP_ROOT/devlex-v4-qwen3-emb-0.6b-cam-gpu3-20261225/adapter" ""
run_e3 "e2b_qwen06_gpcra" "$QWEN_BASE" "$EXP_ROOT/devlex-v4-qwen3-emb-0.6b-gpcra-gpu3-20261225/adapter" ""
run_e3 "e4_qwen06_mrl_listkd" "$QWEN_BASE" "$EXP_ROOT/devlex-v4-qwen3-emb-0.6b-mrl-listkd-gpu3-20261225-r2/adapter" ""

echo "[devlex-v4-e3] done $(date -Is)"
