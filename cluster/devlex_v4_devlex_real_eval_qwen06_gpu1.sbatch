#!/bin/bash
# DevLex-Real evaluation on existing Qwen3-Embedding-0.6B adapters (E1/E2b/E4 + ablations).
#SBATCH --job-name=devlex-v4-real-qwen06
#SBATCH --partition=GPU1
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
QWEN_BASE="/gpfs/hpc/home/lijc/yangzs/gpu15_data/models/embedding/≤1B/Qwen-Alibaba/Qwen3-Embedding-0.6B/snapshots/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"

cd "$EXP_DIR"
mkdir -p logs evaluation
echo "[devlex-v4-real-qwen06] job=${SLURM_JOB_ID:-none} host=$(hostname) started=$(date -Is)"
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
  local dims="${3:-}"
  echo "[devlex-v4-real-qwen06] evaluating ${label}"
  if [ -n "$dims" ]; then
    python -u python/devlex_ml/eval_encoder.py \
      --base-model "$QWEN_BASE" --adapter "$adapter" \
      --concepts-dir data/concepts_v3_ext \
      --seen-concepts-dir data/concepts \
      --benchmark data/eval_v4/devlex_real_eval.jsonl \
      --val-file /nonexistent \
      --multi-concept-strategy topk --eval-dims "$dims" \
      --output "evaluation/${label}_devlex_real.json"
  else
    python -u python/devlex_ml/eval_encoder.py \
      --base-model "$QWEN_BASE" --adapter "$adapter" \
      --concepts-dir data/concepts_v3_ext \
      --seen-concepts-dir data/concepts \
      --benchmark data/eval_v4/devlex_real_eval.jsonl \
      --val-file /nonexistent \
      --multi-concept-strategy topk \
      --output "evaluation/${label}_devlex_real.json"
  fi
}

run_eval "e1_qwen06_cam" "$EXP_ROOT/devlex-v4-qwen3-emb-0.6b-cam-gpu3-20261225/adapter" ""
run_eval "e2b_qwen06_gpcra" "$EXP_ROOT/devlex-v4-qwen3-emb-0.6b-gpcra-gpu3-20261225/adapter" ""
run_eval "e4_qwen06_mrl_listkd" "$EXP_ROOT/devlex-v4-qwen3-emb-0.6b-mrl-listkd-gpu3-20261225-r2/adapter" "128,256,512,1024"
run_eval "qwen06_cam_listkd_nomrl" "$EXP_ROOT/devlex-v4-qwen3-emb-0.6b-cam-listkd-no-mrl-gpu1-20261226/adapter" ""
run_eval "qwen06_gpcra_listkd_nomrl" "$EXP_ROOT/devlex-v4-qwen3-emb-0.6b-gpcra-listkd-no-mrl-gpu1-20261226/adapter" ""
run_eval "qwen06_cam_mrl_listkd" "$EXP_ROOT/devlex-v4-qwen3-emb-0.6b-cam-mrl-listkd-gpu1-20261226/adapter" "128,256,512,1024"
run_eval "qwen06_cam_mrl_nokd" "$EXP_ROOT/devlex-v4-qwen3-emb-0.6b-cam-mrl-no-kd-gpu1-20261226/adapter" "128,256,512,1024"

echo "[devlex-v4-real-qwen06] done $(date -Is)"
