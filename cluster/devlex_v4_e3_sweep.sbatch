#!/bin/bash
# DevLex v4 E3 parameter sweep: ORCP stop_ratio/alpha/beta grid on representative adapters.
#SBATCH --job-name=devlex-v4-e3-sweep
#SBATCH --partition=GPU3
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

EXP_DIR="${EXP_DIR:-$PWD}"
VENV_ACTIVATE="${VENV_ACTIVATE:-/gpfs/hpc/home/lijc/yangzs/venvs/peft-cluster/bin/activate}"
NEM_BASE="/gpfs/hpc/home/lijc/yangzs/gpu15_data/models/embedding/8B/NVIDIA/Nemotron-3-Embed-8B-BF16"
QWEN_BASE="/gpfs/hpc/home/lijc/yangzs/gpu15_data/models/embedding/≤1B/Qwen-Alibaba/Qwen3-Embedding-0.6B/snapshots/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
EXP_ROOT="/gpfs/hpc/home/lijc/yangzs/peft-cluster-runs/experiments"

cd "$EXP_DIR"
mkdir -p logs evaluation
echo "[devlex-v4-e3-sweep] job=${SLURM_JOB_ID:-none} node=${SLURM_JOB_NODELIST:-none} host=$(hostname) started=$(date -Is)"
if [ -f "$VENV_ACTIVATE" ]; then
  # shellcheck disable=SC1090
  source "$VENV_ACTIVATE"
fi
export PYTHONPATH="$EXP_DIR/python"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

run_sweep() {
  local label="$1" base_model="$2" adapter="$3"
  echo "[devlex-v4-e3-sweep] sweeping ${label}"
  python -u python/devlex_ml/eval_e3.py \
    --base-model "$base_model" --adapter "$adapter" \
    --concepts-dir data/concepts_v3 \
    --benchmark data/training/eval_benchmark.jsonl \
    --strategies topk,mmr,residual_no_graph,residual \
    --sweep-stop-ratios 0.15,0.25,0.35,0.45,0.58 \
    --sweep-alphas 0.55,0.80 --sweep-betas 0.60 \
    --candidate-k 30 --label "${label}_sweep" \
    --output "evaluation/${label}_sweep.json"
}

run_sweep "e4_qwen06_mrl_listkd" "$QWEN_BASE" "$EXP_ROOT/devlex-v4-qwen3-emb-0.6b-mrl-listkd-gpu3-20261225-r2/adapter"
run_sweep "e2b_nem8b_gpcra" "$NEM_BASE" "$EXP_ROOT/devlex-v4-nemotron-3-embed-8b-gpcra-gpu3-20261225/adapter"
echo "[devlex-v4-e3-sweep] done $(date -Is)"
