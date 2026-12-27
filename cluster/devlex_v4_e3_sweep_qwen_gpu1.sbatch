#!/bin/bash
# DevLex v4 E3 ORCP parameter sweep on GPU1 (0.6B MRL-ListKD adapter).
#SBATCH --job-name=devlex-v4-e3-sweep-qwen
#SBATCH --partition=GPU1
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -euo pipefail
EXP_DIR="${EXP_DIR:-$PWD}"
VENV_ACTIVATE="${VENV_ACTIVATE:-/gpfs/hpc/home/lijc/yangzs/venvs/peft-cluster/bin/activate}"
QWEN_BASE="/gpfs/hpc/home/lijc/yangzs/gpu15_data/models/embedding/≤1B/Qwen-Alibaba/Qwen3-Embedding-0.6B/snapshots/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
ADAPTER="/gpfs/hpc/home/lijc/yangzs/peft-cluster-runs/experiments/devlex-v4-qwen3-emb-0.6b-mrl-listkd-gpu3-20261225-r2/adapter"
cd "$EXP_DIR"
mkdir -p logs evaluation
echo "[devlex-v4-e3-sweep-qwen] job=${SLURM_JOB_ID:-none} node=${SLURM_JOB_NODELIST:-none} host=$(hostname) started=$(date -Is)"
if [ -f "$VENV_ACTIVATE" ]; then source "$VENV_ACTIVATE"; fi
export PYTHONPATH="$EXP_DIR/python"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if command -v nvidia-smi >/dev/null 2>&1; then nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv,noheader; fi
python -u python/devlex_ml/eval_e3.py \
  --base-model "$QWEN_BASE" --adapter "$ADAPTER" \
  --concepts-dir data/concepts_v3 \
  --benchmark data/training/eval_benchmark.jsonl \
  --strategies topk,mmr,residual_no_graph,residual \
  --sweep-stop-ratios 0.15,0.25,0.35,0.45,0.58 \
  --sweep-alphas 0.55,0.80 --sweep-betas 0.60 \
  --candidate-k 30 --label e4_qwen06_mrl_listkd_sweep \
  --output evaluation/e4_qwen06_mrl_listkd_sweep.json
echo "[devlex-v4-e3-sweep-qwen] done $(date -Is)"
