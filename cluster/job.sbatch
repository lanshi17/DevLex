#!/bin/bash
#SBATCH --job-name=devlex-e5-small-lora
#SBATCH --partition=GPU1
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/gpfs/hpc/home/yangzs/peft-cluster-runs/experiments/devlex-e5-small-lora/logs/%x-%j.out
#SBATCH --error=/gpfs/hpc/home/yangzs/peft-cluster-runs/experiments/devlex-e5-small-lora/logs/%x-%j.err

set -euo pipefail
cd /gpfs/hpc/home/yangzs/peft-cluster-runs/experiments/devlex-e5-small-lora

echo "[peft-cluster] job=${SLURM_JOB_ID:-none} nodes=${SLURM_JOB_NODELIST:-none} host=$(hostname) started=$(date -Is)"

source "$HOME/venvs/peft-cluster/bin/activate"

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv,noheader
else
  echo "[peft-cluster] nvidia-smi not found on this host" >&2
fi

export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

python -u python/devlex_ml/train_encoder.py --config cluster/config.yaml

python -u python/devlex_ml/eval_encoder.py --config cluster/config.yaml --adapter adapter --output evaluation/metrics.json

echo "[peft-cluster] finished=$(date -Is)"
