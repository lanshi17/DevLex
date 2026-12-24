#!/bin/bash
#SBATCH --job-name=devlex-v3-nemotron-8b
#SBATCH --partition=GPU3
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/gpfs/hpc/home/lijc/yangzs/peft-cluster-runs/experiments/devlex-v3-nemotron-3-embed-8b-lora-gpu3-20261223/logs/%x-%j.out
#SBATCH --error=/gpfs/hpc/home/lijc/yangzs/peft-cluster-runs/experiments/devlex-v3-nemotron-3-embed-8b-lora-gpu3-20261223/logs/%x-%j.err
set -euo pipefail
EXP=/gpfs/hpc/home/lijc/yangzs/peft-cluster-runs/experiments/devlex-v3-nemotron-3-embed-8b-lora-gpu3-20261223
cd "$EXP"
echo "[v3-train-eval] job=${SLURM_JOB_ID:-none} node=${SLURM_JOB_NODELIST:-none} host=$(hostname) started=$(date -Is)"
source /gpfs/hpc/home/lijc/yangzs/venvs/peft-cluster/bin/activate
export PYTHONPATH="$EXP/python"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if command -v nvidia-smi >/dev/null 2>&1; then nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv,noheader; fi
python -u python/devlex_ml/train_encoder.py --config config.yaml
echo "[v3-train-eval] training done $(date -Is)"
mkdir -p evaluation
python -u python/devlex_ml/eval_encoder.py --config config.yaml --adapter adapter \
  --concepts-dir data/concepts_v3 \
  --benchmark data/eval_v3/ai_vague_queries_15000.jsonl \
  --val-file data/training_v3/val.jsonl \
  --output evaluation/metrics.json
echo "[v3-train-eval] eval done $(date -Is)"
