#!/usr/bin/env bash
#SBATCH --job-name=b2_mse_full
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --output=case_b2_mse_full_%j.out
#SBATCH --error=case_b2_mse_full_%j.err

set -Eeuo pipefail

PROJECT_DIR="$HOME/projects/Hybrid-Quantum-Classical-Multimodal-Continuous-Emotion-Recognition-and-Trajectory-Forecasting"
cd "$PROJECT_DIR"

source .venv/bin/activate
export PYTHONPATH="$PROJECT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

echo "Job ID: ${SLURM_JOB_ID:-none}"
echo "Node: $(hostname)"
echo "Started: $(date -u)"

python -m py_compile training/train_case_b2_fixed_mse.py

srun python -u -m training.train_case_b2_fixed_mse \
    --epochs 10 \
    --train-batches 0 \
    --val-batches 0 \
    --batch-size 8 \
    --run-base runs/case_b2_fixed_mse_full

echo "Completed: $(date -u)"
