#!/usr/bin/env bash
#SBATCH --job-name=b2_mse_safe
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --output=case_b2_mse_safe_%j.out
#SBATCH --error=case_b2_mse_safe_%j.err
set -Eeuo pipefail
PROJECT_DIR="$HOME/projects/Hybrid-Quantum-Classical-Multimodal-Continuous-Emotion-Recognition-and-Trajectory-Forecasting"
cd "$PROJECT_DIR"
source .venv/bin/activate
export PYTHONPATH="$PROJECT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
python -m py_compile training/train_case_b2_fixed_mse_safe.py
srun python -u -m training.train_case_b2_fixed_mse_safe \
  --epochs 3 --train-batches 0 --val-batches 0 --batch-size 8 \
  --lr 0.0001 --clip 0.5 \
  --run-base runs/case_b2_fixed_mse_stability
