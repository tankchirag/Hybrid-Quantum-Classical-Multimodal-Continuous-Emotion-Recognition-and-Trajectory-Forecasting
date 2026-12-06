#!/usr/bin/env bash
#SBATCH --job-name=omg-b2-gpu-dev
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --output=logs/omg_b2_gpu_dev_%j.out
#SBATCH --error=logs/omg_b2_gpu_dev_%j.err

set -Eeuo pipefail

REPO=/hpc/home/chandrayan/projects/thesis-omg-phase2
DATA=/hpc/faststorage/chandrayan/thesis_omg_phase2/datasets
RUN=/hpc/faststorage/chandrayan/thesis_omg_phase2/runs/b2_gpu_dev_v1
PYTHON=/hpc/home/chandrayan/projects/Hybrid-Quantum-Classical-Multimodal-Continuous-Emotion-Recognition-and-Trajectory-Forecasting/.venv/bin/python

cd "$REPO"

export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4

echo "=== OMG B2 FULL-DATA GPU DEVELOPMENT TRAINING ==="
date -Is
hostname
git rev-parse HEAD

srun "$PYTHON" -u -m training.train_omg_b2_full \
  --config configs/omg_b2_gpu_dev_v1.yaml \
  --window-dir "$DATA/omg_native_va_windows_full_dev_candidate_v2" \
  --run-dir "$RUN"

echo "=== DEVELOPMENT TRAINING FINISHED ==="
date -Is
