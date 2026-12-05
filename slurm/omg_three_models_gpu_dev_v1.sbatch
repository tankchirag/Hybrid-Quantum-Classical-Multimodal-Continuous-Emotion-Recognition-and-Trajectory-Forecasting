#!/usr/bin/env bash
#SBATCH --job-name=omg-full-dev
#SBATCH --partition=gpu
#SBATCH --array=0-2%2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=logs/omg_full_dev_%A_%a.out
#SBATCH --error=logs/omg_full_dev_%A_%a.err

set -Eeuo pipefail

REPO=/hpc/home/chandrayan/projects/thesis-omg-phase2
DATA=/hpc/faststorage/chandrayan/thesis_omg_phase2/datasets
BASE=/hpc/faststorage/chandrayan/thesis_omg_phase2/runs
PYTHON=/hpc/home/chandrayan/projects/Hybrid-Quantum-Classical-Multimodal-Continuous-Emotion-Recognition-and-Trajectory-Forecasting/.venv/bin/python

METHODS=(b1 b3 qsal)
METHOD="${METHODS[$SLURM_ARRAY_TASK_ID]}"

cd "$REPO"

export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4

echo "=== OMG FULL GPU DEVELOPMENT TRAINING ==="
echo "Method: $METHOD"
echo "Git commit: ${OMG_GIT_COMMIT:-unavailable}"
echo "Job: $SLURM_JOB_ID"
date -Is
hostname
nvidia-smi --query-gpu=name,memory.total --format=csv

srun "$PYTHON" -u -m training.train_omg_full \
  --method "$METHOD" \
  --config "configs/omg_${METHOD}_gpu_dev_v1.yaml" \
  --window-dir "$DATA/omg_native_va_windows_full_dev_candidate_v2" \
  --run-dir "$BASE/${METHOD}_gpu_dev_v1"

echo "=== TRAINING FINISHED ==="
date -Is
