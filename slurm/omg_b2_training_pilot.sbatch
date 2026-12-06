#!/usr/bin/env bash
#SBATCH --job-name=omg-b2-train
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=logs/omg_b2_train_%j.out
#SBATCH --error=logs/omg_b2_train_%j.err

set -Eeuo pipefail

REPO=/hpc/home/chandrayan/projects/thesis-omg-phase2
DATA=/hpc/faststorage/chandrayan/thesis_omg_phase2/datasets
PYTHON=/hpc/home/chandrayan/projects/Hybrid-Quantum-Classical-Multimodal-Continuous-Emotion-Recognition-and-Trajectory-Forecasting/.venv/bin/python

cd "$REPO"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1

echo "=== OMG B2 ACTUAL TRAINING PILOT ==="
date -Is
git rev-parse HEAD

srun "$PYTHON" -u -m training.run_omg_b2 \
  --config configs/omg_b2_full_dev.yaml \
  --window-dir "$DATA/omg_native_va_windows_full_dev_candidate_v2" \
  --run-dir runs/omg_phase2/b2/pilot_001 \
  --max-train-batches 2 \
  --max-val-batches 1

echo "=== TRAINING PILOT FINISHED ==="
