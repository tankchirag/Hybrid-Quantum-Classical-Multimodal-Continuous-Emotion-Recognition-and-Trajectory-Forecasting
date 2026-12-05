#!/usr/bin/env bash
#SBATCH --job-name=case_v2_delta
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=08:00:00
#SBATCH --output=slurm/case_v2_delta_%j.out
#SBATCH --error=slurm/case_v2_delta_%j.err

set -Eeuo pipefail

REPO=/hpc/home/chandrayan/projects/Thesis-CASE-V2
V1=/hpc/home/chandrayan/projects/Hybrid-Quantum-Classical-Multimodal-Continuous-Emotion-Recognition-and-Trajectory-Forecasting
DATA=/hpc/faststorage/chandrayan/thesis_case_v2/dataset
PYTHON="$V1/.venv/bin/python"

MODE="${MODE:?Set MODE=smoke or MODE=train}"

case "$MODE" in
    smoke|train) ;;
    *) echo "Invalid MODE=$MODE"; exit 1 ;;
esac

cd "$REPO"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1

echo "=== CASE-V2 TRAJECTORY LOSS ABLATION ==="
echo "MODE=$MODE"
echo "JOB=$SLURM_JOB_ID"
date -Is
git rev-parse HEAD

srun "$PYTHON" -u -m training.train_case_v2_b2_delta_ablation \
  "--$MODE" \
  --v1-fold "$V1/runs/case_b2_cv_folds/20261126/fold_01" \
  --v2-root "$DATA" \
  --preflight "runs/case_v2/controlled_b2/preflight_fold01_seed42_v1/preflight.json" \
  --baseline-run "runs/case_v2/controlled_b2/training/v2/fold_01/20261204_221223_151542" \
  --output-root "runs/case_v2/delta_ablation/lambda_1" \
  --lambda-delta 1.0 \
  --batch-size 8 \
  --seed 42

echo "=== DELTA ABLATION FINISHED ==="
date -Is
