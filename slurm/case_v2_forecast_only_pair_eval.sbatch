#!/usr/bin/env bash
#SBATCH --job-name=case_forecast_pair
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=02:00:00
#SBATCH --output=slurm/case_forecast_pair_%j.out
#SBATCH --error=slurm/case_forecast_pair_%j.err

set -Eeuo pipefail

REPO=/hpc/home/chandrayan/projects/Thesis-CASE-V2
V1=/hpc/home/chandrayan/projects/Hybrid-Quantum-Classical-Multimodal-Continuous-Emotion-Recognition-and-Trajectory-Forecasting
DATA=/hpc/faststorage/chandrayan/thesis_case_v2/dataset
PYTHON="$V1/.venv/bin/python"

cd "$REPO"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1

echo '=== FROZEN JOINT / FORECAST-ONLY EVALUATION ==='
date -Is
if command -v git >/dev/null 2>&1; then
  git rev-parse HEAD
else
  echo 'NOTE: git unavailable on compute node'
fi

srun "$PYTHON" -u -m tools.diagnostics.evaluate_case_v2_forecast_only_pair \
  --joint-run 'runs/case_v2/controlled_b2/training/v2/fold_01/20261204_221223_151542' \
  --forecast-run 'runs/case_v2/forecast_only/training/fold_01/20261205_222027_049771' \
  --dataset-root "$DATA" \
  --preflight 'runs/case_v2/controlled_b2/preflight_fold01_seed42_v1/preflight.json' \
  --output-dir "runs/case_v2/forecast_only/evaluations/fold01_${SLURM_JOB_ID}"

echo '=== FROZEN EVALUATION FINISHED ==='
date -Is
