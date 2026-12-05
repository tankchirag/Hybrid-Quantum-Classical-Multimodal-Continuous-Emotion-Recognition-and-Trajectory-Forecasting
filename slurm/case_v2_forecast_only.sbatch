#!/usr/bin/env bash
#SBATCH --job-name=case_forecast_only
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=08:00:00
#SBATCH --output=slurm/case_forecast_only_%j.out
#SBATCH --error=slurm/case_forecast_only_%j.err

set -Eeuo pipefail

REPO=/hpc/home/chandrayan/projects/Thesis-CASE-V2
V1=/hpc/home/chandrayan/projects/Hybrid-Quantum-Classical-Multimodal-Continuous-Emotion-Recognition-and-Trajectory-Forecasting
DATA=/hpc/faststorage/chandrayan/thesis_case_v2/dataset
PYTHON="$V1/.venv/bin/python"

MODE="${MODE:-smoke}"

if [[ "$MODE" != "smoke" && "$MODE" != "train" ]]; then
    echo "ERROR: MODE must be smoke or train"
    exit 1
fi

cd "$REPO"

export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1

echo "=== CASE-V2 FORECAST-ONLY ABLATION ==="
echo "MODE=$MODE JOB=$SLURM_JOB_ID"
date -Is
if command -v git >/dev/null 2>&1; then
    git rev-parse HEAD
else
    echo "NOTE: git unavailable on compute node; source commit recorded at submission."
fi

ARGS=()

if [[ "$MODE" == "smoke" ]]; then
    ARGS+=(--smoke)
else
    ARGS+=(--train)
fi

srun "$PYTHON" -u \
  -m training.train_case_v2_forecast_only \
  "${ARGS[@]}" \
  --v1-fold "$V1/runs/case_b2_cv_folds/20261126/fold_01" \
  --v2-root "$DATA" \
  --preflight "runs/case_v2/controlled_b2/preflight_fold01_seed42_v1/preflight.json" \
  --baseline-run "runs/case_v2/controlled_b2/training/v2/fold_01/20261204_221223_151542" \
  --output-root "runs/case_v2/forecast_only/training" \
  --batch-size 8 \
  --seed 42

echo "=== FORECAST-ONLY JOB FINISHED ==="
date -Is
