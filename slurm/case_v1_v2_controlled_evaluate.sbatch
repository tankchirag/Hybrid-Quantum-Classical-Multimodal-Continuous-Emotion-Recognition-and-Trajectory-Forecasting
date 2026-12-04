#!/usr/bin/env bash
#SBATCH --job-name=case_controlled_eval
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=02:00:00
#SBATCH --output=slurm/case_controlled_eval_%j.out
#SBATCH --error=slurm/case_controlled_eval_%j.err

set -Eeuo pipefail

REPO=/hpc/home/chandrayan/projects/Thesis-CASE-V2
V1=/hpc/home/chandrayan/projects/Hybrid-Quantum-Classical-Multimodal-Continuous-Emotion-Recognition-and-Trajectory-Forecasting
DATA=/hpc/faststorage/chandrayan/thesis_case_v2/dataset
PYTHON="$V1/.venv/bin/python"

cd "$REPO"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1

echo "=== CONTROLLED CASE-V1/V2 EVALUATION ==="
date -Is
git rev-parse HEAD

srun "$PYTHON" -u -m tools.diagnostics.evaluate_case_v1_v2_controlled_b2 \
  --v1-run "runs/case_v2/controlled_b2/training/v1/fold_01/20261204_221221_539064" \
  --v2-run "runs/case_v2/controlled_b2/training/v2/fold_01/20261204_221223_151542" \
  --v1-fold "$V1/runs/case_b2_cv_folds/20261126/fold_01" \
  --v2-root "$DATA" \
  --preflight "runs/case_v2/controlled_b2/preflight_fold01_seed42_v1/preflight.json" \
  --output-dir "runs/case_v2/controlled_b2/evaluations/fold01_${SLURM_JOB_ID}"

echo "=== CONTROLLED EVALUATION FINISHED ==="
date -Is
