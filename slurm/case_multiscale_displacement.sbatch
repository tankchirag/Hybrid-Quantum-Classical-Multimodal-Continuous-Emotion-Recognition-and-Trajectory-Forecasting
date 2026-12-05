#!/usr/bin/env bash
#SBATCH --job-name=case_multiscale
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=02:00:00
#SBATCH --output=slurm/case_multiscale_%j.out
#SBATCH --error=slurm/case_multiscale_%j.err

set -Eeuo pipefail

REPO=/hpc/home/chandrayan/projects/Thesis-CASE-V2
V1=/hpc/home/chandrayan/projects/Hybrid-Quantum-Classical-Multimodal-Continuous-Emotion-Recognition-and-Trajectory-Forecasting
DATA=/hpc/faststorage/chandrayan/thesis_case_v2/dataset
PYTHON="$V1/.venv/bin/python"

cd "$REPO"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1

echo "=== FROZEN MULTI-HORIZON DISPLACEMENT EVALUATION ==="
date -Is
git rev-parse HEAD

srun "$PYTHON" -u -m tools.diagnostics.evaluate_case_multiscale_displacement \
  --baseline-run "runs/case_v2/controlled_b2/training/v2/fold_01/20261204_221223_151542" \
  --delta-run "runs/case_v2/delta_ablation/lambda_1/fold_01/20261205_122957_680253" \
  --dataset-root "$DATA" \
  --preflight "runs/case_v2/controlled_b2/preflight_fold01_seed42_v1/preflight.json" \
  --output-dir "runs/case_v2/delta_ablation/multiscale_evaluations/fold01_${SLURM_JOB_ID}"

echo "=== MULTISCALE EVALUATION FINISHED ==="
date -Is
