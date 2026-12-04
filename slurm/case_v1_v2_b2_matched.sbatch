#!/usr/bin/env bash
#SBATCH --job-name=case_v1v2_b2
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=slurm/case_v1v2_b2_%j.out
#SBATCH --error=slurm/case_v1v2_b2_%j.err

set -Eeuo pipefail

REPO=/hpc/home/chandrayan/projects/Thesis-CASE-V2
V1=/hpc/home/chandrayan/projects/Hybrid-Quantum-Classical-Multimodal-Continuous-Emotion-Recognition-and-Trajectory-Forecasting
DATA=/hpc/faststorage/chandrayan/thesis_case_v2/dataset
PYTHON="$V1/.venv/bin/python"

cd "$REPO"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1

echo "=== CASE-V1/V2 MATCHED B2 COMPARISON ==="
date -Is
git rev-parse HEAD

"$PYTHON" -c 'import torch; assert torch.cuda.is_available(); print("GPU:",torch.cuda.get_device_name(0))'

srun "$PYTHON" -u -m tools.diagnostics.compare_case_v1_v2_b2_matched \
  --v1-run "$V1/runs/case_b2_grouped_cv/20261126/fold_01/20261126_130356_766318" \
  --v2-run "runs/case_v2/b2/fold_01/20261204_155800_999479" \
  --v1-data "$V1/runs/case_b2_cv_folds/20261126/fold_01" \
  --v2-manifest "$DATA/processed_v2/manifests/fold1_validation.csv" \
  --v2-diagnostics "runs/case_v2/diagnostics/fold01_12162_12186" \
  --output-dir "runs/case_v2/comparisons/v1_v2_b2_fold01_${SLURM_JOB_ID}" \
  --batch-size 8

echo "=== MATCHED COMPARISON FINISHED ==="
date -Is
