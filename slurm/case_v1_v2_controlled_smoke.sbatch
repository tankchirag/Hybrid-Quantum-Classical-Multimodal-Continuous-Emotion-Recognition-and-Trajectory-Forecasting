#!/usr/bin/env bash
#SBATCH --job-name=case_v1v2_gateb
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:40:00
#SBATCH --output=slurm/case_v1v2_gateb_%j.out
#SBATCH --error=slurm/case_v1v2_gateb_%j.err

set -Eeuo pipefail

REPO=/hpc/home/chandrayan/projects/Thesis-CASE-V2
V1=/hpc/home/chandrayan/projects/Hybrid-Quantum-Classical-Multimodal-Continuous-Emotion-Recognition-and-Trajectory-Forecasting
DATA=/hpc/faststorage/chandrayan/thesis_case_v2/dataset
PYTHON="$V1/.venv/bin/python"

cd "$REPO"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1

echo "=== CONTROLLED CASE-V1/V2 GATE B ==="
date -Is
git rev-parse HEAD

srun "$PYTHON" -u -m tools.diagnostics.smoke_case_v1_v2_controlled \
  --v1-fold "$V1/runs/case_b2_cv_folds/20261126/fold_01" \
  --v2-root "$DATA" \
  --preflight "runs/case_v2/controlled_b2/preflight_fold01_seed42_v1/preflight.json" \
  --output "runs/case_v2/controlled_b2/gate_b_${SLURM_JOB_ID}.json"

echo "=== GATE B FINISHED ==="
date -Is
