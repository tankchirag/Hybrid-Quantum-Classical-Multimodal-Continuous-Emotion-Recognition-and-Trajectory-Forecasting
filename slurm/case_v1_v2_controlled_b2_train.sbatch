#!/usr/bin/env bash
#SBATCH --job-name=case_controlled_b2
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=08:00:00
#SBATCH --output=slurm/case_controlled_b2_%j.out
#SBATCH --error=slurm/case_controlled_b2_%j.err

set -Eeuo pipefail

REPO=/hpc/home/chandrayan/projects/Thesis-CASE-V2
V1=/hpc/home/chandrayan/projects/Hybrid-Quantum-Classical-Multimodal-Continuous-Emotion-Recognition-and-Trajectory-Forecasting
DATA=/hpc/faststorage/chandrayan/thesis_case_v2/dataset
PYTHON="$V1/.venv/bin/python"

MODEL="${MODEL:?Set MODEL=v1 or MODEL=v2}"

if [[ "$MODEL" != "v1" && "$MODEL" != "v2" ]]; then
    echo "ERROR: MODEL must be v1 or v2"
    exit 1
fi

cd "$REPO"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1

echo "=== CONTROLLED CASE B2 TRAINING ==="
echo "MODEL=$MODEL"
echo "SLURM_JOB_ID=$SLURM_JOB_ID"
date -Is
git rev-parse HEAD

srun "$PYTHON" -u -m training.train_case_v1_v2_controlled_b2 \
  --model "$MODEL" \
  --v1-fold "$V1/runs/case_b2_cv_folds/20261126/fold_01" \
  --v2-root "$DATA" \
  --preflight "runs/case_v2/controlled_b2/preflight_fold01_seed42_v1/preflight.json" \
  --output-root "runs/case_v2/controlled_b2/training" \
  --batch-size 8 \
  --seed 42

echo "=== CONTROLLED TRAINING FINISHED ==="
date -Is
