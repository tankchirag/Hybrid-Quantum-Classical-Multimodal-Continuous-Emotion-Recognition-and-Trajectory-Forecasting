#!/usr/bin/env bash
#SBATCH --job-name=omg-val
#SBATCH --partition=gpu
#SBATCH --array=0-3%2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=logs/omg_validation_%A_%a.out
#SBATCH --error=logs/omg_validation_%A_%a.err

set -Eeuo pipefail

REPO=/hpc/home/chandrayan/projects/thesis-omg-phase2
BASE=/hpc/faststorage/chandrayan/thesis_omg_phase2
PYTHON=/hpc/home/chandrayan/projects/Hybrid-Quantum-Classical-Multimodal-Continuous-Emotion-Recognition-and-Trajectory-Forecasting/.venv/bin/python

METHODS=(b1 b2 b3 qsal)
METHOD="${METHODS[$SLURM_ARRAY_TASK_ID]}"

cd "$REPO"

export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4

echo "=== OMG BEST CHECKPOINT VALIDATION ==="
echo "Method: $METHOD"
echo "Git commit: ${OMG_GIT_COMMIT:-unavailable}"
echo "Job: $SLURM_JOB_ID"
date -Is

srun "$PYTHON" -u -m evaluation.evaluate_omg_checkpoints \
  --method "$METHOD" \
  --config "configs/omg_${METHOD}_gpu_dev_v1.yaml" \
  --checkpoint "$BASE/runs/${METHOD}_gpu_dev_v1/best.pt" \
  --window-dir "$BASE/datasets/omg_native_va_windows_full_dev_candidate_v2" \
  --output-dir reports/omg_validation_v1 \
  --batch-size 8

echo "=== VALIDATION FINISHED ==="
date -Is
