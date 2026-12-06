#!/usr/bin/env bash
#SBATCH --job-name=omg_production_remediation
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=03:00:00
#SBATCH --array=0-3%1
set -euo pipefail

repo="${1:?research worktree}"
project_python="${2:?existing project Python}"
dataset="${3:?verified development dataset root}"
windows="${4:?verified native window root}"
output="${5:?new private experiment parent}"
methods=(b1 b2 b3 qsal)
method="${methods[SLURM_ARRAY_TASK_ID]}"
cd "$repo"
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
srun "$project_python" -B -m training.omg_production_remediation --config-root configs \
  --dataset-root "$dataset" --window-dir "$windows" \
  --recipe configs/omg_production_remediation_gpu_review_v1.yaml --device cuda --save-checkpoints \
  --methods "$method" --out "$output/${SLURM_ARRAY_JOB_ID}_$method"
