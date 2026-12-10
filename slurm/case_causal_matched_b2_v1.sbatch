#!/usr/bin/env bash
#SBATCH --job-name=case_causal_matched_b2
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=03:00:00
#SBATCH --array=0-11%2

set -euo pipefail

repo="${1:?repository}"
project_python="${2:?existing project Python}"
v1="${3:?legacy Fold 1 root}"
v2="${4:?legacy waveform root}"
causal="${5:?verified causal artifact root}"
preflights="${6:?folder containing seed-specific four-arm preflight reports}"
output="${7:?fresh output parent}"

arms=(offline_v1 offline_v2 causal_v1 causal_v2)
seeds=(42 43 44)
arm="${arms[SLURM_ARRAY_TASK_ID % 4]}"
seed="${seeds[SLURM_ARRAY_TASK_ID / 4]}"
cd "$repo"
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
srun "$project_python" -B -m training.case_causal_matched_b2 train \
  --config configs/experiments/case_causal_matched_b2_v1.yaml \
  --v1-fold "$v1" --v2-root "$v2" --causal-root "$causal" \
  --approved-preflight "$preflights/preflight_seed_$seed.json" \
  --arm "$arm" --seed "$seed" --output "$output/${SLURM_ARRAY_JOB_ID}_${arm}_seed_${seed}"
