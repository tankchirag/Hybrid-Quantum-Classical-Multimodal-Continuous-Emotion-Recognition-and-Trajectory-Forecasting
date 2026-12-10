#!/usr/bin/env bash
#SBATCH --job-name=guarded-case-waveform
#SBATCH --partition=gpu
#SBATCH --exclude=zits-slurmlogin1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:25:00
set -euo pipefail
umask 077
cd "${1:?worktree}"
mkdir -- "${4:?private output}"
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
printf '%s\n' "${CASE_WAVE_BASE:?}" > "$4/base_revision.txt"
exec "$2" -Bu -m training.case_guarded_waveform --raw "$3" --out "$4" --config configs/forecasting_generalization_resolution_v1.json
