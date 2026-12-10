#!/usr/bin/env bash
#SBATCH --job-name=guarded-case-generalization
#SBATCH --partition=gpu
#SBATCH --exclude=zits-slurmlogin1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
set -euo pipefail
umask 077
cd "${1:?worktree}"
mkdir -- "${4:?out}"
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
exec "$2" -Bu -m training.autonomous_case_resolution --raw "$3" --out "$4" --plan configs/autonomous_case_resolution_v1.json --previous reports/case_recognition_forecasting_benchmark_v1/provenance.json "${@:5}"
