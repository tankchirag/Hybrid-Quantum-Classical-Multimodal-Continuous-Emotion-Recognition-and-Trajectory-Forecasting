#!/usr/bin/env bash
#SBATCH --job-name=guarded-case-tasks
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
exec "$2" -Bu -m training.case_multitask_benchmark --raw "$3" --out "$4" --plan configs/case_multitask_benchmark_v1.json "${@:5}"
