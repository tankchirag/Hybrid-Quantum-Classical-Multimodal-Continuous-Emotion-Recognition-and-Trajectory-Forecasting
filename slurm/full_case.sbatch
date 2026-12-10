#!/usr/bin/env bash
#SBATCH --job-name=case-coverage
#SBATCH --exclude=zits-slurmlogin1
#SBATCH --cpus-per-task=4
#SBATCH --mem=18G
set -euo pipefail
umask 077
cd "${1:?worktree}"
worker_python="${2:?worker interpreter}"
shift 2
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
exec "$worker_python" -Bu -m training.case_full_coverage "$@"
