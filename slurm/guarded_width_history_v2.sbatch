#!/bin/bash
#SBATCH --cpus-per-task=4
#SBATCH --mem=18G
#SBATCH --time=01:00:00
#SBATCH --gres=gpu:1
#SBATCH --exclude=zits-slurmlogin1
set -eu
cd "$1"
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
py="$2"
shift 2
exec "$py" -Bu -m "$@"
