#!/usr/bin/env bash
#SBATCH --job-name=thesis-train-attribution
#SBATCH --partition=gpu
#SBATCH --exclude=zits-slurmlogin1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
set -euo pipefail
umask 077
cd "${1:?worktree}"
mkdir -- "${5:?out}"
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
exec "$2" -Bu -m training.training_quantum_attribution "$6" --windows "$3" --raw "$4" --out "$5" --plan configs/training_quantum_attribution_v1.json --seed "${7:-42}"
