#!/usr/bin/env bash
#SBATCH --job-name=guarded-case-wrapper-screen
#SBATCH --partition=gpu
#SBATCH --exclude=zits-slurmlogin1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
set -euo pipefail
umask 077
cd "${1:?worktree}"
mkdir -- "${5:?out}"
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
exec "$2" -Bu -m training.case_multitask_extension --raw "$3" --primary "$4" --out "$5" --plan configs/case_multitask_benchmark_v1.json --extension configs/case_multitask_extension_v1.json
