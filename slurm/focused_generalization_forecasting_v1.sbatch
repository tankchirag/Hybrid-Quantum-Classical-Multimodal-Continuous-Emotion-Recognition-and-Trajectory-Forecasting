#!/usr/bin/env bash
#SBATCH --job-name=thesis-decoder-depth
#SBATCH --partition=gpu
#SBATCH --exclude=zits-slurmlogin1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:40:00
set -euo pipefail
umask 077
cd "${1:?worktree}"
python="${2:?project Python}"
out="${3:?private output}"
windows="${4:?development windows}"
mkdir -- "$out"
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
printf '%s\n' "${FOCUSED_BASE_REVISION:?}" > "$out/base_revision.txt"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv > "$out/gpu.csv"
exec "$python" -Bu -m training.omg_decoder_depth --windows "$windows" --out "$out" \
    --config configs/focused_generalization_forecasting_v1.json
