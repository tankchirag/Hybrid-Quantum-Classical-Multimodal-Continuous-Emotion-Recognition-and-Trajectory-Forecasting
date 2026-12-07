#!/usr/bin/env bash
#SBATCH --job-name=thesis-final
#SBATCH --partition=gpu
#SBATCH --exclude=zits-slurmlogin1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=03:00:00
set -euo pipefail
umask 077
cd "${1:?repo}"
python="${2:?Python}"
domain="${3:?domain}"
dir="${4:?private output}"
mkdir -- "$dir"
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
printf '%s\n' "${MULTISEED_BASE:?}" > "$dir/base_revision.txt"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv > "$dir/gpu.csv"
if [[ "$domain" == case ]]; then
    "$python" -B -m tools.diagnostics.final_case_gate "${7:?verified OMG run}" "$dir/omg_gate.json"
fi
exec "$python" -Bu -m training.final_multiseed --domain "$domain" --out "$dir" \
  --windows "${5:?windows}" --case-manifest "${6:?CASE manifest}" --config configs/final_multiseed_v1.json
