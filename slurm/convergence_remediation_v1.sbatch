#!/usr/bin/env bash
#SBATCH --job-name=thesis-convergence
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=00:35:00
set -euo pipefail
umask 077
stage="${1:?smoke or pilot}"
repo="${2:?research worktree}"
python="${3:?project Python}"
output="${4:?private output}"
data="${5:?OMG dataset root}"
windows="${6:?OMG native windows}"
manifest="${7:?CASE Fold manifest}"
cd "$repo"
export PYTHONPATH="$repo" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
mkdir -- "$output"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv > "$output/gpu.csv"
printf "%s\n" "${CONVERGENCE_BASE_REVISION:?}" > "$output/base_revision.txt"
if [[ "$stage" == smoke ]]; then
    for domain in omg case; do
        for method in b1 b2 b3 qsal; do
            log="$output/${domain}_${method}"
            code=0
            timeout --kill-after=15s 210s "$python" -Bu -m training.convergence_smoke \
                --domain "$domain" --method "$method" --windows "$windows" \
                --case-manifest "$manifest" --out "$log" > "$log.log" 2>&1 || code=$?
            printf '%s,%s,%s\n' "$domain" "$method" "$code" >> "$output/status.csv"
        done
    done
    exit 0
fi
[[ "$stage" == pilot ]]
exec "$python" -Bu -m training.convergence_pilot --out "$output" \
    --windows "$windows" --case-manifest "$manifest" --smoke "${8:?completed smoke directory}"
