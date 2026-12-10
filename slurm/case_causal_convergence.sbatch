#!/usr/bin/env bash
#SBATCH --job-name=case-true-pass
#SBATCH --exclude=zits-slurmlogin1
#SBATCH --cpus-per-task=4
#SBATCH --mem=18G
set -euo pipefail
umask 077
cd "${1:?research worktree}"
worker_python="${2:?worker interpreter}"
output="${3:?fresh output directory}"
prepared="${4:?verified preparation}"
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
: "${CASE_WAVEFORM_GIT_SHA:?pinned clean source SHA}"
for seed in 42 43 44; do
    "$worker_python" -Bu -m training.case_causal_convergence train --config configs/case_causal_convergence_v1.json \
        --prepared "$prepared" --out "$output/seed_$seed" --seed "$seed" --minutes 10
done
