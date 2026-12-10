#!/usr/bin/env bash
#SBATCH --job-name=case-v2-h0h2
#SBATCH --exclude=zits-slurmlogin1
#SBATCH --cpus-per-task=4
#SBATCH --mem=18G
set -euo pipefail
umask 077
cd "${1:?worktree}"
: "${CASE_WAVEFORM_GIT_SHA:?set from git rev-parse HEAD before submission}"
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python_worker="${2:?Python environment}"
shift 2
exec "$python_worker" -Bu -m training.case_v2_causal_h0_h2 "$@" --config configs/case_v2_causal_h0_h2_v1.json
