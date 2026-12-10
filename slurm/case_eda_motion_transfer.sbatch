#!/usr/bin/env bash
#SBATCH --job-name=guarded-case-eda-clips
#SBATCH --partition=cpu
#SBATCH --exclude=zits-slurmlogin1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:07:00
set -euo pipefail
umask 077
cd "${1:?worktree}"
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec "$2" -Bu -m tools.diagnostics.case_eda_motion_transfer --raw "$3" --primary "$4" --out "$5" --plan configs/autonomous_case_resolution_v1.json --followup configs/case_eda_motion_transfer_v1.json
