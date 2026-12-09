#!/usr/bin/env bash
#SBATCH --job-name=thesis-case-robustness
#SBATCH --partition=cpu
#SBATCH --exclude=zits-slurmlogin1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:08:00
set -euo pipefail
umask 077
cd "${1:?worktree}"
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec "$2" -Bu -m tools.diagnostics.autonomous_case_extrapolation --raw "$3" --prior "$4" --out "$5" --plan configs/autonomous_performance_v1.json --followup configs/autonomous_case_extrapolation_v1.json
