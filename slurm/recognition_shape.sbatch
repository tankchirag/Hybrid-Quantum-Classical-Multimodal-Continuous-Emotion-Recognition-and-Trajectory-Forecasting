#!/usr/bin/env bash
#SBATCH --job-name=thesis-level-shape
#SBATCH --partition=cpu
#SBATCH --exclude=zits-slurmlogin1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:04:00
set -euo pipefail
umask 077
cd "${1:?worktree}"
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec "$2" -Bu -m tools.diagnostics.recognition_shape --windows "$3" --prior "$4" --out "$5" --plan configs/recognition_first_v1.json --followup configs/recognition_shape_v1.json
