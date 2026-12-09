#!/usr/bin/env bash
#SBATCH --job-name=thesis-recognition-first
#SBATCH --partition=cpu
#SBATCH --exclude=zits-slurmlogin1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:08:00
set -euo pipefail
umask 077
cd "${1:?worktree}"
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec "$2" -Bu -m tools.diagnostics.recognition_first --windows "$3" --out "$4" --plan configs/recognition_first_v1.json --previous reports/training_generalization_quantum_attribution_v1
