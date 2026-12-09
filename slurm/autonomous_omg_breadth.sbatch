#!/usr/bin/env bash
#SBATCH --job-name=thesis-omg-source-breadth
#SBATCH --partition=cpu
#SBATCH --exclude=zits-slurmlogin1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:04:00
set -euo pipefail
umask 077
cd "${1:?worktree}"
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec "$2" -Bu -m tools.diagnostics.autonomous_omg_breadth --windows "$3" --prior "$4" --out "$5" --plan configs/autonomous_performance_v1.json --followup configs/autonomous_omg_breadth_v1.json
