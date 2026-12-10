#!/usr/bin/env bash
#SBATCH --job-name=thesis-checkpoint-recovery
#SBATCH --partition=cpu
#SBATCH --exclude=zits-slurmlogin1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:07:00
set -euo pipefail
umask 077
cd "${1:?worktree}"
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec "$2" -Bu -m tools.diagnostics.audit_research_registry --recover configs/research_checkpoint_recovery_v1.json --out "$3"
