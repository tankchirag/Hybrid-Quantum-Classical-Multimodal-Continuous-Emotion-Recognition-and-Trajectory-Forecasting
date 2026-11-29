#!/usr/bin/env bash
#SBATCH --job-name=case4_audit
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=slurm/case4_audit_%j.out
#SBATCH --error=slurm/case4_audit_%j.err
set -Eeuo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
python tools/audit/audit_case_four_methods.py
