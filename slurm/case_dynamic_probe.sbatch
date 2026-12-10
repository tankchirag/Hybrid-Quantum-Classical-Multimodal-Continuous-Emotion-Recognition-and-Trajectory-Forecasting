#!/bin/bash
#SBATCH --job-name=case_change_probe
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=slurm/case_change_probe_%j.out
#SBATCH --error=slurm/case_change_probe_%j.err

set -Eeuo pipefail
cd "${SLURM_SUBMIT_DIR}"
source .venv/bin/activate
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

python -u tools/diagnostics/probe_case_physio_dynamic_ablation.py
