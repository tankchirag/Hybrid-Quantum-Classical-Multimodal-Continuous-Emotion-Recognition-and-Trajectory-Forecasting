#!/usr/bin/env bash
#SBATCH --job-name=case_pqc_bridge
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=slurm/case_pqc_bridge_%j.out
#SBATCH --error=slurm/case_pqc_bridge_%j.err
set -Eeuo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
python -m py_compile quantum/unified_pqc.py tools/diagnostics/test_pqc_device_bridge.py
srun python -u tools/diagnostics/test_pqc_device_bridge.py --require-cuda --backend default.qubit
