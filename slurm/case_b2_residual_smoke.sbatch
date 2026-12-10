#!/bin/bash
#SBATCH --job-name=b2_res_smoke
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=slurm/b2_res_smoke_%j.out
#SBATCH --error=slurm/b2_res_smoke_%j.err

set -Eeuo pipefail

cd "${SLURM_SUBMIT_DIR}"
source .venv/bin/activate
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

python -u -m training.train_case_b2_residual_cv \
  --method b2 --fold 1 --smoke
