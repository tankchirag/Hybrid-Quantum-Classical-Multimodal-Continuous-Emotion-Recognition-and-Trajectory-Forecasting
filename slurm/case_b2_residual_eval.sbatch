#!/bin/bash
#SBATCH --job-name=b2_res_eval
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=slurm/b2_res_eval_%j.out
#SBATCH --error=slurm/b2_res_eval_%j.err

set -Eeuo pipefail

cd "${SLURM_SUBMIT_DIR}"
source .venv/bin/activate
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

python -u \
  tools/diagnostics/evaluate_case_b2_residual_generalization.py \
  --method b2 \
  --run runs/case_b2_residual_h0/b2/fold_01/20261130_104214_011295 \
  --splits train val \
  --batch-size 8 \
  --device cuda \
  --output runs/case_b2_residual_h0/residual_fold01_generalization.json
