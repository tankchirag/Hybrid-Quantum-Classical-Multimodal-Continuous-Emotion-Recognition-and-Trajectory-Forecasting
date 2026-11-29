#!/usr/bin/env bash
#SBATCH --job-name=case_h0_matched
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=slurm/case_h0_matched_%j.out
#SBATCH --error=slurm/case_h0_matched_%j.err

set -Eeuo pipefail

cd "${SLURM_SUBMIT_DIR:?}"
source .venv/bin/activate

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

srun python -u -m training.evaluate_case_b2_h0_matched \
  --run-dir \
  runs/case_four_method_cv/b2/fold_01/20261128_121138_003033 \
  --eligibility-dir \
  runs/case_h2_eligibility/fold_01_20261128T205337_933407Z \
  --device cuda \
  --batch-size 8
