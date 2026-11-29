#!/usr/bin/env bash
#SBATCH --job-name=case_delta_eval
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=slurm/case_b2_delta_eval_%j.out
#SBATCH --error=slurm/case_b2_delta_eval_%j.err

set -Eeuo pipefail

cd "${SLURM_SUBMIT_DIR:?}"
source .venv/bin/activate
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

srun python -u -m training.evaluate_case_b2_delta_h1 \
  --run-dir runs/case_b2_delta_h1_cv/b2/fold_01/20261128_193611_223998 \
  --device cuda \
  --batch-size 8
