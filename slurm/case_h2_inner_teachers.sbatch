#!/usr/bin/env bash
#SBATCH --job-name=h2_inner_teacher
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --array=1-4%2
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=slurm/h2_inner_%A_%a.out
#SBATCH --error=slurm/h2_inner_%A_%a.err

set -Eeuo pipefail

cd "${SLURM_SUBMIT_DIR:?}"
source .venv/bin/activate

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

srun python -u -m training.train_case_h2_inner_teacher \
  --inner-fold "${SLURM_ARRAY_TASK_ID}" \
  --epochs 3 \
  --patience 2 \
  --batch-size 8
