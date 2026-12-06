#!/bin/bash
#SBATCH --job-name=b2_res_train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=slurm/b2_res_train_%j.out
#SBATCH --error=slurm/b2_res_train_%j.err

set -Eeuo pipefail

cd "${SLURM_SUBMIT_DIR}"
source .venv/bin/activate
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

python -u -m training.train_case_b2_residual_cv \
  --method b2 \
  --fold 1 \
  --epochs 3 \
  --batch-size 8 \
  --lr 0.0001 \
  --seed 42 \
  --train
