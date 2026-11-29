#!/usr/bin/env bash
#SBATCH --job-name=b2_delta_pilot
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=slurm/case_b2_delta_pilot_%j.out
#SBATCH --error=slurm/case_b2_delta_pilot_%j.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=4
. .venv/bin/activate
python -u -m training.train_case_b2_delta_pilot --fold "${FOLD:?FOLD must be set}" --train \
  --epochs 3 --batch-size 8 --lr 0.0001 --clip 0.5 --delta-weight 10
