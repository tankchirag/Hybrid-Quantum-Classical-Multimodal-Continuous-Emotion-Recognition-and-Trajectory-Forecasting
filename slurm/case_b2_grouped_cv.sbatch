#!/usr/bin/env bash
#SBATCH --job-name=b2_cv
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --output=slurm/case_b2_cv_%j.out
#SBATCH --error=slurm/case_b2_cv_%j.err
set -Eeuo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
: "${FOLD:?Set FOLD=1..5 using sbatch --export=ALL,FOLD=1 ...}"
python -m py_compile training/train_case_b2_grouped_cv.py
srun python -u -m training.train_case_b2_grouped_cv \
  --fold "$FOLD" --train --epochs 3 --batch-size 8 --lr 0.0001 --clip 0.5
