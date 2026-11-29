#!/usr/bin/env bash
#SBATCH --job-name=h2_rec_teacher
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=slurm/h2_rec_teacher_%j.out
#SBATCH --error=slurm/h2_rec_teacher_%j.err

set -Eeuo pipefail

cd "${SLURM_SUBMIT_DIR:?}"
source .venv/bin/activate

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

srun python -u -m training.train_case_h2_recognition_teacher \
  --epochs 7 \
  --min-epochs 3 \
  --patience 2 \
  --batch-size 8
