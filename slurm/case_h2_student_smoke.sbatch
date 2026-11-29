#!/usr/bin/env bash
#SBATCH --job-name=case_h2_smoke
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=slurm/case_h2_smoke_%j.out
#SBATCH --error=slurm/case_h2_smoke_%j.err
set -Eeuo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source .venv/bin/activate
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
srun python -u -m training.train_case_b2_h2_cv --smoke --epochs 7 --patience 2 --batch-size 8
