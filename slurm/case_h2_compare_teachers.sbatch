#!/usr/bin/env bash
#SBATCH --job-name=h2_compare_teachers
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=slurm/h2_compare_teachers_%j.out
#SBATCH --error=slurm/h2_compare_teachers_%j.err

set -Eeuo pipefail

cd "${SLURM_SUBMIT_DIR:?}"
source .venv/bin/activate

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

srun python -u -m tools.diagnostics.compare_case_h2_teachers \
  --device cuda \
  --batch-size 8
