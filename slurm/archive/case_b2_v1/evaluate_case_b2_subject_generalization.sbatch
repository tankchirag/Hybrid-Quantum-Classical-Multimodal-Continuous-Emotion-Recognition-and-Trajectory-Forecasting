#!/bin/bash
#SBATCH --job-name=b2-subject-eval
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --output=b2_subject_eval_%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
srun python -u tools/diagnostics/evaluate_case_b2_subject_generalization.py \
  --run runs/case_b2_fixed_mse_stability/20261122_224553_104391 \
  --splits train val \
  --device cuda \
  --batch-size 8 \
  --max-batches 0 \
  --output runs/case_b2_fixed_mse_stability/20261122_224553_104391/subject_generalization_full.json
