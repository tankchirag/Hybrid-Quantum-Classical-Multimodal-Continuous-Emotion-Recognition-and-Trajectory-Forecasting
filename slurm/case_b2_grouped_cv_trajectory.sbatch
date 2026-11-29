#!/usr/bin/env bash
#SBATCH --job-name=b2_cv_trajectory
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=slurm/case_b2_cv_trajectory_%j.out
#SBATCH --error=slurm/case_b2_cv_trajectory_%j.err
set -Eeuo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
python -m py_compile tools/diagnostics/evaluate_case_b2_grouped_cv_trajectories.py
srun python -u tools/diagnostics/evaluate_case_b2_grouped_cv_trajectories.py \
  --runs-root runs/case_b2_grouped_cv/20261126 \
  --fold-manifest runs/case_b2_cv_folds/20261126/fold_manifest.json \
  --output-dir runs/case_b2_grouped_cv_trajectory/20261126 \
  --device cuda --batch-size 8
