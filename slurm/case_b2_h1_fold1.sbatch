#!/usr/bin/env bash
#SBATCH --job-name=case_b2_h1_f1
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=slurm/case_b2_h1_train_%j.out
#SBATCH --error=slurm/case_b2_h1_train_%j.err

set -Eeuo pipefail

cd "${SLURM_SUBMIT_DIR:?Missing SLURM_SUBMIT_DIR}"
source .venv/bin/activate

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

echo "CASE B2 H1, oracle-lagged VA, ratio 4"
echo "Job: ${SLURM_JOB_ID}"
echo "Git HEAD: ${CASE_GIT_COMMIT:-unknown}"
echo "Started: $(date -u --iso-8601=seconds)"

srun python -u -m training.train_case_b2_history_cv \
  --method b2 \
  --fold 1 \
  --train \
  --epochs 3 \
  --batch-size 8 \
  --lr 0.0001 \
  --weight-decay 0.0001 \
  --clip 0.5 \
  --seed 42

echo "Finished: $(date -u --iso-8601=seconds)"
