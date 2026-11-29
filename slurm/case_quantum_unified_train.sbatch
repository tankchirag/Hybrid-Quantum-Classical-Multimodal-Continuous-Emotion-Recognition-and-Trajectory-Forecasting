#!/usr/bin/env bash
#SBATCH --job-name=case_quantum_cv
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --array=1-2%1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=slurm/case_quantum_cv_%A_%a.out
#SBATCH --error=slurm/case_quantum_cv_%A_%a.err

set -Eeuo pipefail

cd "${SLURM_SUBMIT_DIR:?}"
source .venv/bin/activate

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

case "${SLURM_ARRAY_TASK_ID}" in
  1) METHOD=b3 ;;
  2) METHOD=qsal ;;
  *) exit 2 ;;
esac

echo "METHOD=${METHOD}"
echo "JOB=${SLURM_JOB_ID}"

srun python -u -m training.train_case_four_method_cv \
  --method "${METHOD}" \
  --fold 1 \
  --train \
  --epochs 3 \
  --batch-size 8 \
  --lr 0.0001 \
  --weight-decay 0.0001 \
  --clip 0.5 \
  --seed 42
