#!/usr/bin/env bash
#SBATCH --job-name=case_b2_h1
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=slurm/case_b2_h1_%j.out
#SBATCH --error=slurm/case_b2_h1_%j.err

set -Eeuo pipefail

cd "${SLURM_SUBMIT_DIR:?Missing SLURM_SUBMIT_DIR}"
source .venv/bin/activate

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

echo "Git commit: ${CASE_GIT_COMMIT:-unknown}"
echo "SLURM job: ${SLURM_JOB_ID}"
echo "Start: $(date -u --iso-8601=seconds)"

srun python -u -m training.smoke_case_b2_history \
  --fold 1 \
  --batch-size 8 \
  --examples 2

echo "End: $(date -u --iso-8601=seconds)"
