#!/usr/bin/env bash
#SBATCH --job-name=case_h1_eval
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=slurm/case_h1_eval_%j.out
#SBATCH --error=slurm/case_h1_eval_%j.err

set -Eeuo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
source .venv/bin/activate
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

RUN_DIR="${CASE_H1_RUN_DIR:-runs/case_b2_history_h1_cv/b2/fold_01/20261128_180117_120833}"
echo "Evaluation run: ${RUN_DIR}"
echo "SLURM job: ${SLURM_JOB_ID}"
srun python -u -m training.evaluate_case_b2_h1 --run-dir "${RUN_DIR}" --device cuda --batch-size 8
