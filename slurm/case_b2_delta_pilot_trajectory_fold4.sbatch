#!/usr/bin/env bash
#SBATCH --job-name=b2_delta_eval_f4
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --output=slurm/case_b2_delta_eval_f4_%j.out
#SBATCH --error=slurm/case_b2_delta_eval_f4_%j.err
set -Eeuo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
python -m py_compile tools/diagnostics/evaluate_case_b2_delta_pilot.py
srun python -u tools/diagnostics/evaluate_case_b2_delta_pilot.py \
 --fold 4 \
 --baseline-run runs/case_b2_grouped_cv/20261126/fold_04/20261126_214906_962289 \
 --pilot-run runs/case_b2_delta_pilot/20261127/fold_04/20261127_183047_063075 \
 --output-dir runs/case_b2_delta_pilot_trajectory/20261127/fold_04 \
 --device cuda --batch-size 8
