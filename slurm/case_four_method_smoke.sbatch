#!/usr/bin/env bash
#SBATCH --job-name=case_4m_smoke
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --array=0-3%1
#SBATCH --output=slurm/case_4m_smoke_%A_%a.out
#SBATCH --error=slurm/case_4m_smoke_%A_%a.err
set -Eeuo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
methods=(b1 b2 b3 qsal)
method="${methods[$SLURM_ARRAY_TASK_ID]}"
echo "SMOKE METHOD=$method FOLD=1"
srun python -u -m training.train_case_four_method_cv --method "$method" --fold 1 --smoke --batch-size 1
