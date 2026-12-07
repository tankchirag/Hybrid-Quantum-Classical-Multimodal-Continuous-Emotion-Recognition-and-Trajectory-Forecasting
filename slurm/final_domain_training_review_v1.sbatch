#!/usr/bin/env bash
#SBATCH --job-name=thesis_domain_controlled
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=03:00:00
#SBATCH --array=0-11%1
set -euo pipefail

domain="${1:?case or omg}"
repo="${2:?research worktree}"
project_python="${3:?existing Python}"
output="${4:?private output parent}"
methods=(b1 b2 b3 qsal)
seeds=(42 43 44)
id="${SLURM_ARRAY_TASK_ID:?}"
(( id >= 0 && id < 12 ))
method="${methods[id % 4]}"
seed="${seeds[id / 4]}"
cd "$repo"
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
run_parent="$output/${SLURM_ARRAY_JOB_ID}_${domain}_${method}_seed_${seed}"
mkdir -- "$run_parent"

case "$domain" in
  case)
    manifest="${5:?verified CASE development fold manifest}"
    fold="${6:?CASE fold index}"
    srun "$project_python" -B -m training.train_case_four_method_cv \
      --method "$method" --fold "$fold" --fold-manifest "$manifest" \
      --train --seed "$seed" --epochs 3 --batch-size 8 --lr 0.0001 \
      --weight-decay 0.0001 --clip 0.5 --output-dir "$run_parent"
    ;;
  omg)
    dataset="${5:?verified OMG dataset root}"
    windows="${6:?verified native window root}"
    "$project_python" -B - "$seed" "$run_parent/recipe.yaml" <<'PY'
import sys
import yaml
from pathlib import Path
recipe = yaml.safe_load(Path("configs/omg_production_remediation_gpu_review_v1.yaml").read_text())
recipe.update(seed=int(sys.argv[1]), split_seed=42)
with Path(sys.argv[2]).open("x") as stream:
    yaml.safe_dump(recipe, stream)
PY
    srun "$project_python" -B -m training.omg_production_remediation \
      --config-root configs --dataset-root "$dataset" --window-dir "$windows" \
      --recipe "$run_parent/recipe.yaml" --device cuda --save-checkpoints \
      --methods "$method" --out "$run_parent/run"
    ;;
  *) exit 2 ;;
esac
