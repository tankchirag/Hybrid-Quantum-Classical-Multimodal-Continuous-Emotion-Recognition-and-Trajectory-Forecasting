#!/usr/bin/env bash
#SBATCH --job-name=case_v2_diag_f1
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=slurm/case_v2_diag_%j.out
#SBATCH --error=slurm/case_v2_diag_%j.err

set -Eeuo pipefail
REPO=/hpc/home/chandrayan/projects/Thesis-CASE-V2
PYTHON=/hpc/home/chandrayan/projects/Hybrid-Quantum-Classical-Multimodal-Continuous-Emotion-Recognition-and-Trajectory-Forecasting/.venv/bin/python
DATA=/hpc/faststorage/chandrayan/thesis_case_v2/dataset
RUN=runs/case_v2/b2/fold_01/20261204_155800_999479

cd "$REPO"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1

echo '=== CASE-V2 B2 read-only diagnostics ==='
date -Is
git rev-parse HEAD
"$PYTHON" -c 'import torch; assert torch.cuda.is_available(); print("GPU:", torch.cuda.get_device_name(0))'

# Default: validate original 7,100 held-out windows and checkpoint MSE first.
# Full train+val only when explicitly requested with DIAG_SPLITS="train validation".
read -r -a SPLITS <<< "${DIAG_SPLITS:-validation}"
case "${SPLITS[*]}" in
  validation|"train validation") ;;
  *) echo "DIAG_SPLITS must be 'validation' or 'train validation'" >&2; exit 2 ;;
esac
OUT="runs/case_v2/diagnostics/fold01_12162_${SLURM_JOB_ID}"
test ! -e "$OUT" || { echo "Output exists; refusing overwrite: $OUT" >&2; exit 1; }

srun "$PYTHON" -u -m tools.diagnostics.evaluate_case_v2_b2_checkpoint \
   --run "$RUN" --dataset-root "$DATA" \
   --splits "${SPLITS[@]}" \
   --device cuda --batch-size 8 --output-dir "$OUT"

echo '=== V2 diagnostics completed ==='
date -Is
