#!/usr/bin/env bash
#SBATCH --job-name=case_b2_fixed_eval
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=case_b2_fixed_eval_%j.out
#SBATCH --error=case_b2_fixed_eval_%j.err

# Submit from the repository root using:
#   sbatch evaluate_case_b2_fixed.sbatch
# Do not execute this script directly with bash or the VS Code Run button.
set -Eeuo pipefail

PROJECT_DIR="$HOME/projects/Hybrid-Quantum-Classical-Multimodal-Continuous-Emotion-Recognition-and-Trajectory-Forecasting"
RUN_REL="runs/case_b2_fixed_smoke/20261122_211522"
REPORT_REL="$RUN_REL/diagnostics_global.json"
EVALUATOR="tools/diagnostics/evaluate_case_b2_fixed.py"

on_exit() {
    code=$?
    echo "============================================================"
    echo "Finished UTC: $(date -u +'%Y-%m-%dT%H:%M:%SZ')"
    echo "Exit code: $code"
    echo "Job ID: ${SLURM_JOB_ID:-not-allocated}"
    echo "============================================================"
}
trap on_exit EXIT

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo 'ERROR: No SLURM allocation detected. Submit with: sbatch evaluate_case_b2_fixed.sbatch' >&2
    exit 2
fi

cd "$PROJECT_DIR"
[[ -f .venv/bin/activate ]] || { echo "ERROR: missing .venv" >&2; exit 3; }
[[ -f "$EVALUATOR" ]] || { echo "ERROR: missing $EVALUATOR" >&2; exit 4; }
[[ -f "$RUN_REL/best.pt" ]] || { echo "ERROR: missing $RUN_REL/best.pt" >&2; exit 5; }
[[ -f "$RUN_REL/config_used.json" ]] || { echo "ERROR: missing $RUN_REL/config_used.json" >&2; exit 6; }
if [[ -e "$REPORT_REL" ]]; then
    echo "ERROR: $REPORT_REL already exists. Not overwriting it." >&2
    exit 7
fi

source .venv/bin/activate
export PYTHONPATH="$PROJECT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

echo "============================================================"
echo "CASE B2 FIXED / NO HISTORY — FULL VALIDATION (READ ONLY)"
echo "Started UTC: $(date -u +'%Y-%m-%dT%H:%M:%SZ')"
echo "Job ID: $SLURM_JOB_ID"
echo "Host: $(hostname)"
echo "Project: $PROJECT_DIR"
echo "Checkpoint: $RUN_REL/best.pt"
echo "Report: $REPORT_REL"
echo "Python: $(command -v python)"
echo "============================================================"

python -m py_compile "$EVALUATOR"
python - <<'PY'
import torch
print('PyTorch:', torch.__version__, flush=True)
print('CUDA available:', torch.cuda.is_available(), flush=True)
if not torch.cuda.is_available():
    raise SystemExit('ERROR: No CUDA GPU available inside job allocation')
print('GPU:', torch.cuda.get_device_name(0), flush=True)
PY

# srun ensures execution within the allocated compute job.
srun --ntasks=1 python -u "$EVALUATOR" \
    --run "$RUN_REL" \
    --max-batches 0 \
    --batch-size 4 \
    --device cuda \
    --output "$REPORT_REL"

[[ -s "$REPORT_REL" ]] || { echo "ERROR: evaluation returned but report missing/empty" >&2; exit 8; }
echo 'SUCCESS: Global validation JSON generated.'
python - "$REPORT_REL" <<'PY'
import json, sys
p = sys.argv[1]
with open(p) as f:
    d = json.load(f)
print('Validation batches:', d['validation_batches'])
print('Partial validation:', d['partial_validation'])
for task, labels in d['metrics'].items():
    print('\n' + task)
    for name, m in labels.items():
        print(f"  {name}: CCC={m['ccc']:.4f}, RMSE={m['rmse']:.4f}, MAE={m['mae']:.4f}")
print('\nHorizon diversity:')
for name, item in d['within_sample_horizon_diversity'].items():
    print(f"  {name}: {item}")
PY
