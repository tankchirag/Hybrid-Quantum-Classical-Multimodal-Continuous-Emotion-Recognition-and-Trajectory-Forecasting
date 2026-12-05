#!/usr/bin/env bash
#SBATCH --job-name=case_decoder_audit
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=02:00:00
#SBATCH --output=slurm/case_decoder_audit_%j.out
#SBATCH --error=slurm/case_decoder_audit_%j.err

set -Eeuo pipefail

REPO=/hpc/home/chandrayan/projects/Thesis-CASE-V2
V1=/hpc/home/chandrayan/projects/Hybrid-Quantum-Classical-Multimodal-Continuous-Emotion-Recognition-and-Trajectory-Forecasting
DATA=/hpc/faststorage/chandrayan/thesis_case_v2/dataset
PYTHON="$V1/.venv/bin/python"

cd "$REPO"

export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1

echo "=== FROZEN DECODER COLLAPSE AUDIT ==="
date -Is
git rev-parse HEAD

srun "$PYTHON" -u -m tools.diagnostics.audit_case_v2_decoder_collapse \
  --baseline-run "runs/case_v2/controlled_b2/training/v2/fold_01/20261204_221223_151542" \
  --delta-run "runs/case_v2/delta_ablation/lambda_1/fold_01/20261205_122957_680253" \
  --dataset-root "$DATA" \
  --preflight "runs/case_v2/controlled_b2/preflight_fold01_seed42_v1/preflight.json" \
  --output-dir "runs/case_v2/delta_ablation/decoder_audits/fold01_${SLURM_JOB_ID}"

echo "=== DECODER AUDIT FINISHED ==="
date -Is
