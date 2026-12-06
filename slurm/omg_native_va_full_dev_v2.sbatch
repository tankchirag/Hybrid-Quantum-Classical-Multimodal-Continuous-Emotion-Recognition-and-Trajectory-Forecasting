#!/usr/bin/env bash
#SBATCH --job-name=omg-va-v2
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/omg_va_v2_%j.out
#SBATCH --error=logs/omg_va_v2_%j.err

set -Eeuo pipefail

REPO=/hpc/home/chandrayan/projects/thesis-omg-phase2
DATA=/hpc/faststorage/chandrayan/thesis_omg_phase2/datasets
PYTHON=/hpc/home/chandrayan/projects/Hybrid-Quantum-Classical-Multimodal-Continuous-Emotion-Recognition-and-Trajectory-Forecasting/.venv/bin/python

cd "$REPO"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1

echo "=== OMG NATIVE VA FULL DEVELOPMENT V2 ==="
date -Is
hostname
git rev-parse HEAD

test ! -e "$DATA/omg_native_va_windows_full_dev_candidate_v2" || {
    echo "ERROR: Output already exists"
    exit 1
}

srun "$PYTHON" -u -m tools.preprocessing.run_omg_window_config \
    --config configs/experiments/omg_native_va_full_dev_candidate_v2.yaml \
    --repo-root "$DATA"

echo "=== WINDOW GENERATION COMPLETED ==="
date -Is
