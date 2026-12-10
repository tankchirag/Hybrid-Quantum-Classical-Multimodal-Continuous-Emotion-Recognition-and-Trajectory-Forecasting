#!/usr/bin/env bash
#SBATCH --job-name=b2_compare
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=b2_compare_%j.out
#SBATCH --error=b2_compare_%j.err

set -Eeuo pipefail

cd "$HOME/projects/Hybrid-Quantum-Classical-Multimodal-Continuous-Emotion-Recognition-and-Trajectory-Forecasting"
source .venv/bin/activate
export PYTHONPATH="$PWD"

FULL="runs/case_b2_fixed_mse_full/20261122_220107_937129"
SAFE="runs/case_b2_fixed_mse_stability/20261122_224553_104391"

for RUN in "$FULL" "$SAFE"; do
    echo "Evaluating $RUN"

    srun python -u tools/diagnostics/evaluate_case_b2_fixed.py \
        --run "$RUN" \
        --max-batches 0 \
        --batch-size 4 \
        --device cuda \
        --output "$RUN/diagnostics_best.json" \
        > "$RUN/diagnostics_best.log"

    echo "Completed $RUN"
done

echo "SUCCESS: Both checkpoints evaluated"
