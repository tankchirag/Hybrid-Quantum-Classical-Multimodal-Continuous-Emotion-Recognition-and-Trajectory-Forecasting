#!/usr/bin/env bash
#SBATCH --job-name=b2_depthaware
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=b2_depthaware_%j.out
#SBATCH --error=b2_depthaware_%j.err
set -Eeuo pipefail
cd "$HOME/projects/Hybrid-Quantum-Classical-Multimodal-Continuous-Emotion-Recognition-and-Trajectory-Forecasting"
source .venv/bin/activate
export PYTHONPATH="$PWD"
RUN="runs/case_b2_decoder2_ablation/20261123_120020_109147"
srun python -u tools/diagnostics/evaluate_case_b2_trajectory_depthaware.py \
    --run "$RUN" --max-batches 0 --batch-size 4 --device cuda \
    --output "$RUN/trajectory_diagnostics_depthaware.json" \
    > "$RUN/trajectory_diagnostics_depthaware.log"
srun python -u tools/diagnostics/diagnose_b2_decoder_dynamics_depthaware.py \
    --run "$RUN" --batch-size 4 --device cuda \
    --output "$RUN/decoder_probe_depthaware.json" \
    > "$RUN/decoder_probe_depthaware.log"
echo "SUCCESS: Two-layer checkpoint evaluated and probed"
