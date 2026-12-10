#!/usr/bin/env bash
#SBATCH --job-name=b2_decoder_probe
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=b2_decoder_probe_%j.out
#SBATCH --error=b2_decoder_probe_%j.err
set -Eeuo pipefail
cd "$HOME/projects/Hybrid-Quantum-Classical-Multimodal-Continuous-Emotion-Recognition-and-Trajectory-Forecasting"
source .venv/bin/activate
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python -m py_compile tools/diagnostics/diagnose_b2_decoder_dynamics.py
for RUN in \
  runs/case_b2_fixed_mse_full/20261122_220107_937129 \
  runs/case_b2_fixed_mse_stability/20261122_224553_104391; do
  echo "Probing $RUN"
  srun python -u tools/diagnostics/diagnose_b2_decoder_dynamics.py \
    --run "$RUN" --batch-size 4 --device cuda \
    --output "$RUN/decoder_probe.json"
done
